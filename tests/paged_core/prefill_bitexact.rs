//! Dense vs paged prefill, bit for bit: the same token ids prefilled in the same chunks, comparing the
//! logits of every chunk's last position (raw f32 bits) and, at the end, every slot's K/V rows the
//! page pool must hold (every position of a full-attention slot, the final window of a sliding-window
//! slot). Needs the IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_prefill_bitexact -- --ignored --nocapture
//!
//! Two processes (dense writes the reference, paged compares), like tests/paged_bitexact.rs: the
//! first engine has to be gone before the second is mapped. Each process loads the model once per
//! chunk size and resets between prompt lengths.

use inkling::engine::{Engine, HD, N_SLOT, EXT};
use inkling::paged::KV_BLK;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13)) % 50_000) as u32).collect() }

/// K and V of group 0 for one (slot, position), wherever the cache is: the dense ring or the page pool
fn kv_row(eng: &Engine, slot: usize, pos: usize) -> (Vec<u16>, Vec<u16>) {
    let (swa, i) = eng.slot_kind[slot];
    let read = |buf: &inkling::metal::Buf, base: usize| -> Vec<u16> {
        let p = buf.contents().as_ptr() as *const u16;
        unsafe { std::slice::from_raw_parts(p.add(base), HD) }.to_vec()
    };
    if let Some(p) = eng.paged.borrow().as_ref() {
        let (class, table) = if swa { (&p.swa, &p.seqs[0].swa) } else { (&p.full, &p.seqs[0].full) };
        let pid = table.entries[table.index_of(pos / KV_BLK)];
        assert!(pid != u32::MAX, "page {pos} is not mapped");
        let k = class.row(pid, i, 0, 0, pos % KV_BLK);
        let v = class.row(pid, i, 1, 0, pos % KV_BLK);
        (read(&class.buf, k), read(&class.buf, v))
    } else {
        let (kb, vb, cap) = eng.kv_slot(slot);
        let buf = if swa { eng.kv_swa.borrow() } else { eng.kv_full.borrow() };
        let idx = if swa { pos % cap as usize } else { pos };
        (read(&buf, kb as usize + idx * HD), read(&buf, vb as usize + idx * HD))
    }
}

/// the rows the paged cache must hold at `n`: every position of a full-attention slot, the visible
/// window of a sliding-window slot
fn cached_rows(eng: &Engine, n: usize) -> Vec<(Vec<u16>, Vec<u16>)> {
    let lo = n.saturating_sub(EXT);
    let mut out = Vec::new();
    for slot in 0..N_SLOT {
        let (swa, _) = eng.slot_kind[slot];
        let from = if swa { lo } else { 0 };
        for pos in from..n { out.push(kv_row(eng, slot, pos)); }
    }
    out
}

/// prefill `toks` in `chunk`-sized batches, keeping the logits of every batch's last position.
/// The engine is reused across cases: `reset` clears the cache and conv state first.
fn collect(eng: &Engine, chunk: usize, toks: &[u32]) -> (Vec<Vec<f32>>, Vec<(Vec<u16>, Vec<u16>)>) {
    eng.reset();
    eng.set_tokens(0, toks);
    let n = toks.len();
    eng.reserve(n + 1, true);
    eng.ensure_batch(n.min(chunk));
    let mut logits = Vec::new();
    let mut p0 = 0;
    while p0 < n {
        let t = (n - p0).min(chunk);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        logits.push(eng.logits().to_vec());
        p0 += t;
    }
    eng.paged_finish_prefill();
    (logits, cached_rows(eng, n))
}

fn dump(path: &str, logits: &[Vec<f32>], rows: &[(Vec<u16>, Vec<u16>)]) {
    let mut b = Vec::new();
    b.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    b.extend_from_slice(&(logits[0].len() as u32).to_le_bytes());
    b.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for v in logits { for &x in v { b.extend_from_slice(&x.to_le_bytes()); } }
    for (k, v) in rows { for &x in k.iter().chain(v.iter()) { b.extend_from_slice(&x.to_le_bytes()); } }
    std::fs::write(path, b).unwrap();
}

fn load_dump(path: &str) -> (Vec<Vec<f32>>, Vec<(Vec<u16>, Vec<u16>)>) {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (nc, nv, nr) = (u(0), u(4), u(8));
    let mut o = 12;
    let mut logits = Vec::new();
    for _ in 0..nc {
        logits.push((0..nv).map(|_| { let x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect::<Vec<f32>>());
    }
    let mut rows = Vec::new();
    for _ in 0..nr {
        let k = (0..HD).map(|_| { let x = u16::from_le_bytes(b[o..o + 2].try_into().unwrap()); o += 2; x }).collect();
        let v = (0..HD).map(|_| { let x = u16::from_le_bytes(b[o..o + 2].try_into().unwrap()); o += 2; x }).collect();
        rows.push((k, v));
    }
    (logits, rows)
}

fn compare(case: &str, ref_logits: &[Vec<f32>], logits: &[Vec<f32>], ref_rows: &[(Vec<u16>, Vec<u16>)], rows: &[(Vec<u16>, Vec<u16>)]) {
    assert_eq!(ref_logits.len(), logits.len());
    let mut worst = 0f32;
    for (i, (a, b)) in ref_logits.iter().zip(logits).enumerate() {
        let mut step = 0f32;
        for (&p, &q) in a.iter().zip(b) {
            if p.to_bits() != q.to_bits() { step = step.max((p - q).abs()); }
        }
        if step != 0.0 { println!("  chunk {i}: max abs diff {step:e}"); }
        worst = worst.max(step);
    }
    let mut bad = 0;
    for (a, b) in ref_rows.iter().zip(rows) {
        if a.0 != b.0 || a.1 != b.1 { bad += 1; if bad <= 8 { println!("  row {bad} differs"); } }
    }
    println!("{case}: {} chunk logits max abs diff {worst:e}; {} / {} cached rows differ", ref_logits.len(), bad, ref_rows.len());
    assert!(worst == 0.0, "{case}: dense and paged prefill logits differ");
    assert_eq!(bad, 0, "{case}: dense and paged cached K/V rows differ");
}

/// one role's whole run: load the model once at `ctx`, then prefill every `ns` entry in turn
fn run_role(role: &str, chunk: usize, ctx: usize, ns: &[usize], dir: &str) {
    if role == "paged" { std::env::set_var("INK_PAGED_KV", "1"); } else { std::env::remove_var("INK_PAGED_KV"); }
    std::env::set_var("INK_CHUNK", chunk.to_string());
    let eng = Engine::load(&model(), ctx);
    for &n in ns {
        let case = format!("ctx {ctx} chunk {chunk} {n} tok");
        let (logits, rows) = collect(&eng, chunk, &prompt(n));
        let path = format!("{dir}/paged-pf-{n}-{chunk}.bin");
        if role == "dense" {
            println!("dense {case}: {} chunk logits, {} rows", logits.len(), rows.len());
            dump(&path, &logits, &rows);
        } else {
            let (ref_logits, ref_rows) = load_dump(&path);
            compare(&case, &ref_logits, &logits, &ref_rows, &rows);
        }
    }
}

#[test]
#[ignore]
fn paged_prefill_is_bit_identical() {
    let dir = std::env::temp_dir();
    let dir = dir.to_str().unwrap().to_string();
    if let Ok(role) = std::env::var("PAGED_PF_ROLE") {
        let envn = |k: &str, d: usize| std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d);
        let ns: Vec<usize> = std::env::var("PAGED_PF_NS").unwrap().split(',').map(|v| v.parse().unwrap()).collect();
        run_role(&role, envn("PAGED_PF_CHUNK", 256), envn("PAGED_PF_CTX", 1024), &ns, &dir);
        return;
    }
    let full = std::env::var("PAGED_PF_FULL").is_ok();
    let ns: Vec<usize> = if full { vec![1000, 4096, 8192] } else { vec![1000, 4096] };
    let ctx = if full { 8320 } else { 4160 };
    let exe = std::env::current_exe().unwrap();
    for chunk in [256usize, 1024] {
        for role_name in ["dense", "paged"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "prefill_bitexact::paged_prefill_is_bit_identical", "--ignored", "--nocapture"])
                .env("PAGED_PF_ROLE", role_name).env("PAGED_PF_CTX", ctx.to_string())
                .env("PAGED_PF_NS", ns.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(","))
                .env("PAGED_PF_CHUNK", chunk.to_string())
                .status().unwrap();
            assert!(st.success(), "{role_name} chunk {chunk} failed");
        }
    }
}
