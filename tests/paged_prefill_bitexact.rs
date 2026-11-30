//! Dense vs paged prefill, bit for bit: the same token ids prefilled in the same chunks, comparing the
//! logits of every chunk's last position (raw f32 bits) and, at the end, every slot's K/V rows the
//! page pool must hold (every position of a full-attention slot, the final window of a sliding-window
//! slot). Needs the IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_prefill_bitexact -- --ignored --nocapture
//!
//! Two processes, one engine each (dense writes the reference, paged compares), like
//! tests/paged_bitexact.rs: the first engine has to be gone before the second is mapped.

use inkling::engine::{Engine, HD, NKV, N_SLOT, EXT};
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

/// prefill `toks` in `chunk`-sized batches, keeping the logits of every batch's last position
fn collect(ctx: usize, chunk: usize, toks: &[u32]) -> (Vec<Vec<f32>>, Vec<(Vec<u16>, Vec<u16>)>) {
    let eng = Engine::load(&model(), ctx);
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
    (logits, cached_rows(&eng, n))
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

fn case(ctx: usize, n_tok: usize, chunk: usize, path: &str) {
    let toks = prompt(n_tok);
    // the engine's chunk size is configuration; `collect` splits the prompt the same way
    std::env::set_var("INK_CHUNK", chunk.to_string());
    if std::env::var("PAGED_PF_ROLE").is_err() {
        let exe = std::env::current_exe().unwrap();
        for role in ["dense", "paged"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "paged_prefill_is_bit_identical", "--ignored", "--nocapture"])
                .env("PAGED_PF_ROLE", role).env("PAGED_PF_CTX", ctx.to_string())
                .env("PAGED_PF_NS", n_tok.to_string()).env("PAGED_PF_CHUNK", chunk.to_string())
                .env("PAGED_PF_FILE", path)
                .status().unwrap();
            assert!(st.success(), "{role} pass failed");
        }
        return;
    }
    let role = std::env::var("PAGED_PF_ROLE").unwrap();
    if role == "dense" {
        std::env::remove_var("INK_PAGED_KV");
        let (logits, rows) = collect(ctx, chunk, &toks);
        println!("dense: {} chunk logits, {} rows", logits.len(), rows.len());
        dump(path, &logits, &rows);
    } else {
        std::env::set_var("INK_PAGED_KV", "1");
        let (ref_logits, ref_rows) = load_dump(path);
        let (logits, rows) = collect(ctx, chunk, &toks);
        assert_eq!(ref_logits.len(), logits.len());
        let mut worst = 0f32;
        for (i, (a, b)) in ref_logits.iter().zip(&logits).enumerate() {
            let mut step = 0f32;
            for (&p, &q) in a.iter().zip(b) {
                if p.to_bits() != q.to_bits() { step = step.max((p - q).abs()); }
            }
            if step != 0.0 { println!("  chunk {i}: max abs diff {step:e}"); }
            worst = worst.max(step);
        }
        let mut bad = 0;
        for (i, (a, b)) in ref_rows.iter().zip(&rows).enumerate() {
            if a.0 != b.0 || a.1 != b.1 { bad += 1; if bad <= 8 { println!("  row {i} differs"); } }
        }
        println!("ctx {ctx} chunk {chunk} {n_tok} tok: {} chunk logits max abs diff {worst:e}; {} / {} cached rows differ",
                 ref_logits.len(), bad, ref_rows.len());
        assert!(worst == 0.0, "ctx {ctx} chunk {chunk}: dense and paged prefill logits differ");
        assert_eq!(bad, 0, "ctx {ctx} chunk {chunk}: dense and paged cached K/V rows differ");
    }
}

#[test]
#[ignore]
fn paged_prefill_is_bit_identical() {
    if std::env::var("PAGED_PF_ROLE").is_ok() {
        let envn = |k: &str, d: usize| std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d);
        case(envn("PAGED_PF_CTX", 1024), envn("PAGED_PF_NS", 900), envn("PAGED_PF_CHUNK", 256),
             &std::env::var("PAGED_PF_FILE").unwrap());
        return;
    }
    let dir = std::env::temp_dir();
    let dir = dir.to_str().unwrap().to_string();
    for (ctx, n, chunk) in [(1024, 1000, 256), (1024, 1000, 1024), (4160, 4096, 256), (4160, 4096, 1024)] {
        case(ctx, n, chunk, &format!("{dir}/paged-pf-{ctx}-{chunk}.bin"));
    }
    if std::env::var("PAGED_PF_FULL").is_ok() {
        case(8320, 8192, 256, &format!("{dir}/paged-pf-8320-256.bin"));
        case(8320, 8192, 1024, &format!("{dir}/paged-pf-8320-1024.bin"));
    }
}
