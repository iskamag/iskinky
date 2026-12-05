//! `INK_LOOP_KV` semantic checks.
//!
//! A reader pass computes the current chunk's own K/V and reads the owner's cache for positions
//! before the chunk (the HF `last_loop` shape). That is deliberately chunk-dependent, so the checks
//! here are the two invariants that are not:
//!
//!  * a one-chunk prompt has no history, so `l02`/`last` must be bit-identical to `per_loop`;
//!  * at a fixed serving chunk size, dense and paged prefill must be bit-identical (logits and every
//!    cached K/V row). This is the check that catches a reader reading the wrapped dense ring, or
//!    the owner's current chunk clobbering the window `l02` still needs (`Engine::swa_ring`).
//!
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_core -- --ignored --nocapture loop_kv

use inkling::engine::{BatchSample, Engine, PackedSeg, EXT, HD, N_SLOT};
use inkling::paged::KV_BLK;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13)) % 50_000) as u32).collect() }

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
        (read(&class.buf, class.row(pid, i, 0, 0, pos % KV_BLK)), read(&class.buf, class.row(pid, i, 1, 0, pos % KV_BLK)))
    } else {
        let (kb, vb, cap) = eng.kv_slot(slot);
        let buf = if swa { eng.kv_swa.borrow() } else { eng.kv_full.borrow() };
        let idx = if swa { pos % cap as usize } else { pos };
        (read(&buf, kb as usize + idx * HD), read(&buf, vb as usize + idx * HD))
    }
}

fn cached_rows(eng: &Engine, n: usize) -> Vec<(Vec<u16>, Vec<u16>)> {
    let lo = n.saturating_sub(EXT);
    let mut out = Vec::new();
    for slot in 0..N_SLOT {
        let (swa, _) = eng.slot_kind[slot];
        for pos in (if swa { lo } else { 0 })..n { out.push(kv_row(eng, slot, pos)); }
    }
    out
}

/// prefill one chunk (`chunk == n`) or the whole prompt, returning the last position's logits
fn prefill(eng: &Engine, chunk: usize, toks: &[u32]) -> Vec<f32> {
    eng.reset();
    eng.set_tokens(0, toks);
    eng.reserve(toks.len() + 1, true);
    eng.ensure_batch(toks.len().min(chunk));
    let mut p0 = 0;
    let mut last = Vec::new();
    while p0 < toks.len() {
        let t = (toks.len() - p0).min(chunk);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        p0 += t;
        last = eng.logits().to_vec();
    }
    last
}

fn dump(path: &str, logits: &[f32], rows: &[(Vec<u16>, Vec<u16>)]) {
    let mut b = Vec::new();
    b.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    b.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for &x in logits { b.extend_from_slice(&x.to_le_bytes()); }
    for (k, v) in rows { for &x in k.iter().chain(v.iter()) { b.extend_from_slice(&x.to_le_bytes()); } }
    std::fs::write(path, b).unwrap();
}

fn load_dump(path: &str) -> (Vec<f32>, Vec<(Vec<u16>, Vec<u16>)>) {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (nv, nr) = (u(0), u(4));
    let mut o = 8;
    let logits = (0..nv).map(|_| { let x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect();
    let rows = (0..nr).map(|_| {
        let k = (0..HD).map(|_| { let x = u16::from_le_bytes(b[o..o + 2].try_into().unwrap()); o += 2; x }).collect();
        let v = (0..HD).map(|_| { let x = u16::from_le_bytes(b[o..o + 2].try_into().unwrap()); o += 2; x }).collect();
        (k, v)
    }).collect();
    (logits, rows)
}

/// `case` is `exact` (one chunk vs per_loop), `paged` (dense vs paged at chunk 512), or `packed`
/// (single-stream paged vs packed prefill, both split 512+512)
fn run_role(case: &str, role: &str, mode: &str) {
    let (n, paged) = match (case, role) {
        ("exact", _) => (512, false),
        ("paged", "ref") => (4096, false),
        ("paged", "cmp") => (4096, true),
        ("packed", _) => (1572, true),
        other => panic!("unknown case {other:?}"),
    };
    std::env::set_var("INK_CHUNK", "512");
    std::env::set_var("INK_STRICT_PARITY", "1");
    if mode == "per_loop" { std::env::remove_var("INK_LOOP_KV"); } else { std::env::set_var("INK_LOOP_KV", mode); }
    if paged { std::env::set_var("INK_PAGED_KV", "1"); } else { std::env::remove_var("INK_PAGED_KV"); }
    let eng = Engine::load(&model(), 4160);
    std::env::remove_var("INK_LOOP_KV");
    let toks = prompt(n);
    let logits = if case == "packed" {
        // same two chunk boundaries in both roles; only the packed path changes
        eng.reset();
        eng.set_tokens(0, &toks);
        eng.reserve(n + 1, true);
        eng.ensure_batch(512);
        let mut last = Vec::new();
        let mut p0 = 0;
        while p0 < n {
            let len = (n - p0).min(512);
            let segs = [PackedSeg { seq: 0, p0, len, want_logits: true,
                                    sample: BatchSample::greedy(), swa_min_kpos: 0 }];
            if let Some(v) = eng.prefill_packed_with_logits(&segs)[0].take() { last = v; }
            p0 += len;
        }
        last
    } else {
        prefill(&eng, 512, &toks)
    };
    let rows = if case == "exact" { Vec::new() } else {
        if eng.paged_mode { eng.paged_finish_prefill(); }
        cached_rows(&eng, n)
    };
    // one decode step over the prefilled history (single-stream vs the batched twin), so a reader's
    // late-write restore is checked on the batched path too
    let dec = if case == "packed" {
        eng.set_tokens_on(0, n, &[42]);
        if role == "ref" {
            eng.step_on(0, n, true, false).waitUntilCompleted();
            eng.logits().to_vec()
        } else {
            eng.step_batch(&[n], true, false).waitUntilCompleted();
            eng.batch_logits(0).to_vec()
        }
    } else { Vec::new() };
    let path = std::env::temp_dir().join(format!("loopkv-{case}-{n}.bin"));
    let path = path.to_str().unwrap();
    let dpath = std::env::temp_dir().join(format!("loopkv-{case}-dec-{n}.bin"));
    let dpath = dpath.to_str().unwrap();
    if role == "ref" {
        dump(path, &logits, &rows);
        std::fs::write(dpath, dec.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        return;
    }
    let (ref_logits, ref_rows) = load_dump(path);
    for (i, (a, b)) in ref_logits.iter().zip(&logits).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{case} {mode}: logit {i} differs ({a} vs {b})");
    }
    for (i, (a, b)) in ref_rows.iter().zip(&rows).enumerate() {
        assert!(a.0 == b.0 && a.1 == b.1, "{case} {mode}: cached row {i} differs");
    }
    if case == "packed" {
        let rb = std::fs::read(dpath).unwrap();
        assert_eq!(rb.len(), dec.len() * 4, "{case} {mode}: decode logits length differs");
        for i in 0..dec.len() {
            let a = f32::from_le_bytes(rb[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(a.to_bits(), dec[i].to_bits(), "{case} {mode}: decode logit {i} differs ({a} vs {})", dec[i]);
        }
    }
}

#[test]
#[ignore]
fn loop_kv_prefill_is_bit_identical() {
    if let Ok(case) = std::env::var("LOOP_KV_CASE") {
        run_role(&case, &std::env::var("LOOP_KV_ROLE").unwrap(), &std::env::var("LOOP_KV_MODE").unwrap());
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let run = |case: &str, mode: &str, role: &str| {
        let st = std::process::Command::new(&exe)
            .args(["--exact", "loop_kv::loop_kv_prefill_is_bit_identical", "--ignored", "--nocapture"])
            .env("LOOP_KV_CASE", case).env("LOOP_KV_MODE", mode).env("LOOP_KV_ROLE", role)
            .status().unwrap();
        assert!(st.success(), "{case} {mode} {role} failed");
    };
    for mode in ["l02", "last"] {
        run("exact", "per_loop", "ref");
        run("exact", mode, "cmp");
        run("paged", mode, "ref");
        run("paged", mode, "cmp");
        run("packed", mode, "ref");
        run("packed", mode, "cmp");
    }
}
