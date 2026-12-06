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

use inkling::engine::{BatchSample, Engine, LoadOpts, PackedSeg, EXT, HD, NKV, N_SLOT};
use inkling::kv4::{KV4_BLK_BYTES, KV4_BLK_WORDS_BYTES};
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

/// Raw byte snapshot of one paged KV row (KV8 = 128 B, WHT-KV4 = 68 B).
fn kv4_cached_bytes(eng: &Engine, n: usize) -> Vec<u8> {
    let lo = n.saturating_sub(EXT);
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("paged pool");
    let mut out = Vec::new();
    for slot in 0..N_SLOT {
        let (swa, i) = eng.slot_kind[slot];
        let (class, tbl, pos0) = if swa { (&p.swa, &p.seqs[0].swa, lo) } else { (&p.full, &p.seqs[0].full, 0) };
        let base_ptr = class.buf.contents().as_ptr() as *const u8;
        let is_kv4 = eng.slot_kv4(swa);
        let is_kivi = eng.slot_kivi(swa);
        if is_kivi {
            let tail_pos0 = p.seqs[0].n_pos & !(KV_BLK - 1);
            let pb = class.page_bytes;
            let p0 = pos0 / KV_BLK;
            let p1 = n / KV_BLK;
            for pg_i in p0..p1 {
                let pid = tbl.entries[tbl.index_of(pg_i)];
                assert!(pid != u32::MAX, "page {pg_i} (swa={swa}) not mapped");
                out.extend_from_slice(&class.buf.read_range::<u8>((i * class.n_pages + pid as usize) * pb, pb));
            }
            if n > tail_pos0 {
                for which in 0..2 {
                    let toff = class.tail_base() + inkling::kivi::tail_row_rel_off(class.n_slots, 0, i, which, 0, 0);
                    out.extend_from_slice(&class.buf.read_range::<u8>(toff, (n - tail_pos0) * HD));
                }
            }
            continue;
        }
        for pos in pos0..n {
            let pid = tbl.entries[tbl.index_of(pos / KV_BLK)];
            assert!(pid != u32::MAX, "page {pos} (swa={swa}) not mapped");
            let r = pos % KV_BLK;
            for which in 0..2 {
                if is_kv4 {
                    let blk_idx = ((i * class.n_pages + pid as usize) * 2 * NKV + which * NKV) * KV4_BLK_BYTES;
                    unsafe {
                        out.extend_from_slice(std::slice::from_raw_parts(base_ptr.add(blk_idx + r * 64), 64));
                        out.extend_from_slice(std::slice::from_raw_parts(base_ptr.add(blk_idx + KV4_BLK_WORDS_BYTES + r * 4), 4));
                    }
                } else {
                    let off = class.row(pid, i, which, 0, r);
                    out.extend_from_slice(unsafe { std::slice::from_raw_parts(base_ptr.add(off), HD) });
                }
            }
        }
    }
    out
}

fn run_kv4_role(case: &str, role: &str, mode: &str) {
    std::env::set_var("INK_CHUNK", "512");
    std::env::set_var("INK_STRICT_PARITY", "1");
    std::env::set_var("INK_PAGED_KV", "1");
    if mode == "per_loop" { std::env::remove_var("INK_LOOP_KV"); } else { std::env::set_var("INK_LOOP_KV", mode); }
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts { max_ctx: 2048, kv8: true, kv4: true, streams: 2, ..Default::default() },
    );
    std::env::remove_var("INK_LOOP_KV");

    if case == "kv4_exact" {
        let toks = prompt(512);
        let logits = prefill(&eng, 512, &toks);
        let path = std::env::temp_dir().join("loopkv-kv4-exact-512.bin");
        if role == "ref" {
            std::fs::write(&path, logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            return;
        }
        let rb = std::fs::read(&path).unwrap();
        assert_eq!(rb.len(), logits.len() * 4);
        let ref_lg: Vec<f32> = (0..logits.len())
            .map(|i| f32::from_le_bytes(rb[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect();
        // Compacted `slot_i` changes the Rademacher sign seed `D_{slot_i, g}` for KV4 layers, so
        // 1-chunk prefill has slightly different 4-bit rounding noise while remaining distributionally
        // identical (tiny KLD, exact argmax match).
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let mp = ref_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mq = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sp: f64 = ref_lg.iter().map(|&x| (x as f64 - mp).exp()).sum();
        let sq: f64 = logits.iter().map(|&x| (x as f64 - mq).exp()).sum();
        let (lp, lq) = (mp + sp.ln(), mq + sq.ln());
        let kl: f64 = ref_lg.iter().zip(&logits).map(|(&a, &b)| {
            let la = a as f64 - lp;
            let lb = b as f64 - lq;
            let pa = la.exp();
            if pa > 0.0 { pa * (la - lb) } else { 0.0 }
        }).sum();
        eprintln!("[loop_kv kv4_exact {mode}] 1-chunk vs per_loop: KLD={kl:.6} argmax={} vs {}", argmax(&ref_lg), argmax(&logits));
        assert!(kl < 0.05, "kv4_exact {mode}: 1-chunk KLD too high ({kl})");
        assert_eq!(argmax(&ref_lg), argmax(&logits), "kv4_exact {mode}: 1-chunk argmax mismatch");
        return;
    }

    // `kv4_packed`: multi-chunk (1572 > EXT=1024) single-stream paged vs packed prefill + decode,
    // PLUS 2-stream shared-prefix batched decode (exercises `k_attn_paged_kv4_shared_b` +
    // `loop_kv_row_bak_paged` across `bak_group = 0, 1` with `use_kv4 = true`!).
    let n = 1572usize;
    let toks = prompt(n);

    // 1. Single-stream paged prefill + 2 decode steps (reference)
    let ref_pf = prefill(&eng, 512, &toks);
    eng.paged_finish_prefill();
    let ref_rows = kv4_cached_bytes(&eng, n);
    eng.set_tokens_on(0, n, &[42]);
    eng.step_on(0, n, true, false).waitUntilCompleted();
    let ref_dec0 = eng.logits().to_vec();
    eng.set_tokens_on(0, n + 1, &[77]);
    eng.step_on(0, n + 1, true, false).waitUntilCompleted();
    let ref_dec1 = eng.logits().to_vec();

    // 2. Packed prefill + batched decode (B=1) -> must be bit-identical on prefill, KV rows, and decode!
    eng.reset();
    eng.set_tokens(0, &toks);
    eng.reserve(n + 4, true);
    eng.ensure_batch(512);
    let mut packed_pf = Vec::new();
    let mut p0 = 0;
    while p0 < n {
        let len = (n - p0).min(512);
        let is_last = p0 + len == n;
        let segs = [PackedSeg { seq: 0, p0, len, want_logits: is_last, sample: BatchSample::greedy(), swa_min_kpos: 0 }];
        if let Some(v) = eng.prefill_packed_with_logits(&segs)[0].take() { packed_pf = v; }
        p0 += len;
    }
    eng.paged_finish_prefill();
    let packed_rows = kv4_cached_bytes(&eng, n);
    assert_eq!(ref_pf.len(), packed_pf.len());
    for (i, (&a, &b)) in ref_pf.iter().zip(&packed_pf).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "kv4_packed {mode}: prefill logit {i} differs ({a} vs {b})");
    }
    assert_eq!(ref_rows, packed_rows, "kv4_packed {mode}: cached KV8/KV4 rows differ after packed prefill");

    eng.set_tokens_on(0, n, &[42]);
    eng.step_batch(&[n], true, false).waitUntilCompleted();
    let bat_dec0 = eng.batch_logits(0).to_vec();
    for (i, (&a, &b)) in ref_dec0.iter().zip(&bat_dec0).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "kv4_packed {mode}: B=1 decode logit {i} differs ({a} vs {b})");
    }
    eng.set_tokens_on(0, n + 1, &[77]);
    eng.step_batch(&[n + 1], true, false).waitUntilCompleted();
    let bat_dec1 = eng.batch_logits(0).to_vec();
    for (i, (&a, &b)) in ref_dec1.iter().zip(&bat_dec1).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "kv4_packed {mode}: B=1 step2 decode logit {i} differs ({a} vs {b})");
    }

    // 3. 2-stream shared-prefix batched decode (B=2) with shared full pages + `bak_group = 0, 1`:
    //    Fork stream 0 -> stream 1 at `n` (sharing all 49 full pages!), then step both with
    //    different tokens (`42` vs `99`) and verify stream 0 matches `ref_dec0`/`ref_dec1`!
    std::env::remove_var("INK_STRICT_PARITY");
    let _ = prefill(&eng, 512, &toks);
    eng.paged_finish_prefill_on(0);
    {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        let n_full_pg = n.div_ceil(KV_BLK);
        let swa_p0 = (n + 1).saturating_sub(EXT) / KV_BLK;
        let swa_cnt = n_full_pg - swa_p0;
        p.share_range(0, 1, 1, 0, 0, n_full_pg);
        p.share_range(0, 1, 0, swa_p0, swa_p0, swa_cnt);
        p.seqs[1].n_pos = n;
        p.seqs[1].swa_min_kpos = p.seqs[0].swa_min_kpos;
    }
    let cs0 = eng.snapshot_stream_cs(0);
    eng.restore_stream_cs(1, &cs0);
    eng.gpu_tail_copy(0, 0, 1);
    eng.gpu_tail_copy(1, 0, 1);
    eng.sync_stream_tables(1);
    eng.set_tokens_on(0, n, &[42]);
    eng.set_tokens_on(1, n, &[99]);
    eng.step_batch_seqs(&[(0, n), (1, n)], true, None).waitUntilCompleted();
    let s0_step0 = eng.batch_logits(0).to_vec();
    eng.set_tokens_on(0, n + 1, &[77]);
    eng.set_tokens_on(1, n + 1, &[123]);
    eng.step_batch_seqs(&[(0, n + 1), (1, n + 1)], true, None).waitUntilCompleted();
    let s0_step1 = eng.batch_logits(0).to_vec();
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let d0 = max_diff(&ref_dec0, &s0_step0);
    let d1 = max_diff(&ref_dec1, &s0_step1);
    eprintln!("[loop_kv kv4 {mode}] B=2 shared-prefix decode: step0 max_diff={d0:.6} argmax_eq={}, step1 max_diff={d1:.6} argmax_eq={}",
              argmax(&ref_dec0) == argmax(&s0_step0), argmax(&ref_dec1) == argmax(&s0_step1));
    assert!(d0 < 2e-2 && argmax(&ref_dec0) == argmax(&s0_step0), "kv4 {mode}: B=2 shared step0 drifted ({d0})");
    assert!(d1 < 2e-2 && argmax(&ref_dec1) == argmax(&s0_step1), "kv4 {mode}: B=2 shared step1 drifted ({d1})");
}

#[test]
#[ignore]
fn loop_kv_kv4_prefill_packed_and_batched_decode() {
    if let Ok(case) = std::env::var("LOOP_KV4_CASE") {
        run_kv4_role(&case, &std::env::var("LOOP_KV4_ROLE").unwrap(), &std::env::var("LOOP_KV4_MODE").unwrap());
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let run = |case: &str, mode: &str, role: &str| {
        let st = std::process::Command::new(&exe)
            .args(["--exact", "loop_kv::loop_kv_kv4_prefill_packed_and_batched_decode", "--ignored", "--nocapture"])
            .env("LOOP_KV4_CASE", case).env("LOOP_KV4_MODE", mode).env("LOOP_KV4_ROLE", role)
            .status().unwrap();
        assert!(st.success(), "{case} {mode} {role} failed");
    };
    run("kv4_exact", "per_loop", "ref");
    for mode in ["l02", "l02r", "l02f", "no_swa", "l12", "last"] {
        run("kv4_exact", mode, "cmp");
        run("kv4_packed", mode, "cmp");
    }
}
