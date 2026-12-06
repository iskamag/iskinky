//! Consolidated paged multi-stream, snapshot/restore, and 4-stream batched decode test
//! sharing ONE 4-stream paged `Engine::load` (previously 3 separate binaries & 3 full loads).
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test paged_core --paged -- streams_snap_batch

use inkling::engine::{Engine, KvSnapshot, LoadOpts, DEFAULT_LOOP_CD, HD, NKV, N_SLOT};
use inkling::paged::{row_elems, KV_BLK};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn argmax(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 }

struct Run {
    logits: Vec<Vec<u32>>,
    feed: Vec<u32>,
    last_rows: Vec<Vec<u8>>,
    n_past: usize,
}

fn rows(eng: &Engine, seq: usize, pos: usize) -> Vec<Vec<u8>> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("paged pool");
    (0..N_SLOT).map(|slot| {
        let (swa, i) = eng.slot_kind[slot];
        let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
        let pid = table.entry(pos / KV_BLK);
        assert_ne!(pid, u32::MAX, "slot {slot} of stream {seq} has no page for position {pos}");
        let off = pos % KV_BLK;
        if eng.slot_kivi(swa) {
            let tail_pos0 = p.seqs[seq].n_pos & !(KV_BLK - 1);
            if pos >= tail_pos0 {
                let mut v = Vec::with_capacity(2 * NKV * HD);
                for which in 0..2 {
                    for g in 0..NKV {
                        let toff = class.tail_base() + inkling::kivi::tail_row_rel_off(class.n_slots, seq, i, which, g, pos - tail_pos0);
                        v.extend(class.buf.read_range::<u8>(toff, HD));
                    }
                }
                v
            } else {
                let pb = class.page_bytes;
                class.buf.read_range::<u8>((i * class.n_pages + pid as usize) * pb, pb)
            }
        } else if eng.slot_kv4(swa) {
            let mut v = Vec::with_capacity(2 * NKV * 68);
            for which in 0..2 {
                for g in 0..NKV {
                    let blk = ((i * class.n_pages + pid as usize) * 2 * NKV + which * NKV + g) * inkling::kv4::KV4_BLK_BYTES;
                    v.extend(class.buf.read_range::<u8>(blk + off * 64, 64));
                    v.extend(class.buf.read_range::<u8>(blk + inkling::kv4::KV4_BLK_WORDS_BYTES + off * 4, 4));
                }
            }
            v
        } else {
            let mut v = Vec::with_capacity(2 * NKV * HD * class.kvb);
            for which in 0..2 {
                for g in 0..NKV {
                    let e = row_elems(class.n_pages, pid, i, which, g, off);
                    v.extend(class.buf.read_range::<u8>(e * class.kvb, HD * class.kvb));
                }
            }
            v
        }
    }).collect()
}

fn alone(eng: &Engine, tk: &Tokenizer, stream: usize, toks: &[u32], steps: usize) -> Run {
    let mut s = Session::with_stream(eng, tk, stream);
    let mut feed = vec![s.prefill(toks)];
    let mut logits = vec![bits(eng.logits())];
    for i in 0..steps {
        eng.set_tokens_on(stream, s.n_past, &[feed[i]]);
        eng.step_on(stream, s.n_past, true, false).waitUntilCompleted();
        s.n_past += 1;
        logits.push(bits(eng.logits()));
        if i + 1 < steps { feed.push(argmax(eng.logits())); }
    }
    Run { logits, feed, last_rows: Vec::new(), n_past: s.n_past }
}

fn serial(eng: &Engine, tk: &Tokenizer, prompts: &[Vec<u32>], steps: usize) -> Vec<Run> {
    let mut out = Vec::new();
    for (s, toks) in prompts.iter().enumerate() {
        let mut ses = Session::with_stream(eng, tk, s);
        let mut feed = vec![ses.prefill(toks)];
        let mut logits = Vec::new();
        for i in 0..steps {
            eng.set_tokens_on(s, ses.n_past, &[feed[i]]);
            eng.step_on(s, ses.n_past, true, false).waitUntilCompleted();
            ses.n_past += 1;
            logits.push(bits(eng.logits()));
            if i + 1 < steps { feed.push(argmax(eng.logits())); }
        }
        out.push(Run { logits, feed, last_rows: rows(eng, s, ses.n_past - 1), n_past: ses.n_past });
    }
    out
}

fn batched(eng: &Engine, tk: &Tokenizer, prompts: &[Vec<u32>], steps: usize) -> Vec<Run> {
    let mut ses: Vec<Session> = (0..prompts.len()).map(|s| Session::with_stream(eng, tk, s)).collect();
    let feed0: Vec<u32> = prompts.iter().enumerate().map(|(s, toks)| ses[s].prefill(toks)).collect();
    let mut poss: Vec<usize> = ses.iter().map(|s| s.n_past).collect();
    let mut runs: Vec<Run> = feed0.iter().map(|&t| Run { logits: Vec::new(), feed: vec![t], last_rows: Vec::new(), n_past: 0 }).collect();
    for i in 0..steps {
        for s in 0..prompts.len() { eng.set_tokens_on(s, poss[s], &[runs[s].feed[i]]); }
        eng.step_batch(&poss, true, true).waitUntilCompleted();
        for s in 0..prompts.len() {
            runs[s].logits.push(bits(&eng.batch_logits(s)));
            poss[s] += 1;
            if i + 1 < steps { runs[s].feed.push(argmax(&eng.batch_logits(s))); }
        }
    }
    for (s, r) in runs.iter_mut().enumerate() {
        r.last_rows = rows(eng, s, poss[s] - 1);
        r.n_past = poss[s];
    }
    runs
}

fn compare_step(what: &str, a: &[u32], b: &[u32], step: usize) {
    assert_eq!(a.len(), b.len(), "{what}: step {step} vocab");
    if let Some(j) = a.iter().zip(b).position(|(p, q)| p != q) {
        let (p, q) = (f32::from_bits(a[j]), f32::from_bits(b[j]));
        panic!("{what}: step {step} differs at logit {j}: {} vs {}", p.to_bits(), q.to_bits());
    }
}

fn compare_step_eps(what: &str, a: &[u32], b: &[u32], step: usize, eps: f32) {
    assert_eq!(a.len(), b.len(), "{what}: step {step} vocab");
    for (p, q) in a.iter().zip(b) {
        let (x, y) = (f32::from_bits(*p), f32::from_bits(*q));
        assert!((x - y).abs() <= eps, "{what}: step {step} differs: {x} vs {y} (eps {eps})");
    }
}

fn compare_all(what: &str, a: &[Vec<u32>], b: &[Vec<u32>]) {
    assert_eq!(a.len(), b.len(), "{what}: step count");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        compare_step(what, x, y, i);
    }
}

fn check_two_streams_interleaved(eng: &Engine, tk: &Tokenizer) {
    let (a, b) = (prompt(96, 0), prompt(71, 1));
    let steps = 40;
    let ra = alone(eng, tk, 0, &a, steps);
    let rb = alone(eng, tk, 1, &b, steps);
    assert_eq!(ra.n_past, a.len() + steps);
    assert_eq!(rb.n_past, b.len() + steps);

    let mut sa = Session::with_stream(eng, tk, 0);
    let mut sb = Session::with_stream(eng, tk, 1);
    assert_eq!(sa.prefill(&a), ra.feed[0], "A prefill argmax");
    let la0 = bits(eng.logits());
    assert_eq!(sb.prefill(&b), rb.feed[0], "B prefill argmax");
    let lb0 = bits(eng.logits());
    assert_eq!(la0, ra.logits[0], "A prefill logits");
    assert_eq!(lb0, rb.logits[0], "B prefill logits");

    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        for kind in 0..2 {
            let map = |s: usize| -> std::collections::HashSet<u32> {
                let t = if kind == 0 { &p.seqs[s].swa } else { &p.seqs[s].full };
                t.entries.iter().cloned().filter(|&x| x != u32::MAX).collect()
            };
            let (x, y) = (map(0), map(1));
            assert!(!x.is_empty() && !y.is_empty(), "kind {kind}: both sequences map pages");
            assert!(x.is_disjoint(&y), "kind {kind}: streams share pages without prefix sharing");
        }
        assert_eq!(p.seqs[0].cs, 0);
        assert_eq!(p.seqs[1].cs, 1);
    }

    let mut la = vec![la0];
    let mut lb = vec![lb0];
    for i in 0..steps {
        eng.set_tokens_on(0, sa.n_past, &[ra.feed[i]]);
        eng.step_on(0, sa.n_past, true, false).waitUntilCompleted();
        sa.n_past += 1;
        la.push(bits(eng.logits()));
        eng.set_tokens_on(1, sb.n_past, &[rb.feed[i]]);
        eng.step_on(1, sb.n_past, true, false).waitUntilCompleted();
        sb.n_past += 1;
        lb.push(bits(eng.logits()));
    }
    compare_all("stream 0", &ra.logits, &la);
    compare_all("stream 1", &rb.logits, &lb);
    println!("  [paged_streams] interleaved 2 x {steps} steps bit-identical");
}

fn check_four_streams_batched(eng: &Engine, tk: &Tokenizer, streams: usize) {
    // Single-stream vs batched decode bit-exactness is only valid in the reference geometry.
    let _strict = crate::StrictParity::on();
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD, "Engine must enable --loop-cd by default");
    let all = [(96usize, 0usize), (71, 1), (53, 2), (40, 3)];
    let prompts: Vec<Vec<u32>> = all[..streams].iter().map(|&(n, s)| prompt(n, s)).collect();
    let steps = 64;
    assert_eq!(eng.batch_info(), (0, 0), "no batched arena before the first batched step");

    let cases = [
        (0.0f32, 0usize, "plain", false, 0.0f32),
        // alpha -> 0 leaves `z0 - alpha*z1`; a logit that is exactly 0 becomes ~-1e-28.
        (1e-30, 0, "--loop-cd 1e-30", true, 1e-20),
        (1.0, 2, "--loop-cd 1 --loop-cd-pass 2", true, 0.0),
        (DEFAULT_LOOP_CD, 0, "default --loop-cd", false, 0.0),
    ];
    let mut base: Option<Vec<Run>> = None;
    for (alpha, pass, name, is_identity, ident_eps) in cases {
        eng.loop_cd.set(alpha);
        eng.loop_cd_pass.set(pass);
        let rs = serial(eng, tk, &prompts, steps);
        let rb = batched(eng, tk, &prompts, steps);
        if let Some(b0) = &base {
            let mut bad_l = None;
            for (s, (a, b)) in b0.iter().zip(&rb).enumerate() {
                for i in 0..a.logits.len() {
                    if let Some(j) = a.logits[i].iter().zip(&b.logits[i]).position(|(x, y)| x != y) {
                        bad_l = Some(format!("stream {s} step {i} logit {j}"));
                        break;
                    }
                }
                if bad_l.is_some() { break; }
            }
            if !is_identity {
                assert!(bad_l.is_some(), "{name}: default loop-cd had no effect on logits");
            }
        }
        for (s, (a, b)) in rs.iter().zip(&rb).enumerate() {
            assert_eq!(a.feed, b.feed, "{name}: stream {s} feed mismatch");
            assert_eq!(a.logits.len(), b.logits.len(), "{name}: stream {s}: step count");
            for i in 0..a.logits.len() {
                compare_step(&format!("{name} stream {s}"), &a.logits[i], &b.logits[i], i);
            }
            assert_eq!(a.last_rows.len(), N_SLOT);
            for (slot, (x, y)) in a.last_rows.iter().zip(&b.last_rows).enumerate() {
                assert_eq!(x, y, "{name}: stream {s}: K/V row of slot {slot} differs");
            }
        }
        match base.take() {
            None => {
                let (arena_streams, arena_bytes) = eng.batch_info();
                assert_eq!(arena_streams, streams);
                println!("  [paged_batch] {name}: {streams} x {steps} bit-identical (arena {:.1} MiB)", arena_bytes as f64 / 1048576.0);
                base = Some(rb);
            }
            Some(b0) => {
                if is_identity {
                    for (s, (a, b)) in b0.iter().zip(&rb).enumerate() {
                        assert_eq!(a.feed, b.feed, "{name}: stream {s}: identity tokens");
                        for i in 0..a.logits.len() {
                            let what = format!("{name} identity stream {s}");
                            if ident_eps > 0.0 { compare_step_eps(&what, &a.logits[i], &b.logits[i], i, ident_eps); }
                            else { compare_step(&what, &a.logits[i], &b.logits[i], i); }
                        }
                        for (slot, (x, y)) in a.last_rows.iter().zip(&b.last_rows).enumerate() {
                            assert_eq!(x, y, "{name}: stream {s}: identity K/V row of slot {slot}");
                        }
                    }
                }
                println!("  [paged_batch] {name}: bit-identical ({streams} x {steps} steps)");
                base = Some(b0);
            }
        }
    }
    eng.loop_cd.set(DEFAULT_LOOP_CD);
    eng.loop_cd_pass.set(0);
}

fn snap_feed(eng: &Engine, snap: &KvSnapshot, stream: usize, n: usize, steps: usize) -> Vec<u32> {
    eng.restore(snap);
    let mut v = Vec::with_capacity(steps);
    for i in 0..steps {
        eng.set_tokens_on(stream, n + i, &[if i == 0 { 0 } else { v[i - 1] }]);
        eng.step_on(stream, n + i, true, false).waitUntilCompleted();
        v.push(argmax(eng.logits()));
    }
    v
}

fn snap_run(eng: &Engine, snap: &KvSnapshot, stream: usize, n: usize, feed: &[u32]) -> Vec<Vec<u32>> {
    eng.restore(snap);
    let mut out = Vec::with_capacity(feed.len());
    for (i, &t) in feed.iter().enumerate() {
        eng.set_tokens_on(stream, n + i, &[t]);
        eng.step_on(stream, n + i, true, false).waitUntilCompleted();
        out.push(bits(eng.logits()));
    }
    out
}

fn check_snapshot_restore(eng: &Engine, tk: &Tokenizer) {
    for s in 0..eng.streams { eng.reset_stream(s); }
    let n_prompt = 1100;
    let steps = 96;
    let p0 = prompt(n_prompt, 4);
    let p1 = prompt(420, 5);
    Session::with_stream(eng, tk, 0).prefill(&p0);
    Session::with_stream(eng, tk, 1).prefill(&p1);
    let snap = eng.snapshot();
    assert!(!snap.paged_meta().is_empty(), "a paged snapshot must carry its meta blob");
    for (s, n, st) in [(0usize, n_prompt, steps), (1usize, 420, 40)] {
        let f = snap_feed(eng, &snap, s, n, st);
        let a = snap_run(eng, &snap, s, n, &f);
        eng.restore(&snap);
        let snap2 = eng.snapshot();
        let b = snap_run(eng, &snap2, s, n, &f);
        assert_eq!(a, b, "stream {s}: rerun from snapshot of restored state differs");
        let c = snap_run(eng, &snap, s, n, &f);
        assert_eq!(a, c, "stream {s}: rerun after restore is not bit-identical");
        println!("  [paged_snapshot] stream {s} ({n}+{st} tok): bit-identical across 3 restores");
    }
}

#[test]
#[ignore]
fn streams_snapshot_and_batched_decode() {
    assert!(std::env::var("INK_PAGED_KV").is_ok(), "this test needs INK_PAGED_KV=1");
    let kv8 = std::env::var("INK_KV8").is_ok();
    let streams: usize = std::env::var("INK_BATCH_STREAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 1280, kv8, streams, ..Default::default() });
    assert_eq!(eng.streams, streams);
    assert!(eng.paged_decode(), "the batched/multi-stream path is the paged path");
    let tk = Tokenizer::load(&eng.g);

    check_two_streams_interleaved(&eng, &tk);
    check_four_streams_batched(&eng, &tk, streams);
    check_snapshot_restore(&eng, &tk);
}
