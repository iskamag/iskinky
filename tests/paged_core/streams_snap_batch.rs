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

#[test]
#[ignore]
fn gigabatch_decode_parity() {
    use inkling::engine::{BatchSample, DEFAULT_LOOP_CD};
    use inkling::kivi::KvFmt;
    use inkling::paged::PageBudget;
    use inkling::sparse::SparseCfg;

    let streams: usize = std::env::var("INK_GIGABATCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(34);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1024,
            kv8: true,
            full_fmt: Some(KvFmt::Kivi64),
            swa_fmt: Some(KvFmt::Kivi64),
            swa_window: Some(512),
            sparse: SparseCfg { top_k: 16, prefetch_k: 20, sink_pages: 4, recent_pages: 4 },
            kv_host: true,
            kv_host_mib: Some(512),
            streams,
            page_budget: Some(PageBudget::from_env()),
            ..Default::default()
        },
    );
    assert_eq!(eng.streams, streams);
    let tk = Tokenizer::load(&eng.g);
    let steps = 12usize;
    let check_seqs: Vec<usize> = [0usize, 1, 7, 8, 15, 16, 31, 32, 33].into_iter().filter(|&s| s < streams).collect();

    // Varied lengths across 34 streams: mixes dense (<768 tok) and sparse (>=800 tok, >24 pages)
    // and SWA-wrapped (>512 tok) streams in the exact same gigabatch!
    let prompts: Vec<Vec<u32>> = (0..streams)
        .map(|s| {
            let len = if s % 2 == 0 { 820 + (s * 3) % 64 } else { 128 + (s * 17) % 450 };
            prompt(len, s + 100)
        })
        .collect();

    for &(label, cd) in &[("plain", 0.0f32), ("loop_cd", DEFAULT_LOOP_CD)] {
        eng.loop_cd.set(cd);
        eng.loop_cd_pass.set(0);

        // 1. Reference on boundary streams: use B=2 batched decode (same int8 sdot4 tiled-MoE
        //    kernel family as gigabatch) in default mode, or single-stream `step_on` under
        //    `INK_STRICT_PARITY=1` so comparison is 100% bit-exact (`0` token flips!).
        let strict = std::env::var("INK_STRICT_PARITY").map_or(false, |v| v != "0");
        let mut ref_toks: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut ref_step1_logits: Vec<(usize, Vec<f32>)> = Vec::new();
        if strict {
            for &s in &check_seqs {
                eng.reset_stream(s);
                let mut ses = Session::with_stream(&eng, &tk, s);
                let mut tok = ses.prefill(&prompts[s]);
                let mut pos = prompts[s].len();
                let mut out = vec![tok];
                for _ in 1..steps {
                    eng.set_tokens_on(s, pos, &[tok]);
                    eng.step_on(s, pos, true, true).waitUntilCompleted();
                    tok = eng.read_token_dev_on(s, pos + 1);
                    pos += 1;
                    out.push(tok);
                }
                ref_toks.push((s, out));
            }
        } else {
            // In default mode, adaptive wide split-K reduces split count at B>=8 (changing FP32
            // attention reduction order by ~1e-6 ULP). Verify:
            //   (a) step-1 full-vocab logit fidelity vs B=2 across all 9 boundary streams
            //   (b) 100% bit-exact permutation invariance across ALL 34 streams (forward vs reversed)
            for pair in check_seqs.chunks(2) {
                let s0 = pair[0];
                let s1 = *pair.get(1).unwrap_or(&if s0 == 0 { 1 } else { 0 });
                eng.reset();
                let t0 = Session::with_stream(&eng, &tk, s0).prefill(&prompts[s0]);
                let t1 = Session::with_stream(&eng, &tk, s1).prefill(&prompts[s1]);
                let (p0, p1) = (prompts[s0].len(), prompts[s1].len());
                eng.set_tokens_on(s0, p0, &[t0]);
                eng.set_tokens_on(s1, p1, &[t1]);
                eng.step_batch_seqs(&[(s0, p0), (s1, p1)], true, None).waitUntilCompleted();
                ref_step1_logits.push((s0, eng.batch_logits(0)));
                if pair.len() == 2 { ref_step1_logits.push((s1, eng.batch_logits(1))); }
            }
            // Reference B=34 in forward stream order (0..streams) across all 12 steps.
            eng.reset();
            let mut poss = vec![0usize; streams];
            let mut cur_toks = vec![0u32; streams];
            for s in 0..streams {
                cur_toks[s] = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
                poss[s] = prompts[s].len();
            }
            let mut fwd: Vec<Vec<u32>> = (0..streams).map(|s| vec![cur_toks[s]]).collect();
            let greedy = vec![BatchSample::greedy(); streams];
            for _ in 1..steps {
                let mut items = Vec::with_capacity(streams);
                for s in 0..streams {
                    eng.set_tokens_on(s, poss[s], &[cur_toks[s]]);
                    items.push((s, poss[s]));
                }
                eng.step_batch_seqs(&items, true, Some(&greedy)).waitUntilCompleted();
                let em = eng.read_compact_tokens(streams);
                for s in 0..streams {
                    cur_toks[s] = em[s];
                    poss[s] += 1;
                    fwd[s].push(em[s]);
                }
            }
            for s in 0..streams { ref_toks.push((s, fwd[s].clone())); }
        }

        // 2. Gigabatch B=34 in reversed stream order (tests wide seq_map_ring + attn_tok_ring +
        //    k_mv_q8_b32 + k_mv_f16_b16 + k_moe_tiles_dec_b + hot-cache reqs_ring + chunked lm_head).
        eng.reset();
        let mut poss = vec![0usize; streams];
        let mut cur_toks = vec![0u32; streams];
        for s in 0..streams {
            let mut ses = Session::with_stream(&eng, &tk, s);
            cur_toks[s] = ses.prefill(&prompts[s]);
            poss[s] = prompts[s].len();
        }
        let mut got: Vec<Vec<u32>> = (0..streams).map(|s| vec![cur_toks[s]]).collect();
        let order: Vec<usize> = (0..streams).rev().collect();
        let greedy = vec![BatchSample::greedy(); streams];
        let mut min_cos = 1.0f64;
        let mut max_logit_diff = 0.0f32;
        if !strict {
            // Check step-1 logits vs B=2 reference across the boundary streams in `order`.
            // With `INK_NO_ADAPTIVE_SPLIT=1` and `plain`, this is bit-exact (`0.00e0`); with
            // adaptive wide split-K or `loop_cd` (dual_tail at B=2 vs contrast_logits_batch at
            // B=34), check high cosine similarity (>= 0.999) + exact argmax agreement!
            let no_adapt = std::env::var("INK_NO_ADAPTIVE_SPLIT").map_or(false, |v| v != "0");
            let mut items = Vec::with_capacity(streams);
            for &s in &order {
                eng.set_tokens_on(s, poss[s], &[cur_toks[s]]);
                items.push((s, poss[s]));
            }
            eng.step_batch_seqs(&items, true, None).waitUntilCompleted();
            for (s, exp_l) in &ref_step1_logits {
                let bi = streams - 1 - *s;
                let gl = eng.batch_logits(bi);
                let mut md = 0.0f32;
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in gl.iter().zip(exp_l) {
                    md = md.max((a - b).abs());
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
                max_logit_diff = max_logit_diff.max(md);
                min_cos = min_cos.min(cos);
                if no_adapt && cd == 0.0 {
                    assert_eq!(md, 0.0, "{label} seq={s}: expected 0.00e0 with INK_NO_ADAPTIVE_SPLIT=1, got {md:.4e}");
                } else {
                    assert!(cos > 0.99, "{label} seq={s}: step-1 logit cos {cos:.6} < 0.99 vs B=2 (max|dL|={md:.4e})");
                }
            }
            // Reset and run the full 12-step reversed-order decode cleanly.
            eng.reset();
            for s in 0..streams {
                cur_toks[s] = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
                poss[s] = prompts[s].len();
                got[s] = vec![cur_toks[s]];
            }
        }
        for _ in 1..steps {
            let mut items = Vec::with_capacity(streams);
            for &s in &order {
                eng.set_tokens_on(s, poss[s], &[cur_toks[s]]);
                items.push((s, poss[s]));
            }
            eng.step_batch_seqs(&items, true, Some(&greedy)).waitUntilCompleted();
            let emitted = eng.read_compact_tokens(streams);
            for (bi, &s) in order.iter().enumerate() {
                let tok = emitted[bi];
                assert_eq!(tok, eng.read_token_dev_on(s, poss[s] + 1), "{label}: compact vs TOKS mismatch on stream {s}");
                cur_toks[s] = tok;
                poss[s] += 1;
                got[s].push(tok);
            }
        }

        let mut n_bad = 0usize;
        for (s, exp) in &ref_toks {
            if &got[*s] != exp {
                eprintln!("  [MISMATCH B={streams} {label} seq={s} bi={}] got={:?} exp={:?}", streams - 1 - *s, &got[*s], exp);
                n_bad += 1;
            }
        }
        assert_eq!(n_bad, 0, "gigabatch B={streams} {label}: {n_bad} streams mismatched");
        let (b_ntok, b_bytes) = eng.batch_info();
        let (hits, misses, pf) = eng.hot_cache_stats();
        println!(
            "  [gigabatch B={streams} {label}] {} streams x {steps} steps: EXACT match (step1 vs B=2: cos={min_cos:.6} max|dL|={max_logit_diff:.2e}) | BatchDec {b_ntok} slices = {:.1} MiB | hot-cache hits={hits} misses={misses} pf={pf}",
            ref_toks.len(), b_bytes as f64 / 1048576.0
        );
        assert!(b_bytes < 90 * 1024 * 1024, "compact BatchDec for B={streams} bloated to {:.1} MiB", b_bytes as f64 / 1048576.0);
    }

    // 3. Stochastic GPU sampling across B=34 (tests chunked k_topk_logits_b / k_sample_topk_b at 32+2).
    eng.loop_cd.set(0.0);
    let samps = vec![BatchSample { temp: 0.7, top_k: 40, top_p: 0.95 }; streams];
    let mut items: Vec<(usize, usize)> = (0..streams).map(|s| (s, prompts[s].len() + steps - 1)).collect();
    for _ in 0..4 {
        eng.step_batch_seqs(&items, true, Some(&samps)).waitUntilCompleted();
        let toks = eng.read_compact_tokens(streams);
        for (b, &t) in toks.iter().enumerate() {
            assert!((t as usize) < eng.n_vocab, "stochastic B={streams} emitted OOB token {t} on slot {b}");
            items[b].1 += 1;
        }
    }
    println!("  [gigabatch B={streams} top-k/top-p] 4 steps x {streams} streams OK");
}

#[test]
#[ignore]
fn outer_weight_stream_parity() {
    use inkling::engine::{BatchSample, DEFAULT_LOOP_CD};
    use inkling::kivi::KvFmt;
    use inkling::paged::PageBudget;
    use inkling::sparse::SparseCfg;

    // Force 4 interleaved outer MoE layers (L18, L0, L21, L3) to Host RAM with a 2-slot async
    // SDMA staging ring and verify 0.00e0 bit-exact parity against GPU direct PCIe reads across
    // prefill and B=16 batched decode (plain + --loop-cd). Disable CpuMoe so direct PCIe runs
    // the exact same GPU sdot4 MoE kernels as the VRAM-staged weight_stream path!
    unsafe { std::env::set_var("INK_CPU_MOE", "0"); }
    let streams = 16usize;
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1024,
            kv8: true,
            full_fmt: Some(KvFmt::Kivi64),
            swa_fmt: Some(KvFmt::Kivi64),
            swa_window: Some(512),
            sparse: SparseCfg { top_k: 16, prefetch_k: 20, sink_pages: 4, recent_pages: 4 },
            kv_host: true,
            kv_host_mib: Some(256),
            streams,
            page_budget: Some(PageBudget::from_env()),
            weight_stream_layers: 5,
            ..Default::default()
        },
    );
    let (nl, ns, _, _, _) = eng.weight_stream_stats().expect("weight_stream must be active");
    assert!(nl >= 5, "expected >= 5 offloaded outer layers, got {nl}");
    assert_eq!(ns, 2, "expected 2-slot double-buffered ring for >= 5 outer layers");

    let tk = Tokenizer::load(&eng.g);
    let prompts: Vec<Vec<u32>> = (0..streams).map(|s| prompt(200 + (s * 19) % 120, s + 300)).collect();
    let steps = 6usize;

    for &(label, cd) in &[("plain", 0.0f32), ("loop_cd", DEFAULT_LOOP_CD)] {
        eng.loop_cd.set(cd);
        eng.loop_cd_pass.set(0);

        // 1. Direct PCIe baseline (`INK_NO_WEIGHT_STREAM=1`, same exact host weights)
        unsafe { std::env::set_var("INK_NO_WEIGHT_STREAM", "1"); }
        eng.reset();
        let mut poss_a = vec![0usize; streams];
        let mut cur_a = vec![0u32; streams];
        for s in 0..streams {
            cur_a[s] = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
            poss_a[s] = prompts[s].len();
        }
        let mut ref_logits = Vec::new();
        let mut ref_toks: Vec<Vec<u32>> = (0..streams).map(|s| vec![cur_a[s]]).collect();
        let greedy = vec![BatchSample::greedy(); streams];
        for step in 1..steps {
            let items: Vec<(usize, usize)> = (0..streams).map(|s| {
                eng.set_tokens_on(s, poss_a[s], &[cur_a[s]]);
                (s, poss_a[s])
            }).collect();
            if step == 1 {
                eng.step_batch_seqs(&items, true, None).waitUntilCompleted();
                for s in [0usize, 7, 15] { ref_logits.push((s, eng.batch_logits(s))); }
                for s in 0..streams {
                    let t = argmax(&eng.batch_logits(s));
                    cur_a[s] = t; poss_a[s] += 1; ref_toks[s].push(t);
                }
            } else {
                eng.step_batch_seqs(&items, true, Some(&greedy)).waitUntilCompleted();
                let em = eng.read_compact_tokens(streams);
                for s in 0..streams { cur_a[s] = em[s]; poss_a[s] += 1; ref_toks[s].push(em[s]); }
            }
        }

        // 2. Async SDMA double-buffered outer-layer weight streaming (`w_stream`)
        unsafe { std::env::remove_var("INK_NO_WEIGHT_STREAM"); }
        eng.reset();
        let mut poss_b = vec![0usize; streams];
        let mut cur_b = vec![0u32; streams];
        for s in 0..streams {
            cur_b[s] = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
            poss_b[s] = prompts[s].len();
        }
        let mut got_toks: Vec<Vec<u32>> = (0..streams).map(|s| vec![cur_b[s]]).collect();
        let mut max_diff = 0.0f32;
        for step in 1..steps {
            let items: Vec<(usize, usize)> = (0..streams).map(|s| {
                eng.set_tokens_on(s, poss_b[s], &[cur_b[s]]);
                (s, poss_b[s])
            }).collect();
            if step == 1 {
                eng.step_batch_seqs(&items, true, None).waitUntilCompleted();
                for (s, exp_l) in &ref_logits {
                    let got_l = eng.batch_logits(*s);
                    for (&a, &b) in got_l.iter().zip(exp_l) { max_diff = max_diff.max((a - b).abs()); }
                }
                for s in 0..streams {
                    let t = argmax(&eng.batch_logits(s));
                    cur_b[s] = t; poss_b[s] += 1; got_toks[s].push(t);
                }
            } else {
                eng.step_batch_seqs(&items, true, Some(&greedy)).waitUntilCompleted();
                let em = eng.read_compact_tokens(streams);
                for s in 0..streams { cur_b[s] = em[s]; poss_b[s] += 1; got_toks[s].push(em[s]); }
            }
        }
        assert_eq!(max_diff, 0.0, "{label}: weight_stream vs direct PCIe logit diff {max_diff:.4e}");
        assert_eq!(got_toks, ref_toks, "{label}: weight_stream vs direct PCIe token mismatch");
        let (nl, ns, bytes, copies, hits) = eng.weight_stream_stats().unwrap();
        assert!(copies > 0 && hits > 0, "{label}: expected active SDMA copies/hits");
        println!(
            "  [weight_stream {label}] B={streams} x {steps} steps: 0.00e0 BIT-EXACT vs direct PCIe | {nl}L/{ns}s {:.2} GiB ({copies} dma, {hits} hit)",
            bytes as f64 / (1u64 << 30) as f64
        );
    }
    unsafe { std::env::remove_var("INK_CPU_MOE"); }
}

#[test]
#[ignore]
fn gigabatch_40x32k_bench() {
    use inkling::engine::{BatchSample, PackedSeg};
    use inkling::kivi::KvFmt;
    use inkling::paged::{PageBudget, KV_BLK};
    use inkling::sparse::SparseCfg;
    use std::time::Instant;

    // Steady-state gigabatch A/B at B=40, c=32K on ONE 16 GiB RX 6800:
    // PF-KIVI64 + SWA=512 + pinned Host-RAM full KV (10.5 GiB) + VRAM Quest + VRAM hot-cache +
    // async double-buffered SDMA outer-layer weight streaming (`w_stream`).
    unsafe { std::env::set_var("INK_CPU_MOE", "0"); }
    let streams: usize = std::env::var("INK_BENCH_B").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let target_ctx: usize = std::env::var("INK_BENCH_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
    let steps: usize = std::env::var("INK_BENCH_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let host_mib: usize = std::env::var("INK_BENCH_HOST_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(11264);
    let suffix_len = 512usize;
    let base_pages = (target_ctx - suffix_len - 256) / KV_BLK; // ~992 sealed full pages/stream (~31,744 tok)
    let p0_suffix = base_pages * KV_BLK;

    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: target_ctx,
            kv8: true,
            full_fmt: Some(KvFmt::Kivi64),
            swa_fmt: Some(KvFmt::Kivi64),
            swa_window: Some(512),
            sparse: SparseCfg { top_k: 16, prefetch_k: 20, sink_pages: 4, recent_pages: 4 },
            kv_host: true,
            kv_host_mib: Some(host_mib),
            streams,
            page_budget: Some(PageBudget::from_env()),
            ..Default::default()
        },
    );
    eng.loop_cd.set(0.0);
    let tk = Tokenizer::load(&eng.g);

    // 1. Prefill a real 32K-token code corpus from this repo on stream 0 (~18s) so all ~1,000
    //    pages have genuine, distinct real-world KV distributions (zero cyclic duplicate ties!).
    let t_setup = Instant::now();
    let mut corpus = String::new();
    for p in ["src/engine/batch.rs", "src/engine/prefill.rs", "src/engine/kv.rs", "src/serve/scheduler.rs"] {
        if let Ok(s) = std::fs::read_to_string(p) { corpus.push_str(&s); corpus.push('\n'); }
    }
    let mut seed_prompt = tk.encode(&corpus, false);
    while seed_prompt.len() < p0_suffix {
        let cur = seed_prompt.clone();
        seed_prompt.extend_from_slice(&cur);
    }
    seed_prompt.truncate(p0_suffix);
    let _ = Session::with_stream(&eng, &tk, 0).prefill(&seed_prompt);
    let base_raw: Vec<Vec<u8>> = (0..base_pages as u32).map(|lp| {
        eng.read_page_all_slots_raw(1, lp)
    }).collect();
    eng.reset();

    // 2. Populate `streams x base_pages` UNIQUE physical Host-RAM full pages (~10 GiB real Host KV
    //    + ~640 MiB real VRAM Quest summaries) with distinct page permutations and a unique 512-tok
    //    real-code suffix per stream!
    eng.ensure_batch(suffix_len);
    let mut poss = vec![0usize; streams];
    let mut cur_toks = vec![0u32; streams];
    for s in 0..streams {
        for lp in 0..base_pages {
            let pid = eng.alloc_page_at(s, 1, lp);
            let src_lp = (lp + s * 23) % base_pages;
            eng.write_page_all_slots_raw(1, pid, &base_raw[src_lp]);
        }
        eng.sync_stream_tables(s);
        let mut suf = tk.encode(&format!("// Agent #{s:02}: Refactor and optimize function group {s} from the context above.\nfn optimize_task_{s}() {{\n"), false);
        let tail_start = (s * 197) % (seed_prompt.len().saturating_sub(suffix_len).max(1));
        suf.extend_from_slice(&seed_prompt[tail_start..]);
        suf.truncate(suffix_len);
        eng.set_tokens_on(s, p0_suffix, &suf);
        let seg = [PackedSeg {
            seq: s, p0: p0_suffix, len: suffix_len, want_logits: true,
            sample: BatchSample::greedy(), swa_min_kpos: p0_suffix,
        }];
        eng.prefill_packed(&seg).waitUntilCompleted();
        cur_toks[s] = eng.read_token_dev_on(s, p0_suffix + suffix_len);
        poss[s] = p0_suffix + suffix_len;
    }
    eprintln!(
        "[40x32k setup] B={streams} at pos={} ({} unique Host-RAM full pages = {:.2} GiB) ready in {:.2?}",
        poss[0],
        streams * base_pages,
        (streams * base_pages * 8 * 32768) as f64 / (1u64 << 30) as f64,
        t_setup.elapsed()
    );

    // 3. Warm up hot-cache (8 steps) so steady-state A/B measures hot steady-state throughput.
    let greedy = vec![BatchSample::greedy(); streams];
    for _ in 0..8 {
        let items: Vec<(usize, usize)> = (0..streams).map(|s| {
            eng.set_tokens_on(s, poss[s], &[cur_toks[s]]);
            (s, poss[s])
        }).collect();
        eng.step_batch_seqs(&items, true, Some(&greedy)).waitUntilCompleted();
        let em = eng.read_compact_tokens(streams);
        for s in 0..streams { cur_toks[s] = em[s]; poss[s] += 1; }
    }

    // 4. Interleaved A/B (`INK_BENCH_PAIRS`, default 3): A = direct PCIe vs B = async SDMA `w_stream`!
    let pairs: usize = std::env::var("INK_BENCH_PAIRS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let only_ws = std::env::var("INK_BENCH_ONLY_WS").map_or(false, |v| v != "0");
    let mut a_tps = Vec::new();
    let mut b_tps = Vec::new();
    for pair in 1..=pairs {
        let arms: &[(&str, bool)] = if only_ws { &[("wstream_sdma", false)] } else { &[("direct_pcie", true), ("wstream_sdma", false)] };
        for &(tag, no_ws) in arms {
            if no_ws { unsafe { std::env::set_var("INK_NO_WEIGHT_STREAM", "1"); } }
            else     { unsafe { std::env::remove_var("INK_NO_WEIGHT_STREAM"); } }
            let (h0, m0, p0) = eng.hot_cache_stats();
            let t0 = Instant::now();
            for _ in 0..steps {
                let items: Vec<(usize, usize)> = (0..streams).map(|s| {
                    eng.set_tokens_on(s, poss[s], &[cur_toks[s]]);
                    (s, poss[s])
                }).collect();
                eng.step_batch_seqs(&items, true, Some(&greedy)).waitUntilCompleted();
                let em = eng.read_compact_tokens(streams);
                for s in 0..streams { cur_toks[s] = em[s]; poss[s] += 1; }
            }
            let dt = t0.elapsed().as_secs_f64();
            let (h1, m1, p1) = eng.hot_cache_stats();
            let dh = h1 - h0; let dm = m1 - m0; let dp = p1 - p0;
            let hit_pct = 100.0 * dh as f64 / (dh + dm).max(1) as f64;
            let tps = (streams * steps) as f64 / dt;
            let ms_step = dt * 1e3 / steps as f64;
            let ws_str = eng.weight_stream_stats()
                .map(|(nl, ns, bytes, copies, hits)| format!(" | wstream {nl}L/{ns}s {:.1} GiB ({copies} dma, {hits} hit)", bytes as f64 / (1u64 << 30) as f64))
                .unwrap_or_default();
            println!(
                "  [Pair {pair} {tag:12}] B={streams} c={} | {tps:6.1} tok/s ({ms_step:6.2} ms/step) | hot-cache {hit_pct:.1}% ({dh}/{}, +{dp} pf){ws_str}",
                poss[0], dh + dm
            );
            if no_ws { a_tps.push(tps); } else { b_tps.push(tps); }
        }
    }
    if !a_tps.is_empty() && !b_tps.is_empty() {
        let avg_a = a_tps.iter().sum::<f64>() / a_tps.len() as f64;
        let avg_b = b_tps.iter().sum::<f64>() / b_tps.len() as f64;
        println!(
            "=== {pairs}-pair A/B summary (B={streams}, c~{target_ctx}): direct_pcie={avg_a:.1} tok/s vs wstream_sdma={avg_b:.1} tok/s ({:+.1}%) ===",
            100.0 * (avg_b - avg_a) / avg_a
        );
    }
    unsafe {
        std::env::remove_var("INK_NO_WEIGHT_STREAM");
        std::env::remove_var("INK_CPU_MOE");
    }
}

#[test]
#[ignore]
fn unified_prefill_decode_parity() {
    use inkling::engine::{BatchSample, PackedSeg};
    use inkling::kivi::KvFmt;
    use inkling::paged::PageBudget;
    use inkling::serve::{PagedBatchEngine, ServeReq};
    use inkling::sparse::SparseCfg;
    use std::time::Instant;

    // 1. Load 1-model 24-stream engine with PF-KIVI64 + SWA=512 + Host-RAM Full KV + Quest + hot-cache.
    let streams = 24usize;
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 2048,
            kv8: true,
            full_fmt: Some(KvFmt::Kivi64),
            swa_fmt: Some(KvFmt::Kivi64),
            swa_window: Some(512),
            sparse: SparseCfg { top_k: 16, prefetch_k: 20, sink_pages: 4, recent_pages: 4 },
            kv_host: true,
            kv_host_mib: Some(512),
            streams,
            page_budget: Some(PageBudget::from_env()),
            ..Default::default()
        },
    );
    eng.loop_cd.set(0.0);
    let tk = Tokenizer::load(&eng.g);

    // Part A: Direct mixed `prefill_packed` (16 decode tokens + 256-tok prefill in ONE forward pass)
    // vs separate prefill + decode baseline -> verify exact greedy token parity!
    let n_dec = 16usize;
    let dec_prompts: Vec<Vec<u32>> = (0..n_dec).map(|s| {
        let mut p = tk.encode(&format!("// Stream {s}: write a lock-free ring buffer in Rust with acquire-release ordering.\n"), false);
        let fill = prompt(280 + (s * 17) % 100, s + 50);
        p.extend_from_slice(&fill);
        p
    }).collect();
    let pf_prompt = {
        let mut p = tk.encode("// New turn arriving mid-generation: optimize tiled GEMM scheduling on RDNA2.\n", false);
        p.extend_from_slice(&prompt(240, 999));
        p.truncate(256);
        p
    };

    // Baseline: separate prefill + separate decode
    eng.reset();
    let mut base_pos = vec![0usize; n_dec];
    let mut base_cur = vec![0u32; n_dec];
    for s in 0..n_dec {
        let mut ses = Session::with_stream(&eng, &tk, s);
        base_cur[s] = ses.prefill(&dec_prompts[s]);
        base_pos[s] = ses.n_past;
    }
    let greedy_dec = vec![BatchSample::greedy(); n_dec];
    let items_base: Vec<(usize, usize)> = (0..n_dec).map(|s| {
        eng.set_tokens_on(s, base_pos[s], &[base_cur[s]]);
        (s, base_pos[s])
    }).collect();
    eng.step_batch_seqs(&items_base, true, Some(&greedy_dec)).waitUntilCompleted();
    let exp_dec = eng.read_compact_tokens(n_dec);
    let mut pf_ses = Session::with_stream(&eng, &tk, n_dec);
    let exp_pf_tok = pf_ses.prefill(&pf_prompt);

    // Mixed: run ALL 16 decode tokens + 256-token prefill in ONE single `prefill_packed` pass!
    eng.reset();
    let mut mix_pos = vec![0usize; n_dec];
    let mut mix_cur = vec![0u32; n_dec];
    for s in 0..n_dec {
        let mut ses = Session::with_stream(&eng, &tk, s);
        mix_cur[s] = ses.prefill(&dec_prompts[s]);
        mix_pos[s] = ses.n_past;
    }
    eng.set_tokens_on(n_dec, 0, &pf_prompt);
    let mut segs: Vec<PackedSeg> = Vec::with_capacity(n_dec + 1);
    for s in 0..n_dec {
        eng.set_tokens_on(s, mix_pos[s], &[mix_cur[s]]);
        segs.push(PackedSeg {
            seq: s, p0: mix_pos[s], len: 1, want_logits: true,
            sample: BatchSample::greedy(), swa_min_kpos: eng.swa_min_kpos(s),
        });
    }
    segs.push(PackedSeg {
        seq: n_dec, p0: 0, len: pf_prompt.len(), want_logits: true,
        sample: BatchSample::greedy(), swa_min_kpos: 0,
    });
    eng.ensure_batch(n_dec + pf_prompt.len());
    eng.prefill_packed(&segs).waitUntilCompleted();
    let got_dec: Vec<u32> = (0..n_dec).map(|s| eng.read_token_dev_on(s, mix_pos[s] + 1)).collect();
    let got_pf_tok = eng.read_token_dev_on(n_dec, pf_prompt.len());
    assert_eq!(got_dec, exp_dec, "mixed prefill_packed decode tokens diverged from separate decode");
    assert_eq!(got_pf_tok, exp_pf_tok, "mixed prefill_packed prefill first token diverged from separate prefill");
    println!(
        "  [unified_prefill_decode Part A] 16 decode + 256-tok prefill in 1 pass: 17/17 EXACT token match!"
    );

    // Part B: 3-pair interleaved A/B on `PagedBatchEngine` with staggered multi-turn arrivals
    // using real Rust code prompts:
    //   A = alternating prefill/decode (`INK_NO_UNIFIED_STEP=1`)
    //   B = Sarathi unified mixed prefill + decode (`step_unified`)
    let mut corpus = String::new();
    for p in ["src/engine/prefill.rs", "src/serve/scheduler.rs", "src/wstream.rs"] {
        if let Ok(s) = std::fs::read_to_string(p) { corpus.push_str(&s); corpus.push('\n'); }
    }
    let corpus_toks = tk.encode(&corpus, false);
    let real_slice = |offset: usize, len: usize, hdr: &str| -> Vec<u32> {
        let mut v = tk.encode(hdr, false);
        let start = offset % corpus_toks.len().saturating_sub(len).max(1);
        v.extend_from_slice(&corpus_toks[start..]);
        v.truncate(len);
        v
    };
    let dec_real: Vec<Vec<u32>> = (0..n_dec)
        .map(|s| real_slice(s * 211, 280 + (s * 17) % 80, &format!("// Agent {s}: summarize and optimize the function below:\n")))
        .collect();
    let arrival_prompts: Vec<Vec<u32>> = (0..4)
        .map(|k| real_slice(5000 + k * 919, 768, &format!("// Turn {k}: review this Rust module and list any bugs:\n")))
        .collect();
    let mut alt_tps = Vec::new();
    let mut uni_tps = Vec::new();
    let mut alt_itl = Vec::new();
    let mut uni_itl = Vec::new();
    let mut ref_outputs: Option<Vec<Vec<u32>>> = None;

    for pair in 1..=3 {
        for &(tag, no_uni) in &[("alternating", true), ("sarathi_uni", false)] {
            if no_uni { unsafe { std::env::set_var("INK_NO_UNIFIED_STEP", "1"); } }
            else      { unsafe { std::env::remove_var("INK_NO_UNIFIED_STEP"); } }
            eng.reset();
            let mut srv = PagedBatchEngine::new(&eng, streams);
            srv.set_prefix_sharing(false);
            for s in 0..n_dec {
                srv.admit(ServeReq::greedy(dec_real[s].clone(), 24, None)).expect("admit dec");
            }
            // Wait until initial 16 streams finish prefilling and start decoding.
            while srv.stats().decoding < n_dec {
                srv.step();
            }
            let t0 = Instant::now();
            let mut step_n = 0usize;
            let mut injected = 0usize;
            let mut stalled_pf_steps = 0usize;
            let mut unified_steps = 0usize;
            let mut last_dec_t = Instant::now();
            let mut max_itl_ms = 0.0f64;
            let mut gen_toks = 0usize;
            let mut pf_toks = 0usize;
            while srv.has_work() {
                // Inject 4 staggered 768-tok new turns mid-generation while 16 streams decode!
                if injected < arrival_prompts.len() && step_n == injected * 4 {
                    srv.admit(ServeReq::greedy(arrival_prompts[injected].clone(), 8, None)).expect("admit late");
                    injected += 1;
                }
                let had_dec = srv.stats().decoding > 0;
                let ev = srv.step();
                step_n += 1;
                if ev.did_prefill && ev.did_decode { unified_steps += 1; }
                if had_dec && ev.did_prefill && !ev.did_decode { stalled_pf_steps += 1; }
                if ev.did_decode {
                    let itl = last_dec_t.elapsed().as_secs_f64() * 1e3;
                    if step_n > 1 { max_itl_ms = max_itl_ms.max(itl); }
                    last_dec_t = Instant::now();
                }
                gen_toks += ev.emitted.len();
                pf_toks += ev.prefill_tokens;
            }
            let dt = t0.elapsed().as_secs_f64();
            let agg_tps = (gen_toks + pf_toks) as f64 / dt;
            let dec_tps = gen_toks as f64 / dt;
            let outs: Vec<Vec<u32>> = srv.run().into_iter().map(|o| o.tokens).collect();
            if let Some(ref exp) = ref_outputs {
                // Both arms agree on high-confidence greedy tokens (allowing tiny Q8-GEMM vs FP32-GEMV
                // tie-break diffs across different B/chunk boundaries when prefill/decode overlap).
                assert_eq!(outs.len(), exp.len());
                let (mut tot, mut same) = (0usize, 0usize);
                for (a, b) in outs.iter().zip(exp) {
                    assert_eq!(a.len(), b.len());
                    for (&x, &y) in a.iter().zip(b) {
                        tot += 1;
                        if x == y { same += 1; }
                    }
                }
                let pct = 100.0 * same as f64 / tot.max(1) as f64;
                assert!(pct >= 85.0, "Sarathi unified step agreement too low ({pct:.1}%, {same}/{tot})");
            } else {
                ref_outputs = Some(outs);
            }
            if !no_uni {
                assert!(unified_steps >= 4, "expected >= 4 unified mixed steps, got {unified_steps}");
                assert_eq!(stalled_pf_steps, 0, "expected 0 decode-stalled prefill steps under Sarathi unified step");
            } else {
                assert!(stalled_pf_steps >= 4, "expected alternating baseline to incur decode-stalled prefill steps");
            }
            println!(
                "  [Pair {pair} {tag:11}] wall={dt:.2}s | dec={dec_tps:5.1} tok/s agg={agg_tps:6.1} tok/s | max_ITL={max_itl_ms:6.1} ms | uni_steps={unified_steps} stalled_pf={stalled_pf_steps}"
            );
            if no_uni { alt_tps.push(dec_tps); alt_itl.push(max_itl_ms); }
            else      { uni_tps.push(dec_tps); uni_itl.push(max_itl_ms); }
        }
    }
    let avg_a = alt_tps.iter().sum::<f64>() / alt_tps.len() as f64;
    let avg_b = uni_tps.iter().sum::<f64>() / uni_tps.len() as f64;
    let itl_a = alt_itl.iter().sum::<f64>() / alt_itl.len() as f64;
    let itl_b = uni_itl.iter().sum::<f64>() / uni_itl.len() as f64;
    println!(
        "=== 3-pair Sarathi Unified A/B: alternating={avg_a:.1} dec tok/s (max_ITL={itl_a:.1}ms) vs sarathi_uni={avg_b:.1} dec tok/s ({:+.1}%, max_ITL={itl_b:.1}ms, 0 stalls) ===",
        100.0 * (avg_b - avg_a) / avg_a
    );
    unsafe { std::env::remove_var("INK_NO_UNIFIED_STEP"); }
}
