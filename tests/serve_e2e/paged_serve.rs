//! Multi-stream paged serving end-to-end GPU tests (Phase 3c + 3d).
//!
//! Run fp16:
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_serve -- --ignored --nocapture
//!
//! Run kv8:
//!   INK_KV8=1 INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_serve -- --ignored --nocapture

use inkling::engine::{BatchSample, Engine, LoadOpts, PackedSeg, DEFAULT_LOOP_CD, HD, NKV, N_SLOT};
use inkling::paged::{row_elems, PageBudget, KV_BLK};
use inkling::sampler::Sampler;
use inkling::serve::{PagedBatchEngine, SeqState, ServeReq};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL")
        .unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn kv8_flag() -> bool {
    std::env::var("INK_KV8").is_ok()
}

fn synth_prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32
}

/// Read every slot's logical K/V row at `pos` for `seq`.
fn read_rows(eng: &Engine, seq: usize, pos: usize) -> Vec<Vec<u8>> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("paged pool");
    (0..N_SLOT)
        .map(|slot| {
            let (swa, i) = eng.slot_kind[slot];
            let (class, table) = if swa {
                (&p.swa, &p.seqs[seq].swa)
            } else {
                (&p.full, &p.seqs[seq].full)
            };
            let pid = table.entry(pos / KV_BLK);
            assert_ne!(pid, u32::MAX, "slot {slot} of stream {seq} missing page for pos {pos}");
            let mut v = Vec::with_capacity(2 * NKV * HD * class.kvb);
            for which in 0..2 {
                for g in 0..NKV {
                    let e = row_elems(class.n_pages, pid, i, which, g, pos % KV_BLK);
                    v.extend(class.buf.read_range::<u8>(e * class.kvb, HD * class.kvb));
                }
            }
            v
        })
        .collect()
}

fn assert_bits_eq(label: &str, a: &[u32], b: &[u32]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    if let Some(j) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!(
            "{label}: differs at index {j}: 0x{:08x} ({}) vs 0x{:08x} ({})",
            a[j],
            f32::from_bits(a[j]),
            b[j],
            f32::from_bits(b[j]),
        );
    }
}

/// Bit-exact when `eps` is `0`, otherwise every logit must match within `eps`.
fn assert_bits_close(label: &str, a: &[u32], b: &[u32], eps: f32) {
    if eps == 0.0 {
        return assert_bits_eq(label, a, b);
    }
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
        assert!((x - y).abs() <= eps, "{label}: differs at index {i}: {x} vs {y} (eps {eps:e})");
    }
}

/// Run a single sequence with single-stream paged prefill + `steps` greedy decode steps.
fn single_stream_greedy(eng: &Engine, tk: &Tokenizer, prompt: &[u32], steps: usize) -> (Vec<u32>, Vec<u32>) {
    let mut ses = Session::with_stream(eng, tk, 0);
    let tok0 = ses.prefill(prompt);
    let logits0 = bits(eng.logits());
    let mut out = Vec::with_capacity(steps);
    if steps > 0 {
        out.push(tok0);
        let mut cur = tok0;
        for _ in 1..steps {
            eng.set_tokens_on(0, ses.n_past, &[cur]);
            eng.step_on(0, ses.n_past, true, false).waitUntilCompleted();
            ses.n_past += 1;
            cur = argmax(eng.logits());
            out.push(cur);
        }
    }
    eng.reset_stream(0);
    (logits0, out)
}

/// Run a single sequence with CPU `Sampler` for `steps` tokens (for checking GPU top-k/top-p parity).
fn single_stream_sampled(
    eng: &Engine,
    tk: &Tokenizer,
    prompt: &[u32],
    steps: usize,
    sample: BatchSample,
    seed: u64,
) -> Vec<u32> {
    let mut ses = Session::with_stream(eng, tk, 0);
    let _ = ses.prefill(prompt);
    let mut sampler = Sampler::new(sample.temp, sample.top_k, sample.top_p, eng.softcap, seed);
    let mut out = Vec::with_capacity(steps);
    if steps == 0 {
        eng.reset_stream(0);
        return out;
    }
    let mut cur = sampler.sample(eng.logits());
    out.push(cur);
    for _ in 1..steps {
        eng.set_tokens_on(0, ses.n_past, &[cur]);
        eng.step_on(0, ses.n_past, true, false).waitUntilCompleted();
        ses.n_past += 1;
        cur = sampler.sample(eng.logits());
        out.push(cur);
    }
    eng.reset_stream(0);
    out
}

/// Part 1: Packed multi-sequence prefill is bit-exact against single-stream paged prefill across
/// plain, `--loop-cd 1e-30`, and `--loop-cd 1 --loop-cd-pass 2` (both fp16 and `--kv8`).
/// Also checks that the first decode step after `--loop-cd 1 --loop-cd-pass 2` packed prefill
/// matches the plain decode step bit-for-bit (proving prefill contrast backup/restore is exact).
fn run_packed_prefill_bit_exact(eng: &Engine, tk: &Tokenizer, kv8: bool) {
    let prompts: Vec<Vec<u32>> = vec![
        synth_prompt(97, 10),
        synth_prompt(65, 20),
        synth_prompt(41, 30),
        synth_prompt(19, 40),
    ];

    let cases = [
        (0.0f32, 0usize, "plain"),
        (1e-30, 0, "--loop-cd 1e-30"),
        (1.0, 2, "--loop-cd 1 --loop-cd-pass 2"),
        (DEFAULT_LOOP_CD, 0, "--loop-cd 0.35 (default)"),
    ];
    let mut plain_prefill_logits: Option<Vec<Vec<u32>>> = None;
    let mut plain_dec0_logits: Option<Vec<Vec<u32>>> = None;
    let mut plain_tok0: Vec<u32> = Vec::new();

    for (alpha, pass, name) in cases {
        eng.loop_cd.set(alpha);
        eng.loop_cd_pass.set(pass);

        // Reference: single-stream paged prefill on stream 0 for each prompt.
        let mut ref_logits = Vec::new();
        let mut ref_last_rows = Vec::new();
        for p in &prompts {
            let mut ses = Session::with_stream(eng, tk, 0);
            let _ = ses.prefill(p);
            ref_logits.push(bits(eng.logits()));
            ref_last_rows.push(read_rows(eng, 0, p.len() - 1));
            eng.reset_stream(0);
        }

        // Packed prefill across streams 0..4 in two sub-chunks:
        //   Chunk 1: first half of streams 0, 1, 2, plus all of stream 3 (want_logits on stream 3).
        //   Chunk 2: remaining halves of streams 0, 1, 2 (want_logits on all three).
        for s in 0..4 {
            eng.reset_stream(s);
            eng.set_tokens_on(s, 0, &prompts[s]);
        }
        let cuts = [51usize, 33, 20, prompts[3].len()];
        let segs1: Vec<PackedSeg> = (0..4)
            .map(|s| PackedSeg {
                seq: s,
                p0: 0,
                len: cuts[s],
                want_logits: cuts[s] == prompts[s].len(),
                sample: BatchSample::greedy(),
                swa_min_kpos: 0,
            })
            .collect();
        let t1: usize = segs1.iter().map(|s| s.len).sum();
        eng.ensure_batch(t1);
        let out1 = eng.prefill_packed_with_logits(&segs1);
        let mut got_logits: Vec<Option<Vec<u32>>> = vec![None; 4];
        for (i, o) in out1.into_iter().enumerate() {
            if let Some(v) = o {
                got_logits[i] = Some(bits(&v));
            }
        }

        let segs2: Vec<PackedSeg> = (0..3)
            .map(|s| PackedSeg {
                seq: s,
                p0: cuts[s],
                len: prompts[s].len() - cuts[s],
                want_logits: true,
                sample: BatchSample::greedy(),
                swa_min_kpos: 0,
            })
            .collect();
        let t2: usize = segs2.iter().map(|s| s.len).sum();
        eng.ensure_batch(t2);
        let out2 = eng.prefill_packed_with_logits(&segs2);
        for (s, o) in out2.into_iter().enumerate() {
            got_logits[s] = Some(bits(&o.expect("logits for finishing segment")));
        }

        for s in 0..4 {
            let gl = got_logits[s].as_ref().unwrap();
            assert_bits_eq(&format!("{name} stream {s} packed vs single logits"), &ref_logits[s], gl);
            let got_rows = read_rows(eng, s, prompts[s].len() - 1);
            assert_eq!(ref_last_rows[s], got_rows, "{name} stream {s} last K/V rows differ");
        }

        // Feed the plain run's first token into all 4 streams and run 1 batched decode step to verify
        // K/V row and conv-state backup/restore identity under both --loop-cd no-op modes.
        if plain_tok0.is_empty() {
            plain_tok0 = (0..4)
                .map(|s| {
                    let f: Vec<f32> = got_logits[s].as_ref().unwrap().iter().map(|&u| f32::from_bits(u)).collect();
                    argmax(&f)
                })
                .collect();
        }
        let items: Vec<(usize, usize)> = (0..4)
            .map(|s| {
                eng.paged_finish_prefill_on(s);
                eng.set_tokens_on(s, prompts[s].len(), &[plain_tok0[s]]);
                (s, prompts[s].len())
            })
            .collect();
        eng.step_batch_seqs(&items, true, None).waitUntilCompleted();
        let dec0: Vec<Vec<u32>> = (0..4).map(|s| bits(&eng.batch_logits(s))).collect();

        if let Some(base_pf) = &plain_prefill_logits {
            // The 1e-30 fold is an fp32 no-op up to `CD_ALPHA_FLOOR_EPS`; pass 2 is exact (`2z - z = z`).
            let ident_eps = if alpha < 1e-20 { crate::CD_ALPHA_FLOOR_EPS } else { 0.0 };
            if alpha < 1e-20 {
                for s in 0..4 {
                    assert_bits_close(
                        &format!("{name} stream {s} prefill identity vs plain"),
                        &base_pf[s],
                        got_logits[s].as_ref().unwrap(),
                        ident_eps,
                    );
                }
            }
            // On decode, BOTH real and contrast run the decode tail, so both no-op modes are identity.
            if alpha < 1e-20 || pass == 2 {
                let base_d0 = plain_dec0_logits.as_ref().unwrap();
                for s in 0..4 {
                    assert_bits_close(&format!("{name} stream {s} decode0 identity vs plain"), &base_d0[s], &dec0[s], ident_eps);
                }
            }
        } else {
            plain_prefill_logits = Some(got_logits.into_iter().map(|o| o.unwrap()).collect());
            plain_dec0_logits = Some(dec0);
        }

        for s in 0..4 {
            eng.reset_stream(s);
        }
        eprintln!("[paged_serve] packed_prefill {name} (kv8={kv8}): 4 streams BIT-EXACT");
    }
    // Restore default --loop-cd (0.35) so Parts 2-4 exercise the production default end-to-end.
    eng.loop_cd.set(DEFAULT_LOOP_CD);
    eng.loop_cd_pass.set(0);
}

/// Part 2: Mixed prefill/decode scheduler (`PagedBatchEngine`), GPU sampling (greedy + top-k/top-p),
/// non-contiguous active decode subsets, cancellation, interleaving invariant, and zero page leaks.
fn run_scheduler_mixed_sampling_and_cancel(eng: &Engine, tk: &Tokenizer, kv8: bool) {
    let prompts: Vec<Vec<u32>> = (0..6).map(|i| synth_prompt(36 + i * 11, 100 + i)).collect();
    let max_news = [10usize, 4, 12, 8, 6, 9];
    let sample_cfg = BatchSample { temp: 0.8, top_p: 0.9, top_k: 40 };
    let sample_seed = 0x1234_5678_9abc_def0u64;

    let mut ref_tokens: Vec<Vec<u32>> = Vec::new();
    for i in 0..5 {
        if i == 3 {
            ref_tokens.push(single_stream_sampled(eng, tk, &prompts[i], max_news[i], sample_cfg, sample_seed));
        } else {
            let (_, toks) = single_stream_greedy(eng, tk, &prompts[i], max_news[i]);
            ref_tokens.push(toks);
        }
    }

    let (init_swa, init_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };

    let mut sched = PagedBatchEngine::new(eng, 4).with_prefix_sharing(false);
    let mut ids = Vec::new();
    for i in 0..6 {
        let req = if i == 3 {
            ServeReq {
                prompt: prompts[i].clone(),
                max_new: max_news[i],
                sample: sample_cfg,
                seed: sample_seed,
                eos: None,
                contexts: Vec::new(),
                }
        } else {
            ServeReq::greedy(prompts[i].clone(), max_news[i], None)
        };
        ids.push(sched.admit(req).expect("admit"));
    }

    let oversized = ServeReq::greedy(synth_prompt(2000, 999), 16, None);
    assert!(sched.admit(oversized).is_err(), "oversized request must be rejected");

    let mut consecutive_prefills_while_decoding = 0usize;
    let mut cancelled_5 = false;
    while sched.has_work() {
        let st_before = sched.stats();
        let ev = sched.step();
        if ev.did_prefill && st_before.decoding > 0 {
            consecutive_prefills_while_decoding += 1;
            assert!(
                consecutive_prefills_while_decoding <= 1,
                "at most 1 prefill chunk allowed between decode steps"
            );
        } else if ev.did_decode {
            consecutive_prefills_while_decoding = 0;
        }
        if !cancelled_5 && ev.emitted.iter().any(|&(id, _)| id == ids[5]) {
            assert!(sched.cancel(ids[5]), "cancel active request 5");
            cancelled_5 = true;
        }
    }

    assert!(cancelled_5, "request 5 should have emitted at least one token before cancel");
    let st = sched.stats();
    assert_eq!(st.completed, 5);
    assert_eq!(st.cancelled, 1);
    assert_eq!(st.rejected, 1);
    assert!(st.peak_batch >= 3, "expected batched decode, peak_batch={}", st.peak_batch);
    assert_eq!(st.free_swa_pages, init_swa, "SWA page leak after scheduler drain");
    assert_eq!(st.free_full_pages, init_full, "full page leak after scheduler drain");

    for i in 0..5 {
        let out = sched.take_done(ids[i]).expect("completed outcome");
        assert_eq!(out.state, SeqState::Done);
        assert_eq!(
            out.tokens, ref_tokens[i],
            "request {i} (sampled={}) tokens mismatch vs single-stream reference",
            i == 3
        );
    }
    let out5 = sched.take_done(ids[5]).expect("cancelled outcome");
    assert_eq!(out5.state, SeqState::Cancelled);

    drop(sched);
    let pg = eng.paged.borrow();
    let p = pg.as_ref().unwrap();
    assert_eq!(p.free_pages(0), init_swa, "SWA page leak after drop");
    assert_eq!(p.free_pages(1), init_full, "full page leak after drop");
    eprintln!(
        "[paged_serve] scheduler mixed+sampling+cancel (kv8={kv8}): 5/5 exact (incl. GPU top-k/top-p), peak_batch={}, 0 leaks",
        st.peak_batch
    );
}

/// Part 3: Phase 3d prefix sharing, COW on unaligned shared tail, and NoPE full-slot assembly
/// across streams (both fp16 and `--kv8`).
fn run_prefix_sharing_cow_and_nope(eng: &Engine, tk: &Tokenizer, kv8: bool) {
    // Part A: Aligned shared prefix (96 tokens = 3 full pages) + 3 distinct suffixes.
    let shared_aligned = synth_prompt(96, 500);
    let suffixes = [synth_prompt(25, 501), synth_prompt(41, 502), synth_prompt(17, 503)];
    let aligned_prompts: Vec<Vec<u32>> = suffixes
        .iter()
        .map(|suf| {
            let mut p = shared_aligned.clone();
            p.extend_from_slice(suf);
            p
        })
        .collect();

    // Part B: Exact unaligned shared prompt (53 tokens = 1 full page + 21 tail tokens)
    // exercises COW (`k_page_copy`) when decoding writes position 53 into the shared tail page!
    let unaligned_prompt = synth_prompt(53, 600);

    let steps = 12usize;
    let ref_aligned: Vec<Vec<u32>> = aligned_prompts
        .iter()
        .map(|p| single_stream_greedy(eng, tk, p, steps).1)
        .collect();
    let ref_unaligned_greedy = single_stream_greedy(eng, tk, &unaligned_prompt, steps).1;
    let samp = BatchSample { temp: 0.9, top_p: 0.92, top_k: 40 };
    let ref_unaligned_s1 = single_stream_sampled(eng, tk, &unaligned_prompt, steps, samp, 1111);
    let ref_unaligned_s2 = single_stream_sampled(eng, tk, &unaligned_prompt, steps, samp, 2222);

    let (init_swa, init_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };

    {
        let mut sched = PagedBatchEngine::new(eng, 4).with_prefix_sharing(true);
        sched.pin_prefix(&shared_aligned).expect("pin aligned prefix");
        let a_ids: Vec<u64> = aligned_prompts
            .iter()
            .map(|p| sched.admit(ServeReq::greedy(p.clone(), steps, None)).expect("admit aligned"))
            .collect();
        let a_out = sched.run();
        for (i, &id) in a_ids.iter().enumerate() {
            let o = a_out.iter().find(|o| o.id == id).expect("aligned outcome");
            assert_eq!(o.cached_prefix_tokens, 96, "aligned req {i} should hit 96 cached prefix tokens");
            assert_eq!(o.tokens, ref_aligned[i], "aligned prefix req {i} tokens mismatch");
        }

        sched.pin_prefix(&unaligned_prompt).expect("pin unaligned prefix");
        let u0 = sched.admit(ServeReq::greedy(unaligned_prompt.clone(), steps, None)).unwrap();
        let u1 = sched
            .admit(ServeReq { prompt: unaligned_prompt.clone(), max_new: steps, sample: samp, seed: 1111, eos: None,
                contexts: Vec::new(),
                })
            .unwrap();
        let u2 = sched
            .admit(ServeReq { prompt: unaligned_prompt.clone(), max_new: steps, sample: samp, seed: 2222, eos: None,
                contexts: Vec::new(),
                })
            .unwrap();
        let u_out = sched.run();
        let o0 = u_out.iter().find(|o| o.id == u0).expect("u0 outcome");
        let o1 = u_out.iter().find(|o| o.id == u1).expect("u1 outcome");
        let o2 = u_out.iter().find(|o| o.id == u2).expect("u2 outcome");
        assert_eq!(o0.cached_prefix_tokens, 53);
        assert_eq!(o1.cached_prefix_tokens, 53);
        assert_eq!(o2.cached_prefix_tokens, 53);
        assert_eq!(o0.tokens, ref_unaligned_greedy, "COW greedy stream mismatch");
        assert_eq!(o1.tokens, ref_unaligned_s1, "COW sampled stream 1 mismatch");
        assert_eq!(o2.tokens, ref_unaligned_s2, "COW sampled stream 2 mismatch");

        // Exact full-prompt cache hit with max_new=1 MUST emit token 0 and finish in StepEvent
        // (regression test for HTTP/SSE exact-hit drop/hang).
        let u_one = sched.admit(ServeReq::greedy(unaligned_prompt.clone(), 1, None)).unwrap();
        let ev1 = sched.step();
        assert_eq!(ev1.emitted, vec![(u_one, ref_unaligned_greedy[0])], "exact hit must emit token 0 in StepEvent");
        assert_eq!(ev1.finished, vec![u_one], "exact hit with max_new=1 must report finished in StepEvent");
        let o_one = sched.take_done(u_one).expect("exact hit max_new=1 outcome");
        assert_eq!(o_one.tokens, vec![ref_unaligned_greedy[0]]);

        let st = sched.stats();
        assert!(st.prefix_hits >= 6, "expected >=6 prefix hits, got {}", st.prefix_hits);
        eprintln!(
            "[paged_serve] prefix sharing + COW (kv8={kv8}): hits={}, cached_toks={}, all BIT-EXACT",
            st.prefix_hits, st.cached_prefix_tokens
        );
    }

    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        assert_eq!(p.free_pages(0), init_swa, "SWA pages leaked after prefix cache drop");
        assert_eq!(p.free_pages(1), init_full, "full pages leaked after prefix cache drop");
    }

    // Part C: NoPE arbitrary full-slot page assembly across streams.
    {
        let p0 = synth_prompt(64, 700);
        let p1 = synth_prompt(64, 701);
        let mut s0 = Session::with_stream(eng, tk, 0);
        let _ = s0.prefill(&p0);
        let mut s1 = Session::with_stream(eng, tk, 1);
        let _ = s1.prefill(&p1);

        let (pid_s1_p1, pid_s0_p0) = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (p.seqs[1].full.entry(1), p.seqs[0].full.entry(0))
        };
        let expect_row_0 = read_rows(eng, 1, KV_BLK + 7);
        let expect_row_1 = read_rows(eng, 0, 5);

        eng.assemble_full_pages(2, &[pid_s1_p1, pid_s0_p0]);
        {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            assert_eq!(p.pid_refs(1, pid_s1_p1), 2, "assembled page must be refcounted (refs=2)");
            assert_eq!(p.pid_refs(1, pid_s0_p0), 2, "assembled page must be refcounted (refs=2)");
            for slot in 0..N_SLOT {
                let (swa, i) = eng.slot_kind[slot];
                if swa { continue; }
                let pid0 = p.seqs[2].full.entry(0);
                let pid1 = p.seqs[2].full.entry(1);
                assert_eq!(pid0, pid_s1_p1);
                assert_eq!(pid1, pid_s0_p0);
                let mut got0 = Vec::new();
                let mut got1 = Vec::new();
                for which in 0..2 {
                    for g in 0..NKV {
                        let e0 = row_elems(p.full.n_pages, pid0, i, which, g, 7);
                        got0.extend(p.full.buf.read_range::<u8>(e0 * p.full.kvb, HD * p.full.kvb));
                        let e1 = row_elems(p.full.n_pages, pid1, i, which, g, 5);
                        got1.extend(p.full.buf.read_range::<u8>(e1 * p.full.kvb, HD * p.full.kvb));
                    }
                }
                assert_eq!(got0, expect_row_0[slot], "NoPE assembled slot {slot} page 0 mismatch");
                assert_eq!(got1, expect_row_1[slot], "NoPE assembled slot {slot} page 1 mismatch");
            }
        }
        eng.reset_stream(0);
        eng.reset_stream(1);
        eng.reset_stream(2);
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        assert_eq!(p.free_pages(0), init_swa, "SWA leak after NoPE assembly cleanup");
        assert_eq!(p.free_pages(1), init_full, "full leak after NoPE assembly cleanup");
        eprintln!("[paged_serve] NoPE full-slot assembly (kv8={kv8}): refcounted & byte-exact, 0 leaks");
    }
}

/// Part 4: Generalized `ChunkCache` — position-free NoPE full-slot chunk reuse (zero SWA pages
/// pinned) + bounded 1024-token SWA replay on a >1024-token prompt with reordered `[B, A]` chunks.
fn run_chunk_cache_nope_reuse_and_bounded_swa_replay(eng: &Engine, kv8: bool) {
    let (init_swa, init_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };

    let chunk_a = synth_prompt(128, 801);
    let chunk_b = synth_prompt(128, 802);
    let suffix = synth_prompt(1024, 803);

    // Reordered assembly [B (128), A (128), suffix (1024)] = 1280 tokens.
    // All 256 tokens (8 full pages) of [B, A] sit > EXT (1024) behind prompt_len, so all 8 full
    // pages are reused zero-compute while bounded SWA replay runs only over 256..1280.
    let mut prompt = Vec::with_capacity(1280);
    prompt.extend_from_slice(&chunk_b);
    prompt.extend_from_slice(&chunk_a);
    prompt.extend_from_slice(&suffix);

    {
        let mut sched = PagedBatchEngine::new(eng, 4)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true);
        sched.pin_chunk(&chunk_a).expect("pin chunk A");
        sched.pin_chunk(&chunk_b).expect("pin chunk B");

        // Verify NoPE chunks pin ZERO SWA pages and exactly 4 + 4 = 8 full-attention pages!
        let st_pin = sched.stats();
        assert_eq!(st_pin.free_swa_pages, init_swa, "pin_chunk must not pin any SWA pages");
        assert_eq!(st_pin.free_full_pages, init_full - 8, "pin_chunk must pin exactly 8 full pages");
        assert_eq!(st_pin.chunk_entries, 2);

        let id = sched.admit(ServeReq::greedy(prompt, 8, None)).expect("admit chunk-reused req");
        // Step through prefill once and verify no wasted SWA pages below replay_start (256 -> page 8)
        // are allocated during bounded SWA replay.
        let mut checked_swa = false;
        while sched.has_work() {
            let ev = sched.step();
            if ev.did_prefill && !checked_swa {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                for &lp in &p.seqs[0].swa.page_of {
                    assert!(lp < 0 || lp >= 8, "bounded SWA replay must not allocate SWA page {lp} < 8");
                }
                checked_swa = true;
            }
        }
        assert!(checked_swa, "expected at least one prefill step for bounded SWA replay");
        let o = sched.take_done(id).expect("chunk-reused outcome");
        assert_eq!(o.state, SeqState::Done);
        assert_eq!(o.cached_prefix_tokens, 256, "expected 256 NoPE chunk tokens reused");
        assert_eq!(o.tokens.len(), 8);

        let st = sched.stats();
        assert_eq!(st.chunk_hits, 1);
        assert_eq!(st.chunk_reused_tokens, 256);
        assert_eq!(st.free_swa_pages, init_swa, "SWA leak after bounded replay run");
        assert_eq!(st.free_full_pages, init_full - 8, "only the 2 pinned chunks should remain in full pool");
        eprintln!(
            "[paged_serve] ChunkCache NoPE reuse + bounded SWA replay (kv8={kv8}): reused={} tok (8 full pages, 0 SWA pinned), gen={:?}",
            st.chunk_reused_tokens, o.tokens
        );
    }

    let pg = eng.paged.borrow();
    let p = pg.as_ref().unwrap();
    assert_eq!(p.free_pages(0), init_swa, "SWA leak after ChunkCache drop");
    assert_eq!(p.free_pages(1), init_full, "full leak after ChunkCache drop");
}

#[test]
#[ignore]
fn paged_serve_end_to_end() {
    // Bit-exact single-vs-packed comparisons below are only valid in the reference geometry.
    let _strict = crate::StrictParity::on();
    let kv8 = kv8_flag();
    let budget = PageBudget { total_mib: Some(1000), swa_split: Some(0.55) };
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1536,
            kv8,
            streams: 4,
            page_budget: Some(budget),
            ..Default::default()
        },
    );
    assert!(eng.paged_decode());
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD, "Engine must default to DEFAULT_LOOP_CD");
    eng.assert_nope("paged_serve_end_to_end");
    let tk = Tokenizer::load(&eng.g);

    run_packed_prefill_bit_exact(&eng, &tk, kv8);
    run_scheduler_mixed_sampling_and_cancel(&eng, &tk, kv8);
    run_prefix_sharing_cow_and_nope(&eng, &tk, kv8);
    run_chunk_cache_nope_reuse_and_bounded_swa_replay(&eng, kv8);
}
