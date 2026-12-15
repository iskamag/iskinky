//! End-to-end GPU verification of Post-Softcap LSE-Conserving Soft-APC Lazy LoopCD:
//! 1. Lazy (`loop_cd_lazy=true`) vs Eager (`loop_cd_lazy=false`) parity across:
//!    - Single-stream `B=1` greedy (`step_on`) AND stochastic `T=0.7` (`step_single_sampled`)
//!    - `BatchDec` `B=4` across 36 decode steps (crossing a 32-token KIVI72 page boundary!) with
//!      mixed greedy + stochastic `T=0.7` sampling (verifying exact RNG alignment & skip telemetry)
//!    - Gigadecode `B=16` (`step_batch_seqs` greedy & sampled, forced Lazy vs Eager `cd_batched`)
//!    - Unified mixed prefill+decode (`prefill_packed`: 16 decode + 1 prefill chunk) +
//!      `prefill_packed_hidden_logits` (`want_count == 1`, `len == 1` hidden mirror regression check)
//!    - `CpuDecoder` Lazy Soft-APC vs GPU parity
//!    - `.qualia` `gigainkling_v2.q2` 4-gate compaction parity under `B=4` Lazy vs Eager
//! 2. Real `loop_cd_lazy_stats()` skip-rate check (`skips > 0`, skip rate >= 30%)
//! 3. Identity checks (`1e-30 == 0.0` and `1.0 @ pass 2 == 0.0`)

use std::sync::Arc;
use inkling::cpu_decode::{CpuDecoder, CpuModel};
use inkling::engine::{set_loop_cd_lazy, BatchSample, Engine, LoadOpts, PackedSeg, DEFAULT_LOOP_CD};
use inkling::kivi::KvFmt;
use inkling::paged::PageBudget;
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

struct LazyGuard(bool);
impl LazyGuard {
    fn set(eng: &Engine, v: bool) -> Self {
        let prev = eng.loop_cd_lazy();
        set_loop_cd_lazy(v);
        Self(prev)
    }
}
impl Drop for LazyGuard {
    fn drop(&mut self) {
        set_loop_cd_lazy(self.0);
    }
}

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

fn kl_capped(p_raw: &[f32], q_raw: &[f32], cap: f32) -> f64 {
    let mp = p_raw.iter().map(|&x| softcap(x, cap) as f64).fold(f64::NEG_INFINITY, f64::max);
    let mq = q_raw.iter().map(|&x| softcap(x, cap) as f64).fold(f64::NEG_INFINITY, f64::max);
    let lp = mp + p_raw.iter().map(|&x| (softcap(x, cap) as f64 - mp).exp()).sum::<f64>().ln();
    let lq = mq + q_raw.iter().map(|&x| (softcap(x, cap) as f64 - mq).exp()).sum::<f64>().ln();
    p_raw.iter().zip(q_raw).map(|(&a, &b)| {
        let ca = softcap(a, cap) as f64 - lp;
        let cb = softcap(b, cap) as f64 - lq;
        ca.exp() * (ca - cb)
    }).sum()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

fn real_prompts(tk: &Tokenizer) -> Vec<Vec<u32>> {
    let texts = [
        "def lru_cache_get(cache, key):\n    if key not in cache:\n        return -1\n    cache.move_to_end(key)\n    return cache[key]\n# Write a complete Python LRU cache class with O(1) get and put:\n",
        "Solve step by step: A train travels 120 km at 60 km/h and returns the same distance at 40 km/h. What is the average speed for the round trip?\n",
        "In Rust, implement a thread-safe bounded ring buffer using std::sync::atomic::AtomicUsize with acquire/release memory ordering:\n",
        "Explain briefly why Log-Sum-Exp conservation prevents probability mass leakage when contrasting only a top-K candidate subset of logits:\n",
    ];
    texts.iter().map(|s| tk.encode(s, true)).collect()
}

#[test]
#[ignore]
fn soft_apc_lazy_loopcd_parity_and_skips() {
    let streams = 18usize;
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1024,
            kv8: true,
            full_fmt: Some(KvFmt::Kivi72),
            swa_fmt: Some(KvFmt::Kivi72),
            swa_window: Some(512),
            kv_host: true,
            kv_host_mib: Some(512),
            streams,
            page_budget: Some(PageBudget::from_env()),
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);
    let base_prompts = real_prompts(&tk);
    eng.loop_cd.set(DEFAULT_LOOP_CD);
    eng.loop_cd_pass.set(0);

    // ---- 1. Single-stream B=1: Lazy vs Eager (greedy + stochastic T=0.7, crossing KIVI 32-tok boundary!)
    {
        let _strict = crate::StrictParity::on();
        let p = &base_prompts[0];
        let steps = 40usize;
        let mut eager_greedy = Vec::new();
        let mut lazy_greedy = Vec::new();
        let mut eager_logits0 = Vec::new();
        let mut lazy_logits0 = Vec::new();

        for (is_lazy, out_toks, out_lg0) in [
            (false, &mut eager_greedy, &mut eager_logits0),
            (true, &mut lazy_greedy, &mut lazy_logits0),
        ] {
            let _g = LazyGuard::set(&eng, is_lazy);
            eng.reset();
            let mut ses = Session::with_stream(&eng, &tk, 0);
            let mut tok = ses.prefill(p);
            let mut pos = ses.n_past;
            out_toks.push(tok);
            for step in 0..steps {
                eng.set_tokens_on(0, pos, &[tok]);
                eng.step_on(0, pos, true, true).waitUntilCompleted();
                if step == 0 {
                    *out_lg0 = eng.logits().to_vec();
                }
                tok = eng.read_token_dev_on(0, pos + 1);
                pos += 1;
                out_toks.push(tok);
            }
        }
        assert_eq!(lazy_greedy, eager_greedy, "B=1 greedy Lazy vs Eager diverged across 40 steps (incl. KIVI boundary)");
        let kl0 = kl_capped(&eager_logits0, &lazy_logits0, eng.softcap);
        assert!(kl0 < 1e-6, "B=1 step-0 Lazy vs Eager KL too large: {kl0:.3e}");
        let max_diff0 = eager_logits0.iter().zip(&lazy_logits0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[soft_apc B=1 greedy] 40/40 EXACT tokens, step-0 max_diff={max_diff0:.3e}, kl={kl0:.3e}");

        // Stochastic T=0.7 top_k=40 top_p=0.95 with identical RNG seed (proves zero extra/missed RNG draws!)
        let sp = BatchSample { temp: 0.7, top_k: 40, top_p: 0.95 };
        let mut eager_samp = Vec::new();
        let mut lazy_samp = Vec::new();
        for (is_lazy, out_toks) in [(false, &mut eager_samp), (true, &mut lazy_samp)] {
            let _g = LazyGuard::set(&eng, is_lazy);
            eng.reset();
            eng.set_stream_rng(0, 0xCAFE_BABE_1234_5678);
            let mut ses = Session::with_stream(&eng, &tk, 0);
            let mut tok = ses.prefill(p);
            let mut pos = ses.n_past;
            for _ in 0..steps {
                eng.set_tokens_on(0, pos, &[tok]);
                eng.step_single_sampled(0, pos, sp).waitUntilCompleted();
                tok = eng.read_token_dev_on(0, pos + 1);
                pos += 1;
                out_toks.push(tok);
            }
        }
        assert_eq!(lazy_samp, eager_samp, "B=1 stochastic T=0.7 Lazy vs Eager diverged (RNG/re-sort mismatch)");
        println!("[soft_apc B=1 T=0.7] 40/40 EXACT sampled tokens & RNG alignment");

        // 1c. Identity checks under Lazy Soft-APC: `alpha = 1e-30` and `alpha = 1.0 @ pass 2` == `alpha = 0.0`
        let run_step0_lg = |alpha: f32, pass: usize| -> Vec<f32> {
            let _g = LazyGuard::set(&eng, true);
            eng.loop_cd.set(alpha);
            eng.loop_cd_pass.set(pass);
            eng.reset_stream(0);
            let mut ses = Session::with_stream(&eng, &tk, 0);
            let tok = ses.prefill(&base_prompts[0]);
            eng.set_tokens_on(0, ses.n_past, &[tok]);
            eng.step_on(0, ses.n_past, true, true).waitUntilCompleted();
            eng.logits().to_vec()
        };
        let lg_plain = run_step0_lg(0.0, 0);
        let lg_eps = run_step0_lg(1e-30, 0);
        let lg_p2 = run_step0_lg(1.0, 2);
        let max_eps = lg_plain.iter().zip(&lg_eps).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_p2 = lg_plain.iter().zip(&lg_p2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eng.loop_cd.set(DEFAULT_LOOP_CD);
        eng.loop_cd_pass.set(0);
        assert_eq!(max_eps, 0.0, "Lazy Soft-APC 1e-30 identity drifted by {max_eps:e}");
        assert_eq!(max_p2, 0.0, "Lazy Soft-APC pass=2 identity drifted by {max_p2:e}");
        println!("[soft_apc identity] 1e-30 diff={max_eps:e}, pass=2 diff={max_p2:e} (BIT-EXACT)");
    }

    // ---- 2. BatchDec B=4: Lazy vs Eager across 36 steps (KIVI 32-tok boundary + mixed greedy/T=0.7!)
    {
        let _strict = crate::StrictParity::on();
        let samps = [
            BatchSample::greedy(),
            BatchSample { temp: 0.7, top_k: 40, top_p: 0.95 },
            BatchSample::greedy(),
            BatchSample { temp: 0.8, top_k: 80, top_p: 0.92 },
        ];
        let steps = 36usize;
        let run_b4 = |is_lazy: bool| -> Vec<Vec<u32>> {
            let _g = LazyGuard::set(&eng, is_lazy);
            eng.reset();
            let mut poss = vec![0usize; 4];
            let mut cur = vec![0u32; 4];
            let mut outs = vec![Vec::new(); 4];
            for s in 0..4 {
                eng.set_stream_rng(s, 0x1000 + s as u64 * 0x9E37);
                let mut ses = Session::with_stream(&eng, &tk, s);
                cur[s] = ses.prefill(&base_prompts[s]);
                poss[s] = ses.n_past;
            }
            for _ in 0..steps {
                let items: Vec<(usize, usize)> = (0..4).map(|s| {
                    eng.set_tokens_on(s, poss[s], &[cur[s]]);
                    (s, poss[s])
                }).collect();
                eng.step_batch_seqs(&items, true, Some(&samps)).waitUntilCompleted();
                let next = eng.read_compact_tokens(4);
                for s in 0..4 {
                    cur[s] = next[s];
                    poss[s] += 1;
                    outs[s].push(next[s]);
                }
            }
            outs
        };
        let eager_b4 = run_b4(false);
        let (sk0, rn0) = eng.loop_cd_lazy_stats();
        let lazy_b4 = run_b4(true);
        let (sk1, rn1) = eng.loop_cd_lazy_stats();
        let d_sk = sk1 - sk0;
        let d_rn = rn1 - rn0;
        let skip_pct = 100.0 * d_sk as f64 / (d_sk + d_rn).max(1) as f64;
        assert_eq!(lazy_b4, eager_b4, "B=4 mixed greedy+T=0.7 Lazy vs Eager diverged across 36 KIVI72 steps");
        assert!(d_sk > 0 && d_rn > 0, "expected both lazy skips and lazy runs, got skips={d_sk} runs={d_rn}");
        assert!(skip_pct >= 30.0, "expected >=30% real skip rate, got {skip_pct:.1}% ({d_sk}/{})", d_sk + d_rn);
        println!("[soft_apc B=4 mixed] 4x36 EXACT tokens (incl. KIVI boundary, top_k=80) | skips={d_sk} runs={d_rn} ({skip_pct:.1}% skipped)");
    }

    // ---- 3. Gigadecode B=16 + Unified Mixed Prefill/Decode (`prefill_packed` 16 decode + 1 prefill)
    {
        let prompts16: Vec<Vec<u32>> = (0..16).map(|s| {
            let mut p = tk.encode(&format!("// Stream {s}\n"), true);
            p.extend_from_slice(&base_prompts[s % base_prompts.len()][1..]);
            p
        }).collect();
        let pf_chunk = tk.encode("def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n", true);
        let samps16: Vec<BatchSample> = (0..16).map(|s| {
            if s % 3 == 0 { BatchSample { temp: 0.7, top_k: 40, top_p: 0.95 } } else { BatchSample::greedy() }
        }).collect();

        // 3a. Gigadecode B=16 Lazy vs Eager step-1 logits & argmax parity (force Lazy at B=16 via env)
        let run_b16_step = |is_lazy: bool| -> (Vec<u32>, Vec<Vec<f32>>) {
            let _g = LazyGuard::set(&eng, is_lazy);
            if is_lazy { std::env::set_var("INK_LOOPCD_LAZY_MAX_B", "64"); }
            else { std::env::remove_var("INK_LOOPCD_LAZY_MAX_B"); }
            eng.reset();
            let mut items = Vec::with_capacity(16);
            for s in 0..16 {
                eng.set_stream_rng(s, 0x5555 + s as u64);
                let mut ses = Session::with_stream(&eng, &tk, s);
                let t = ses.prefill(&prompts16[s]);
                eng.set_tokens_on(s, ses.n_past, &[t]);
                items.push((s, ses.n_past));
            }
            eng.step_batch_seqs(&items, true, None).waitUntilCompleted();
            let lgs: Vec<Vec<f32>> = (0..16).map(|s| eng.batch_logits(s)).collect();
            // Also run sampled step on the same setup!
            eng.reset();
            let mut items2 = Vec::with_capacity(16);
            for s in 0..16 {
                eng.set_stream_rng(s, 0x5555 + s as u64);
                let mut ses = Session::with_stream(&eng, &tk, s);
                let t = ses.prefill(&prompts16[s]);
                eng.set_tokens_on(s, ses.n_past, &[t]);
                items2.push((s, ses.n_past));
            }
            eng.step_batch_seqs(&items2, true, Some(&samps16)).waitUntilCompleted();
            std::env::remove_var("INK_LOOPCD_LAZY_MAX_B");
            (eng.read_compact_tokens(16), lgs)
        };
        let (toks_e16, lgs_e16) = run_b16_step(false);
        let (toks_l16, lgs_l16) = run_b16_step(true);
        let mut worst_kl16 = 0.0f64;
        let mut am_agree = 0usize;
        for s in 0..16 {
            let kl = kl_capped(&lgs_e16[s], &lgs_l16[s], eng.softcap);
            worst_kl16 = worst_kl16.max(kl);
            if argmax(&lgs_e16[s]) == argmax(&lgs_l16[s]) { am_agree += 1; }
        }
        let tok_agree = toks_e16.iter().zip(&toks_l16).filter(|(a, b)| a == b).count();
        println!("[soft_apc B=16 Gigadecode] argmax={am_agree}/16, sampled={tok_agree}/16, worst_kl={worst_kl16:.3e}");
        assert!(worst_kl16 < 2e-2, "B=16 Gigadecode Lazy vs Eager worst_kl={worst_kl16:.3e}");
        assert!(am_agree >= 15, "B=16 Gigadecode argmax agreement {am_agree}/16 < 15");
        assert!(tok_agree >= 15, "B=16 Gigadecode stochastic sampled agreement {tok_agree}/16 < 15");

        // 3b. Unified Mixed Prefill+Decode (`prefill_packed`: 16 decode + 1 prefill chunk wanting logits!)
        let _g = LazyGuard::set(&eng, true);
        eng.reset();
        let mut dec_items = Vec::with_capacity(16);
        for s in 0..16 {
            let mut ses = Session::with_stream(&eng, &tk, s);
            let t = ses.prefill(&prompts16[s]);
            eng.set_tokens_on(s, ses.n_past, &[t]);
            dec_items.push((s, ses.n_past));
        }
        let greedy16 = vec![BatchSample::greedy(); 16];
        eng.step_batch_seqs(&dec_items, true, Some(&greedy16)).waitUntilCompleted();
        let ref_dec_toks = eng.read_compact_tokens(16);
        let mut pf_ses = Session::with_stream(&eng, &tk, 16);
        let ref_pf_tok = pf_ses.prefill(&pf_chunk);

        eng.reset();
        let mut segs = Vec::with_capacity(17);
        for s in 0..16 {
            let mut ses = Session::with_stream(&eng, &tk, s);
            let t = ses.prefill(&prompts16[s]);
            eng.set_tokens_on(s, ses.n_past, &[t]);
            segs.push(PackedSeg {
                seq: s, p0: ses.n_past, len: 1, want_logits: true,
                sample: BatchSample::greedy(), swa_min_kpos: eng.swa_min_kpos(s),
            });
        }
        eng.set_tokens_on(16, 0, &pf_chunk);
        segs.push(PackedSeg {
            seq: 16, p0: 0, len: pf_chunk.len(), want_logits: true,
            sample: BatchSample::greedy(), swa_min_kpos: 0,
        });
        let (sk_u0, rn_u0) = eng.loop_cd_lazy_stats();
        let cap_lgs = eng.prefill_packed_with_logits(&segs);
        let (sk_u1, rn_u1) = eng.loop_cd_lazy_stats();
        let mix_dec_toks: Vec<u32> = (0..16).map(|s| eng.read_token_dev_on(s, segs[s].p0 + 1)).collect();
        let mix_pf_tok = eng.read_token_dev_on(16, pf_chunk.len());
        let mix_agree = mix_dec_toks.iter().zip(&ref_dec_toks).filter(|(a, b)| a == b).count();
        assert_eq!(cap_lgs.iter().filter(|x| x.is_some()).count(), 17, "prefill_packed_with_logits must return all 17 logit vectors");
        assert!((sk_u1 - sk_u0) + (rn_u1 - rn_u0) == 17, "unified prefill_packed must route all 17 want_logits tokens through Lazy Soft-APC");
        println!(
            "[soft_apc Unified 16dec+1pf] dec_agree={mix_agree}/16, pf_tok={} vs {}, lazy skips={} runs={}",
            mix_pf_tok, ref_pf_tok, sk_u1 - sk_u0, rn_u1 - rn_u0,
        );
        assert!(mix_agree >= 15, "Unified 16dec+1pf Lazy Soft-APC decode agreement {mix_agree}/16 < 15");
        assert_eq!(mix_pf_tok, ref_pf_tok, "Unified 16dec+1pf prefill token mismatch");

        // 3c. `prefill_packed_hidden_logits` (want_count=1, len=1) must mirror BOTH `ar.fout` & `ar.logits`!
        let run_hid = |is_lazy: bool| -> (Vec<f32>, Vec<f32>) {
            let _g = LazyGuard::set(&eng, is_lazy);
            eng.reset_stream(0);
            let mut ses = Session::with_stream(&eng, &tk, 0);
            let t = ses.prefill(&base_prompts[0]);
            eng.set_tokens_on(0, ses.n_past, &[t]);
            let seg = PackedSeg {
                seq: 0, p0: ses.n_past, len: 1, want_logits: true,
                sample: BatchSample::greedy(), swa_min_kpos: eng.swa_min_kpos(0),
            };
            eng.prefill_packed_hidden_logits(&[seg])[0].clone().expect("hidden+logits")
        };
        let (h_e, l_e) = run_hid(false);
        let (h_l, l_l) = run_hid(true);
        let h_diff = h_e.iter().zip(&h_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let l_kl = kl_capped(&l_e, &l_l, eng.softcap);
        assert!(h_diff < 1e-4, "prefill_packed_hidden_logits ar.fout mirror drifted by {h_diff:e}");
        assert!(l_kl < 1e-3, "prefill_packed_hidden_logits logits KL={l_kl:e}");
        println!("[soft_apc prefill_packed_hidden_logits] fout_diff={h_diff:.3e}, logits_kl={l_kl:.3e}");

        // 3d. CpuDecoder Lazy Soft-APC vs GPU parity
        if let Some(cpu_model) = CpuModel::from_engine(&eng) {
            let _g = LazyGuard::set(&eng, true);
            let mut cpu_dec = CpuDecoder::new(Arc::new(cpu_model), 4);
            eng.reset_stream(0);
            eng.reset_stream(1);
            let mut ses0 = Session::with_stream(&eng, &tk, 0);
            let mut cur = ses0.prefill(&base_prompts[1]);
            let mut pos = ses0.n_past;
            let mut ses1 = Session::with_stream(&eng, &tk, 1);
            let cur1 = ses1.prefill(&base_prompts[1]);
            assert_eq!(cur, cur1);
            let mut cpu_st = eng.demote_stream_to_cpu(1, cur);
            let mut agree = 0usize;
            let mut worst_kl = 0.0f64;
            for _ in 0..8 {
                eng.set_tokens_on(0, pos, &[cur]);
                eng.step_on(0, pos, true, true).waitUntilCompleted();
                let g_lg = eng.logits().to_vec();
                let (_c_am, c_lg) = cpu_dec.step(&mut cpu_st, cur, eng.loop_cd.get(), eng.loop_cd_pass.get());
                let kl = kl_capped(&g_lg, c_lg, eng.softcap);
                worst_kl = worst_kl.max(kl);
                if argmax(&g_lg) == argmax(c_lg) { agree += 1; }
                cur = argmax(&g_lg) as u32;
                pos += 1;
            }
            println!("[soft_apc CpuDecoder] 8 steps argmax={agree}/8, worst_kl={worst_kl:.3e}");
            assert!(worst_kl < 1e-2, "CpuDecoder Lazy Soft-APC worst_kl={worst_kl:.3e}");
            assert!(agree >= 7, "CpuDecoder Lazy Soft-APC argmax={agree}/8 < 7");
        }
    }

    // ---- 4. Production `.qualia` (`gigainkling_v2.q2`, 4 gates) Lazy vs Eager gate-compaction parity!
    let qpath = "ref/mi/modules/gigainkling_v2.q2";
    if std::path::Path::new(qpath).exists() {
        let _strict = crate::StrictParity::on();
        eng.apply_qualia(qpath);
        let run_q = |is_lazy: bool| -> Vec<Vec<u32>> {
            let _g = LazyGuard::set(&eng, is_lazy);
            eng.reset();
            let mut poss = vec![0usize; 4];
            let mut cur = vec![0u32; 4];
            let mut outs = vec![Vec::new(); 4];
            let greedy4 = [BatchSample::greedy(); 4];
            for s in 0..4 {
                let mut ses = Session::with_stream(&eng, &tk, s);
                cur[s] = ses.prefill(&base_prompts[s]);
                poss[s] = ses.n_past;
            }
            for _ in 0..24 {
                let items: Vec<(usize, usize)> = (0..4).map(|s| {
                    eng.set_tokens_on(s, poss[s], &[cur[s]]);
                    (s, poss[s])
                }).collect();
                eng.step_batch_seqs(&items, true, Some(&greedy4)).waitUntilCompleted();
                let next = eng.read_compact_tokens(4);
                for s in 0..4 {
                    cur[s] = next[s];
                    poss[s] += 1;
                    outs[s].push(next[s]);
                }
            }
            outs
        };
        let q_eager = run_q(false);
        let q_lazy = run_q(true);
        let (mut same, mut tot) = (0usize, 0usize);
        for (a, b) in q_eager.iter().zip(&q_lazy) {
            for (&x, &y) in a.iter().zip(b) {
                tot += 1;
                if x == y { same += 1; }
            }
        }
        println!("[soft_apc gigainkling_v2.q2 B=4] Lazy vs Eager agreement={same}/{tot}");
        // Note: eager Pass-0 contrast tail sees previous-step ex23/ex35 gates while post-real-tail
        // Lazy CB #2 sees current-step ex23/ex35 gates; check high agreement & zero corruption.
        assert!(same * 100 >= tot * 90, "gigainkling_v2.q2 Lazy vs Eager diverged: {same}/{tot}");
    }
}
