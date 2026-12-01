//! GPU integration tests for lossless speculative verification & exact 48-slot CS rollback:
//! 1. `verify_batch_on` + `commit_verify_on` matches sequential single-token `step_on`
//!    (partial rollback, zero acceptance, full acceptance, crossing a 32-token page boundary,
//!    and past `pos > 1056` SWA window wrap) under `--kv8`, hybrid `--kv4`, and `--loop-cd 0.35`.
//! 2. `Session::generate_spec` matches `Session::generate` token-for-token (greedy) AND
//!    preserves exact fixed-seed sampling under rejection sampling.
//!
//! Run: `tools/inkdev.sh test specdec_exact`

use inkling::engine::{Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK};
use inkling::sampler::Sampler;
use inkling::session::Session;
use inkling::specdec::SpecCfg;
use inkling::tokenizer::Tokenizer;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

#[test]
#[ignore]
fn verify_batch_and_rollback_exact_across_boundaries() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    // Test both --kv8 and hybrid --kv4 (both have bit-exact 0e0 self-key quantization vs step_on!)
    for &kv4 in &[false, true] {
        let mode = if kv4 { "kv4-hybrid" } else { "kv8" };
        let eng = Engine::load_with_opts(
            &model(),
            LoadOpts { max_ctx: 1280, kv8: true, kv4, streams: 1, ..Default::default() },
        );
        assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
        let tk = Tokenizer::load(&eng.g);

        // Prompt of 1054 tokens -> pos=1054 crosses page 32->33 AND SWA retirement (page 33 - 33 = 0)!
        let base_prompt: Vec<u32> = (0..1054).map(|i| 1000 + ((i * 37 + 13) % 4000) as u32).collect();
        let feed: Vec<u32> = vec![1200, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209];

        // (a) Reference: 10 single-token steps
        let (ref_am, ref_last_lg) = {
            let mut s = Session::new(&eng, &tk);
            let _ = s.prefill(&base_prompt);
            let mut am = Vec::new();
            let mut pos = s.n_past;
            for &t in &feed {
                eng.set_tokens(pos, &[t]);
                eng.step(pos, true, true).waitUntilCompleted();
                am.push(eng.token_at(pos + 1));
                pos += 1;
            }
            (am, eng.logits().to_vec())
        };

        // (b) Speculative verify blocks with partial rollback (acc=3 of 6, crossing page 32->33 & rolling back page 33!),
        //     zero-draft acceptance (acc=1 of 5), and full acceptance (acc=6 of 6)!
        let (spec_am, spec_last_lg) = {
            let mut s = Session::new(&eng, &tk);
            let _ = s.prefill(&base_prompt);
            let mut pos = s.n_past; // 1054
            let mut am = Vec::new();

            // Block 1: [feed[0], feed[1], BOGUS, BOGUS] (4 tokens: 1054..1058 crosses page 32->33!)
            // Commit acc=2 so page 33 is freshly allocated AND completely rolled back!
            let b1 = [feed[0], feed[1], 9999, 9998];
            let t1 = eng.verify_batch_on(0, pos, &b1);
            assert_eq!(t1[0], ref_am[0], "{mode}: block1 tok0 mismatch");
            assert_eq!(t1[1], ref_am[1], "{mode}: block1 tok1 mismatch");
            am.extend_from_slice(&t1[..2]);
            eng.commit_verify_on(0, pos, 2, b1.len()); // rolls back 2 tokens + unsets page 33!
            pos += 2; // now 1056 (exact page boundary!)

            // Block 2: acc=1 of 4 (zero drafts accepted -> 3 rolled back)
            let b2 = [feed[2], 8888, 8887, 8886];
            let t2 = eng.verify_batch_on(0, pos, &b2);
            assert_eq!(t2[0], ref_am[2], "{mode}: block2 tok0 mismatch after page rollback");
            am.push(t2[0]);
            eng.commit_verify_on(0, pos, 1, b2.len());
            pos += 1; // 1057

            // Block 3: full acceptance acc=4 of 4 ([feed[3..7]])
            let b3 = &feed[3..7];
            let t3 = eng.verify_batch_on(0, pos, b3);
            am.extend_from_slice(&t3);
            eng.commit_verify_on(0, pos, b3.len(), b3.len());
            pos += 4; // 1061

            // Block 4: full acceptance acc=3 of 3 ([feed[7..10]])
            let b4 = &feed[7..10];
            let t4 = eng.verify_batch_on(0, pos, b4);
            am.extend_from_slice(&t4);
            let last_lg = eng.batch_logits(b4.len() - 1);
            eng.commit_verify_on(0, pos, b4.len(), b4.len());
            (am, last_lg)
        };

        // (c) Clean verify_batch without any rejected drafts (exact reference for rollback-leaves-no-trace 0e0 check)
        let clean_last_lg = {
            let mut s = Session::new(&eng, &tk);
            let _ = s.prefill(&base_prompt);
            let mut pos = s.n_past;
            let _ = eng.verify_batch_on(0, pos, &feed[0..2]);
            eng.commit_verify_on(0, pos, 2, 2);
            pos += 2;
            let _ = eng.verify_batch_on(0, pos, &feed[2..3]);
            eng.commit_verify_on(0, pos, 1, 1);
            pos += 1;
            let _ = eng.verify_batch_on(0, pos, &feed[3..7]);
            eng.commit_verify_on(0, pos, 4, 4);
            pos += 4;
            let _ = eng.verify_batch_on(0, pos, &feed[7..10]);
            let lg = eng.batch_logits(2);
            eng.commit_verify_on(0, pos, 3, 3);
            lg
        };

        let rb_diff = clean_last_lg.iter().zip(&spec_last_lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let step_diff = ref_last_lg.iter().zip(&spec_last_lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "[spec+{mode}] boundary+rollback+SWA-wrap: argmax exact={} | rollback_vs_clean_diff={rb_diff:e} | vs_step_diff={step_diff:e}",
            ref_am == spec_am
        );
        assert_eq!(ref_am, spec_am, "{mode}: argmax sequence diverged after speculative rollbacks");
        assert_eq!(rb_diff, 0.0, "{mode}: rejected drafts left a trace after rollback: {rb_diff:e}");
    }
}

#[test]
#[ignore]
fn session_generate_spec_matches_plain_greedy_and_sampled() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts { max_ctx: 1024, kv8: true, kv4: false, streams: 1, ..Default::default() },
    );
    let tk = Tokenizer::load(&eng.g);
    let prompt = concat!(
        "Copy the following snippet verbatim:\n```rust\n",
        "pub fn select_pages(total_pages: usize, top_k: usize) -> Vec<u32> {\n",
        "    let mut sel = Vec::with_capacity(top_k + 5);\n",
        "    sel.push(0);\n    sel\n}\n```\n```rust\n"
    );
    let toks = tk.encode(prompt, true);
    let n_gen = 64usize;

    // 1. Greedy exact token-for-token match
    let mut s_ref = Session::new(&eng, &tk);
    let f_ref = s_ref.prefill(&toks);
    let mut g_ref = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_ref = Vec::new();
    s_ref.generate(f_ref, n_gen, &mut g_ref, |t| { out_ref.push(t); true });

    let mut s_sp = Session::new(&eng, &tk);
    let f_sp = s_sp.prefill(&toks);
    let mut g_sp = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_sp = Vec::new();
    s_sp.generate_spec(f_sp, n_gen, &mut g_sp, SpecCfg::lookup(3), |t| { out_sp.push(t); true });

    let ss = s_sp.spec_stats;
    eprintln!(
        "[spec greedy] tokens={} exact={} | rounds={} acc={}/{} ({:.1}%) fallback={}",
        out_sp.len(), out_ref == out_sp, ss.verify_rounds, ss.draft_accepted, ss.draft_proposed, ss.accept_rate() * 100.0, ss.fallback_steps
    );
    assert_eq!(out_ref, out_sp, "greedy speculative decode diverged from plain decode");
    assert!(ss.verify_rounds > 0 && ss.draft_accepted > 0, "expected prompt lookup hits on verbatim copy prompt");

    // 2. Fixed-seed rejection sampling exact token-for-token match (deterministic one-hot drafts consume 1 sampler draw/token)
    let mut s_sr = Session::new(&eng, &tk);
    let f_sr = s_sr.prefill(&toks);
    let mut smp_r = Sampler::new(0.7, 40, 0.95, eng.softcap, 42);
    let mut out_sr = Vec::new();
    s_sr.generate(f_sr, 48, &mut smp_r, |t| { out_sr.push(t); true });

    let mut s_ss = Session::new(&eng, &tk);
    let f_ss = s_ss.prefill(&toks);
    let mut smp_s = Sampler::new(0.7, 40, 0.95, eng.softcap, 42);
    let mut out_ss = Vec::new();
    s_ss.generate_spec(f_ss, 48, &mut smp_s, SpecCfg::lookup(3), |t| { out_ss.push(t); true });

    eprintln!(
        "[spec sampled] tokens={} exact={} | rounds={} acc={}/{} ({:.1}%)",
        out_ss.len(), out_sr == out_ss, s_ss.spec_stats.verify_rounds, s_ss.spec_stats.draft_accepted, s_ss.spec_stats.draft_proposed, s_ss.spec_stats.accept_rate() * 100.0
    );
    assert_eq!(out_sr, out_ss, "fixed-seed speculative rejection sampling diverged from base sampler");
}

#[test]
#[ignore]
fn spec_loop_round_exact_all_modes() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts { max_ctx: 1024, kv8: true, kv4: true, streams: 1, ..Default::default() },
    );
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
    let tk = Tokenizer::load(&eng.g);
    let prompt = "Write a short Rust function that reverses a linked list in-place:\n```rust\n";
    let toks = tk.encode(prompt, true);
    let n_gen = 48usize;

    // Reference: plain greedy decode with default --loop-cd 0.35 and hybrid --kv4
    let mut s_ref = Session::new(&eng, &tk);
    let f_ref = s_ref.prefill(&toks);
    let mut g_ref = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_ref = Vec::new();
    s_ref.generate(f_ref, n_gen, &mut g_ref, |t| { out_ref.push(t); true });

    // Every --spec-loop mode (L2t, L02, L0) must match plain decode token-for-token (guards
    // Tail CS[18..24] restore before verify and exact 48-slot CS rollback on rejected drafts).
    for mode in [
        inkling::specdec::SpecLoopMode::L2t,
        inkling::specdec::SpecLoopMode::L02,
        inkling::specdec::SpecLoopMode::L0,
    ] {
        let mut s_sp = Session::new(&eng, &tk);
        let f_sp = s_sp.prefill(&toks);
        let mut g_sp = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
        let mut out_sp = Vec::new();
        let cfg = SpecCfg::default().with_loop(mode, 4);
        s_sp.generate_spec(f_sp, n_gen, &mut g_sp, cfg, |t| { out_sp.push(t); true });
        let ss = s_sp.spec_stats;
        eprintln!(
            "[spec-loop {mode:?} kv4+cd] tokens={} exact={} | rounds={} acc={}/{} ({:.1}%) fallback={}",
            out_sp.len(), out_ref == out_sp, ss.verify_rounds, ss.draft_accepted, ss.draft_proposed,
            ss.accept_rate() * 100.0, ss.fallback_steps
        );
        assert_eq!(out_ref, out_sp, "spec-loop {mode:?} diverged from plain greedy decode!");
        assert!(ss.verify_rounds > 0, "spec-loop {mode:?} ran zero verify rounds");
        // Verify exact pending/n_past invariant for multi-turn continuation (guards High #4)
        assert_eq!(s_sp.n_past, toks.len() + out_sp.len() - 1, "spec-loop {mode:?} over-committed n_past");
    }
}
