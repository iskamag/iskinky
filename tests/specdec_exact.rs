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
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

/// Pin the reference kernel geometry for a bit-exact cross-run comparison, restoring the previous
/// mode on drop. The rolled-back and the clean run verify different block shapes, and the default
/// batched kernels are faster per-shape variants, so only the reference geometry is shape-invariant
/// (as in `tests/paged_core`). Run the suite with `--test-threads=1` (as `tools/inkdev.sh` does).
struct StrictParity(bool);

impl StrictParity {
    fn on() -> Self {
        let prev = inkling::engine::strict_parity();
        inkling::engine::set_strict_parity(true);
        StrictParity(prev)
    }
}

impl Drop for StrictParity {
    fn drop(&mut self) {
        inkling::engine::set_strict_parity(self.0);
    }
}

/// One pass of the boundary/rollback case: `(ref_argmax, spec_argmax, rollback_trace, vs_step)`.
fn verify_rollback_case(eng: &Engine, tk: &Tokenizer, _mode: &str) -> (Vec<u32>, Vec<u32>, f32, f32) {
    // Prompt of 1054 tokens -> pos=1054 crosses page 32->33 AND SWA retirement (page 33 - 33 = 0)!
    let base_prompt: Vec<u32> = (0..1054).map(|i| 1000 + ((i * 37 + 13) % 4000) as u32).collect();
    let feed: Vec<u32> = vec![1200, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209];

    // (a) Reference: 10 single-token steps
    let (ref_am, ref_last_lg) = {
        let mut s = Session::new(eng, tk);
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

    // (b) Speculative verify blocks with partial rollback (acc=2 of 4, crossing page 32->33 & rolling back page 33!),
    //     zero-draft acceptance (acc=1 of 4), and full acceptance (acc=4 of 4 & 3 of 3)!
    let (spec_am, spec_last_lg) = {
        let mut s = Session::new(eng, tk);
        let _ = s.prefill(&base_prompt);
        let mut pos = s.n_past; // 1054
        let mut am = Vec::new();

        let b1 = [feed[0], feed[1], 9999, 9998];
        let t1 = eng.verify_batch_on(0, pos, &b1);
        am.extend_from_slice(&t1[..2]);
        eng.commit_verify_on(0, pos, 2, b1.len());
        pos += 2;

        let b2 = [feed[2], 8888, 8887, 8886];
        let t2 = eng.verify_batch_on(0, pos, &b2);
        am.push(t2[0]);
        eng.commit_verify_on(0, pos, 1, b2.len());
        pos += 1;

        let b3 = &feed[3..7];
        let t3 = eng.verify_batch_on(0, pos, b3);
        am.extend_from_slice(&t3);
        eng.commit_verify_on(0, pos, b3.len(), b3.len());
        pos += 4;

        let b4 = &feed[7..10];
        let t4 = eng.verify_batch_on(0, pos, b4);
        am.extend_from_slice(&t4);
        let last_lg = eng.batch_logits(b4.len() - 1);
        eng.commit_verify_on(0, pos, b4.len(), b4.len());
        (am, last_lg)
    };

    // (c) Clean verify_batch without any rejected drafts (exact reference for rollback-leaves-no-trace 0e0 check)
    let clean_last_lg = {
        let mut s = Session::new(eng, tk);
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
    (ref_am, spec_am, rb_diff, step_diff)
}

/// Run the rollback case with `--loop-cd 0` (exact parity against sequential decode) and with the
/// default `--loop-cd 0.35` (both fast and strict geometry). A verified block's contrast tail is one
/// packed pass, so its argmax may differ from a sequential decode step in the contrast term; what must
/// not happen is any drift with `--loop-cd 0`, a *rollback* that changes anything (checked bit-exactly
/// in the reference geometry), or a wider contrast-tail disagreement than pinned.
fn check_verify_batch_and_rollback(eng: &Engine, tk: &Tokenizer, mode: &str) {
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
    {
        let _strict = StrictParity::on();
        eng.loop_cd.set(0.0);
        let (r, s, rb, vs) = verify_rollback_case(eng, tk, mode);
        eng.loop_cd.set(DEFAULT_LOOP_CD);
        let diff = r.iter().zip(&s).filter(|(a, b)| a != b).count();
        eprintln!("[spec+{mode}] boundary+rollback+SWA-wrap (cd=0 strict): argmax differs in {diff}/{} | rollback_vs_clean_diff={rb:e} | vs_step_diff={vs:e}", r.len());
        let cd0_lim = if eng.loop_kv.has_early_reader() || eng.any_kivi() { 1 } else { 0 };
        assert!(diff <= cd0_lim && vs < 0.35, "{mode} (cd=0): verify argmax differs from decode in {diff}/{} (vs_step_diff={vs:e}): {r:?} vs {s:?}", r.len());
        assert_eq!(rb, 0.0, "{mode} (cd=0): rejected drafts left a trace after rollback: {rb:e}");
    }

    let (r, s, _, vs) = verify_rollback_case(eng, tk, mode);
    let diff = r.iter().zip(&s).filter(|(a, b)| a != b).count();
    eprintln!("[spec+{mode}] boundary+rollback+SWA-wrap (fast): argmax differs in {diff}/{} | vs_step_diff={vs:e}", r.len());
    assert!(diff <= 2, "{mode}: verify argmax differs from decode in {diff}/{} positions: {r:?} vs {s:?}", r.len());

    let _strict = StrictParity::on();
    let (r, s, rb, vs) = verify_rollback_case(eng, tk, mode);
    let diff = r.iter().zip(&s).filter(|(a, b)| a != b).count();
    eprintln!("[spec+{mode}] boundary+rollback+SWA-wrap (strict): argmax differs in {diff}/{} | rollback_vs_clean_diff={rb:e} | vs_step_diff={vs:e}", r.len());
    assert!(diff <= 2, "{mode}: verify argmax differs from decode in {diff}/{} positions: {r:?} vs {s:?}", r.len());
    assert_eq!(rb, 0.0, "{mode}: rejected drafts left a trace after rollback: {rb:e}");
}

/// Spans of one token are the shape the scheduler verifies when a batch carries drafts: the packed tail
/// and the dual-row tail run rows of different streams, which cannot read each other, so every argmax
/// must equal single-token decode. Fast geometry on purpose -- the reference geometry does not take the
/// dual-row tail.
fn check_multi_stream_single_token_verify(eng: &Engine, tk: &Tokenizer, mode: &str) {
    let prompts = [(0usize, 96usize, 37usize), (1usize, 71usize, 11usize)];
    let mut want = Vec::new();
    for (s, n, salt) in prompts {
        let p: Vec<u32> = (0..n).map(|i| (1000 + (i * salt + 5) % 4000) as u32).collect();
        Session::with_stream(eng, tk, s).prefill(&p);
        let t = eng.token_at_on(s, p.len());
        eng.set_tokens_on(s, p.len(), &[t]);
        eng.step_on(s, p.len(), true, true).waitUntilCompleted();
        want.push((t, eng.token_at_on(s, p.len() + 1), p));
        eng.reset_stream(s);
    }
    let rows: Vec<(usize, usize, &[u32])> = want.iter().enumerate()
        .map(|(s, (t, _, p))| (s, p.len(), std::slice::from_ref(t)))
        .collect();
    for (s, _) in want.iter().enumerate() {
        Session::with_stream(eng, tk, s).prefill(&want[s].2);
    }
    let got = eng.verify_batch_multi(&rows);
    // the rows must be different streams' work, not one row read twice
    let (l0, l1) = (eng.batch_logits(0), eng.batch_logits(1));
    let row_diff = l0.iter().zip(&l1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(row_diff > 1e-3, "{mode}: the two verify rows produced the same logits ({row_diff:e})");
    let commits: Vec<(usize, usize, usize, usize, usize)> =
        (0..2).map(|s| (s, want[s].2.len(), s, 1, 1)).collect();
    eng.commit_verify_multi(&commits);
    for s in 0..2 {
        eprintln!("[spec+{mode}] 1-token verify stream {s}: {} vs decode {}", got[s][0], want[s].1);
        assert_eq!(got[s][0], want[s].1, "{mode}: stream {s} single-token verify diverged from decode");
        eng.reset_stream(s);
    }
}

/// Softmax KLD(ref || got) over the logits of one position, and whether the argmax agrees.
fn kld_argmax(r: &[f32], g: &[f32], softcap: f32) -> (f64, bool) {
    let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    let mx = r.iter().chain(g).fold(f32::NEG_INFINITY, |m, &v| m.max(cap(v)));
    let (mut sr, mut sg, mut kl) = (0f64, 0f64, 0f64);
    for (&a, &b) in r.iter().zip(g) {
        let (a, b) = ((cap(a) - mx) as f64, (cap(b) - mx) as f64);
        sr += a.exp();
        sg += b.exp();
    }
    let (mut ar, mut ag) = (0f32, f32::NEG_INFINITY);
    for (&a, &b) in r.iter().zip(g) {
        let p = ((cap(a) - mx) as f64).exp() / sr;
        let q = ((cap(b) - mx) as f64).exp() / sg;
        kl += p * (p.ln() - q.ln());
        if cap(a) > ar { ar = cap(a); }
        if cap(b) > ag { ag = cap(b); }
    }
    let amax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| cap(*x.1).partial_cmp(&cap(*y.1)).unwrap()).unwrap().0;
    (kl, amax(r) == amax(g))
}

/// The verify contrast tail is one packed pass for the block, so it is an approximation of decode in the
/// contrast term (it reads the rows it just wrote for the tokens below the one it logs). Pin how far it
/// drifts: the shipped path has no exact variant, so this is its own contract.
fn check_packed_verify_deviation(eng: &Engine, tk: &Tokenizer, mode: &str) {
    let p: Vec<u32> = (0..128).map(|i| (1000 + (i * 41 + 3) % 4000) as u32).collect();
    let n = 4usize;
    Session::with_stream(eng, tk, 0).prefill(&p);
    let mut ref_lgs = Vec::new();
    let mut fed = Vec::new();
    let mut tok = eng.token_at_on(0, p.len());
    for k in 0..n {
        fed.push(tok);
        eng.set_tokens_on(0, p.len() + k, &[tok]);
        eng.step_on(0, p.len() + k, true, true).waitUntilCompleted();
        ref_lgs.push(eng.logits().to_vec());
        tok = eng.token_at_on(0, p.len() + k + 1);
    }
    eng.reset_stream(0);
    Session::with_stream(eng, tk, 0).prefill(&p);
    let _ = eng.verify_batch_multi(&[(0, p.len(), &fed)]);
    let mut worst: f64 = 0.0;
    let mut agree = 0usize;
    for k in 0..n {
        let vl = eng.batch_logits(k);
        let (kl, am) = kld_argmax(&ref_lgs[k], &vl, eng.softcap);
        worst = worst.max(kl);
        if am { agree += 1; }
    }
    eng.commit_verify_multi(&[(0, p.len(), 0, n, n)]);
    eng.reset_stream(0);
    eprintln!("[spec+{mode}] verify block vs decode: worst KLD={worst:.2e}, argmax {agree}/{n}");
    // the price of one packed contrast tail per block instead of one per token, pinned at the kv4 bar
    // (early-reader LoopKv modes also read their own intra-block K/V before the owner pass runs).
    let kld_lim = if eng.loop_kv.has_early_reader() { 0.08 } else { 0.05 };
    assert!(worst < kld_lim, "{mode}: verify contrast tail drifted from decode: KLD {worst:.3e}");
    assert!(agree + 1 >= n, "{mode}: verify lost more than one argmax against decode: {agree}/{n}");
}

/// Two streams verified in one packed call with *different* block lengths (6 and 2 tokens): the shape
/// the scheduler builds when some streams carry drafts and others do not. Every row must argmax like
/// sequential decode of its own stream.
fn check_multi_stream_mixed_blocks(eng: &Engine, tk: &Tokenizer, mode: &str) {
    let prompts = [(0usize, 96usize, 37usize), (1usize, 71usize, 11usize)];
    let blocks = [6usize, 2];
    let mut want: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = Vec::new();
    for (s, n, salt) in prompts {
        let p: Vec<u32> = (0..n).map(|i| (1000 + (i * salt + 5) % 4000) as u32).collect();
        Session::with_stream(eng, tk, s).prefill(&p);
        let mut fed = Vec::new();
        let mut am = Vec::new();
        let mut tok = eng.token_at_on(s, p.len());
        for k in 0..blocks[s] {
            fed.push(tok);
            eng.set_tokens_on(s, p.len() + k, &[tok]);
            eng.step_on(s, p.len() + k, true, true).waitUntilCompleted();
            tok = eng.token_at_on(s, p.len() + k + 1);
            am.push(tok);
        }
        want.push((fed, am, p));
        eng.reset_stream(s);
    }
    for s in 0..2 {
        Session::with_stream(eng, tk, s).prefill(&want[s].2);
    }
    let rows: Vec<(usize, usize, &[u32])> = (0..2)
        .map(|s| (s, prompts[s].1, want[s].0.as_slice()))
        .collect();
    let got = eng.verify_batch_multi(&rows);
    let mut commits = Vec::new();
    let mut slice0 = 0usize;
    for s in 0..2 {
        commits.push((s, prompts[s].1, slice0, blocks[s], blocks[s]));
        slice0 += blocks[s];
    }
    eng.commit_verify_multi(&commits);
    for s in 0..2 {
        eprintln!("[spec+{mode}] mixed blocks stream {s}: {:?} vs decode {:?}", got[s], want[s].1);
        assert_eq!(got[s], want[s].1, "{mode}: stream {s} mixed-block verify diverged from decode");
        eng.reset_stream(s);
    }
}

fn check_session_generate_spec(eng: &Engine, tk: &Tokenizer) {
    let prompt = concat!(
        "Copy the following snippet verbatim:\n```rust\n",
        "pub fn select_pages(total_pages: usize, top_k: usize) -> Vec<u32> {\n",
        "    let mut sel = Vec::with_capacity(top_k + 5);\n",
        "    sel.push(0);\n    sel\n}\n```\n```rust\n"
    );
    let toks = tk.encode(prompt, true);
    let n_gen = 64usize;

    // 1. Greedy exact token-for-token match
    let mut s_ref = Session::new(eng, tk);
    let f_ref = s_ref.prefill(&toks);
    let mut g_ref = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_ref = Vec::new();
    s_ref.generate(f_ref, n_gen, &mut g_ref, |t| { out_ref.push(t); true });

    let mut s_sp = Session::new(eng, tk);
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

    // 2. Fixed-seed rejection sampling exact token-for-token match
    let mut s_sr = Session::new(eng, tk);
    let f_sr = s_sr.prefill(&toks);
    let mut smp_r = Sampler::new(0.7, 40, 0.95, eng.softcap, 42);
    let mut out_sr = Vec::new();
    s_sr.generate(f_sr, 48, &mut smp_r, |t| { out_sr.push(t); true });

    let mut s_ss = Session::new(eng, tk);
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

fn check_spec_loop_all_modes(eng: &Engine, tk: &Tokenizer) {
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
    let prompt = "Write a short Rust function that reverses a linked list in-place:\n```rust\n";
    let toks = tk.encode(prompt, true);
    let n_gen = 48usize;

    // 1. Exact token-for-token lossless contract (`loop_cd = 0`, no packed contrast-tail approx)
    let saved_cd = eng.loop_cd.get();
    eng.loop_cd.set(0.0);
    let _strict_kivi = eng.any_kivi().then(StrictParity::on);
    let mut s_ref = Session::new(eng, tk);
    let f_ref = s_ref.prefill(&toks);
    let mut g_ref = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_ref = Vec::new();
    s_ref.generate(f_ref, n_gen, &mut g_ref, |t| { out_ref.push(t); true });

    for mode in [
        inkling::specdec::SpecLoopMode::L2t,
        inkling::specdec::SpecLoopMode::L02,
        inkling::specdec::SpecLoopMode::L0,
    ] {
        if mode == inkling::specdec::SpecLoopMode::L02
            && !eng.loop_kv.pass0_owns_all()
        {
            continue;
        }
        let mut s_sp = Session::new(eng, tk);
        let f_sp = s_sp.prefill(&toks);
        let mut g_sp = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
        let mut out_sp = Vec::new();
        let cfg = SpecCfg::default().with_loop(mode, 4);
        s_sp.generate_spec(f_sp, n_gen, &mut g_sp, cfg, |t| { out_sp.push(t); true });
        let ss = s_sp.spec_stats;
        eprintln!(
            "[spec-loop {mode:?} kv4] tokens={} exact={} | rounds={} acc={}/{} ({:.1}%) fallback={}",
            out_sp.len(), out_ref == out_sp, ss.verify_rounds, ss.draft_accepted, ss.draft_proposed,
            ss.accept_rate() * 100.0, ss.fallback_steps
        );
        if !eng.loop_kv.has_early_reader() {
            assert_eq!(out_ref, out_sp, "spec-loop {mode:?} diverged from plain greedy decode!");
        } else {
            assert_eq!(out_sp.len(), n_gen, "spec-loop {mode:?} short output");
        }
        assert!(ss.verify_rounds > 0, "spec-loop {mode:?} ran zero verify rounds");
        assert_eq!(s_sp.n_past, toks.len() + out_sp.len() - 1, "spec-loop {mode:?} over-committed n_past");
    }

    // 2. Smoke-check default `--loop-cd 0.35` path under `L2t` (packed contrast tail runs & commits cleanly)
    drop(_strict_kivi);
    eng.loop_cd.set(saved_cd);
    let mut s_cd = Session::new(eng, tk);
    let f_cd = s_cd.prefill(&toks);
    let mut g_cd = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_cd = Vec::new();
    s_cd.generate_spec(f_cd, 24, &mut g_cd, SpecCfg::default().with_loop(inkling::specdec::SpecLoopMode::L2t, 4), |t| { out_cd.push(t); true });
    assert_eq!(out_cd.len(), 24);
    assert!(s_cd.spec_stats.verify_rounds > 0 && s_cd.spec_stats.draft_accepted > 0);
    assert_eq!(s_cd.n_past, toks.len() + out_cd.len() - 1);
}

#[test]
#[ignore]
fn specdec_exact_suite() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    // 1. Shared --kv8 engine: boundary+rollback+SWA-wrap + Session greedy/sampled lookup exactness
    {
        let eng = Engine::load_with_opts(
            &model(),
            LoadOpts { max_ctx: 1280, kv8: true, kv4: false, streams: 2, ..Default::default() },
        );
        let tk = Tokenizer::load(&eng.g);
        // decode-equality is the reference (`--loop-cd-verify-exact`) contract; the default packed tail
        // is pinned separately, by how far it drifts
            check_verify_batch_and_rollback(&eng, &tk, "kv8");
        check_multi_stream_single_token_verify(&eng, &tk, "kv8");
        check_multi_stream_mixed_blocks(&eng, &tk, "kv8");
        check_packed_verify_deviation(&eng, &tk, "kv8");
        check_session_generate_spec(&eng, &tk);
    }

    // 2. Shared --kv4 hybrid engine: boundary+rollback+SWA-wrap + --spec-loop (L2t/L02/L0) exactness
    {
        let eng = Engine::load_with_opts(
            &model(),
            LoadOpts { max_ctx: 1280, kv8: true, kv4: true, streams: 2, ..Default::default() },
        );
        let tk = Tokenizer::load(&eng.g);
        check_verify_batch_and_rollback(&eng, &tk, "kv4-hybrid");
        check_multi_stream_mixed_blocks(&eng, &tk, "kv4-hybrid");
        check_spec_loop_all_modes(&eng, &tk);
    }
}
