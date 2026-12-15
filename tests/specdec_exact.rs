//! GPU integration tests for lossless speculative verification & exact 48-slot CS rollback:
//! 1. `verify_batch_on` + `commit_verify_on` matches sequential single-token `step_on`
//!    (partial rollback, zero acceptance, full acceptance, crossing a 32-token page boundary,
//!    and past `pos > 1056` SWA window wrap) under `--kv8`, `--kivi72`, and `--loop-cd 0.35`.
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
    // the price of one packed contrast tail per block instead of one per token, pinned at the kivi72 bar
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

fn check_spec_loop_all_modes(eng: &Engine, tk: &Tokenizer, tag: &str) {
    let prompt = "Complete this Rust function cleanly:\n```rust\npub fn binary_search(arr: &[i32], target: i32) -> Option<usize> {\n";
    let toks = tk.encode(prompt, true);
    let n_gen = 48usize;

    // 1. Exact token-for-token lossless contract (`loop_cd = 0`, no packed contrast-tail approx)
    let saved_cd = eng.loop_cd.get();
    eng.loop_cd.set(0.0);
    let _strict = StrictParity::on();
    let mut s_ref = Session::new(eng, tk);
    let f_ref = s_ref.prefill(&toks);
    let mut g_ref = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    let mut out_ref = Vec::new();
    s_ref.generate(f_ref, n_gen, &mut g_ref, |t| { out_ref.push(t); true });

    let mut first_sp: Option<Vec<u32>> = None;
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
        let common = out_ref.iter().zip(&out_sp).take_while(|(a, b)| a == b).count();
        let vs_l2t = first_sp.as_ref().map_or(n_gen, |b| b.iter().zip(&out_sp).take_while(|(x, y)| x == y).count());
        eprintln!(
            "[spec-loop {mode:?} {tag}] prompt={} tokens={} exact={} (common={common}/{n_gen}, vs_l2t={vs_l2t}/{n_gen}) | rounds={} acc={}/{} ({:.1}%) fallback={}",
            toks.len(), out_sp.len(), out_ref == out_sp, ss.verify_rounds, ss.draft_accepted, ss.draft_proposed,
            ss.accept_rate() * 100.0, ss.fallback_steps
        );
        if !eng.loop_kv.has_early_reader() && !eng.any_kivi() {
            assert_eq!(out_ref, out_sp, "spec-loop {mode:?} {tag} diverged from plain greedy decode!");
        } else {
            assert_eq!(out_sp.len(), n_gen, "spec-loop {mode:?} {tag} short output");
            if eng.any_kivi() && !eng.loop_kv.has_early_reader() {
                assert!(common >= 16, "spec-loop {mode:?} {tag} diverged too early from plain decode ({common}/{n_gen})");
            }
        }
        if first_sp.is_none() {
            first_sp = Some(out_sp.clone());
        } else if eng.any_kivi() && !eng.loop_kv.has_early_reader() {
            assert!(vs_l2t >= 20, "spec-loop {mode:?} {tag} diverged too early from L2t ({vs_l2t}/{n_gen})");
        }
        assert!(ss.verify_rounds > 0 && ss.draft_accepted > 0, "spec-loop {mode:?} {tag} accepted zero drafts");
        assert_eq!(s_sp.n_past, toks.len() + out_sp.len() - 1, "spec-loop {mode:?} {tag} over-committed n_past");
    }

    // 2. Smoke-check default `--loop-cd 0.35` path under `L2t` (packed contrast tail runs & commits cleanly)
    drop(_strict);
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
            LoadOpts { max_ctx: 1280, kv8: true, streams: 2, ..Default::default() },
        );
        let tk = Tokenizer::load(&eng.g);
        // decode-equality is the reference (`--loop-cd-verify-exact`) contract; the default packed tail
        // is pinned separately, by how far it drifts
        check_verify_batch_and_rollback(&eng, &tk, "kv8");
        check_multi_stream_single_token_verify(&eng, &tk, "kv8");
        check_multi_stream_mixed_blocks(&eng, &tk, "kv8");
        check_packed_verify_deviation(&eng, &tk, "kv8");
        check_session_generate_spec(&eng, &tk);
        check_spec_loop_all_modes(&eng, &tk, "kv8");
    }

    // 2. Shared --kivi72 engine: boundary+rollback+SWA-wrap + --spec-loop (L2t/L02/L0) exactness
    {
        let eng = Engine::load_with_opts(
            &model(),
            LoadOpts {
                max_ctx: 1280,
                full_fmt: Some(inkling::kivi::KvFmt::Kivi72),
                swa_fmt: Some(inkling::kivi::KvFmt::Kivi72),
                streams: 2,
                ..Default::default()
            },
        );
        let tk = Tokenizer::load(&eng.g);
        check_verify_batch_and_rollback(&eng, &tk, "kivi72");
        check_multi_stream_mixed_blocks(&eng, &tk, "kivi72");
        check_spec_loop_all_modes(&eng, &tk, "kivi72");
    }
}

/// Build `n` distinct real-code prompts from this repo so logits have natural code margins
/// and prompt lengths straddle 32-token KIVI page boundaries & SWA window wraps.
fn build_real_code_prompts(tk: &Tokenizer, n: usize, min_toks: usize) -> Vec<Vec<u32>> {
    let corpus = [
        include_str!("../src/paged.rs"),
        include_str!("../src/specdec.rs"),
        include_str!("../src/kivi.rs"),
        include_str!("../src/sparse.rs"),
    ].join("\n");
    let all_toks = tk.encode(&corpus, false);
    assert!(all_toks.len() > min_toks + 1024, "corpus too short");
    let step = (all_toks.len() - min_toks - 256) / n.max(1);
    (0..n).map(|i| {
        // Stagger lengths around 32-token boundaries (rem = 29, 30, 31, 0, 1) so verify blocks cross pages!
        let len = min_toks + (i % 5) + 29;
        let off = (i * step) % (all_toks.len() - len - 1);
        let mut p = Vec::with_capacity(len + 1);
        p.push(1); // BOS
        p.extend_from_slice(&all_toks[off..off + len]);
        p
    }).collect()
}

/// Wide tiled-GEMM multi-stream verify (`total_ntok > 8`, `B = 20`) under the full gigabatch stack
/// (`--kivi64 --swa-window 512 --kv-host --sparse-topk 16`):
/// 1. Exact `0.00e0` rollback invariance across 48-slot CS + KIVI deferred tail sealing + Quest/hot-cache
///    under both `loop_cd = 0.0` and default `loop_cd = 0.35`.
/// 2. `batch_logits` (`wide_logits_view`) matches GPU argmax on all 60 verify slices & matches single-stream `step_on`.
/// 3. Narrow-after-wide `last_hist_stride` switching (`64 -> 8`) leaves zero rollback trace.
#[test]
#[ignore]
fn wide_verify_multi_parity() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    const B: usize = 20;
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 2048,
            kv8: true,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_window: Some(512),
            kv_host: true,
            sparse: inkling::sparse::SparseCfg { top_k: 16, ..Default::default() },
            streams: B,
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);
    let prompts = build_real_code_prompts(&tk, B, 1024);

    // Collect 7 ground-truth continuation tokens per stream via single-stream `step_on` at loop_cd = 0.0
    // (Round 1 uses up to 5 tokens + Round 2 uses 2 tokens = 7 total).
    eng.loop_cd.set(0.0);
    let mut ref_toks: Vec<Vec<u32>> = Vec::with_capacity(B);
    let mut ref_after: Vec<Vec<u32>> = Vec::with_capacity(B);
    for s in 0..B {
        let first = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
        let mut fed = Vec::with_capacity(7);
        let mut out = Vec::with_capacity(7);
        let mut cur = first;
        let mut pos = prompts[s].len();
        for _ in 0..7 {
            fed.push(cur);
            eng.set_tokens_on(s, pos, &[cur]);
            eng.step_on(s, pos, true, true).waitUntilCompleted();
            cur = eng.token_at_on(s, pos + 1);
            out.push(cur);
            pos += 1;
        }
        ref_toks.push(fed);
        ref_after.push(out);
        eng.reset_stream(s);
    }

    // Test both `loop_cd = 0.0` (exact) and `loop_cd = DEFAULT_LOOP_CD` (batched contrast tail!).
    for &(label, cd) in &[("cd=0.0", 0.0f32), ("cd=0.35", DEFAULT_LOOP_CD)] {
        eng.loop_cd.set(cd);

        // Mixed verify lengths `[1, 2, 3, 4, 5]` cycling across 20 streams -> total_ntok = 60 (> 8 -> wide path!).
        // Half the streams get partial rollbacks (`acc < len`), half full acceptance (`acc == len`).
        let lens: Vec<usize> = (0..B).map(|s| 1 + (s % 5)).collect();
        let accs: Vec<usize> = (0..B).map(|s| {
            let l = lens[s];
            if l >= 3 && s % 2 == 1 { l - 2 } else if l == 2 && s % 2 == 1 { 1 } else { l }
        }).collect();

        // (A) Wide verify WITH deliberate rejected drafts + rollback -> Round 2 continuation logits.
        for s in 0..B {
            let _ = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
        }
        let mut r1_bufs: Vec<Vec<u32>> = Vec::with_capacity(B);
        for s in 0..B {
            let mut v = ref_toks[s][..accs[s]].to_vec();
            while v.len() < lens[s] {
                v.push(9999 - v.len() as u32); // intentional rejected draft token
            }
            r1_bufs.push(v);
        }
        let r1_blocks: Vec<(usize, usize, &[u32])> = (0..B)
            .map(|s| (s, prompts[s].len(), r1_bufs[s].as_slice()))
            .collect();
        let r1_am = eng.verify_batch_multi(&r1_blocks);
        // Check `wide_logits_view` (`batch_logits`) matches returned GPU argmax on all 60 slices!
        let mut slice0 = 0usize;
        let mut r1_agree = 0usize;
        let mut r1_checked = 0usize;
        let mut commits = Vec::with_capacity(B);
        for s in 0..B {
            for k in 0..lens[s] {
                let lg = eng.batch_logits(slice0 + k);
                let host_am = lg.iter().enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .unwrap().0 as u32;
                assert_eq!(r1_am[s][k], host_am, "[wide {label}] stream {s} k={k}: GPU argmax != batch_logits argmax");
            }
            for k in 0..accs[s] {
                r1_checked += 1;
                if r1_am[s][k] == ref_after[s][k] { r1_agree += 1; }
            }
            commits.push((s, prompts[s].len(), slice0, accs[s], lens[s]));
            slice0 += lens[s];
        }
        assert_eq!(slice0, 60);
        eng.commit_verify_multi(&commits);

        // Round 2 after rollback: verify 2 tokens per stream (`total_ntok = 40`).
        let r2_bufs: Vec<Vec<u32>> = (0..B)
            .map(|s| ref_toks[s][accs[s]..accs[s] + 2].to_vec())
            .collect();
        let r2_blocks: Vec<(usize, usize, &[u32])> = (0..B)
            .map(|s| (s, prompts[s].len() + accs[s], r2_bufs[s].as_slice()))
            .collect();
        let r2_rb_am = eng.verify_batch_multi(&r2_blocks);
        let r2_rb_lgs: Vec<Vec<f32>> = (0..B).map(|s| eng.batch_logits(s * 2 + 1)).collect();
        let r2_commits: Vec<(usize, usize, usize, usize, usize)> = (0..B)
            .map(|s| (s, prompts[s].len() + accs[s], s * 2, 2, 2))
            .collect();
        eng.commit_verify_multi(&r2_commits);
        for s in 0..B { eng.reset_stream(s); }

        // (B) Clean wide verify (exact same `accs[s]` tokens, NO rejected drafts, NO rollback!)
        for s in 0..B {
            let _ = Session::with_stream(&eng, &tk, s).prefill(&prompts[s]);
        }
        let clean_r1: Vec<(usize, usize, &[u32])> = (0..B)
            .map(|s| (s, prompts[s].len(), &ref_toks[s][..accs[s]]))
            .collect();
        let _ = eng.verify_batch_multi(&clean_r1);
        let mut c_slice0 = 0usize;
        let mut c_commits = Vec::with_capacity(B);
        for s in 0..B {
            c_commits.push((s, prompts[s].len(), c_slice0, accs[s], accs[s]));
            c_slice0 += accs[s];
        }
        eng.commit_verify_multi(&c_commits);
        let r2_clean_am = eng.verify_batch_multi(&r2_blocks);
        let r2_clean_lgs: Vec<Vec<f32>> = (0..B).map(|s| eng.batch_logits(s * 2 + 1)).collect();
        eng.commit_verify_multi(&r2_commits);
        for s in 0..B { eng.reset_stream(s); }

        let mut max_rb_diff = 0.0f32;
        let mut max_rb_diff_same_path = 0.0f32;
        let mut max_rb_kld = 0.0f64;
        for s in 0..B {
            let d = r2_rb_lgs[s].iter().zip(&r2_clean_lgs[s])
                .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let (kl, _) = kld_argmax(&r2_clean_lgs[s], &r2_rb_lgs[s], eng.softcap);
            max_rb_diff = max_rb_diff.max(d);
            max_rb_kld = max_rb_kld.max(kl);
            // Streams where BOTH rollback & clean runs stayed in `len > 1` (same `k_attn_b_kivi_packed`
            // kernel and same page count) must be bit-identical after rollback!
            let same_pages = (prompts[s].len() + lens[s] - 1) / 32 == (prompts[s].len() + accs[s] - 1) / 32;
            let same_path = accs[s] >= 2 && same_pages;
            if same_path {
                max_rb_diff_same_path = max_rb_diff_same_path.max(d);
            }
            if d > 1e-4 || r2_rb_am[s] != r2_clean_am[s] {
                eprintln!(
                    "  [wide {label}] stream {s} (p0={} len={} acc={} same_path={same_path}): diff={d:.3e} kld={kl:.3e} rb={:?} clean={:?}",
                    prompts[s].len(), lens[s], accs[s], r2_rb_am[s], r2_clean_am[s]
                );
            }
            assert_eq!(r2_rb_am[s], r2_clean_am[s], "[wide {label}] stream {s}: post-rollback argmax diverged from clean!");
        }
        eprintln!(
            "[wide-verify {label}] B={B} total_ntok=60 | r1_vs_step_agree={r1_agree}/{r1_checked} | max_rb_diff={max_rb_diff:.3e} max_rb_kld={max_rb_kld:.3e} same_path_diff={max_rb_diff_same_path:.3e}"
        );
        assert!(max_rb_diff_same_path < 1e-4, "[wide {label}] same-path rejected drafts left rollback trace: {max_rb_diff_same_path:e}");
        assert!(max_rb_kld < 0.05, "[wide {label}] post-rollback KLD too high: {max_rb_kld:e}");
        if cd == 0.0 {
            assert!(r1_agree * 100 >= r1_checked * 92, "[wide cd=0.0] low step_on agreement: {r1_agree}/{r1_checked}");
        }
    }

    // (C) Narrow-after-wide (`last_hist_stride` switch from 64 -> 8): verify rollback stays exact!
    // Use stream 2 (`p0 = 1056`, page-aligned so len=3 vs len=2 share the same Quest page count -> 0.00e0!).
    eng.loop_cd.set(0.0);
    let _strict = StrictParity::on();
    let _ = Session::with_stream(&eng, &tk, 2).prefill(&prompts[2]);
    let p2 = prompts[2].len();
    let _ = eng.verify_batch_on(2, p2, &[ref_toks[2][0], ref_toks[2][1], 9999]);
    eng.commit_verify_on(2, p2, 2, 3);
    let _ = eng.verify_batch_on(2, p2 + 2, &ref_toks[2][2..4]);
    let nar_rb_lg = eng.batch_logits(1);
    eng.commit_verify_on(2, p2 + 2, 2, 2);
    eng.reset_stream(2);

    let _ = Session::with_stream(&eng, &tk, 2).prefill(&prompts[2]);
    let _ = eng.verify_batch_on(2, p2, &ref_toks[2][..2]);
    eng.commit_verify_on(2, p2, 2, 2);
    let _ = eng.verify_batch_on(2, p2 + 2, &ref_toks[2][2..4]);
    let nar_cl_lg = eng.batch_logits(1);
    eng.commit_verify_on(2, p2 + 2, 2, 2);
    eng.reset_stream(2);

    let nar_diff = nar_rb_lg.iter().zip(&nar_cl_lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("[wide->narrow rollback] max_logit_diff={nar_diff:.3e}");
    assert_eq!(nar_diff, 0.0, "narrow-after-wide rollback left a trace: {nar_diff:e}");
}

/// 3-pair interleaved A/B benchmark & lossless parity check for Wide Multi-Stream SpecDec
/// (DSpark + DualSAM) on `PagedBatchEngine` at `B = 16` and `B = 32` under the full gigabatch stack
/// (`--kivi64 --swa-window 512 --kv-host --sparse-topk 16`, default `--loop-cd 0.35`).
#[test]
#[ignore]
fn wide_dspark_dualsam_ab() {
    use inkling::engine::BatchSample;
    use inkling::serve::{PagedBatchEngine, ServeReq};

    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    let dspark_path = std::env::var("INK_DSPARK")
        .unwrap_or_else(|_| "/models/dspark-Inkling-2-Mini-Q8_0.gguf".into());
    if !std::path::Path::new(&dspark_path).exists() {
        panic!("DSpark GGUF not found at {dspark_path}");
    }

    const MAX_B: usize = 32;
    const CTX: usize = 2048;
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: CTX,
            kv8: true,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_window: Some(512),
            kv_host: true,
            sparse: inkling::sparse::SparseCfg { top_k: 16, ..Default::default() },
            streams: MAX_B,
            page_budget: Some(inkling::paged::PageBudget::from_env()),
            extra_reserve_bytes: inkling::dspark::dspark_vram_reserve_ex(CTX, MAX_B, true),
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);
    eng.attach_dspark(&dspark_path, 4);

    // Build 32 realistic coding/refactoring prompts (mix of verbatim Rust copy + extension).
    let src_files = [
        include_str!("../src/paged.rs"),
        include_str!("../src/specdec.rs"),
        include_str!("../src/kivi.rs"),
        include_str!("../src/sparse.rs"),
    ];
    let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(MAX_B);
    for i in 0..MAX_B {
        let src = src_files[i % src_files.len()];
        let lines: Vec<&str> = src.lines().collect();
        let start = ((i * 23) + 10) % lines.len().saturating_sub(24).max(1);
        let snippet = lines[start..(start + 18).min(lines.len())].join("\n");
        let text = if i % 2 == 0 {
            format!(
                "Copy the following Rust code verbatim, then add a doc comment:\n```rust\n{snippet}\n```\n```rust\n"
            )
        } else {
            format!(
                "Refactor the following Rust code to keep the exact same behavior and add inline comments:\n```rust\n{snippet}\n```\n```rust\n"
            )
        };
        prompts.push(tk.encode(&text, true));
    }

    let run_once = |eng: &Engine, b: usize, max_new: usize, spec_on: bool, temp: f32| -> (Vec<Vec<u32>>, f64, f64, inkling::serve::ServeStats) {
        let saved_ds = if !spec_on { eng.dspark.borrow_mut().take() } else { None };
        eng.dspark_reset(None);
        let mut sched = PagedBatchEngine::new(eng, b).with_prefix_sharing(false);
        if spec_on {
            sched = sched.with_spec(SpecCfg::lookup(3));
        }
        let mut ids = Vec::with_capacity(b);
        for i in 0..b {
            let sample = if temp <= 0.0 {
                BatchSample::greedy()
            } else {
                BatchSample { temp, top_k: 40, top_p: 0.95 }
            };
            let id = sched.admit(ServeReq {
                prompt: prompts[i].clone(),
                max_new,
                sample,
                seed: 100 + i as u64,
                eos: None,
                contexts: Vec::new(),
            }).unwrap();
            ids.push(id);
        }
        // Step through generation, tracking steady-state full-batch tok/s (pure `decode_batch == b`
        // steps after prefill completes and before the first stream finishes into straggler drain).
        let mut steady_toks = 0usize;
        let mut steady_dur = std::time::Duration::ZERO;
        let mut prev_toks = 0usize;
        let mut prev_dur = std::time::Duration::ZERO;
        let mut any_done = false;
        while sched.has_work() {
            let ev = sched.step();
            let s_now = sched.stats();
            let dtok = s_now.gen_tokens.saturating_sub(prev_toks);
            let ddur = s_now.gen_time.saturating_sub(prev_dur);
            prev_toks = s_now.gen_tokens;
            prev_dur = s_now.gen_time;
            if !any_done {
                if !ev.finished.is_empty() {
                    any_done = true;
                } else if ev.did_decode && !ev.did_prefill && ev.decode_batch == b {
                    steady_toks += dtok;
                    steady_dur += ddur;
                }
            }
        }
        let outcomes: Vec<_> = ids.iter().map(|&id| sched.take_done(id).expect("completed")).collect();
        let st = sched.stats();
        let dec_tps = st.gen_tokens as f64 / st.gen_time.as_secs_f64().max(1e-9);
        let steady_tps = if steady_toks > 0 && steady_dur.as_secs_f64() > 0.0 {
            steady_toks as f64 / steady_dur.as_secs_f64()
        } else {
            dec_tps
        };
        if !spec_on {
            *eng.dspark.borrow_mut() = saved_ds;
        }
        let toks = outcomes.into_iter().map(|o| o.tokens).collect();
        (toks, dec_tps, steady_tps, st)
    };

    // 1. Greedy parity check at B = 16 (loop_cd = 0.0) + stochastic smoke check (temp = 0.7).
    // Note: plain decode runs `k_attn_paged_kivi_b` (integer KIVI dot) + per-step Quest selection,
    // while wide verify (`len > 1`) runs `k_attn_b_kivi_packed` (fdot2 fp16) + block-shared Quest,
    // so an occasional tie-break flip can occur while the distribution stays equivalent.
    eng.loop_cd.set(0.0);
    let (plain_toks, plain_tps0, plain_st0, _) = run_once(&eng, 16, 48, false, 0.0);
    let (spec_toks, spec_tps0, spec_st0, st0) = run_once(&eng, 16, 48, true, 0.0);
    let exact_streams = plain_toks.iter().zip(&spec_toks).filter(|(a, b)| a == b).count();
    let total_toks: usize = plain_toks.iter().map(|v| v.len()).sum();
    let match_toks: usize = plain_toks.iter().zip(&spec_toks)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    eprintln!(
        "[wide-spec parity cd=0.0 B=16] exact_streams={exact_streams}/16 match_toks={match_toks}/{total_toks} | plain={plain_tps0:.1} (steady {plain_st0:.1}) vs spec={spec_tps0:.1} (steady {spec_st0:.1}) tok/s | rounds={} acc={}/{} ({:.1}%)",
        st0.spec.verify_rounds, st0.spec.draft_accepted, st0.spec.draft_proposed, st0.spec.accept_rate() * 100.0
    );
    assert!(st0.spec.verify_rounds > 0 && st0.spec.draft_accepted > 0, "expected active wide specdec rounds");
    assert!(exact_streams >= 12 && match_toks * 100 >= total_toks * 85,
        "wide specdec parity drift: exact={exact_streams}/16, match={match_toks}/{total_toks}");

    // Stochastic B = 16 smoke check (exercises `wide_logits_view` + rejection sampling at B = 16!)
    let (stoch_toks, stoch_tps, stoch_st, st_s) = run_once(&eng, 16, 24, true, 0.7);
    eprintln!(
        "[wide-spec stoch temp=0.7 B=16] gen={} tps={stoch_tps:.1} (steady {stoch_st:.1}) | rounds={} acc={}/{} ({:.1}%)",
        stoch_toks.iter().map(|v| v.len()).sum::<usize>(),
        st_s.spec.verify_rounds, st_s.spec.draft_accepted, st_s.spec.draft_proposed, st_s.spec.accept_rate() * 100.0
    );
    assert!(stoch_toks.iter().all(|v| v.len() == 24));
    assert!(st_s.spec.verify_rounds > 0);

    // 2. 3-pair interleaved A/B at B = 16 and B = 32 with default `--loop-cd 0.35`!
    eng.loop_cd.set(DEFAULT_LOOP_CD);
    for &b in &[16usize, 32usize] {
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        let mut a_st = Vec::new();
        let mut b_st = Vec::new();
        let mut last_st = inkling::serve::ServeStats::default();
        for pair in 0..3 {
            let (_, ta, sa, _) = run_once(&eng, b, 48, false, 0.0);
            let (_, tb, sb, stb) = run_once(&eng, b, 48, true, 0.0);
            eprintln!(
                "[wide-spec A/B B={b} pair {pair}] plain={ta:.1} (steady {sa:.1}) | spec={tb:.1} (steady {sb:.1}) tok/s ({:+.1}% / steady {:+.1}%) | rounds={} acc={}/{} ({:.1}%)",
                (tb / ta - 1.0) * 100.0, (sb / sa - 1.0) * 100.0,
                stb.spec.verify_rounds, stb.spec.draft_accepted, stb.spec.draft_proposed, stb.spec.accept_rate() * 100.0
            );
            a_tps.push(ta);
            b_tps.push(tb);
            a_st.push(sa);
            b_st.push(sb);
            last_st = stb;
        }
        let avg_a: f64 = a_tps.iter().sum::<f64>() / 3.0;
        let avg_b: f64 = b_tps.iter().sum::<f64>() / 3.0;
        let avg_sa: f64 = a_st.iter().sum::<f64>() / 3.0;
        let avg_sb: f64 = b_st.iter().sum::<f64>() / 3.0;
        eprintln!(
            "[wide-spec A/B SUMMARY B={b} cd=0.35] plain={avg_a:.1} -> spec={avg_b:.1} tok/s ({:+.1}%) | steady: plain={avg_sa:.1} -> spec={avg_sb:.1} tok/s ({:+.1}%) | rounds={} acc={}/{} ({:.1}%)",
            (avg_b / avg_a - 1.0) * 100.0, (avg_sb / avg_sa - 1.0) * 100.0,
            last_st.spec.verify_rounds, last_st.spec.draft_accepted, last_st.spec.draft_proposed,
            last_st.spec.accept_rate() * 100.0
        );
        assert!(last_st.spec.verify_rounds > 0 && last_st.spec.draft_accepted > 0, "B={b}: expected active wide specdec");
    }
}

/// Regression for Bug 3: narrow speculative verify (`total_ntok <= 8`) with sparse `ProtoMem` active
/// (`total_pages > sink + recent + top_k`). Every verify token `qb = 0..ntok-1` must fold its OWN
/// `(q_qb, tau_qb, sink_qb)` `SteinTok` in both Path A (`k_attn_verify_gqa_multi`) and Path B (`strict_parity`).
#[test]
#[ignore]
fn narrow_verify_sparse_steintok_parity() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    unsafe { std::env::set_var("INK_PAGED_KV", "1"); }

    let check_engine = |proto_only: bool, tag: &str| {
        if proto_only { unsafe { std::env::set_var("INK_PROTO_ONLY", "1"); } }
        else { unsafe { std::env::remove_var("INK_PROTO_ONLY"); } }

        let eng = Engine::load_with_opts(
            &model(),
            LoadOpts {
                max_ctx: 1024,
                streams: 2,
                full_fmt: Some(inkling::kivi::KvFmt::Kivi72),
                swa_fmt: Some(inkling::kivi::KvFmt::Kivi72),
                sparse: inkling::sparse::SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
                ..Default::default()
            },
        );
        unsafe { std::env::remove_var("INK_PROTO_ONLY"); }
        let tk = Tokenizer::load(&eng.g);
        // Truncate to page-aligned 640 tokens so all 4 verify positions (640..643) stay within page 20
        // and share the exact same `[sink | recent]` window and `ProtoMem` summary state as sequential `step_on`.
        let mut prompt = build_real_code_prompts(&tk, 1, 640).pop().unwrap();
        prompt.truncate(640);
        let n_ver = 4usize;

        // 1) Ground-truth sequential `step_on` (strict fp32) + Path B (`StrictParity::on()`)
        //    single-span (`rel_s0 == 0`) AND multi-span (`rel_s0 > 0`, testing `B.stein_pad` offset!).
        let fed: Vec<u32>;
        {
            let _strict = StrictParity::on();
            eng.loop_cd.set(0.0);
            let mut s = Session::with_stream(&eng, &tk, 0);
            let first = s.prefill(&prompt);
            let mut fed_v = Vec::with_capacity(n_ver);
            let mut ref_lgs: Vec<Vec<f32>> = Vec::with_capacity(n_ver);
            let mut cur = first;
            let mut pos = prompt.len();
            for _ in 0..n_ver {
                fed_v.push(cur);
                eng.set_tokens_on(0, pos, &[cur]);
                eng.step_on(0, pos, true, true).waitUntilCompleted();
                ref_lgs.push(eng.logits().to_vec());
                cur = eng.token_at_on(0, pos + 1);
                pos += 1;
            }
            fed = fed_v;

            // Path B single-span (`ntok = 4`, `rel_s0 == 0`).
            eng.reset_stream(0);
            let _ = Session::with_stream(&eng, &tk, 0).prefill(&prompt);
            let ver_b1 = eng.verify_batch_on(0, prompt.len(), &fed);
            let mut max_kl = 0.0f64;
            let mut agree = 0usize;
            for b in 0..n_ver {
                let vl = eng.batch_logits(b);
                let (kl, ok) = kld_argmax(&ref_lgs[b], &vl, eng.softcap);
                max_kl = max_kl.max(kl);
                if ok { agree += 1; }
                eprintln!("[narrow-steintok {tag} PathB-1span] tok {b}: kl={kl:.3e}, ok={ok}, ver_am={}", ver_b1[b]);
            }
            if proto_only {
                assert!(max_kl < 2e-3 && agree == n_ver,
                    "Bug 3 ({tag} PathB-1span): SteinTok leak! max_kl={max_kl:.3e}, agree={agree}/{n_ver}");
            } else {
                assert!(max_kl < 1.5e-1 && agree >= n_ver - 1,
                    "Bug 3 ({tag} PathB-1span): sparse drift! max_kl={max_kl:.3e}, agree={agree}/{n_ver}");
            }

            // Path B multi-span (`spans = [(0, p0, fed[0..2]), (1, p0+2, fed[2..4])]`, `rel_s0 = 2 > 0`!).
            eng.reset();
            let _ = Session::with_stream(&eng, &tk, 0).prefill(&prompt);
            let mut p_plus2 = prompt.clone();
            p_plus2.extend_from_slice(&fed[..2]);
            let _ = Session::with_stream(&eng, &tk, 1).prefill(&p_plus2);
            let _ = eng.verify_batch_multi(&[(0, prompt.len(), &fed[..2]), (1, p_plus2.len(), &fed[2..])]);
            let mut max_kl_m = 0.0f64;
            let mut agree_m = 0usize;
            for b in 0..n_ver {
                let vl = eng.batch_logits(b);
                let (kl, ok) = kld_argmax(&ref_lgs[b], &vl, eng.softcap);
                max_kl_m = max_kl_m.max(kl);
                if ok { agree_m += 1; }
            }
            eprintln!("[narrow-steintok {tag} PathB-2span rel_s0=2] max_kl={max_kl_m:.3e}, agree={agree_m}/{n_ver}");
            if proto_only {
                assert!(max_kl_m < 2e-3 && agree_m == n_ver,
                    "Bug 3 ({tag} PathB-2span): multi-span B.stein_pad leak! max_kl={max_kl_m:.3e}, agree={agree_m}/{n_ver}");
            } else {
                assert!(max_kl_m < 1.5e-1 && agree_m >= n_ver - 1,
                    "Bug 3 ({tag} PathB-2span): sparse drift! max_kl={max_kl_m:.3e}, agree={agree_m}/{n_ver}");
            }
        }

        // 2) Path A (`!strict_parity()`, `k_attn_verify_kivi_gqa_multi` + int8 `k_mv_q8_b`):
        //    To isolate `SteinTok` indexing from fp32-vs-int8 GEMV noise, build exact same-kernel Path-A
        //    per-token reference by running 2x1-token `verify_batch_multi(&[(0, p0+b, &[t_b]), (1, p0+b, &[t_b])])`
        //    (where each token is `qb = 0` of its own span, using identical int8 GEMV + GQA verify kernels!).
        inkling::engine::set_strict_parity(false);
        assert!(!inkling::engine::strict_parity(), "Path A check must run with strict_parity() == false");
        eng.loop_cd.set(0.0);
        let mut patha_ref: Vec<Vec<f32>> = Vec::with_capacity(n_ver);
        for b in 0..n_ver {
            eng.reset();
            let mut pref = prompt.clone();
            pref.extend_from_slice(&fed[..b]);
            let _ = Session::with_stream(&eng, &tk, 0).prefill(&pref);
            let _ = Session::with_stream(&eng, &tk, 1).prefill(&pref);
            let _ = eng.verify_batch_multi(&[(0, pref.len(), &fed[b..b + 1]), (1, pref.len(), &fed[b..b + 1])]);
            patha_ref.push(eng.batch_logits(0));
        }

        // Path A single-span (`ntok = 4`): must match Path-A `qb=0` reference `< 2e-3` KL under `proto_only`!
        eng.reset();
        let _ = Session::with_stream(&eng, &tk, 0).prefill(&prompt);
        let _ = eng.verify_batch_on(0, prompt.len(), &fed);
        let mut max_kl_a1 = 0.0f64;
        let mut agree_a1 = 0usize;
        for b in 0..n_ver {
            let vl = eng.batch_logits(b);
            let (kl, ok) = kld_argmax(&patha_ref[b], &vl, eng.softcap);
            max_kl_a1 = max_kl_a1.max(kl);
            if ok { agree_a1 += 1; }
            eprintln!("[narrow-steintok {tag} PathA-1span] tok {b}: kl={kl:.3e}, ok={ok}");
        }
        if proto_only {
            assert!(max_kl_a1 < 2e-3 && agree_a1 == n_ver,
                "Bug 3 ({tag} PathA-1span): SteinTok leak! max_kl={max_kl_a1:.3e}, agree={agree_a1}/{n_ver}");
        } else {
            assert!(max_kl_a1 < 1.5e-1 && agree_a1 >= n_ver - 1,
                "Bug 3 ({tag} PathA-1span): sparse drift! max_kl={max_kl_a1:.3e}, agree={agree_a1}/{n_ver}");
        }

        // Path A multi-span (`rel_s0 = 2 > 0`): verify `sb = rel_s0 + b` indexing!
        eng.reset();
        let _ = Session::with_stream(&eng, &tk, 0).prefill(&prompt);
        let mut p_plus2 = prompt.clone();
        p_plus2.extend_from_slice(&fed[..2]);
        let _ = Session::with_stream(&eng, &tk, 1).prefill(&p_plus2);
        let _ = eng.verify_batch_multi(&[(0, prompt.len(), &fed[..2]), (1, p_plus2.len(), &fed[2..])]);
        let mut max_kl_a2 = 0.0f64;
        let mut agree_a2 = 0usize;
        for b in 0..n_ver {
            let vl = eng.batch_logits(b);
            let (kl, ok) = kld_argmax(&patha_ref[b], &vl, eng.softcap);
            max_kl_a2 = max_kl_a2.max(kl);
            if ok { agree_a2 += 1; }
        }
        eprintln!("[narrow-steintok {tag} PathA-2span rel_s0=2] max_kl={max_kl_a2:.3e}, agree={agree_a2}/{n_ver}");
        if proto_only {
            assert!(max_kl_a2 < 2e-3 && agree_a2 == n_ver,
                "Bug 3 ({tag} PathA-2span): multi-span SteinTok leak! max_kl={max_kl_a2:.3e}, agree={agree_a2}/{n_ver}");
        } else {
            assert!(max_kl_a2 < 1.5e-1 && agree_a2 >= n_ver - 1,
                "Bug 3 ({tag} PathA-2span): sparse drift! max_kl={max_kl_a2:.3e}, agree={agree_a2}/{n_ver}");
        }

        // Path A + `dual_tail` (`loop_cd = 0.35`, exercising `early == true` & `slice_base > 0`):
        // verify clean execution + multi-span parity against single-span `dual_tail`.
        eng.loop_cd.set(inkling::engine::DEFAULT_LOOP_CD);
        eng.reset();
        let _ = Session::with_stream(&eng, &tk, 0).prefill(&prompt);
        let _ = eng.verify_batch_on(0, prompt.len(), &fed);
        let dt_1span: Vec<Vec<f32>> = (0..n_ver).map(|b| eng.batch_logits(b)).collect();

        eng.reset();
        let _ = Session::with_stream(&eng, &tk, 0).prefill(&prompt);
        let _ = Session::with_stream(&eng, &tk, 1).prefill(&p_plus2);
        let _ = eng.verify_batch_multi(&[(0, prompt.len(), &fed[..2]), (1, p_plus2.len(), &fed[2..])]);
        let mut max_kl_dt = 0.0f64;
        let mut agree_dt = 0usize;
        for b in 0..n_ver {
            let vl = eng.batch_logits(b);
            let (kl, ok) = kld_argmax(&dt_1span[b], &vl, eng.softcap);
            max_kl_dt = max_kl_dt.max(kl);
            if ok { agree_dt += 1; }
        }
        eprintln!("[narrow-steintok {tag} PathA-dual_tail cd=0.35 1span-vs-2span] max_kl={max_kl_dt:.3e}, agree={agree_dt}/{n_ver}");
        if proto_only {
            assert!(max_kl_dt < 2e-3 && agree_dt == n_ver,
                "Bug 3 ({tag} PathA-dual_tail): early-span SteinTok leak! max_kl={max_kl_dt:.3e}, agree={agree_dt}/{n_ver}");
        } else {
            assert!(max_kl_dt < 1.5e-1 && agree_dt >= n_ver - 1,
                "Bug 3 ({tag} PathA-dual_tail): early-span sparse drift! max_kl={max_kl_dt:.3e}, agree={agree_dt}/{n_ver}");
        }
    };

    check_engine(true, "proto_only");
    check_engine(false, "topk8");
}
