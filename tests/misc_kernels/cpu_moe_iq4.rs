//! GPU + CPU integration test for AVX2 IQ4_XS / IQ4_NL `CpuMoe` on `Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf`:
//! - Verifies `INK_CPU_MOE=4` (first 4 layers on CPU) and `INK_CPU_MOE=all` (all 24 layers on CPU)
//!   match GPU-resident decode logits closely (tiny KLD, high argmax agreement) under `--loop-cd 0.35`.
//!
//! Run: `tools/inkdev.sh test cpu_moe_iq4`

use inkling::engine::{Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

fn kld(p: &[f32], q: &[f32], softcap: f32) -> (f64, usize, usize) {
    let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    let (mut mp, mut mq, mut ap, mut aq) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0usize, 0usize);
    for (i, (&a, &b)) in p.iter().zip(q).enumerate() {
        let ca = cap(a);
        let cb = cap(b);
        if ca > mp { mp = ca; ap = i; }
        if cb > mq { mq = cb; aq = i; }
    }
    let (mut sp, mut sq) = (0.0f64, 0.0f64);
    for (&a, &b) in p.iter().zip(q) {
        sp += ((cap(a) - mp) as f64).exp();
        sq += ((cap(b) - mq) as f64).exp();
    }
    let (lp, lq) = (mp as f64 + sp.ln(), mq as f64 + sq.ln());
    let mut kl = 0.0f64;
    for (&a, &b) in p.iter().zip(q) {
        let la = cap(a) as f64 - lp;
        let lb = cap(b) as f64 - lq;
        let pa = la.exp();
        if pa > 0.0 { kl += pa * (la - lb); }
    }
    (kl, ap, aq)
}

#[test]
#[ignore]
fn cpu_moe_iq4_matches_gpu_decode() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "0");

    let prompt = "The quick brown fox jumps over the lazy dog while exploring neural architectures on heterogeneous CPU and GPU hardware.";
    let steps = 16usize;

    // 1. GPU-only reference (INK_CPU_MOE=0)
    std::env::set_var("INK_CPU_MOE", "0");
    let (toks, feed, ref_lgs, softcap, gpu_tps) = {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 512, kv8: false, streams: 1, ..Default::default() });
        assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
        let tk = Tokenizer::load(&eng.g);
        let toks = tk.encode(prompt, true);
        let mut sess = Session::new(&eng, &tk);
        let first = sess.prefill(&toks);
        let mut feed = vec![first];
        let mut lgs = Vec::with_capacity(steps);
        let mut pos = toks.len();
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            eng.set_tokens(pos, &[*feed.last().unwrap()]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            feed.push(eng.token_at(pos + 1));
            pos += 1;
        }
        let tps = steps as f64 / t0.elapsed().as_secs_f64();
        (toks, feed, lgs, eng.softcap, tps)
    };
    eprintln!("[cpu_moe_iq4] GPU baseline (0/24 CPU): {gpu_tps:.2} tok/s");

    // 2. Partial (4/24 layers on CPU) and Full (24/24 layers on CPU)
    for &mode in &["4", "all"] {
        std::env::set_var("INK_CPU_MOE", mode);
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 512, kv8: false, streams: 1, ..Default::default() });
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(&eng, &tk);
        let _ = sess.prefill(&toks);
        let mut pos = toks.len();
        let mut sum_kl = 0.0f64;
        let mut agree = 0usize;
        let t0 = std::time::Instant::now();
        for s in 0..steps {
            eng.set_tokens(pos, &[feed[s]]);
            eng.step(pos, true, true).waitUntilCompleted();
            let (kl, ap, aq) = kld(&ref_lgs[s], eng.logits(), softcap);
            sum_kl += kl;
            if ap == aq { agree += 1; }
            pos += 1;
        }
        let tps = steps as f64 / t0.elapsed().as_secs_f64();
        let mean_kl = sum_kl / steps as f64;
        eprintln!("[cpu_moe_iq4] INK_CPU_MOE={mode:>3}: {tps:5.2} tok/s | mean_KLD={mean_kl:.6} | argmax={agree}/{steps}");
        assert!(mean_kl < 0.01, "INK_CPU_MOE={mode} KLD too high: {mean_kl}");
        assert!(agree * 8 >= steps * 7, "INK_CPU_MOE={mode} argmax agreement too low: {agree}/{steps}");
    }
    std::env::remove_var("INK_CPU_MOE");
}
