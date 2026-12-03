//! kv8 vs fp16 K/V quality: the same wikitext documents, prefilled in the same chunks and decoded
//! with teacher-forced tokens, comparing every compared position's distribution (KLD both ways, the
//! max-abs difference and the argmax). kv8 is lossy, so equality is not the assertion; the bounds are
//! a regression guard on the measured quality, not a target.
//!
//! Needs the IQ4_XS model, a GPU and `wikitext-2-raw`; ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test kv8_quality -- --ignored --nocapture
//!
//! `KV8Q_PAGED=1` adds the same comparison with `INK_PAGED_KV=1` on both sides (paged kv8 vs paged
//! fp16). `KV8Q_STEPS=N` / `KV8Q_DOCS=N` widen the sample (default 24 / 2). Two processes per pair:
//! the fp16 engine has to be gone before the kv8 one is mapped.

use inkling::engine::Engine;
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}
fn wiki() -> String {
    std::env::var("INK_WIKI").unwrap_or_else(|_| "/models/wikitext-2-raw/wiki.test.raw".into())
}

/// the first `KV8Q_DOCS` wikitext documents (default 2), each truncated to 512 tokens so the
/// teacher-forced tail fits the 1024-token context
fn docs(tk: &Tokenizer) -> Vec<Vec<u32>> {
    let want: usize = std::env::var("KV8Q_DOCS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).max(1);
    let text = std::fs::read_to_string(wiki()).expect("wikitext-2-raw: set INK_WIKI");
    let mut out = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.len() < 64 { continue; }
        let mut t = tk.encode(l, false);
        if t.len() < 128 { continue; }
        t.truncate(512);
        out.push(t);
        if out.len() == want { break; }
    }
    assert_eq!(out.len(), want, "need {want} >=128-token wikitext lines");
    out
}

fn cape(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

/// prefill each document up to `steps` tokens from its end, then teacher-force those `steps` tokens,
/// recording the softcapped logits after the prefill and after every decode step
fn collect(steps: usize, kv8: bool) -> Vec<Vec<f32>> {
    let ctx = 1024;
    let eng = Engine::load_with(&model(), ctx, kv8);
    // isolate kv8 quantization error from --loop-cd's logit widening on ambiguous positions
    if std::env::var("KV8Q_LOOP_CD").is_err() { eng.loop_cd.set(0.0); }
    let tk = Tokenizer::load(&eng.g);
    let mut out: Vec<Vec<f32>> = Vec::new();
    for doc in docs(&tk) {
        let k = doc.len().checked_sub(steps).expect("KV8Q_STEPS must be smaller than the document");
        let mut s = Session::new(&eng, &tk);
        s.prefill(&doc[..k]);
        // the prefill's headroom covers its own tail, not the teacher-forced steps after it
        eng.reserve(doc.len() + 1, false);
        out.push(eng.logits().iter().map(|&x| cape(x, eng.softcap)).collect());
        for i in 0..steps {
            eng.set_tokens(s.n_past, &[doc[k + i]]);
            eng.step(s.n_past, true, false).waitUntilCompleted();
            s.n_past += 1;
            out.push(eng.logits().iter().map(|&x| cape(x, eng.softcap)).collect());
        }
    }
    out
}

fn dump(path: &str, logits: &[Vec<f32>]) {
    let mut b = Vec::new();
    b.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    b.extend_from_slice(&(logits[0].len() as u32).to_le_bytes());
    for v in logits { for &x in v { b.extend_from_slice(&x.to_le_bytes()); } }
    std::fs::write(path, b).unwrap();
}

fn load(path: &str) -> Vec<Vec<f32>> {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (np, nv) = (u(0), u(4));
    let mut o = 8;
    (0..np).map(|_| (0..nv).map(|_| { let x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect()).collect()
}

/// (KLD ref||test, KLD test||ref, max abs, argmax agreement) over every recorded position.
/// The max-abs and worst-position KLD are diagnostics, not bounds: a tail logit can move without
/// changing the distribution. KLD and the argmax agreement are what sampling and the greedy path see.
fn score(reference: &[Vec<f32>], test: &[Vec<f32>]) -> (f64, f64, f32, usize) {
    let (mut ab, mut ba, mut agree) = (0f64, 0f64, 0usize);
    let (mut worst, mut worst_pos, mut worst_tok, mut worst_kld, mut worst_kld_pos) = (0f32, 0usize, 0usize, 0f64, 0usize);
    let mut flips = Vec::new();
    let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let top2 = |v: &[f32]| {
        let (mut i1, mut v1, mut i2, mut v2) = (0usize, f32::MIN, 0usize, f32::MIN);
        for (i, &x) in v.iter().enumerate() {
            if x > v1 { (i2, v2) = (i1, v1); (i1, v1) = (i, x); } else if x > v2 { (i2, v2) = (i, x); }
        }
        (i1, v1, i2, v2)
    };
    let prob = |v: &[f32], l: f32, i: usize| (v[i] - l).exp() as f64;
    for (pi, (r, t)) in reference.iter().zip(test).enumerate() {
        let (lr, lt) = (lse(r), lse(t));
        let mut pos_ab = 0f64;
        for i in 0..r.len() {
            let (pr, pt) = (r[i] - lr, t[i] - lt);
            let (xr, xt) = (pr.exp(), pt.exp());
            if xr > 0.0 { let d = (xr as f64) * (pr - pt) as f64; ab += d; pos_ab += d; }
            if xt > 0.0 { ba += (xt as f64) * (pt - pr) as f64; }
            let d = (r[i] - t[i]).abs();
            if d > worst { worst = d; worst_pos = pi; worst_tok = i; }
        }
        if pos_ab > worst_kld { worst_kld = pos_ab; worst_kld_pos = pi; }
        let (ar, at) = (am(r), am(t));
        if ar == at { agree += 1; } else { flips.push(pi); }
    }
    println!("  max abs logit difference = {worst:e} at position {worst_pos} token {worst_tok} \
              (p fp16 {:.3e}, kv8 {:.3e})",
             prob(&reference[worst_pos], lse(&reference[worst_pos]), worst_tok),
             prob(&test[worst_pos], lse(&test[worst_pos]), worst_tok));
    println!("  worst per-position KLD(fp16 || kv8) = {worst_kld:.6} at position {worst_kld_pos}");
    if !flips.is_empty() {
        // a flip on a near-tie is expected; a flip with a wide top-2 gap is not
        let gap = flips.iter().map(|&pi| {
            let (_, r1, _, r2) = top2(&reference[pi]);
            let (_, t1, _, t2) = top2(&test[pi]);
            (r1 - r2).min(t1 - t2)
        }).fold(0f32, f32::max);
        println!("  {} argmax flips, largest top-2 gap at a flip = {gap:.4} logit", flips.len());
    }
    for &pi in flips.iter().take(4) {
        let (r1, r1v, r2, r2v) = top2(&reference[pi]);
        let (t1, t1v, t2, t2v) = top2(&test[pi]);
        let (lr, lt) = (lse(&reference[pi]), lse(&test[pi]));
        println!("  argmax flip at position {pi}: fp16 token {r1} (logit {r1v:.4}, p {:.4}) \
                  runner-up {r2} ({r2v:.4}, p {:.4}) | kv8 token {t1} ({t1v:.4}, p {:.4}) \
                  runner-up {t2} ({t2v:.4}, p {:.4})",
                 prob(&reference[pi], lr, r1), prob(&reference[pi], lr, r2),
                 prob(&test[pi], lt, t1), prob(&test[pi], lt, t2));
    }
    (ab / reference.len() as f64, ba / reference.len() as f64, worst, agree)
}

fn pair(tag: &str, steps: usize, paged: bool, path: &str) {
    let exe = std::env::current_exe().unwrap();
    if std::env::var("KV8Q_ROLE").is_err() {
        for role in ["fp16", "kv8"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "kv8_quality::kv8_quality_against_fp16", "--ignored", "--nocapture"])
                .env("KV8Q_ROLE", role).env("KV8Q_STEPS", steps.to_string())
                .env("KV8Q_PAGED", if paged { "1" } else { "0" }).env("KV8Q_FILE", path)
                .status().unwrap();
            assert!(st.success(), "{tag}: {role} pass failed");
        }
        return;
    }
    let role = std::env::var("KV8Q_ROLE").unwrap();
    if paged { std::env::set_var("INK_PAGED_KV", "1"); }
    let kv8 = role == "kv8";
    if role == "fp16" {
        let logits = collect(steps, kv8);
        eprintln!("{tag}: fp16 wrote {} positions x {} logits", logits.len(), logits[0].len());
        dump(path, &logits);
    } else {
        let reference = load(path);
        let logits = collect(steps, kv8);
        assert_eq!(reference.len(), logits.len());
        let (ab, ba, worst, agree) = score(&reference, &logits);
        println!("{tag}: {} positions x {} logits", logits.len(), logits[0].len());
        println!("  KLD(fp16 || kv8) = {ab:.6}");
        println!("  KLD(kv8 || fp16) = {ba:.6}");
        println!("  max abs logit difference = {worst:e}");
        println!("  argmax agreement = {agree}/{}", logits.len());
        // regression bounds, not a quality target: far from the measured KLD and argmax agreement, but
        // tight enough to catch a broken scale or a wrong row
        assert!(ab < 0.02 && ba < 0.02, "{tag}: kv8 KLD {ab:.4}/{ba:.4} exceeds the regression bound");
        assert!(agree * 100 >= logits.len() * 95, "{tag}: argmax agreement {agree}/{} below 95%", logits.len());
    }
}

#[test]
#[ignore]
fn kv8_quality_against_fp16() {
    let if_role = std::env::var("KV8Q_ROLE").is_ok();
    let steps: usize = std::env::var("KV8Q_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let paged = std::env::var("KV8Q_PAGED").is_ok_and(|v| v == "1");
    let path = std::env::var("KV8Q_FILE")
        .unwrap_or_else(|_| format!("{}/kv8q-{}.bin", std::env::temp_dir().display(), std::process::id()));
    if if_role {
        pair(if paged { "paged" } else { "dense" }, steps, paged, &path);
        return;
    }
    pair("dense", steps, false, &format!("{path}.dense"));
    if std::env::var("KV8Q_PAGED").is_ok() { pair("paged", steps, true, &format!("{path}.paged")); }
}
