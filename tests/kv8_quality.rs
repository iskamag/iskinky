//! kv8 vs fp16 K/V quality: the same wikitext documents, prefilled in the same chunks and decoded
//! with teacher-forced tokens, comparing every compared position's distribution (KLD both ways, the
//! max-abs difference and the argmax). kv8 is lossy, so equality is not the assertion; the bounds are
//! a regression guard on the measured quality, not a target.
//!
//! Needs the IQ4_XS model, a GPU and `wikitext-2-raw`; ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test kv8_quality -- --ignored --nocapture
//!
//! `KV8Q_PAGED=1` adds the same comparison with `INK_PAGED_KV=1` on both sides (paged kv8 vs paged
//! fp16). Two processes per pair: the fp16 engine has to be gone before the kv8 one is mapped.

use inkling::engine::Engine;
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}
fn wiki() -> String {
    std::env::var("INK_WIKI").unwrap_or_else(|_| "/models/wikitext-2-raw/wiki.test.raw".into())
}

/// the two wikitext documents this test compares, truncated to a 1024-token context
fn docs(tk: &Tokenizer) -> Vec<Vec<u32>> {
    let text = std::fs::read_to_string(wiki()).expect("wikitext-2-raw: set INK_WIKI");
    let mut out = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.len() < 64 { continue; }
        let mut t = tk.encode(l, false);
        if t.len() < 128 { continue; }
        t.truncate(512);
        out.push(t);
        if out.len() == 2 { break; }
    }
    assert_eq!(out.len(), 2, "two >=128-token wikitext lines");
    out
}

fn cape(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

/// prefill each document up to `steps` tokens from its end, then teacher-force those `steps` tokens,
/// recording the softcapped logits after the prefill and after every decode step
fn collect(steps: usize, kv8: bool) -> Vec<Vec<f32>> {
    let ctx = 1024;
    let eng = Engine::load_with(&model(), ctx, kv8);
    let tk = Tokenizer::load(&eng.g);
    let mut out: Vec<Vec<f32>> = Vec::new();
    for doc in docs(&tk) {
        let k = doc.len() - steps;
        let mut s = Session::new(&eng, &tk);
        s.prefill(&doc[..k]);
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

/// (KLD ref||test, KLD test||ref, max abs, argmax agreement) over every recorded position
fn score(reference: &[Vec<f32>], test: &[Vec<f32>]) -> (f64, f64, f32, usize) {
    let (mut ab, mut ba, mut worst, mut agree) = (0f64, 0f64, 0f32, 0usize);
    let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
    for (r, t) in reference.iter().zip(test) {
        let (lr, lt) = (lse(r), lse(t));
        for i in 0..r.len() {
            let (pr, pt) = (r[i] - lr, t[i] - lt);
            let (xr, xt) = (pr.exp(), pt.exp());
            if xr > 0.0 { ab += (xr as f64) * (pr - pt) as f64; }
            if xt > 0.0 { ba += (xt as f64) * (pt - pr) as f64; }
            worst = worst.max((r[i] - t[i]).abs());
        }
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        if am(r) == am(t) { agree += 1; }
    }
    (ab / reference.len() as f64, ba / reference.len() as f64, worst, agree)
}

fn pair(tag: &str, steps: usize, paged: bool, path: &str) {
    let exe = std::env::current_exe().unwrap();
    if std::env::var("KV8Q_ROLE").is_err() {
        for role in ["fp16", "kv8"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "kv8_quality_against_fp16", "--ignored", "--nocapture"])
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
        // measured margins: dense kv8 is ~0.002 KLD with every argmax equal, paged kv8 the same; the
        // bounds are wide enough not to be a quality target and tight enough to catch a broken scale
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
    let path = std::env::var("KV8Q_FILE").unwrap_or_else(|_| format!("{}/kv8q.bin", std::env::temp_dir().display()));
    if if_role {
        pair(if paged { "paged" } else { "dense" }, steps, paged, &path);
        return;
    }
    pair("dense", steps, false, &format!("{path}.dense"));
    if std::env::var("KV8Q_PAGED").is_ok() { pair("paged", steps, true, &format!("{path}.paged")); }
}
