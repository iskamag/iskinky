//! Backprop-free latent-step research driver.
//!
//! Subcommands:
//!   cap    teacher-forced capture of `fout` + token ids over a corpus (one model load)
//!   roll   autonomous latent rollouts over one held-out passage, one line per arm (one load)
//!   dagger on-policy relabelling rounds: roll out, relabel with the teacher's next embedding,
//!          refit the ridge in closed form, repeat; saves the refit W_a (one load)
//!
//! No engine edits. Everything that is not a forward pass is numpy-equivalent linear algebra here.

use inkling::engine::{Engine, LoadOpts, E};
use inkling::gguf::{Gguf, Tensor, T_F32, T_Q8_0};
use inkling::paged::PageBudget;
use inkling::session::Session;
use inkling::swarm::fit::Wa;
use inkling::swarm::softmax;
use inkling::tokenizer::Tokenizer;
use std::io::Write;

const PAD: u32 = 199999;

// ---------- token-embedding rows ----------

/// Dequantize one row of a `[d, rows]` tensor.
fn deq_row(g: &Gguf, t: &Tensor, v: usize) -> Vec<f32> {
    let d = t.ne[0] as usize;
    let rb = t.row_bytes() as usize;
    let raw = &g.bytes(t)[v * rb..(v + 1) * rb];
    let mut out = vec![0f32; d];
    match t.ty {
        T_Q8_0 => {
            for blk in 0..d / 32 {
                let b = &raw[blk * 34..blk * 34 + 34];
                let scale = inkling::kvrec::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for i in 0..32 { out[blk * 32 + i] = scale * b[2 + i] as i8 as f32; }
            }
        }
        T_F32 => {
            for i in 0..d { out[i] = f32::from_le_bytes(raw[i * 4..][..4].try_into().unwrap()); }
        }
        ty => panic!("row dequant: unsupported type {ty}"),
    }
    out
}

fn norm(x: &[f32]) -> f64 { x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() }
fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) { d += x as f64 * y as f64; na += (x as f64) * (x as f64); nb += (y as f64) * (y as f64); }
    d / (na.sqrt() * nb.sqrt() + 1e-30)
}
fn unit(v: &[f32]) -> Vec<f32> { let n = norm(v).max(1e-30); v.iter().map(|&x| (x as f64 / n) as f32).collect() }
fn scale_to(v: &[f32], target: f64) -> Vec<f32> {
    let n = norm(v);
    let r = if n > 0.0 { target / n } else { 0.0 };
    v.iter().map(|&x| (x as f64 * r) as f32).collect()
}

/// `[row][exec][dim]`-free helper: token embedding row, raw and RMSNormed with tok_norm.
struct Emb<'a> { g: &'a Gguf, t: &'a Tensor, norm_w: Vec<f32> }
impl<'a> Emb<'a> {
    fn raw(&self, v: u32) -> Vec<f32> { deq_row(self.g, self.t, v as usize) }
    fn tnorm(&self, v: u32) -> Vec<f32> {
        let x = self.raw(v);
        inkling::swarm::latent::rmsnorm(&x, &self.norm_w, 1e-6)
    }
    /// mean norm of `tnorm(v)` over the vocabulary (sampled every `step`-th row)
    fn mean_tnorm_norm(&self, step: usize) -> f64 {
        let n = self.t.ne[1] as usize;
        let (mut s, mut c) = (0f64, 0usize);
        let mut v = 0;
        while v < n { s += norm(&self.tnorm(v as u32)); c += 1; v += step; }
        s / c as f64
    }
}

// ---------- sampling ----------

/// softmax with the engine's softcap and a temperature, returning full-vocab probabilities.
fn probs_t(logits: &[f32], softcap: f32, temp: f32) -> Vec<f32> {
    let sc = |x: f32| if softcap > 0.0 { (x / softcap).tanh() * softcap } else { x };
    let inv = 1.0 / temp;
    let mut m = f32::NEG_INFINITY;
    for &x in logits { m = m.max(sc(x) * inv); }
    let mut sum = 0.0f64;
    let mut p: Vec<f32> = logits.iter().map(|&x| { let e = (sc(x) * inv - m).exp(); sum += e as f64; e }).collect();
    for x in &mut p { *x = (*x as f64 / sum) as f32; }
    p
}

/// top-k indices by probability
fn topk_idx(p: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).filter(|&i| p[i] > 0.0).collect();
    let k = k.min(idx.len());
    idx.select_nth_unstable_by(k.saturating_sub(1), |&a, &b| p[b].partial_cmp(&p[a]).unwrap());
    idx.truncate(k);
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
    idx
}

// ---------- arms ----------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Method { Oracle, Hidden, Soft, Ridge, Blend, Text }
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mix { Raw, Norm }

struct Arm {
    name: String,
    method: Method,
    topk: usize,
    temp: f32,
    mix: Mix,
    alpha: f32,
    w: Option<Wa>,
    /// `raw`: keep the map's own magnitude; `target`: rescale to the mean `tnorm` row norm
    mapnorm_raw: bool,
    snap: bool,
    /// emit a real (argmax) token every `burst` steps; 0 = pure latent
    burst: usize,
    scale: f32,
    rescale: bool,
}

impl Default for Arm {
    fn default() -> Self {
        Arm { name: "arm".into(), method: Method::Soft, topk: 64, temp: 1.0, mix: Mix::Norm,
              alpha: 0.0, w: None, mapnorm_raw: false, snap: false, burst: 0, scale: 1.0, rescale: true }
    }
}

fn parse_arm(line: &str) -> Option<Arm> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') { return None; }
    let mut a = Arm::default();
    let mut first = true;
    for kv in line.split_whitespace() {
        if !kv.contains('=') { continue; }
        let (k, v) = kv.split_once('=').unwrap();
        match k {
            "name" => { a.name = v.into(); first = false; }
            "method" => a.method = match v {
                "oracle" => Method::Oracle, "hidden" => Method::Hidden, "soft" => Method::Soft,
                "ridge" => Method::Ridge, "blend" => Method::Blend, "text" => Method::Text,
                _ => panic!("unknown method {v}"),
            },
            "topk" => a.topk = v.parse().unwrap(),
            "temp" => a.temp = v.parse().unwrap(),
            "mix" => a.mix = if v == "raw" { Mix::Raw } else { Mix::Norm },
            "alpha" => a.alpha = v.parse().unwrap(),
            "w" => a.w = Some(Wa::load(std::path::Path::new(v)).expect("load W_a")),
            "mapnorm" => a.mapnorm_raw = v == "raw",
            "snap" => a.snap = v == "1" || v == "true",
            "burst" => a.burst = v.parse().unwrap(),
            "scale" => a.scale = v.parse().unwrap(),
            "rescale" => a.rescale = v == "1" || v == "true",
            _ => panic!("unknown arm key {k}"),
        }
    }
    if first { a.name = line.split_whitespace().next().unwrap_or("arm").into(); }
    Some(a)
}

// ---------- rollout ----------

#[derive(Clone, Copy)]
struct StepRec { nll: f64, hit: bool, ent: f32, argmax: u32, cos: f64, nll_t: f64, guess: u32 }

struct Run { steps: Vec<StepRec> }

fn run_text(eng: &Engine, tok: &Tokenizer, ids: &[u32], plen: usize, steps: usize, emb: &Emb) -> Run {
    // greedy text decoding through the ordinary token path: the no-latent floor
    let mut sess = Session::new(eng, tok);
    sess.prefill(&ids[..plen]);
    let mut logits = eng.logits().to_vec();
    eng.reserve(plen + steps + 2, true);
    let mut out = Vec::with_capacity(steps);
    for t in 0..steps {
        let p_in = probs_t(&logits, eng.softcap, 1.0);
        let mut best = (0usize, 0f32);
        for (i, &x) in p_in.iter().enumerate() { if x > best.1 { best = (i, x); } }
        let v = best.0 as u32;
        let c = cos(&emb.tnorm(v), &emb.tnorm(ids[plen + t]));
        let pos = plen + t;
        eng.gen_reserve(pos);
        eng.set_tokens_on(0, pos, &[v]);
        eng.step_on(0, pos, true, false).waitUntilCompleted();
        let lg = eng.logits().to_vec();
        let p = softmax(&lg, eng.softcap);
        let tgt = ids[plen + t + 1] as usize;
        let nll = -(p[tgt].max(1e-30) as f64).ln();
        let mut b = (0usize, f32::NEG_INFINITY);
        for (i, &x) in p.iter().take(eng.n_vocab).enumerate() { if x > b.1 { b = (i, x); } }
        let ent = inkling::swarm::entropy(&p[..eng.n_vocab]);
        out.push(StepRec { nll, hit: b.0 == tgt, ent, argmax: b.0 as u32, cos: c, nll_t: nll, guess: v });
        logits = lg;
    }
    Run { steps: out }
}

/// mean NLL of the arm's own guessed token sequence under the ordinary text path (coherence, not
/// teacher agreement): a degenerate loop scores badly, a fluent continuation scores well
fn self_nll(eng: &Engine, tok: &Tokenizer, ids: &[u32], plen: usize, guesses: &[u32]) -> f64 {
    let mut sess = Session::new(eng, tok);
    sess.prefill(&ids[..plen]);
    eng.reserve(plen + guesses.len() + 2, true);
    let mut nll = 0f64;
    let mut n = 0usize;
    for t in 0..guesses.len() - 1 {
        let pos = plen + t;
        eng.gen_reserve(pos);
        eng.set_tokens_on(0, pos, &[guesses[t]]);
        eng.step_on(0, pos, true, false).waitUntilCompleted();
        let p = softmax(eng.logits(), eng.softcap);
        let tgt = guesses[t + 1] as usize;
        nll += -(p[tgt].max(1e-30) as f64).ln();
        n += 1;
    }
    nll / n as f64
}

fn run_arm(eng: &Engine, tok: &Tokenizer, ids: &[u32], plen: usize, steps: usize, arm: &Arm,
           emb: &Emb, target_norm: f64) -> Run {
    if arm.method == Method::Text { return run_text(eng, tok, ids, plen, steps, emb); }
    let mut sess = Session::new(eng, tok);
    let greedy = sess.prefill(&ids[..plen]);
    // read the prefill state before reserve/ensure_batch can reallocate the activation arena
    let mut fout = eng.hidden_at(0);
    let mut logits = eng.logits().to_vec();
    if std::env::var_os("LS_DEBUG").is_some() {
        let p0 = probs_t(&logits, eng.softcap, 1.0);
        let mut best = (0usize, 0f32);
        for (i, &x) in p0.iter().enumerate() { if x > best.1 { best = (i, x); } }
        eprintln!("[dbg] {} t0: prefill next {} argmax {} p1 {:.4} target {} cos(argmax,target) {:.3}",
                  arm.name, greedy, best.0, best.1, ids[plen], cos(&emb.tnorm(best.0 as u32), &emb.tnorm(ids[plen])));
    }
    eng.reserve(plen + steps + 2, true);
    eng.ensure_batch(1);
    // pad token rows for the latent positions, as `swarm::run_latent` does
    eng.set_tokens_on(0, plen, &vec![PAD; steps]);
    let mut out = Vec::with_capacity(steps);
    for t in 0..steps {
        // input distribution over the token that belongs at position plen+t
        let p_t = probs_t(&logits, eng.softcap, arm.temp);
        let mut gbest = (0usize, 0f32);
        for (i, &x) in p_t.iter().enumerate() { if x > gbest.1 { gbest = (i, x); } }
        let guess = gbest.0 as u32;
        let e: Vec<f32> = match arm.method {
            Method::Oracle => {
                let mut v = emb.tnorm(ids[plen + t]);
                if arm.scale != 1.0 { v = v.iter().map(|&x| x * arm.scale).collect(); }
                v
            }
            Method::Hidden => {
                let mut v: Vec<f32> = fout.iter().map(|&x| x * arm.scale).collect();
                if arm.rescale { v = scale_to(&v, target_norm); }
                v
            }
            Method::Text => unreachable!(),
            _ => {
                let soft_v: Option<Vec<f32>> = if matches!(arm.method, Method::Soft | Method::Blend) {
                    Some(soft_vector(&p_t, emb, arm))
                } else { None };
                let mut map_v: Option<Vec<f32>> = arm.w.as_ref().map(|w| w.matvec(&fout));
                if let Some(mv) = map_v.as_mut() {
                    if !arm.mapnorm_raw { *mv = scale_to(mv, target_norm); }
                    if arm.snap { *mv = snap_to_row(mv, &p_t, emb); }
                }
                match arm.method {
                    Method::Soft => soft_v.unwrap(),
                    Method::Ridge => map_v.unwrap(),
                    Method::Blend => {
                        let s = unit(&soft_v.unwrap());
                        let m = unit(&map_v.unwrap());
                        let b: Vec<f32> = s.iter().zip(&m).map(|(&x, &y)| (1.0 - arm.alpha) * x + arm.alpha * y).collect();
                        if arm.rescale { scale_to(&b, target_norm) } else { b }
                    }
                    _ => unreachable!(),
                }
            }
        };
        let truth = emb.tnorm(ids[plen + t]);
        if arm.burst > 0 && (t + 1) % arm.burst == 0 {
            // text anchor: feed the model's own argmax token through the ordinary embedding path
            let c = cos(&emb.tnorm(guess), &truth);
            let pos = plen + t;
            eng.gen_reserve(pos);
            eng.set_tokens_on(0, pos, &[guess]);
            eng.step_on(0, pos, true, false).waitUntilCompleted();
            let lg = eng.logits().to_vec();
            fout = eng.hidden_at(0);
            let p = softmax(&lg, eng.softcap);
            let tgt = ids[plen + t + 1] as usize;
            let nll = -(p[tgt].max(1e-30) as f64).ln();
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, &x) in p.iter().take(eng.n_vocab).enumerate() { if x > best.1 { best = (i, x); } }
            let ent = inkling::swarm::entropy(&p[..eng.n_vocab]);
            let nll_t = -(probs_t(&lg, eng.softcap, 1.0)[tgt].max(1e-30) as f64).ln();
            out.push(StepRec { nll, hit: best.0 == tgt, ent, argmax: best.0 as u32, cos: c, nll_t, guess });
            logits = lg;
            continue;
        }
        let c = cos(&e, &truth);
        eng.step_batch_latent(&[(0, plen + t)], &[e], true).waitUntilCompleted();
        let lg = eng.batch_logits(0);
        fout = eng.batch_hidden_slot(0);
        let p = softmax(&lg, eng.softcap);
        let nvb = eng.n_vocab;
        let tgt = ids[plen + t + 1] as usize;
        let nll = -(p[tgt].max(1e-30) as f64).ln();
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, &x) in p.iter().take(nvb).enumerate() { if x > best.1 { best = (i, x); } }
        let ent = inkling::swarm::entropy(&p[..nvb]);
        let clear = probs_t(&lg, eng.softcap, 1.0);
        let nll_t = -(clear[tgt].max(1e-30) as f64).ln();
        out.push(StepRec { nll, hit: best.0 == tgt, ent, argmax: best.0 as u32, cos: c, nll_t, guess });
        logits = lg;
    }
    Run { steps: out }
}

fn soft_vector(p: &[f32], emb: &Emb, arm: &Arm) -> Vec<f32> {
    let idx = topk_idx(p, arm.topk);
    let mut wsum = 0f64;
    for &v in &idx { wsum += p[v] as f64; }
    let mut acc = vec![0f64; E];
    let mut tgt = 0f64;
    for &v in &idx {
        let w = p[v] as f64 / wsum;
        let v = v as u32;
        let row = match arm.mix {
            Mix::Raw => emb.raw(v),
            Mix::Norm => { let r = emb.tnorm(v); tgt += w * norm(&r); r }
        };
        for i in 0..E { acc[i] += w * row[i] as f64; }
    }
    let e: Vec<f32> = acc.iter().map(|&x| x as f32).collect();
    match arm.mix {
        Mix::Raw => inkling::swarm::latent::rmsnorm(&e, &emb.norm_w, 1e-6),
        Mix::Norm => scale_to(&e, tgt),
    }
}

/// project a candidate vector onto the nearest injected row among the distribution's top-k
fn snap_to_row(v: &[f32], p: &[f32], emb: &Emb) -> Vec<f32> {
    let idx = topk_idx(p, 256);
    let mut best = (f64::NEG_INFINITY, 0u32);
    for &cand in &idx {
        let r = emb.tnorm(cand as u32);
        let c = cos(v, &r);
        if c > best.0 { best = (c, cand as u32); }
    }
    emb.tnorm(best.1)
}

// ---------- ridge fit ----------

fn fit_ridge(xs: &[Vec<f32>], ys: &[Vec<f32>], lambda_rel: f64) -> Wa {
    let d = E;
    let n = xs.len();
    assert!(n > 0 && ys.len() == n);
    let threads = 8.min(n);
    let parts: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|ti| {
            let (xs, ys) = (&xs, &ys);
            s.spawn(move || {
                let mut gg = vec![0f64; d * d];
                let mut cc = vec![0f64; d * d];
                let mut i = ti;
                while i < n {
                    let x = &xs[i];
                    let y = &ys[i];
                    for a in 0..d {
                        let ya = y[a] as f64;
                        if ya == 0.0 { continue; }
                        let row = &mut cc[a * d..(a + 1) * d];
                        for b in 0..d { row[b] += ya * x[b] as f64; }
                    }
                    for a in 0..d {
                        let xa = x[a] as f64;
                        if xa == 0.0 { continue; }
                        let row = &mut gg[a * d..(a + 1) * d];
                        for b in a..d { row[b] += xa * x[b] as f64; }
                    }
                    i += threads;
                }
                (gg, cc)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut gg = vec![0f64; d * d];
    let mut cc = vec![0f64; d * d];
    for (g, c) in parts {
        for i in 0..d * d { gg[i] += g[i]; cc[i] += c[i]; }
    }
    // symmetrize the lower triangle
    for a in 0..d { for b in (a + 1)..d { gg[a * d + b] = gg[b * d + a]; } }
    let tr: f64 = (0..d).map(|i| gg[i * d + i]).sum();
    let lambda = (lambda_rel * tr / n as f64).max(1e-9);
    for i in 0..d { gg[i * d + i] += lambda; }
    // Cholesky G = L L^T (lower)
    let mut l = vec![0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = gg[i * d + j];
            for k in 0..j { s -= l[i * d + k] * l[j * d + k]; }
            if i == j {
                assert!(s > 0.0, "ridge Gram is not positive definite (s={s})");
                l[i * d + j] = s.sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    let mut w = vec![0f32; d * d];
    let mut y = vec![0f64; d];
    let mut x = vec![0f64; d];
    for a in 0..d {
        // G x = C[a, :]
        let c = &cc[a * d..(a + 1) * d];
        for i in 0..d {
            let mut s = c[i];
            for k in 0..i { s -= l[i * d + k] * y[k]; }
            y[i] = s / l[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = y[i];
            for k in (i + 1)..d { s -= l[k * d + i] * x[k]; }
            x[i] = s / l[i * d + i];
        }
        for b in 0..d { w[a * d + b] = x[b] as f32; }
    }
    Wa { d, gamma: 1.0, rho: lambda, w }
}

// ---------- entry points ----------

fn get<'a>(args: &'a [String], k: &str, d: &'a str) -> String {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| d.to_string())
}
fn read_prompts(path: &str) -> Vec<String> {
    let text = std::fs::read_to_string(path).expect("read prompts");
    text.split("\n%%%\n").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}
fn plen_of(ids: &[u32], steps: usize) -> usize {
    let room = ids.len().saturating_sub(steps + 1);
    let p = (room.min(ids.len() * 2 / 3) / 32) * 32;
    assert!(p >= 32, "text too short: {} tokens, plen {p}, steps {steps}", ids.len());
    p
}

fn cap(args: &[String]) {
    let model = get(args, "--model", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf");
    let prompts_path = get(args, "--prompts", "/w/latent-wt/tools/latentstep/data/prompts.txt");
    let out = get(args, "--out", "/w/latent-wt/tools/latentstep/art/cap.bin");
    let max_ctx: usize = get(args, "--ctx", "2048").parse().unwrap();
    let eng = Engine::load_with_opts(&model, LoadOpts { max_ctx, streams: 1,
        page_budget: Some(PageBudget::from_env()), ..Default::default() });
    let tk = Tokenizer::load(&eng.g);
    let prompts: Vec<String> = if get(args, "--lines", "0") == "1" {
        std::fs::read_to_string(&prompts_path).unwrap().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()
    } else { read_prompts(&prompts_path) };
    let mut buf: Vec<u8> = Vec::new();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();
    for (pi, p) in prompts.iter().enumerate() {
        let ids = tk.encode(p, true);
        if ids.len() < 3 { continue; }
        let _sess = Session::new(&eng, &tk);
        for i in 0..ids.len() - 1 {
            eng.gen_reserve(i);
            eng.set_tokens_on(0, i, &[ids[i]]);
            eng.step_on(0, i, true, false).waitUntilCompleted();
            let h = eng.hidden_at(0);
            let p = probs_t(eng.logits(), eng.softcap, 1.0);
            let k32 = topk_idx(&p, 32);
            buf.extend_from_slice(&(pi as u32).to_le_bytes());
            buf.extend_from_slice(&(i as u32).to_le_bytes());
            buf.extend_from_slice(&ids[i].to_le_bytes());
            buf.extend_from_slice(&ids[i + 1].to_le_bytes());
            for &v in &k32 { buf.extend_from_slice(&(v as u32).to_le_bytes()); }
            for &v in &k32 { buf.extend_from_slice(&p[v].to_le_bytes()); }
            for x in &h { buf.extend_from_slice(&x.to_le_bytes()); }
            n += 1;
        }
        eprintln!("[cap] prompt {pi}: {} toks", ids.len());
    }
    let mut f = std::fs::File::create(&out).unwrap();
    f.write_all(b"LSC1").unwrap();
    f.write_all(&(n as u32).to_le_bytes()).unwrap();
    f.write_all(&(E as u32).to_le_bytes()).unwrap();
    f.write_all(&buf).unwrap();
    eprintln!("[cap] {n} positions in {:.1}s -> {out}", t0.elapsed().as_secs_f64());
}

fn roll(args: &[String]) {
    let model = get(args, "--model", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf");
    let text_path = get(args, "--text", "/w/latent-wt/tools/latentstep/data/eval_passages.txt");
    let spec_path = get(args, "--spec", "");
    let steps: usize = get(args, "--steps", "32").parse().unwrap();
    let max_ctx: usize = get(args, "--ctx", "2048").parse().unwrap();
    let out = get(args, "--out", "/w/latent-wt/tools/latentstep/art/roll.txt");
    let limit: usize = get(args, "--limit", "64").parse().unwrap();
    let want_self: bool = get(args, "--selfnll", "0") == "1";
    let eng = Engine::load_with_opts(&model, LoadOpts { max_ctx, streams: 1,
        page_budget: Some(PageBudget::from_env()), ..Default::default() });
    let tk = Tokenizer::load(&eng.g);
    let passages = read_prompts(&text_path);
    let enc: Vec<(Vec<u32>, usize)> = passages.iter().take(limit).filter_map(|p| {
        let ids = tk.encode(p, true);
        let room = ids.len().saturating_sub(steps + 1);
        let plen = (room.min(ids.len() * 2 / 3) / 32) * 32;
        if plen < 32 { eprintln!("[roll] skip a {}-token passage (needs >= {} tokens)", ids.len(), steps + 33); return None; }
        Some((ids, plen))
    }).collect();
    let norm_w = eng.tok_norm_weights();
    let emb = Emb { g: &eng.g, t: eng.g.tensor("token_embd.weight"), norm_w };
    let target_norm = emb.mean_tnorm_norm(97);
    eprintln!("[roll] {} passages, steps {steps}, mean tnorm norm {target_norm:.3}", enc.len());
    let text = std::fs::read_to_string(&spec_path).expect("read spec");
    let mut arms: Vec<Arm> = text.lines().filter_map(parse_arm).collect();
    arms.insert(0, Arm { name: "teacher".into(), method: Method::Oracle, ..Default::default() });
    let mut lines = Vec::new();
    let mut per_arm: Vec<(String, Vec<Run>)> = Vec::new();
    for arm in &arms {
        let t0 = std::time::Instant::now();
        let runs: Vec<Run> = enc.iter().map(|(ids, plen)| run_arm(&eng, &tk, ids, *plen, steps, arm, &emb, target_norm)).collect();
        let agg = Agg::new(&runs, steps);
        let snll = if want_self {
            let vals: Vec<f64> = enc.iter().zip(&runs).map(|((ids, plen), r)| {
                let g: Vec<u32> = r.steps.iter().map(|s| s.guess).collect();
                self_nll(&eng, &tk, ids, *plen, &g)
            }).collect();
            vals.iter().sum::<f64>() / vals.len() as f64
        } else { f64::NAN };
        let collapse = runs.iter().filter(|r| first_collapse(r, 8).is_some()).count();
        eprintln!("[roll] {:14} nll {:7.3} acc {:.3} ent {:.3} distinct {:4.1} inj_cos {:.3} self_nll {:6.3} tail_collapse {}/{} | p1 {:.2}/{:.2} p2 {:.2}/{:.2} p4 {:.2}/{:.2} p8 {:.2}/{:.2} p16 {:.2}/{:.2} | {:.1}s",
                  arm.name, agg.nll, agg.acc, agg.ent, agg.distinct, agg.cos, snll, collapse, runs.len(),
                  agg.pn[0], agg.pa[0], agg.pn[1], agg.pa[1], agg.pn[2], agg.pa[2], agg.pn[3], agg.pa[3], agg.pn[4], agg.pa[4],
                  t0.elapsed().as_secs_f64());
        lines.push(format!("{} nll {:.4} acc {:.4} ent {:.4} distinct {:.2} inj_cos {:.4} self_nll {:.4} tail_collapse {}/{} prefix_nll {:?} prefix_acc {:?}",
                           arm.name, agg.nll, agg.acc, agg.ent, agg.distinct, agg.cos, snll, collapse, runs.len(), agg.pn, agg.pa));
        let mut per = String::from("step\tnll\tacc\tent\tcos\n");
        for t in 0..steps {
            let (mut n, mut a, mut e, mut c, mut m) = (0f64, 0f64, 0f64, 0f64, 0usize);
            for r in &runs {
                if t + 1 >= steps { continue; }
                let x = &r.steps[t];
                n += x.nll; a += x.hit as u8 as f64; e += x.ent as f64; c += x.cos; m += 1;
            }
            per.push_str(&format!("{}\t{:.4}\t{:.4}\t{:.3}\t{:.4}\n", t, n / m as f64, a / m as f64, e / m as f64, c / m as f64));
        }
        std::fs::write(format!("{out}.{}.tsv", arm.name), per).unwrap();
        per_arm.push((arm.name.clone(), runs));
    }
    std::fs::write(&out, lines.join("\n") + "\n").unwrap();
    eprintln!("[roll] wrote {out}");
}

struct Agg { nll: f64, acc: f64, ent: f64, distinct: f64, cos: f64, pn: Vec<f64>, pa: Vec<f64> }

impl Agg {
    fn new(runs: &[Run], steps: usize) -> Agg {
        let m = runs.len() as f64;
        let nll = runs.iter().map(|r| mean_nll(r)).sum::<f64>() / m;
        let acc = runs.iter().map(|r| mean_acc(r)).sum::<f64>() / m;
        let ent = runs.iter().map(|r| mean_ent(r)).sum::<f64>() / m;
        let distinct = runs.iter().map(|r| distinct(r) as f64).sum::<f64>() / m;
        let cos = runs.iter().map(|r| r.steps.iter().map(|s| s.cos).sum::<f64>() / steps as f64).sum::<f64>() / m;
        let ks = [1usize, 2, 4, 8, 16];
        let mut pn = Vec::new();
        let mut pa = Vec::new();
        for &k in &ks {
            let k = k.min(steps - 1);
            let mut n = 0f64;
            let mut a = 0f64;
            let mut c = 0;
            for r in runs {
                for t in 0..k { n += r.steps[t].nll; a += r.steps[t].hit as u8 as f64; c += 1; }
            }
            pn.push(n / c as f64);
            pa.push(a / c as f64);
        }
        Agg { nll, acc, ent, distinct, cos, pn, pa }
    }
}

#[inline]

fn mean_nll(r: &Run) -> f64 {
    let n = r.steps.len() - 1;
    r.steps[..n].iter().map(|s| s.nll).sum::<f64>() / n as f64
}
fn mean_nll_teacher(r: &Run) -> f64 {
    let n = r.steps.len() - 1;
    r.steps[..n].iter().map(|s| s.nll_t).sum::<f64>() / n as f64
}
fn mean_acc(r: &Run) -> f64 {
    let n = r.steps.len() - 1;
    r.steps[..n].iter().filter(|s| s.hit).count() as f64 / n as f64
}
fn mean_ent(r: &Run) -> f64 { r.steps.iter().map(|s| s.ent as f64).sum::<f64>() / r.steps.len() as f64 }
fn distinct(r: &Run) -> usize {
    let mut v: Vec<u32> = r.steps.iter().map(|s| s.argmax).collect();
    v.sort_unstable(); v.dedup(); v.len()
}
/// smallest step from which the argmax never changes again, if that run is at least `min_run`
fn first_collapse(r: &Run, min_run: usize) -> Option<usize> {
    let n = r.steps.len();
    let last = r.steps[n - 1].argmax;
    let mut t = n;
    while t > 0 && r.steps[t - 1].argmax == last { t -= 1; }
    if n - t >= min_run { Some(t) } else { None }
}

fn dagger(args: &[String]) {
    let model = get(args, "--model", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf");
    let prompts_path = get(args, "--prompts", "/w/latent-wt/tools/latentstep/data/prompts.txt");
    let w_in = get(args, "--w", "/w/latent-wt/tools/latentstep/art/traj.wav");
    let out = get(args, "--out", "/w/latent-wt/tools/latentstep/art/dagger.wav");
    let rounds: usize = get(args, "--rounds", "3").parse().unwrap();
    let steps: usize = get(args, "--steps", "32").parse().unwrap();
    let lambda_rel: f64 = get(args, "--lambda", "2.0").parse().unwrap();
    let max_ctx: usize = get(args, "--ctx", "2048").parse().unwrap();
    let eng = Engine::load_with_opts(&model, LoadOpts { max_ctx, streams: 1,
        page_budget: Some(PageBudget::from_env()), ..Default::default() });
    let tk = Tokenizer::load(&eng.g);
    let norm_w = eng.tok_norm_weights();
    let emb = Emb { g: &eng.g, t: eng.g.tensor("token_embd.weight"), norm_w };
    let target_norm = emb.mean_tnorm_norm(97);
    let prompts = read_prompts(&prompts_path);
    let mut w = Wa::load(std::path::Path::new(&w_in)).expect("load starting W_a");
    let ids_all: Vec<Vec<u32>> = prompts.iter().map(|p| tk.encode(p, true))
        .filter(|ids| ids.len() >= steps + 33).collect();
    eprintln!("[dagger] {} passages long enough for {steps} steps + prompt", ids_all.len());
    for round in 0..rounds {
        let mut xs: Vec<Vec<f32>> = Vec::new();
        let mut ys: Vec<Vec<f32>> = Vec::new();
        for ids in &ids_all {
            let plen = plen_of(ids, steps);
            let arm = Arm { name: "dagger".into(), method: Method::Ridge,
                            w: Some(Wa { d: w.d, gamma: w.gamma, rho: w.rho, w: w.w.clone() }),
                            mapnorm_raw: false, rescale: true, ..Default::default() };
            let r = run_arm_collect(&eng, &tk, ids, plen, steps, &arm, &emb, target_norm, &mut xs, &mut ys);
            let n = r.steps.len() - 1;
            let nll = r.steps[..n].iter().map(|s| s.nll).sum::<f64>() / n as f64;
            let mcos = r.steps.iter().map(|s| s.cos).sum::<f64>() / r.steps.len() as f64;
            eprintln!("[dagger] round {round} prompt nll {nll:.3} inj_cos {mcos:.3}");
        }
        // held-out style check: map the *eval* passage's teacher states (captured separately) is not
        // available here; report in-sample fit cos against the relabelled targets instead.
        let fitcos: f64 = xs.iter().zip(&ys).map(|(x, y)| cos(&w.matvec(x), y)).sum::<f64>() / xs.len() as f64;
        eprintln!("[dagger] round {round}: {} pairs, in-sample map cos {fitcos:.3}, refitting lambda_rel {lambda_rel}", xs.len());
        w = fit_ridge(&xs, &ys, lambda_rel);
        let fitcos2: f64 = xs.iter().zip(&ys).map(|(x, y)| cos(&w.matvec(x), y)).sum::<f64>() / xs.len() as f64;
        eprintln!("[dagger] round {round}: refit in-sample cos {fitcos2:.3}");
        w.save(std::path::Path::new(&out)).unwrap();
    }
    eprintln!("[dagger] wrote {out}");
}

fn run_arm_collect(eng: &Engine, tok: &Tokenizer, ids: &[u32], plen: usize, steps: usize, arm: &Arm,
                   emb: &Emb, target_norm: f64, xs: &mut Vec<Vec<f32>>, ys: &mut Vec<Vec<f32>>) -> Run {
    let mut sess = Session::new(eng, tok);
    sess.prefill(&ids[..plen]);
    let mut fout = eng.hidden_at(0);
    let mut logits = eng.logits().to_vec();
    eng.reserve(plen + steps + 2, true);
    eng.ensure_batch(1);
    eng.set_tokens_on(0, plen, &vec![PAD; steps]);
    let mut out = Vec::with_capacity(steps);
    for t in 0..steps {
        xs.push(fout.clone());
        ys.push(emb.tnorm(ids[plen + t]));
        let e = arm.w.as_ref().unwrap().matvec(&fout);
        let e = scale_to(&e, target_norm);
        let truth = emb.tnorm(ids[plen + t]);
        let c = cos(&e, &truth);
        eng.step_batch_latent(&[(0, plen + t)], &[e], true).waitUntilCompleted();
        let lg = eng.batch_logits(0);
        fout = eng.batch_hidden_slot(0);
        let p = softmax(&lg, eng.softcap);
        let tgt = ids[plen + t + 1] as usize;
        let nll = -(p[tgt].max(1e-30) as f64).ln();
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, &x) in p.iter().take(eng.n_vocab).enumerate() { if x > best.1 { best = (i, x); } }
        let ent = inkling::swarm::entropy(&p[..eng.n_vocab]);
        out.push(StepRec { nll, hit: best.0 == tgt, ent, argmax: best.0 as u32, cos: c, nll_t: nll, guess: best.0 as u32 });
        logits = lg;
    }
    let _ = logits;
    Run { steps: out }
}

/// 2-agent latent swarm: both agents run the soft-embedding latent step in one batched dispatch,
/// their page-aligned caches are concatenated into a reader stream, then the reader answers.
fn swarm_run(args: &[String]) {
    let model = get(args, "--model", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf");
    let steps: usize = get(args, "--steps", "32").parse().unwrap();
    let topk: usize = get(args, "--topk", "256").parse().unwrap();
    let temp: f32 = get(args, "--temp", "2.0").parse().unwrap();
    let ntok: usize = get(args, "--n", "24").parse().unwrap();
    let max_ctx: usize = get(args, "--ctx", "2048").parse().unwrap();
    let eng = Engine::load_with_opts(&model, LoadOpts { max_ctx, streams: 3,
        page_budget: Some(PageBudget::from_env()), ..Default::default() });
    let tk = Tokenizer::load(&eng.g);
    let norm_w = eng.tok_norm_weights();
    let emb = Emb { g: &eng.g, t: eng.g.tensor("token_embd.weight"), norm_w };
    let target_norm = emb.mean_tnorm_norm(97);
    let problem = get(args, "--problem", "A farmer has 3 chickens that each lay 2 eggs a day. How many eggs does he collect in a week?");
    let focus = ["Work it out arithmetically, step by step.", "Restate the problem, then compute the total."];
    let pad = 199999u32;
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for f in focus.iter() {
        let text = format!("{problem}\n{f}");
        let mut ids = tk.encode(&text, true);
        while (ids.len() + steps) % 32 != 0 { ids.push(pad); }
        prompts.push(ids);
    }
    let plens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let mut fout: Vec<Vec<f32>> = Vec::new();
    let mut logits: Vec<Vec<f32>> = Vec::new();
    for i in 0..2 {
        let mut s = Session::with_stream(&eng, &tk, i);
        s.prefill(&prompts[i]);
        eng.reserve(plens[i] + steps + 2, true);
        fout.push(eng.hidden_at(0));
        logits.push(eng.logits().to_vec());
        eng.set_tokens_on(i, plens[i], &vec![pad; steps]);
    }
    eng.ensure_batch(2);
    let arm = Arm { method: Method::Soft, topk, temp, mix: Mix::Norm, ..Default::default() };
    let t0 = std::time::Instant::now();
    let mut argmax: Vec<Vec<u32>> = vec![Vec::new(), Vec::new()];
    for t in 0..steps {
        let mut vecs: Vec<Vec<f32>> = Vec::new();
        for i in 0..2 {
            let p_t = probs_t(&logits[i], eng.softcap, arm.temp);
            let mut gb = (0usize, 0f32);
            for (j, &x) in p_t.iter().enumerate() { if x > gb.1 { gb = (j, x); } }
            argmax[i].push(gb.0 as u32);
            vecs.push(soft_vector(&p_t, &emb, &arm));
        }
        eng.step_batch_latent(&[(0, plens[0] + t), (1, plens[1] + t)], &vecs, true).waitUntilCompleted();
        for i in 0..2 {
            logits[i] = eng.batch_logits(i);
            fout[i] = eng.batch_hidden_slot(i);
        }
    }
    eprintln!("[swarm] 2 agents x {steps} soft latent steps (top{topk}, T{temp}) in {:.1}s",
              t0.elapsed().as_secs_f64());
    for i in 0..2 {
        let mut v = argmax[i].clone(); v.sort_unstable(); v.dedup();
        let text: String = argmax[i].iter().map(|&t| String::from_utf8_lossy(&tk.decode_bytes(t)).into_owned()).collect();
        eprintln!("[swarm] agent {i}: {} distinct argmax, text {:?}", v.len(), text.replace('\n', " "));
    }
    let mags: Vec<(usize, usize)> = vec![(0, plens[0] + steps), (1, plens[1] + steps)];
    let bus = inkling::swarm::bus::publish(&eng, &mags, 2, 1, inkling::swarm::Aperture::Near,
                                           inkling::swarm::Publish::Share);
    let p0 = bus.pages * 32;
    let instr = tk.encode(&format!("Use the reasoning above. Question: {problem}\nAnswer with the number only.\n"), true);
    let control = {
        eng.reset_stream(2);
        let mut s = Session::with_stream(&eng, &tk, 2);
        s.prefill(&instr);
        inkling::swarm::reader_decode(&eng, 2, instr.len(), ntok)
    };
    inkling::swarm::reader_prefill(&eng, 2, &instr, p0, 0);
    let bus_tokens = inkling::swarm::reader_decode(&eng, 2, p0 + instr.len(), ntok);
    let txt = |v: &[u32]| -> String { v.iter().map(|&t| String::from_utf8_lossy(&tk.decode_bytes(t)).into_owned()).collect::<String>().replace('\n', " ") };
    eprintln!("[swarm] bus {} pages ({} tok), p0 {p0}", bus.pages, bus.pages * 32);
    eprintln!("[swarm] control (no bus): {:?}", txt(&control));
    eprintln!("[swarm] reader (2-agent bus): {:?}", txt(&bus_tokens));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "cap" => cap(&args),
        "roll" => roll(&args),
        "dagger" => dagger(&args),
        "swarm" => swarm_run(&args),
        _ => {
            eprintln!("usage: latentstep <cap|roll|dagger> [args]");
            std::process::exit(2);
        }
    }
}
