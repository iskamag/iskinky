//! Latent agent swarms (SwarmEvolve, arXiv:2611.08483) on the paged-K/V engine.
//!
//! A swarm is a set of ordinary streams. Each agent runs `steps` latent steps: one position is
//! appended per step, its input is `gamma * W_a h / ||W_a h||` from the agent's own last hidden
//! state (`ar.fout`, the vector the LM head consumes), injected through the latent-input path
//! instead of a token. Nothing is decoded. The agent caches are then published into one reader's
//! page table as a plain logical concatenation (`bus`), the reader's own instruction is prefilled
//! *after* the bus at `p0 = 32 * bus_pages`, and the reader decodes text. The model is NoPE, so a
//! concatenated bus needs no key rotation and no new attention kernel.
//!
//! Layout: `fit` (offline `W_a` + `gamma`), `latent` (the latent step vector), `novelty` (the
//! swarm's farthest-point filter), `bus` (publish/release page tables), and the driver below.

pub mod bus;
pub mod fit;
pub mod latent;
pub mod novelty;

pub use bus::{Aperture, Mounted, Publish};
pub use fit::Wa;
pub use latent::Inject;

use crate::engine::{Engine, PackedSeg, PrefillOpts};
use crate::paged::KV_BLK;

/// Everything that parameterizes a swarm, so no shape is baked into the driver.
#[derive(Clone, Copy, Debug)]
pub struct SwarmCfg {
    /// agents (= streams, before the reader)
    pub agents: usize,
    /// latent steps per agent (the paper's 40; the cache is page-aligned around this)
    pub steps: usize,
    /// pad each agent's prompt with `pad_token` until `prompt + steps` is a whole number of pages:
    /// a partial last page cannot be masked and would be read as real keys
    pub page_align: bool,
    pub pad_token: u32,
    pub aperture: Aperture,
    pub inject: Inject,
    /// novelty keep count, `0` = keep every agent
    pub novelty_k: usize,
    /// page duplication (softmax-mass gain): map each agent's pages `gain` times
    pub gain: usize,
    pub publish: Publish,
}

impl Default for SwarmCfg {
    fn default() -> Self {
        SwarmCfg { agents: 4, steps: 32, page_align: true, pad_token: 0, aperture: Aperture::Near,
                   inject: Inject::NormTok, novelty_k: 0, gain: 1, publish: Publish::Share }
    }
}

impl SwarmCfg {
    /// Logical pages one agent publishes.
    pub fn pages_per_agent(&self, n_past: usize) -> usize {
        assert_eq!(n_past % KV_BLK, 0, "agent cache of {n_past} tokens is not page aligned");
        n_past / KV_BLK
    }
}

/// One agent's latent trajectory: `hidden[t]` is the LM-head input after step `t` (`hidden[0]` is
/// the prompt's last token), and the per-step next-token diagnostics when `probe` was on.
pub struct AgentTrace {
    pub stream: usize,
    pub prompt_len: usize,
    pub n_past: usize,
    pub hidden: Vec<Vec<f32>>,
    pub argmax: Vec<u32>,
    pub entropy: Vec<f32>,
    pub probs: Vec<Vec<f32>>,
}

impl AgentTrace {
    pub fn mean_hidden(&self) -> Vec<f32> {
        novelty::mean_hidden(&self.hidden[1..])
    }
}

/// softmax over the softcapped logits, the way the sampler reads them
pub fn softmax(logits: &[f32], softcap: f32) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    let sc = |x: f32| if softcap > 0.0 { (x / softcap).tanh() * softcap } else { x };
    for &x in logits { m = m.max(sc(x)); }
    let mut sum = 0.0f64;
    let mut p: Vec<f32> = logits.iter().map(|&x| { let e = (sc(x) - m).exp(); sum += e as f64; e }).collect();
    for x in &mut p { *x = (*x as f64 / sum) as f32; }
    p
}

pub fn entropy(p: &[f32]) -> f32 {
    let mut h = 0.0f64;
    for &x in p { if x > 0.0 { h -= (x as f64) * (x as f64).ln(); } }
    h as f32
}

pub fn kld(p: &[f32], q: &[f32]) -> f32 {
    let mut s = 0.0f64;
    for (&a, &b) in p.iter().zip(q) { if a > 0.0 { s += (a as f64) * ((a as f64) / (b.max(1e-30) as f64)).ln(); } }
    s as f32
}

pub fn argmax_of(p: &[f32]) -> u32 {
    let mut b = (0usize, f32::NEG_INFINITY);
    for (i, &x) in p.iter().enumerate() { if x > b.1 { b = (i, x); } }
    b.0 as u32
}

/// Pad `prompt` so that `prompt + steps` is a whole number of pages (`page_align`).
pub fn aligned(prompt: &[u32], steps: usize, align: bool, pad: u32) -> Vec<u32> {
    let mut t = prompt.to_vec();
    if align { while (t.len() + steps) % KV_BLK != 0 { t.push(pad); } }
    t
}

/// Prefill every agent's prompt, packed into as few batched forward passes as the chunk allows,
/// and return each agent's first latent-step input (`h_0`).
pub fn prefill_agents(eng: &Engine, prompts: &[Vec<u32>], chunk: usize) -> Vec<Vec<f32>> {
    let n = prompts.len();
    assert!(n >= 1);
    for (i, p) in prompts.iter().enumerate() { assert!(!p.is_empty(), "agent {i} has an empty prompt"); }
    let chunk = chunk.max(1).min(eng.chunk);
    for i in 0..n { eng.set_tokens_on(i, 0, &prompts[i]); }
    let mut off = vec![0usize; n];
    let mut h0: Vec<Option<Vec<f32>>> = vec![None; n];
    while h0.iter().any(|x| x.is_none()) {
        let mut segs: Vec<PackedSeg> = Vec::new();
        let mut used = 0usize;
        for i in 0..n {
            if h0[i].is_some() { continue; }
            let rem = prompts[i].len() - off[i];
            if rem == 0 { continue; }
            let take = rem.min(chunk - used);
            if take == 0 { continue; }
            let done = take == rem;
            segs.push(PackedSeg { seq: i, p0: off[i], len: take, want_logits: done,
                                  sample: Default::default(), swa_min_kpos: 0 });
            used += take;
            if used >= chunk { break; }
        }
        assert!(used > 0, "packed prefill made no progress");
        eng.ensure_batch(used);
        let hs = if segs.iter().any(|s| s.want_logits) {
            eng.prefill_packed_hidden(&segs)
        } else {
            eng.prefill_packed(&segs).waitUntilCompleted();
            vec![None; segs.len()]
        };
        for (si, s) in segs.iter().enumerate() {
            off[s.seq] += s.len;
            if let Some(h) = &hs[si] { h0[s.seq] = Some(h.clone()); }
        }
    }
    h0.into_iter().map(|h| h.unwrap()).collect()
}

/// Run the latent phase for all agents in lockstep, one batched decode per step. `traces` must
/// already contain `hidden[0] = h_0`; `plens[i]` is agent `i`'s prompt length. `probe` also reads
/// and scores every stream's next-token distribution (explicit measurement only).
pub fn run_latent(eng: &Engine, traces: &mut [AgentTrace], plens: &[usize], wa: Option<&Wa>,
                  cfg: &SwarmCfg, norm_w: &[f32], eps: f32, probe: bool) {
    let n = traces.len();
    assert_eq!(n, plens.len());
    for i in 0..n {
        eng.set_tokens_on(i, plens[i], &vec![cfg.pad_token; cfg.steps]);
    }
    for t in 0..cfg.steps {
        let vecs: Vec<Vec<f32>> = (0..n)
            .map(|i| latent::latent_input(wa, &traces[i].hidden[t], cfg.inject, norm_w, eps))
            .collect();
        let items: Vec<(usize, usize)> = (0..n).map(|i| (i, plens[i] + t)).collect();
        eng.step_batch_latent(&items, &vecs, probe).waitUntilCompleted();
        for i in 0..n {
            traces[i].hidden.push(eng.batch_hidden_slot(i));
            if probe {
                let lg = eng.batch_logits(i);
                let p = softmax(&lg, eng.softcap);
                traces[i].argmax.push(argmax_of(&p));
                traces[i].entropy.push(entropy(&p));
                traces[i].probs.push(p);
            }
        }
    }
}

/// Prefill the reader's own text after the bus and return the next-token argmax.
pub fn reader_prefill(eng: &Engine, reader: usize, toks: &[u32], p0: usize, min_kpos: usize) -> u32 {
    eng.reserve(p0 + toks.len() + 2, true);
    eng.ensure_batch(toks.len().min(eng.chunk));
    eng.set_tokens_on(reader, p0, toks);
    let opts = PrefillOpts { skip_full_kv_write: false, skip_swa_kv_write: false, swa_min_kpos: min_kpos };
    let mut at = 0usize;
    let mut last = None;
    while at < toks.len() {
        let t = (toks.len() - at).min(eng.chunk);
        let cb = eng.gpu.cmd();
        eng.encode_prefill_ex(reader, &cb, p0 + at, t, at + t == toks.len(), true, opts);
        cb.commit();
        last = Some(cb);
        at += t;
    }
    if let Some(cb) = last { cb.waitUntilCompleted(); }
    eng.paged_finish_prefill_on(reader);
    eng.token_at_on(reader, p0 + toks.len())
}

/// Greedy-decode `n` tokens from `pos`; the returned vector starts with the prefill's own argmax.
pub fn reader_decode(eng: &Engine, reader: usize, pos: usize, n: usize) -> Vec<u32> {
    let mut pos = pos;
    let mut out = vec![eng.token_at_on(reader, pos)];
    for _ in 1..n {
        if pos + 1 >= eng.max_ctx { break; }
        let tok = *out.last().unwrap();
        eng.set_tokens_on(reader, pos, &[tok]);
        eng.step_on(reader, pos, true, true).waitUntilCompleted();
        pos += 1;
        out.push(eng.token_at_on(reader, pos));
    }
    out
}
