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

pub use bus::{Aperture, BusLayout, Mounted, Publish, Source};
pub use fit::Wa;
pub use latent::Inject;

use crate::engine::{Engine, PackedSeg};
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
    pub agent_mode: AgentMode,
    /// novelty keep count, `0` = keep every agent
    pub novelty_k: usize,
    /// page duplication (softmax-mass gain): map each agent's pages `gain` times
    pub gain: usize,
    pub publish: Publish,
}

impl Default for SwarmCfg {
    fn default() -> Self {
        SwarmCfg { agents: 4, steps: 32, page_align: true, pad_token: 0, aperture: Aperture::Near,
                   inject: Inject::NormTok, agent_mode: AgentMode::Latent, novelty_k: 0, gain: 1,
                   publish: Publish::Share }
    }
}

impl SwarmCfg {
    /// Logical pages one agent publishes.
    pub fn pages_per_agent(&self, n_past: usize) -> usize {
        assert_eq!(n_past % KV_BLK, 0, "agent cache of {n_past} tokens is not page aligned");
        n_past / KV_BLK
    }
}

/// How agents produce their published context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentMode {
    /// the paper's latent step (text-mode is the primary arm on this checkpoint)
    Latent,
    /// ordinary greedy text CoT: the agent's decoded tokens are part of its published cache
    Text,
}

impl AgentMode {
    pub fn parse(s: &str) -> Option<AgentMode> {
        match s.to_ascii_lowercase().as_str() {
            "latent" => Some(AgentMode::Latent),
            "text" => Some(AgentMode::Text),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str { match self { AgentMode::Latent => "latent", AgentMode::Text => "text" } }
}

/// One agent's trajectory: `hidden[t]` is the LM-head input after step `t` (`hidden[0]` is the
/// prompt's last token), and the per-step next-token diagnostics when `probe` was on.
pub struct AgentTrace {
    pub stream: usize,
    pub prompt_len: usize,
    pub n_past: usize,
    /// the exact token sequence its cache holds (`prompt ++ steps`), so the bus publishes by content
    pub tokens: Vec<u32>,
    pub hidden: Vec<Vec<f32>>,
    pub argmax: Vec<u32>,
    pub entropy: Vec<f32>,
    pub probs: Vec<Vec<f32>>,
    /// decoded text tokens for `AgentMode::Text` (empty for latent agents)
    pub text: Vec<u32>,
}

impl AgentTrace {
    /// `h0` is the prompt's last hidden state (`prefill_agents`); the step tokens start as `pad`.
    pub fn new(stream: usize, prompt: &[u32], steps: usize, h0: Vec<f32>, pad: u32) -> AgentTrace {
        let mut tokens = prompt.to_vec();
        tokens.resize(prompt.len() + steps, pad);
        AgentTrace { stream, prompt_len: prompt.len(), n_past: prompt.len() + steps, tokens,
                     hidden: vec![h0], argmax: Vec::new(), entropy: Vec::new(), probs: Vec::new(), text: Vec::new() }
    }

    pub fn mean_hidden(&self) -> Vec<f32> {
        novelty::mean_hidden(&self.hidden[1..])
    }

    pub fn source(&self) -> Source<'_> { Source::new(self.stream, self.n_past, &self.tokens) }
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
    prefill_agents_seed(eng, prompts, chunk, false).0
}

/// Like `prefill_agents`, optionally also returning every agent's prompt-final logits (soft step 0).
pub fn prefill_agents_seed(eng: &Engine, prompts: &[Vec<u32>], chunk: usize, want_logits: bool)
    -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = prompts.len();
    assert!(n >= 1);
    for (i, p) in prompts.iter().enumerate() { assert!(!p.is_empty(), "agent {i} has an empty prompt"); }
    let chunk = chunk.max(1).min(eng.chunk);
    for i in 0..n { eng.set_tokens_on(i, 0, &prompts[i]); }
    let mut off = vec![0usize; n];
    let mut h0: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; n];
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
            if want_logits { eng.prefill_packed_hidden_logits(&segs) } else {
                eng.prefill_packed_hidden(&segs).into_iter().map(|x| x.map(|h| (h, Vec::new()))).collect()
            }
        } else {
            eng.prefill_packed(&segs).waitUntilCompleted();
            vec![None; segs.len()]
        };
        for (si, s) in segs.iter().enumerate() {
            off[s.seq] += s.len;
            if let Some(h) = &hs[si] { h0[s.seq] = Some(h.clone()); }
        }
    }
    let mut hs = Vec::with_capacity(n);
    let mut ls = Vec::with_capacity(n);
    for h in h0 { let (a, b) = h.unwrap(); hs.push(a); ls.push(b); }
    (hs, ls)
}

/// Run the latent phase for all agents in lockstep, one batched decode per step. `traces` must
/// already contain `hidden[0] = h_0`; `plens[i]` is agent `i`'s prompt length. `probe` also reads
/// and scores every stream's next-token distribution (explicit measurement only).
pub fn run_latent(eng: &Engine, traces: &mut [AgentTrace], plens: &[usize], wa: Option<&Wa>,
                  cfg: &SwarmCfg, norm_w: &[f32], eps: f32, probe: bool) {
    let n = traces.len();
    assert_eq!(n, plens.len());
    for i in 0..n {
        assert_eq!(traces[i].stream, i, "agent traces must be in stream order");
        assert_eq!(traces[i].prompt_len, plens[i], "agent {i} prompt length disagrees with its trace");
        assert_eq!(traces[i].tokens.len(), plens[i] + cfg.steps, "agent {i} token vector must be prompt + steps");
        eng.set_tokens_on(i, plens[i], &traces[i].tokens[plens[i]..]);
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

/// Soft-embedding latent rollout: each step mixes the model's own next-token distribution
/// (top-k, temperature 2) in the normed embedding dictionary. `seed_logits[i]` is agent `i`'s
/// distribution after the prompt (prefill with `prefill_agents_seed(..., true)`).
pub fn run_latent_soft(eng: &Engine, traces: &mut [AgentTrace], plens: &[usize],
                       seed_logits: &[Vec<f32>], cfg: &SwarmCfg, norm_w: &[f32], eps: f32,
                       probe: bool, scfg: &latent::SoftCfg, wa: Option<&Wa>) {
    let n = traces.len();
    assert_eq!(n, plens.len());
    assert_eq!(n, seed_logits.len());
    assert!(cfg.steps >= 1);
    for i in 0..n {
        assert_eq!(traces[i].stream, i, "agent traces must be in stream order");
        assert_eq!(traces[i].prompt_len, plens[i], "agent {i} prompt length disagrees with its trace");
        assert_eq!(traces[i].tokens.len(), plens[i] + cfg.steps, "agent {i} token vector must be prompt + steps");
        eng.set_tokens_on(i, plens[i], &traces[i].tokens[plens[i]..]);
    }
    let mut prev: Vec<Vec<(u32, f32)>> = seed_logits.iter()
        .map(|l| latent::topk_soft(l, eng.softcap, scfg.temp, scfg.top_k)).collect();
    for t in 0..cfg.steps {
        let vecs: Vec<Vec<f32>> = (0..n)
            .map(|i| latent::soft_input(eng, &prev[i], &traces[i].hidden[t], wa, norm_w, eps, scfg))
            .collect();
        let items: Vec<(usize, usize)> = (0..n).map(|i| (i, plens[i] + t)).collect();
        eng.step_batch_latent(&items, &vecs, true).waitUntilCompleted();
        for i in 0..n {
            traces[i].hidden.push(eng.batch_hidden_slot(i));
            let lg = eng.batch_logits(i);
            prev[i] = latent::topk_soft(&lg, eng.softcap, scfg.temp, scfg.top_k);
            if probe {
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
    crate::shared_kv::prefill_stream(eng, reader, toks, p0, min_kpos);
    eng.token_at_on(reader, p0 + toks.len())
}

/// Greedy-decode `n` tokens from `pos`; the returned vector starts with the prefill's own argmax.
pub fn reader_decode(eng: &Engine, reader: usize, pos: usize, n: usize) -> Vec<u32> {
    crate::shared_kv::decode_stream(eng, reader, pos, n)
}

/// Run the text-mode swarm: each agent appends ordinary greedy tokens after its prompt, one batched
/// decode per step, and records its LM-head input for the selection arms. Nothing is injected and
/// nothing is decoded through the bus: the agent caches ARE the communication.
pub fn run_text_agents(eng: &Engine, traces: &mut [AgentTrace], plens: &[usize], steps: usize) {
    let n = traces.len();
    assert_eq!(n, plens.len());
    assert!(steps >= 1);
    // the prefill's own argmax is the first generated token
    for i in 0..n {
        assert_eq!(traces[i].stream, i, "agent traces must be in stream order");
        assert_eq!(traces[i].tokens.len(), plens[i] + steps, "agent {i} token vector must be prompt + steps");
        traces[i].text.push(eng.token_at_on(i, plens[i]));
        traces[i].tokens[plens[i]] = traces[i].text[0];
    }
    for t in 0..steps {
        for i in 0..n { eng.set_tokens_on(i, plens[i] + t, &[traces[i].text[t]]); }
        let items: Vec<(usize, usize)> = (0..n).map(|i| (i, plens[i] + t)).collect();
        eng.step_batch_argmax_hidden(&items).waitUntilCompleted();
        for i in 0..n {
            traces[i].hidden.push(eng.batch_hidden_slot(i));
            if t + 1 < steps {
                let next = eng.token_at_on(i, plens[i] + t + 1);
                traces[i].text.push(next);
                traces[i].tokens[plens[i] + t + 1] = next;
            }
        }
    }
}
