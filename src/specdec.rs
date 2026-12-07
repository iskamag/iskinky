//! Lossless speculative decoding for `inkling2_loop`:
//! - Zero-cost prompt/n-gram lookup proposer (`PromptLookup`)
//! - Greedy exact acceptance and lossless rejection sampling
//! - Telemetry counters (`SpecStats`)
//!
//! Verification runs via `Engine::verify_batch` (reusing the Phase 3b batched-decode GEMV/MoE
//! kernels with sequential 4-tap convs across the verify block) + exact 48-slot conv-state
//! rollback (`k_spec_cs_restore`).

use std::collections::HashMap;

use crate::sampler::Sampler;

/// Maximum single-stream / GEMV verify block size (`1` committed input token + up to `7` drafts = `8`, matching `MVB_MAX_NT`).
pub const SPEC_MAX_VERIFY: usize = 8;

/// Maximum packed multi-stream wide tiled-GEMM verify tokens across up to `MAX_BATCH` (64) streams
/// (fits inside `BArena` dead Phase 1 + `b.sk` `--loop-cd` scratch even at `kvb = 1` with 0 extra VRAM!).
pub const SPEC_MAX_VERIFY_WIDE: usize = 160;

/// Loop-skipping self-speculation mode (0 MiB extra model weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecLoopMode {
    /// Disabled.
    Off,
    /// Draft with 1 loop pass: `Prelude (6L) -> Pass 2 KV slots (12L, no-msg) -> Tail (6L)` (24L total, no loopcd; reuses Prelude in verify).
    L2t,
    /// Draft with 2 loop passes: `Prelude -> Loop 0 -> Loop 2 -> Tail` (36L total, no Loop 1, no loopcd; reuses Prelude + Loop 0 in verify).
    L02,
    /// Draft with 1 loop pass: `Prelude -> Loop 0 -> Tail` (24L total, no loopcd; reuses Prelude + Loop 0 + Contrast Tail in verify).
    L0,
}

/// Speculative decoding configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecCfg {
    /// Maximum number of prompt/n-gram lookup draft tokens per verify step (`1..=7`, 0 = off).
    pub max_draft: usize,
    /// Minimum n-gram suffix length to match in history (default 3).
    pub min_ngram: usize,
    /// Maximum n-gram suffix length to try first (default 6).
    pub max_ngram: usize,
    /// Zero-VRAM loop-skipping self-speculation mode (`Off`, `L2t`, `L02`, or `L0`).
    pub loop_mode: SpecLoopMode,
    /// Number of draft tokens per `--spec-loop` round (`1..=7`, 0 = off).
    pub loop_draft: usize,
}

impl Default for SpecCfg {
    fn default() -> Self {
        Self { max_draft: 0, min_ngram: 3, max_ngram: 6, loop_mode: SpecLoopMode::Off, loop_draft: 0 }
    }
}

impl SpecCfg {
    pub fn enabled(&self) -> bool { self.max_draft > 0 || self.loop_enabled() }

    pub fn loop_enabled(&self) -> bool {
        self.loop_mode != SpecLoopMode::Off && self.loop_draft > 0
    }

    pub fn lookup(max_draft: usize) -> Self {
        Self {
            max_draft: max_draft.min(SPEC_MAX_VERIFY - 1),
            min_ngram: 3,
            max_ngram: 6,
            loop_mode: SpecLoopMode::Off,
            loop_draft: 0,
        }
    }

    pub fn with_loop(mut self, mode: SpecLoopMode, k: usize) -> Self {
        self.loop_mode = mode;
        self.loop_draft = k.min(SPEC_MAX_VERIFY - 1);
        self
    }
}

/// Cumulative speculative decoding telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    /// Total verify rounds launched (each verified `1 + d` tokens in one batched pass).
    pub verify_rounds: usize,
    /// Total single-token fallback steps (when proposer found no match).
    pub fallback_steps: usize,
    /// Total draft tokens proposed across all verify rounds.
    pub draft_proposed: usize,
    /// Total draft tokens accepted across all verify rounds.
    pub draft_accepted: usize,
    /// Total tokens emitted via speculative verify (accepted drafts + bonus/correction tokens).
    pub verify_emitted: usize,
}

impl SpecStats {
    pub fn accept_rate(&self) -> f64 {
        if self.draft_proposed == 0 { 0.0 } else { self.draft_accepted as f64 / self.draft_proposed as f64 }
    }

    pub fn mean_emitted_per_verify(&self) -> f64 {
        if self.verify_rounds == 0 { 0.0 } else { self.verify_emitted as f64 / self.verify_rounds as f64 }
    }
}

/// Zero-cost prompt/n-gram lookup proposer.
/// Searches `history` backward (most recent match wins, longest n-gram first from `max_ngram` down
/// to `min_ngram`) and returns up to `cfg.max_draft` continuation tokens.
pub fn propose_ngram(history: &[u32], cfg: SpecCfg, max_allowed: usize) -> Vec<u32> {
    let want = cfg.max_draft.min(SPEC_MAX_VERIFY - 1).min(max_allowed);
    if want == 0 || history.len() < cfg.min_ngram + 1 {
        return Vec::new();
    }
    let hi_n = cfg.max_ngram.min(history.len() - 1);
    let lo_n = cfg.min_ngram.max(1);
    for n in (lo_n..=hi_n).rev() {
        let needle = &history[history.len() - n..];
        // Need at least 1 continuation token after the matched n-gram, and match must start strictly before needle.
        let max_start = history.len() - n - 1;
        for start in (0..=max_start).rev() {
            if &history[start..start + n] == needle {
                let avail = history.len() - (start + n);
                let take = avail.min(want);
                return history[start + n..start + n + take].to_vec();
            }
        }
    }
    Vec::new()
}

/// Greedy verification of `drafts` against `target_argmax` (`target_argmax.len() == drafts.len() + 1`).
///
/// `target_argmax[0]` is the model's prediction after the committed token (`pos`),
/// `target_argmax[k]` is the model's prediction after `drafts[k - 1]`.
///
/// Returns `(emitted_tokens, n_drafts_accepted, n_committed_inputs)`:
/// - `emitted_tokens`: `1..=drafts.len() + 1` tokens in exact generation order (longest accepted
///   prefix of `drafts` followed by the first mismatching/bonus target token).
/// - `n_drafts_accepted`: `0..=drafts.len()` (`emitted_tokens.len() - 1`).
/// - `n_committed_inputs`: `n_drafts_accepted + 1` (number of verify-block positions whose KV/CS
///   must be kept; the last emitted token is the new pending token not yet fed into the model).
pub fn verify_greedy(drafts: &[u32], target_argmax: &[u32]) -> (Vec<u32>, usize, usize) {
    assert_eq!(target_argmax.len(), drafts.len() + 1, "target_argmax length mismatch");
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        let t = target_argmax[i];
        emitted.push(t);
        if t == d {
            accepted += 1;
        } else {
            return (emitted, accepted, accepted + 1);
        }
    }
    // All `drafts.len()` drafts matched; emit the bonus target token from the final verify position!
    emitted.push(target_argmax[drafts.len()]);
    (emitted, accepted, accepted + 1)
}

/// Lossless rejection sampling verification for deterministic (one-hot) drafts such as prompt lookup.
///
/// For a deterministic draft `d` (`q(d) = 1`, `q(x != d) = 0`), standard speculative rejection
/// sampling accepts `d` with probability `p(d)` (where `p` is the target probability distribution
/// after softcap, temperature, top-k, and top-p); on rejection it resamples from the exact residual
/// `norm(max(0, p - q)) = p(x | x != d)`, which preserves the exact target distribution `p`!
///
/// Returns `(emitted_tokens, n_drafts_accepted, n_committed_inputs)`.
pub fn verify_rejection_deterministic(
    drafts: &[u32],
    target_logits: &[&[f32]],
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    assert_eq!(target_logits.len(), drafts.len() + 1, "target_logits length mismatch");
    verify_rejection_deterministic_lazy(drafts, |i| target_logits[i].to_vec(), sampler)
}

/// Lazy variant of `verify_rejection_deterministic`: only pulls `get_logits(i)` over PCIe for
/// slots actually tested (stops immediately on first rejection instead of pulling all `K + 1` rows).
pub fn verify_rejection_deterministic_lazy<F: FnMut(usize) -> Vec<f32>>(
    drafts: &[u32],
    get_logits: F,
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    verify_rejection_deterministic_rows(drafts, get_logits, sampler)
}

/// `verify_rejection_deterministic_lazy`, named for the one-row-per-slice arena it usually reads
/// (`get_logits(k)` is row `k` of the round); the closure may be shared with a caller that needs a
/// row's logits again (e.g. `--logits-dump`).
pub fn verify_rejection_deterministic_rows<F: FnMut(usize) -> Vec<f32>>(
    drafts: &[u32],
    mut get_logits: F,
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    if sampler.greedy() {
        let am: Vec<u32> = (0..=drafts.len()).map(|i| {
            let lg = get_logits(i);
            lg.iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx as u32)
        }).collect();
        return verify_greedy(drafts, &am);
    }
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        let lg = get_logits(i);
        let t = sampler.sample(&lg);
        emitted.push(t);
        if t == d {
            accepted += 1;
        } else {
            return (emitted, accepted, accepted + 1);
        }
    }
    let lg_bonus = get_logits(drafts.len());
    let bonus = sampler.sample(&lg_bonus);
    emitted.push(bonus);
    (emitted, accepted, accepted + 1)
}

/// Sparse top-K draft probability distribution `q` (for lossless stochastic rejection sampling).
#[derive(Clone, Debug)]
pub struct DraftDist {
    pub probs: Vec<(u32, f32)>,
}

impl DraftDist {
    pub fn prob_of(&self, tok: u32) -> f32 {
        for &(id, p) in &self.probs {
            if id == tok { return p; }
        }
        0.0
    }
}

/// Lossless Leviathan/Chen rejection sampling for stochastic drafts `d_i ~ q_i` against target
/// logits `target_logits[0..=K]`.
///
/// Accepts draft `d_i` with probability `min(1, p_i(d_i) / q_i(d_i))`, where `p_i` is the exact
/// target distribution after softcap/temp/top-k/top-p. On first rejection, resamples from the exact
/// residual distribution `norm(max(0, p_i - q_i))` — mathematically identical to sampling from `p_i`!
pub fn verify_rejection_stochastic(
    drafts: &[u32],
    draft_q: &[DraftDist],
    target_logits: &[&[f32]],
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    assert_eq!(drafts.len(), draft_q.len(), "drafts/draft_q length mismatch");
    assert_eq!(target_logits.len(), drafts.len() + 1, "target_logits length mismatch");
    verify_rejection_stochastic_lazy(drafts, draft_q, |i| target_logits[i].to_vec(), sampler)
}

/// Lazy variant of `verify_rejection_stochastic`: only pulls `get_logits(i)` over PCIe for slots
/// actually tested, stopping immediately on the first rejection.
pub fn verify_rejection_stochastic_lazy<F: FnMut(usize) -> Vec<f32>>(
    drafts: &[u32],
    draft_q: &[DraftDist],
    get_logits: F,
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    verify_rejection_stochastic_rows(drafts, draft_q, get_logits, |_, _| {}, sampler)
}

/// `verify_rejection_stochastic_lazy` with the failed draft's own acceptance draw handed to
/// `replay` as `(draft index, u)` (before the sampler's residual pick): a replay sampler
/// `force_u`'d with it and given row `i`'s logits reproduces the token that was emitted.
pub fn verify_rejection_stochastic_rows<F, R>(
    drafts: &[u32],
    draft_q: &[DraftDist],
    mut get_logits: F,
    mut replay: R,
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize)
where
    F: FnMut(usize) -> Vec<f32>,
    R: FnMut(usize, f32),
{
    assert_eq!(drafts.len(), draft_q.len(), "drafts/draft_q length mismatch");
    if sampler.greedy() {
        let am: Vec<u32> = (0..=drafts.len()).map(|i| {
            let lg = get_logits(i);
            lg.iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx as u32)
        }).collect();
        return verify_greedy(drafts, &am);
    }

    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        let lg = get_logits(i);
        let p_dist = sampler.probs(&lg);
        let p_d = p_dist.iter().find(|&&(id, _)| id == d).map_or(0.0f32, |&(_, p)| p);
        let q_d = draft_q[i].prob_of(d);
        let accept_prob = if q_d > 0.0 { (p_d / q_d).min(1.0) } else if p_d > 0.0 { 1.0 } else { 0.0 };
        let u = sampler.next_u01() as f32;
        if u < accept_prob {
            emitted.push(d);
            accepted += 1;
        } else {
            replay(i, u);
            // Exact residual sampling: norm(max(0, p(x) - q(x))).
            let mut resid: Vec<(u32, f32)> = Vec::with_capacity(p_dist.len());
            let mut sum = 0.0f64;
            for &(id, p) in &p_dist {
                let r = (p - draft_q[i].prob_of(id)).max(0.0);
                if r > 0.0 {
                    resid.push((id, r));
                    sum += r as f64;
                }
            }
            let tok = if sum > 0.0 {
                let mut r_u = sampler.next_u01() * sum;
                let mut picked = resid[0].0;
                for &(id, r) in &resid {
                    r_u -= r as f64;
                    if r_u <= 0.0 {
                        picked = id;
                        break;
                    }
                }
                picked
            } else {
                sampler.sample(&lg)
            };
            emitted.push(tok);
            return (emitted, accepted, accepted + 1);
        }
    }
    let lg_bonus = get_logits(drafts.len());
    let bonus = sampler.sample(&lg_bonus);
    emitted.push(bonus);
    (emitted, accepted, accepted + 1)
}

/// Top-K variant of `verify_rejection_deterministic_rows`: operates on GPU-extracted sorted
/// `(logit, token_id)` top-K slices (`K <= 128`), avoiding full-vocab PCIe D2H copies.
pub fn verify_rejection_deterministic_topk(
    drafts: &[u32],
    topk_rows: &[Vec<(f32, u32)>],
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    assert_eq!(topk_rows.len(), drafts.len() + 1, "topk_rows length mismatch");
    if sampler.greedy() {
        let am: Vec<u32> = topk_rows.iter().map(|r| r.first().map_or(0, |&(_, id)| id)).collect();
        return verify_greedy(drafts, &am);
    }
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        let t = sampler.sample_from_topk(&topk_rows[i]);
        emitted.push(t);
        if t == d {
            accepted += 1;
        } else {
            return (emitted, accepted, accepted + 1);
        }
    }
    let bonus = sampler.sample_from_topk(&topk_rows[drafts.len()]);
    emitted.push(bonus);
    (emitted, accepted, accepted + 1)
}

/// Top-K variant of `verify_rejection_stochastic_rows`: exact lossless Leviathan/Chen rejection
/// sampling over GPU-extracted sorted `(logit, token_id)` top-K slices (`K <= 128`), bit-identical
/// to `verify_rejection_stochastic` when `sampler.top_k <= 128`.
pub fn verify_rejection_stochastic_topk(
    drafts: &[u32],
    draft_q: &[DraftDist],
    topk_rows: &[Vec<(f32, u32)>],
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
    assert_eq!(drafts.len(), draft_q.len(), "drafts/draft_q length mismatch");
    assert_eq!(topk_rows.len(), drafts.len() + 1, "topk_rows length mismatch");
    if sampler.greedy() {
        let am: Vec<u32> = topk_rows.iter().map(|r| r.first().map_or(0, |&(_, id)| id)).collect();
        return verify_greedy(drafts, &am);
    }
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        let p_dist = sampler.probs_from_topk(&topk_rows[i]);
        let p_d = p_dist.iter().find(|&&(id, _)| id == d).map_or(0.0f32, |&(_, p)| p);
        let q_d = draft_q[i].prob_of(d);
        let accept_prob = if q_d > 0.0 { (p_d / q_d).min(1.0) } else if p_d > 0.0 { 1.0 } else { 0.0 };
        let u = sampler.next_u01() as f32;
        if u < accept_prob {
            emitted.push(d);
            accepted += 1;
        } else {
            let mut resid: Vec<(u32, f32)> = Vec::with_capacity(p_dist.len());
            let mut sum = 0.0f64;
            for &(id, p) in &p_dist {
                let r = (p - draft_q[i].prob_of(id)).max(0.0);
                if r > 0.0 {
                    resid.push((id, r));
                    sum += r as f64;
                }
            }
            let tok = if sum > 0.0 {
                let mut r_u = sampler.next_u01() * sum;
                let mut picked = resid[0].0;
                for &(id, r) in &resid {
                    r_u -= r as f64;
                    if r_u <= 0.0 {
                        picked = id;
                        break;
                    }
                }
                picked
            } else {
                sampler.sample_from_topk(&topk_rows[i])
            };
            emitted.push(tok);
            return (emitted, accepted, accepted + 1);
        }
    }
    let bonus = sampler.sample_from_topk(&topk_rows[drafts.len()]);
    emitted.push(bonus);
    (emitted, accepted, accepted + 1)
}

// ============================================================================
// O(1) Dual Suffix Automaton Drafter (`TokenSam` + `DualSamDrafter`)
// ============================================================================

/// Sentinel token separating distinct files / `.ikv` cartridges in a `TokenSam` corpus so
/// speculative continuations never bridge across unrelated document boundaries.
pub const SAM_BOUNDARY_SENTINEL: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: i32,
    /// End position (0-based token index in `tokens`) of the most recent occurrence reaching this state.
    end_pos: usize,
    /// Previous distinct occurrence end position (`usize::MAX` if none), used when `end_pos` is
    /// the very last token of the corpus (no continuation yet) or precedes a boundary sentinel.
    prev_end_pos: usize,
    next: HashMap<u32, usize>,
}

/// Linear-time `O(1)` amortized Suffix Automaton over a `u32` token stream.
/// Supports both an internal cursor (`step_cursor`/`propose`) and stateless external cursors
/// (`step_cursor_ext`/`propose_ext`) so many concurrent streams can share one immutable `.ikv` corpus.
#[derive(Clone, Debug)]
pub struct TokenSam {
    states: Vec<SamState>,
    tokens: Vec<u32>,
    last: usize,
    cur_state: usize,
    cur_match_len: usize,
}

impl TokenSam {
    pub fn new() -> Self {
        Self {
            states: vec![SamState {
                len: 0,
                link: -1,
                end_pos: 0,
                prev_end_pos: usize::MAX,
                next: HashMap::new(),
            }],
            tokens: Vec::new(),
            last: 0,
            cur_state: 0,
            cur_match_len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: -1,
            end_pos: 0,
            prev_end_pos: usize::MAX,
            next: HashMap::new(),
        });
        self.tokens.clear();
        self.last = 0;
        self.cur_state = 0;
        self.cur_match_len = 0;
    }

    pub fn len_tokens(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Extend the SAM corpus by one token (`O(1)` amortized).
    pub fn push_corpus_token(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);

        let cur = self.states.len();
        let new_len = self.states[self.last].len + 1;
        self.states.push(SamState {
            len: new_len,
            link: 0,
            end_pos: pos,
            prev_end_pos: usize::MAX,
            next: HashMap::new(),
        });

        let mut p = self.last as i32;
        while p >= 0 && !self.states[p as usize].next.contains_key(&tok) {
            self.states[p as usize].next.insert(tok, cur);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].next[&tok];
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p as usize].len + 1;
                self.states.push(cloned);
                while p >= 0 && self.states[p as usize].next.get(&tok).copied() == Some(q) {
                    self.states[p as usize].next.insert(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
        // Propagate most recent end_pos up suffix links so lookups prefer latest occurrences
        // while preserving `prev_end_pos` when `pos` is the live tail token with no continuation yet.
        let mut up = self.states[cur].link;
        let mut hops = 0usize;
        while up > 0 && hops < 16 {
            let st = &mut self.states[up as usize];
            if st.end_pos != pos {
                st.prev_end_pos = st.end_pos;
                st.end_pos = pos;
            }
            up = st.link;
            hops += 1;
        }
    }

    pub fn extend_corpus(&mut self, toks: &[u32]) {
        self.tokens.reserve(toks.len());
        self.states.reserve(toks.len() * 2);
        for &t in toks {
            self.push_corpus_token(t);
        }
    }

    /// Append a separate document / `.ikv` cartridge separated by `SAM_BOUNDARY_SENTINEL`.
    pub fn add_document(&mut self, toks: &[u32]) {
        if toks.is_empty() { return; }
        if !self.tokens.is_empty() {
            self.push_corpus_token(SAM_BOUNDARY_SENTINEL);
        }
        self.extend_corpus(toks);
    }

    pub fn reset_cursor(&mut self) {
        self.cur_state = 0;
        self.cur_match_len = 0;
    }

    /// Advance an external `(state, match_len)` cursor over this read-only SAM (`O(1)` amortized).
    #[inline]
    pub fn step_cursor_ext(&self, mut st: usize, mut ml: usize, tok: u32) -> (usize, usize) {
        if self.tokens.is_empty() || st >= self.states.len() {
            return (0, 0);
        }
        while st != 0 && !self.states[st].next.contains_key(&tok) {
            let link = self.states[st].link;
            if link < 0 {
                st = 0;
                ml = 0;
                break;
            }
            st = link as usize;
            ml = self.states[st].len;
        }
        if let Some(&nxt) = self.states[st].next.get(&tok) {
            (nxt, ml + 1)
        } else {
            (0, 0)
        }
    }

    pub fn step_cursor(&mut self, tok: u32) {
        let (st, ml) = self.step_cursor_ext(self.cur_state, self.cur_match_len, tok);
        self.cur_state = st;
        self.cur_match_len = ml;
    }

    /// Query continuation tokens from an external cursor `(st, ml)`, truncating at any boundary sentinel.
    /// Falls back through suffix links if the longest matched state only ends at the live corpus tail.
    pub fn propose_ext(&self, mut st: usize, mut ml: usize, min_match: usize, max_k: usize) -> Option<(usize, Vec<u32>)> {
        if ml < min_match || max_k == 0 || st >= self.states.len() {
            return None;
        }
        while st > 0 && ml >= min_match {
            let s = &self.states[st];
            for ep in [s.end_pos, s.prev_end_pos] {
                if ep == usize::MAX { continue; }
                let start = ep + 1;
                if start >= self.tokens.len() { continue; }
                let end = (start + max_k).min(self.tokens.len());
                let mut toks = self.tokens[start..end].to_vec();
                if let Some(pos) = toks.iter().position(|&t| t == SAM_BOUNDARY_SENTINEL) {
                    toks.truncate(pos);
                }
                if !toks.is_empty() {
                    return Some((ml, toks));
                }
            }
            if s.link <= 0 { break; }
            st = s.link as usize;
            ml = self.states[st].len;
        }
        None
    }

    pub fn propose(&self, min_match: usize, max_k: usize) -> Option<(usize, Vec<u32>)> {
        self.propose_ext(self.cur_state, self.cur_match_len, min_match, max_k)
    }
}

impl Default for TokenSam {
    fn default() -> Self {
        Self::new()
    }
}

/// Dual Suffix Automaton combining:
/// - `static_sam`: prompt tokens (and optional static docs),
/// - `dynamic_sam`: tokens generated so far in the current session (self-repetition, JSON/tool schemas).
#[derive(Clone, Debug)]
pub struct DualSamDrafter {
    pub static_sam: TokenSam,
    pub dynamic_sam: TokenSam,
    pub min_match: usize,
    pub max_k: usize,
}

impl DualSamDrafter {
    pub fn new(min_match: usize, max_k: usize) -> Self {
        Self {
            static_sam: TokenSam::new(),
            dynamic_sam: TokenSam::new(),
            min_match: min_match.max(1),
            max_k: max_k.clamp(1, SPEC_MAX_VERIFY - 1),
        }
    }

    pub fn from_prompt(prompt: &[u32], min_match: usize, max_k: usize) -> Self {
        let mut d = Self::new(min_match, max_k);
        d.add_static_tokens(prompt);
        let tail_start = prompt.len().saturating_sub(64);
        d.prime_cursors(&prompt[tail_start..]);
        d
    }

    pub fn add_static_tokens(&mut self, toks: &[u32]) {
        self.static_sam.add_document(toks);
    }

    pub fn prime_cursors(&mut self, tail_toks: &[u32]) {
        self.static_sam.reset_cursor();
        self.dynamic_sam.reset_cursor();
        for &t in tail_toks {
            self.static_sam.step_cursor(t);
            self.dynamic_sam.step_cursor(t);
        }
    }

    /// Commit one accepted token into both cursors + the dynamic automaton (`O(1)` amortized).
    pub fn observe_committed(&mut self, tok: u32) {
        self.static_sam.step_cursor(tok);
        self.dynamic_sam.step_cursor(tok);
        self.dynamic_sam.push_corpus_token(tok);
    }

    /// Query the best draft proposal (longest match wins; ties break in favor of `dynamic_sam`).
    pub fn propose(&self, min_match: usize, max_k: usize) -> Option<(usize, Vec<u32>)> {
        let mk = max_k.min(self.max_k);
        let mm = min_match.max(1);
        let s = self.static_sam.propose(mm, mk);
        let d = self.dynamic_sam.propose(mm, mk);
        match (s, d) {
            (Some((sl, st)), Some((dl, dt))) => {
                if dl >= sl { Some((dl, dt)) } else { Some((sl, st)) }
            }
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_sam_matches_ikv_and_respects_boundaries() {
        let mut sam = DualSamDrafter::new(3, 5);
        sam.add_static_tokens(&[10, 20, 30, 40, 50, 60, 70, 80]);
        sam.add_static_tokens(&[100, 200, 300, 400, 500]);
        sam.prime_cursors(&[10, 20, 30]);
        let (ml, toks) = sam.propose(3, 5).expect("expected 3-tok match");
        assert_eq!(ml, 3);
        assert_eq!(toks, vec![40, 50, 60, 70, 80]);

        // Never cross boundary sentinel between file 1 and file 2
        sam.prime_cursors(&[60, 70, 80]);
        assert!(sam.propose(3, 5).is_none());

        // Dynamic SAM captures self-repetition and breaks ties over static SAM
        for &t in &[10, 20, 30, 99, 98, 97, 10, 20, 30] {
            sam.observe_committed(t);
        }
        let (ml2, toks2) = sam.propose(3, 3).expect("expected dynamic match");
        assert_eq!(ml2, 3);
        assert_eq!(toks2, vec![99, 98, 97]);

        // Shared read-only external cursor over a TokenSam
        let mut shared = TokenSam::new();
        shared.add_document(&[1, 2, 3, 4, 5, 6]);
        let (mut st, mut ml) = (0usize, 0usize);
        for &t in &[1, 2, 3] { (st, ml) = shared.step_cursor_ext(st, ml, t); }
        let (ml3, toks3) = shared.propose_ext(st, ml, 3, 4).expect("external cursor match");
        assert_eq!(ml3, 3);
        assert_eq!(toks3, vec![4, 5, 6]);
    }

    #[test]
    fn ngram_prefers_longest_and_most_recent_match() {
        // History has "10 20 30" followed by [1, 2] early, and [9, 8, 7] later.
        let hist = vec![10, 20, 30, 1, 2, 99, 10, 20, 30, 9, 8, 7, 55, 10, 20, 30];
        let p = propose_ngram(&hist, SpecCfg::lookup(3), 3);
        assert_eq!(p, vec![9, 8, 7]);

        // Longer 4-gram beats shorter 3-gram even if earlier
        let hist2 = vec![5, 10, 20, 30, 42, 43, 99, 10, 20, 30, 77, 5, 10, 20, 30];
        let p2 = propose_ngram(&hist2, SpecCfg::lookup(3), 3);
        assert_eq!(p2, vec![42, 43, 99]);
    }

    #[test]
    fn greedy_verify_exact_prefix_and_bonus() {
        // Full acceptance: 3 drafts + 1 bonus = 4 emitted, 4 committed inputs
        let (em, acc, comm) = verify_greedy(&[10, 20, 30], &[10, 20, 30, 40]);
        assert_eq!((em, acc, comm), (vec![10, 20, 30, 40], 3, 4));

        // Partial acceptance: draft[0]=10 matches, draft[1]=20 != 21 -> emit [10, 21], acc=1, comm=2
        let (em, acc, comm) = verify_greedy(&[10, 20, 30], &[10, 21, 99, 99]);
        assert_eq!((em, acc, comm), (vec![10, 21], 1, 2));

        // Zero acceptance: draft[0]=10 != 11 -> emit [11], acc=0, comm=1
        let (em, acc, comm) = verify_greedy(&[10, 20], &[11, 20, 30]);
        assert_eq!((em, acc, comm), (vec![11], 0, 1));
    }

    #[test]
    fn stochastic_verify_preserves_target_distribution() {
        use crate::sampler::Sampler;
        // 1. Disjoint draft vs target: draft token 0 has p(0) ~ 0, target mass on token 2 -> always rejects and picks 2
        let dq = [DraftDist { probs: vec![(0, 1.0)] }];
        let target0 = [-100.0f32, -100.0, 10.0, -100.0];
        let target1 = [10.0f32, -100.0, -100.0, -100.0];
        let mut s = Sampler::new(1.0, 4, 1.0, 0.0, 42);
        let (em, acc, comm) = verify_rejection_stochastic(&[0], &dq, &[&target0, &target1], &mut s);
        assert_eq!((em, acc, comm), (vec![2], 0, 1));

        // 2. Identical draft and target distributions -> 100% accept + bonus
        let target_logits = [2.0f32, 1.0, 0.0, -1.0];
        let p_pairs = s.probs(&target_logits);
        let mut p_dense = [0.0f32; 4];
        for &(id, pv) in &p_pairs { p_dense[id as usize] = pv; }
        for tok in 0..4u32 {
            let d = [DraftDist { probs: p_pairs.clone() }];
            let (em, acc, comm) = verify_rejection_stochastic(&[tok], &d, &[&target_logits, &target1], &mut s);
            assert_eq!((em, acc, comm), (vec![tok, 0], 1, 2));
        }

        // 3. Mismatched q vs p: Leviathan-Chen residual sampling recovers exact marginal p
        let q = [0.70f32, 0.20, 0.08, 0.02];
        let q_sup: Vec<(u32, f32)> = q.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let mut counts = [0usize; 4];
        let trials = 20_000usize;
        let mut rng = Sampler::new(1.0, 4, 1.0, 0.0, 12345);
        for _ in 0..trials {
            let u = rng.next_u01() as f32;
            let mut acc_q = 0.0f32;
            let mut tok = 3u32;
            for (i, &qi) in q.iter().enumerate() {
                acc_q += qi;
                if u <= acc_q { tok = i as u32; break; }
            }
            let d = [DraftDist { probs: q_sup.clone() }];
            let (em, _, _) = verify_rejection_stochastic(&[tok], &d, &[&target_logits, &target1], &mut rng);
            counts[em[0] as usize] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f32 / trials as f32;
            assert!((emp - p_dense[i]).abs() < 0.015, "token {i}: empirical {emp:.4} vs target {:.4}", p_dense[i]);
        }
    }

    /// The dump's replay: a forced draw plus the failed row's logits reproduces the residual pick
    /// the verifier made, and the forced draw is consumed once.
    #[test]
    fn a_rejected_round_row_replays_its_own_draw() {
        let mut lg: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();
        lg[5] = 3.0;
        let drafts = [31u32];
        let q = [DraftDist { probs: vec![(31, 1.0)] }];
        let mut smp = Sampler::new(1.0, 8, 1.0, 0.0, 7);
        let mut seen: Option<(usize, f32)> = None;
        let (emitted, acc, _) = verify_rejection_stochastic_rows(&drafts, &q, |_| lg.clone(),
                                                                  |i, u| seen = Some((i, u)), &mut smp);
        let (i, u) = seen.expect("a one-hot draft against a peaked target is rejected");
        assert_eq!(i, 0);
        let mut replay = Sampler::new(1.0, 8, 1.0, 0.0, 7);
        replay.force_u(u);
        assert_eq!(replay.sample(&lg), emitted[0]);
        assert_eq!(acc, 0);
    }

    #[test]
    fn the_lazy_verifiers_are_unchanged() {
        let lg = vec![0.1f32, 0.2, 5.0, 0.3];
        let mut a = Sampler::new(1.0, 4, 0.95, 0.0, 3);
        let mut b = a.fork();
        let x = verify_rejection_deterministic_lazy(&[2], |_| lg.clone(), &mut a);
        let y = verify_rejection_deterministic_rows(&[2], |_| lg.clone(), &mut b);
        assert_eq!(x, y);
        // draft and bonus are both the argmax
        assert_eq!(x.0, vec![2, 2]);
        // greedy mode samples nothing and follows the drafts
        let mut g = Sampler::new(0.0, 4, 1.0, 0.0, 1);
        assert_eq!(verify_rejection_deterministic_rows(&[2], |_| lg.clone(), &mut g), ([2, 2].to_vec(), 1, 2));
    }

    #[test]
    fn topk_rejection_verifiers_match_full_logits_bit_exact() {
        let mut rows_lg: Vec<Vec<f32>> = Vec::new();
        let mut rows_tk: Vec<Vec<(f32, u32)>> = Vec::new();
        for r in 0..4usize {
            let mut lg = vec![-4.0f32; 512];
            for i in 0..512 {
                lg[i] = (((i * 37 + r * 91) % 311) as f32 - 155.0) * 0.04;
            }
            lg[10 + r] = 6.5;
            lg[20 + r] = 6.2;
            let mut tk: Vec<(f32, u32)> = lg.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
            tk.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            tk.truncate(40);
            rows_lg.push(lg);
            rows_tk.push(tk);
        }
        let drafts = [10u32, 11, 22];
        let q: Vec<DraftDist> = drafts.iter().map(|&d| DraftDist { probs: vec![(d, 0.7), (d + 10, 0.3)] }).collect();
        let lg_refs: Vec<&[f32]> = rows_lg.iter().map(|v| v.as_slice()).collect();

        for seed in 1..=16u64 {
            let mut s1 = Sampler::new(0.7, 40, 0.9, 30.0, seed);
            let mut s2 = Sampler::new(0.7, 40, 0.9, 30.0, seed);
            assert_eq!(
                verify_rejection_stochastic(&drafts, &q, &lg_refs, &mut s1),
                verify_rejection_stochastic_topk(&drafts, &q, &rows_tk, &mut s2),
            );
            let mut d1 = Sampler::new(0.7, 40, 0.9, 30.0, seed + 100);
            let mut d2 = Sampler::new(0.7, 40, 0.9, 30.0, seed + 100);
            assert_eq!(
                verify_rejection_deterministic(&drafts, &lg_refs, &mut d1),
                verify_rejection_deterministic_topk(&drafts, &rows_tk, &mut d2),
            );
        }
    }
}
