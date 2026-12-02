//! Lossless speculative decoding for `inkling2_loop`:
//! - Zero-cost prompt/n-gram lookup proposer (`PromptLookup`)
//! - Greedy exact acceptance and lossless rejection sampling
//! - Telemetry counters (`SpecStats`)
//!
//! Verification runs via `Engine::verify_batch` (reusing the Phase 3b batched-decode GEMV/MoE
//! kernels with sequential 4-tap convs across the verify block) + exact 48-slot conv-state
//! rollback (`k_spec_cs_restore`).

use crate::sampler::Sampler;

/// Maximum verify block size (`1` committed input token + up to `7` speculative drafts = `8`, matching `MVB_MAX_NT`).
pub const SPEC_MAX_VERIFY: usize = 8;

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
    mut get_logits: F,
    sampler: &mut Sampler,
) -> (Vec<u32>, usize, usize) {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
