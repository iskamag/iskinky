//! Lossless speculative decoding for `inkling2_loop`:
//! - Zero-cost prompt/n-gram lookup proposer (`PromptLookup`)
//! - Greedy exact acceptance and lossless rejection sampling
//! - Telemetry counters (`SpecStats`)
//!
//! Verification runs via `Engine::verify_batch` (reusing the Phase 3b batched-decode GEMV/MoE
//! kernels with sequential 4-tap convs across the verify block) + exact 48-slot conv-state
//! rollback (`k_spec_cs_restore`).

use crate::sampler::Sampler;

/// Maximum verify block size (`1` committed input token + up to `3` speculative drafts = `4`, matching `MVB_NT`).
pub const SPEC_MAX_VERIFY: usize = 4;

/// Speculative decoding configuration. `max_draft == 0` disables speculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecCfg {
    /// Maximum number of draft tokens proposed per verify step (`1..=7`, 0 = off).
    pub max_draft: usize,
    /// Minimum n-gram suffix length to match in history (default 3).
    pub min_ngram: usize,
    /// Maximum n-gram suffix length to try first (default 6).
    pub max_ngram: usize,
}

impl Default for SpecCfg {
    fn default() -> Self {
        Self { max_draft: 0, min_ngram: 3, max_ngram: 6 }
    }
}

impl SpecCfg {
    pub fn enabled(&self) -> bool { self.max_draft > 0 }

    pub fn lookup(max_draft: usize) -> Self {
        Self { max_draft: max_draft.min(SPEC_MAX_VERIFY - 1), min_ngram: 3, max_ngram: 6 }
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
    if sampler.greedy() {
        let am: Vec<u32> = target_logits.iter().map(|lg| {
            lg.iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32)
        }).collect();
        return verify_greedy(drafts, &am);
    }
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut accepted = 0usize;
    for (i, &d) in drafts.iter().enumerate() {
        // Sampling directly from `p` and checking `sampled == d` is mathematically IDENTICAL
        // to accepting `d` with prob `p(d)` and otherwise sampling from `p(x | x != d)`!
        // Proof: P(out = d) = p(d); P(out = x != d) = (1 - p(d)) * p(x)/(1 - p(d)) = p(x).
        let t = sampler.sample(target_logits[i]);
        emitted.push(t);
        if t == d {
            accepted += 1;
        } else {
            return (emitted, accepted, accepted + 1);
        }
    }
    let bonus = sampler.sample(target_logits[drafts.len()]);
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
}
