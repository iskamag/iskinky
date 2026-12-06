//! Paged sparse full-attention (Quest per-page min/max summaries) with paged disk-tier (`ikv`)
//! integration.
//!
//! For each of the 8 full-attention slots and each completed 32-token logical page, we store a
//! compact 264-byte Quest summary per KV group (`8 * 264 = 2,112 B` per slot-page, always resident
//! in VRAM even when cold pages live on disk):
//! ```text
//! struct PageQuestSum {
//!     kmin: [i8; 128],   // 128 B
//!     kmax: [i8; 128],   // 128 B
//!     sc_min: f32,       //   4 B
//!     sc_max: f32,       //   4 B
//! }                      // 264 B (8-byte aligned)
//! ```
//! Because `inkling2_loop` is NoPE (`rope.dimension_count == 0`), Quest summaries depend only on the
//! page's stored keys (in original space for fp16/kv8, or WHT-rotated space for `--kv4`) and remain
//! invariant when pages spill to disk or relocate.
//!
//! At decode time, for any full-attention slot with more than `sink_pages + recent_pages + top_k`
//! logical pages:
//! 1. The GPU scores all candidate middle pages `[sink_pages .. recent_start)` against the query
//!    using the exact Quest upper bound `sum_d max(q_d * kmin_d, q_d * kmax_d)`.
//! 2. We select the top-`top_k` candidate pages and form the sorted union
//!    `sel = [0..sink_pages) U topK U [recent_start..total_pages)`.
//! 3. When `--kv-disk` is active (`res_page > 0`), `sel` splits cleanly at `res_page` into
//!    `cold_sel` (read from disk!) and `hot_sel` (already resident in VRAM): cold unselected pages
//!    are never read from disk, and the split-K reduction over `cold_sel + hot_sel` is bit-identical
//!    to running sparse attention with all pages resident.

use crate::engine::NKV;
use crate::paged::KV_BLK;

/// Bytes of one `(slot_i, page, g)` Quest summary (`PageQuestSum` in `src/hip_kv4.hip`)
pub const QUEST_SUM_BYTES: usize = 264;
/// Candidate pages scored per `k_score_pages_quest` block (`QS_CHUNK` in the kernel): the query
/// scale/norm/WHT is prepared once per block and reused, so this only trades occupancy for less
/// redundant query work.
pub const QUEST_SCORE_CHUNK: usize = 32;
/// Default number of always-kept initial sink pages (page 0 = tokens 0..31)
pub const DEFAULT_SINK_PAGES: usize = 1;
/// Default number of always-kept trailing recent pages (4 pages = 128 tokens)
pub const DEFAULT_RECENT_PAGES: usize = 4;

/// Configuration for paged sparse full-attention decode. `top_k == 0` disables sparse pruning.
/// `prefetch_k` is the wide read-ahead cutoff; `0` means no read-ahead beyond `top_k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseCfg {
    pub top_k: usize,
    pub prefetch_k: usize,
    pub sink_pages: usize,
    pub recent_pages: usize,
}

impl Default for SparseCfg {
    fn default() -> Self {
        Self { top_k: 0, prefetch_k: 0, sink_pages: DEFAULT_SINK_PAGES, recent_pages: DEFAULT_RECENT_PAGES }
    }
}

impl SparseCfg {
    pub fn enabled(&self) -> bool { self.top_k > 0 }

    /// Wide cutoff. A value below `top_k` has no separate read-ahead set.
    pub fn wide_k(&self) -> usize {
        if self.prefetch_k == 0 { self.top_k } else { self.prefetch_k.max(self.top_k) }
    }

    /// Whether sparse selection activates at `total_pages` logical pages.
    /// Returns `Some((cand_start, cand_end))` when pruning reduces the page count.
    pub fn candidate_range(&self, total_pages: usize) -> Option<(usize, usize)> {
        if !self.enabled() { return None; }
        let keep_fixed = self.sink_pages + self.recent_pages;
        if total_pages <= keep_fixed + self.top_k {
            return None;
        }
        let cand_start = self.sink_pages;
        let cand_end = total_pages - self.recent_pages;
        if cand_end <= cand_start + self.top_k {
            return None;
        }
        Some((cand_start, cand_end))
    }
}

/// Total VRAM bytes for the always-resident Quest summary table `[n_pages][n_full_slots][NKV]`.
pub fn summary_table_bytes(n_full_slots: usize, n_pages: usize) -> usize {
    n_pages * n_full_slots * NKV * QUEST_SUM_BYTES
}

/// One Quest ranking split into the attended set and the read-ahead set. `active` contains the sink,
/// top-`top_k` candidates and recent pages, sorted; `prefetch` contains the next ranked candidates
/// through `wide_k`, sorted. The two sets are disjoint and come from one score read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseSelection {
    pub active: Vec<u32>,
    pub prefetch: Vec<u32>,
}

/// Select from one ranking over explicit mapped logical page slices `(sinks, cands, recent)`.
/// Hole-free: `cand_scores.len() == cands.len()`, and only mapped pages are ever scored or emitted.
pub fn select_mapped_dual(
    sinks: &[u32],
    cands: &[u32],
    recent: &[u32],
    cfg: SparseCfg,
    cand_scores: &[f32],
) -> SparseSelection {
    assert_eq!(cand_scores.len(), cands.len(), "candidate score length mismatch");
    if !cfg.enabled() || cands.len() <= cfg.top_k {
        let mut active = Vec::with_capacity(sinks.len() + cands.len() + recent.len());
        active.extend_from_slice(sinks);
        active.extend_from_slice(cands);
        active.extend_from_slice(recent);
        return SparseSelection { active, prefetch: Vec::new() };
    }
    let mut ranked: Vec<(u32, f32)> = cands.iter().copied()
        .zip(cand_scores.iter().copied())
        .filter(|(_, s)| s.is_finite())
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let active_k = cfg.top_k.min(ranked.len());
    let wide_k = cfg.wide_k().min(ranked.len());
    let mut active = Vec::with_capacity(sinks.len() + active_k + recent.len());
    active.extend_from_slice(sinks);
    active.extend(ranked[..active_k].iter().map(|&(p, _)| p));
    active.extend_from_slice(recent);
    active.sort_unstable();
    let mut prefetch: Vec<u32> = ranked[active_k..wide_k].iter().map(|&(p, _)| p).collect();
    prefetch.sort_unstable();
    SparseSelection { active, prefetch }
}

/// Select from one ranking with two cutoffs over contiguous logical pages `0..total_pages`.
/// The narrow set is the only set attention reads; the wide set is a page-level read-ahead hint.
pub fn select_pages_dual(total_pages: usize, cfg: SparseCfg, cand_scores: &[f32]) -> SparseSelection {
    let Some((cand_start, cand_end)) = cfg.candidate_range(total_pages) else {
        return SparseSelection { active: (0..total_pages as u32).collect(), prefetch: Vec::new() };
    };
    let sinks: Vec<u32> = (0..cand_start as u32).collect();
    let cands: Vec<u32> = (cand_start as u32..cand_end as u32).collect();
    let recent: Vec<u32> = (cand_end as u32..total_pages as u32).collect();
    select_mapped_dual(&sinks, &cands, &recent, cfg, cand_scores)
}

/// Select sorted logical page indices given candidate Quest scores for `[cand_start .. cand_end)`.
/// Ties break deterministically to lower logical page index.
pub fn select_pages(total_pages: usize, cfg: SparseCfg, cand_scores: &[f32]) -> Vec<u32> {
    select_pages_dual(total_pages, cfg, cand_scores).active
}

/// Partition sorted selected logical pages at the paged disk tier's `res_page` boundary:
/// `(cold_pages < res_page, hot_pages >= res_page)`.
pub fn partition_disk_pages(sel: &[u32], res_page: usize) -> (Vec<u32>, Vec<u32>) {
    let res = res_page as u32;
    let split = sel.partition_point(|&p| p < res);
    (sel[..split].to_vec(), sel[split..].to_vec())
}

/// Split-K geometry for sparse attention over `n_sel` selected pages (`<= n_sel * 32` keys).
/// Returns `(pages_per_split, nsplit)` where every split covers whole selected pages.
pub fn sparse_split_pages(n_sel: usize, max_splits: usize) -> (usize, usize) {
    assert!(n_sel > 0, "sparse attention requires at least one selected page");
    let max_sp = max_splits.max(1);
    let pps = n_sel.div_ceil(max_sp).max(1);
    let nsplit = n_sel.div_ceil(pps);
    (pps, nsplit)
}

/// One staging round for cold sparse pages read from `--kv-disk`: covers `[sel0..sel1)` in `cold_sel`,
/// mapped into `staging_half` (`0` or `1`) of capacity `per_half` pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseDiskRound {
    pub split0: usize,
    pub split1: usize,
    pub sel0: usize,
    pub sel1: usize,
    pub half: usize,
}

/// Partition cold sparse splits `[0 .. cold_splits)` into staging rounds so each round's selected
/// pages fit inside one staging half of `per_half` pages.
pub fn sparse_disk_rounds(n_cold: usize, pps: usize, per_half: usize) -> Vec<SparseDiskRound> {
    if n_cold == 0 { return Vec::new(); }
    assert!(pps > 0 && per_half >= pps, "staging half ({per_half} pages) smaller than split ({pps} pages)");
    let cold_splits = n_cold.div_ceil(pps);
    let splits_per_round = (per_half / pps).max(1);
    let mut out = Vec::new();
    let mut s = 0usize;
    while s < cold_splits {
        let s1 = (s + splits_per_round).min(cold_splits);
        let sel0 = s * pps;
        let sel1 = (s1 * pps).min(n_cold);
        out.push(SparseDiskRound { split0: s, split1: s1, sel0, sel1, half: out.len() & 1 });
        s = s1;
    }
    out
}

/// Effective upper bound on keys covered by `sel` at query `pos` (for telemetry/testing).
pub fn selected_key_count(sel: &[u32], pos: usize) -> usize {
    let last_page = (pos / KV_BLK) as u32;
    let last_rem = (pos % KV_BLK) + 1;
    sel.iter().map(|&p| if p < last_page { KV_BLK } else if p == last_page { last_rem } else { 0 }).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_pages_keeps_sink_topk_and_recent_sorted_deterministically() {
        let cfg = SparseCfg { top_k: 3, prefetch_k: 0, sink_pages: 1, recent_pages: 4 };
        // total=12 -> sink=[0], cand=[1..8) (7 pages), recent=[8..12)
        let scores = [0.1, 4.5, 2.0, 4.5, -1.0, 9.2, 1.5]; // pages 1..=7
        let sel = select_pages(12, cfg, &scores);
        // top 3 among 1..=7: page 6 (9.2), page 2 (4.5), page 4 (4.5)
        assert_eq!(sel, vec![0, 2, 4, 6, 8, 9, 10, 11]);
    }

    #[test]
    fn select_pages_falls_back_to_all_when_short() {
        let cfg = SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 1, recent_pages: 4 };
        assert_eq!(cfg.candidate_range(13), None);
        assert_eq!(select_pages(13, cfg, &[]), (0..13).collect::<Vec<u32>>());
        assert_eq!(cfg.candidate_range(14), Some((1, 10)));
    }

    #[test]
    fn dual_topk_splits_one_ranking_into_attended_and_read_ahead() {
        let cfg = SparseCfg { top_k: 2, prefetch_k: 5, sink_pages: 1, recent_pages: 2 };
        // total=12 -> sink=[0], cand=[1..10) (9 pages), recent=[10..12)
        let scores = [0.1, 4.5, 2.0, 4.5, -1.0, 9.2, 1.5, 3.0, 7.0]; // pages 1..=9
        let sel = select_pages_dual(12, cfg, &scores);
        // top: 6 (9.2), 9 (7.0); next three: 2 (4.5), 4 (4.5), 8 (3.0)
        assert_eq!(sel.active, vec![0, 6, 9, 10, 11]);
        assert_eq!(sel.prefetch, vec![2, 4, 8]);
        assert!(sel.active.iter().all(|p| !sel.prefetch.contains(p)));
        let single = select_pages(12, SparseCfg { prefetch_k: 0, ..cfg }, &scores);
        assert_eq!(sel.active, single, "wide cutoff must not change attention");
    }

    #[test]
    fn disk_partition_and_rounds_skip_unselected_cold_pages() {
        // Context of 64 pages (2048 tokens), res_page = 32 (32 pages on disk), top_k = 4
        let cfg = SparseCfg { top_k: 4, prefetch_k: 0, sink_pages: 1, recent_pages: 4 };
        let (c0, c1) = cfg.candidate_range(64).unwrap();
        let mut scores = vec![0.0f32; c1 - c0];
        scores[2 - c0] = 10.0;
        scores[15 - c0] = 9.0;
        scores[40 - c0] = 8.0; // resident
        scores[50 - c0] = 7.0; // resident
        let sel = select_pages(64, cfg, &scores);
        assert_eq!(sel, vec![0, 2, 15, 40, 50, 60, 61, 62, 63]);

        let (cold, hot) = partition_disk_pages(&sel, 32);
        // Only 3 of 32 cold pages need to be read from disk (90.6% disk IO skipped!)
        assert_eq!(cold, vec![0, 2, 15]);
        assert_eq!(hot, vec![40, 50, 60, 61, 62, 63]);

        let (pps, nsp) = sparse_split_pages(cold.len(), 8);
        assert_eq!((pps, nsp), (1, 3));
        let rounds = sparse_disk_rounds(cold.len(), pps, 2);
        assert_eq!(rounds.len(), 2);
        assert_eq!(rounds[0], SparseDiskRound { split0: 0, split1: 2, sel0: 0, sel1: 2, half: 0 });
        assert_eq!(rounds[1], SparseDiskRound { split0: 2, split1: 3, sel0: 2, sel1: 3, half: 1 });
    }

    #[test]
    fn select_mapped_dual_filters_non_finite_scores() {
        let cfg = SparseCfg { top_k: 2, prefetch_k: 3, sink_pages: 1, recent_pages: 1 };
        let sinks = [0u32];
        let cands = [1u32, 2, 3, 4, 5];
        let recent = [6u32];
        let scores = [f32::NAN, 1.0, f32::INFINITY, 5.0, 2.0];
        let sel = select_mapped_dual(&sinks, &cands, &recent, cfg, &scores);
        assert_eq!(sel.active, vec![0, 4, 5, 6]);
        assert_eq!(sel.prefetch, vec![2]);
    }
}
