//! Paged sparse full-attention (Platonic E8 240-root lattice descriptors + per-KV-group
//! Round-Robin Top-K + Cross-Layer Ballot Carry + Truncated-Stein U-Net bottleneck) with
//! paged disk-tier (`ikv`) and `--kv-host` hot-cache integration.
//!
//! See `docs/sparse-attention.md` for full architecture and mathematical details.
//!
//! For each of the 8 full-attention slots and each completed 32-token logical page, we store a
//! compact 96-byte 4 x sub-8 Platonic E8 + Haar descriptor per KV group (`8 * 96 = 768 B` per
//! slot-page, always resident in VRAM even when cold pages live in Host RAM or on disk):
//! ```text
//! struct PageE8Desc {
//!     kb_idx: [[u8; 16]; 2],  // 32 B: 2 residual E8 stages for H_8(k_bar - mu_K - cb_sc * CB[cb_idx])
//!     dh_idx: [u8; 16],       // 16 B: 1 E8 stage for H_8(((s2+s3) - (s0+s1)) / 4)
//!     dl_idx: [u8; 16],       // 16 B: 1 E8 stage for H_8((s1 - s0) / 2)
//!     dr_idx: [u8; 16],       // 16 B: 1 E8 stage for H_8((s3 - s2) / 2)
//!     kb_sc:  [u16; 2],       //  4 B: fp16 stage scales for k_bar residual
//!     dh_sc:  u16,            //  2 B: fp16 stage scale for d_half
//!     dl_sc:  u16,            //  2 B: fp16 stage scale for d_lo
//!     dr_sc:  u16,            //  2 B: fp16 stage scale for d_hi
//!     cb_sc:  u16,            //  2 B: fp16 projection scale along CB[cb_idx] (0 if no frozen CB)
//!     cb_idx: u8,             //  1 B: nearest frozen ProtoMem centroid (0..63)
//!     spr:    [u8; 3],        //  3 B: 4 x 6-bit intra-sub-8 RMS spread r_s (step 0.05, [0, 3.15])
//! }                           // 96 B total (zero per-sequence k_dc)
//! ```
//! Because `inkling2_loop` is NoPE (`rope.dimension_count == 0`), `PageE8Desc` depends only on the
//! page's stored keys and is 100% invariant under relocation, prefix sharing, `.ikv` restore,
//! multi-agent swarms, and disk spilling.

use crate::engine::NKV;
use crate::paged::KV_BLK;

/// Bytes of one `(page, slot, g)` Platonic E8 descriptor (`PageE8Desc` in `src/hip_e8.hip`).
pub const E8_DESC_BYTES: usize = 96;
/// Candidate pages scored per `k_score_pages_e8` block (CPU-fallback disk-tier scorer).
pub const E8_SCORE_CHUNK: usize = 32;
/// u32 stride between per-KV-group prefetch lists in `SEL_BASE` (`E8_PF_G_STRIDE` in `src/hip_e8.hip`).
pub const E8_PF_G_STRIDE: usize = 64;
/// Bytes of one `(seq, slot, g)` Cross-Layer Ballot slot (`E8BallotSlot` in `src/hip_e8.hip`).
pub const E8_BALLOT_SLOT_BYTES: usize = 16;
/// Bytes of one `(seq, slot, g)` fixed-point `e-means` parametric head state (`ProtoHeadState` in `src/hip_e8.hip`).
pub const PROTO_HEAD_BYTES: usize = crate::proto_mem::PROTO_HEAD_BYTES;
/// Bytes of one portable FP16 `ProtoAtom` (`ProtoAtom` in `src/hip_e8.hip`).
pub const PROTO_ATOM_BYTES: usize = crate::proto_mem::PROTO_ATOM_BYTES;
/// Bytes of one live evaluator atom (`mu_k`, `mu_v`, `var_k` fp16 + exact count; `ProtoAtomFull`).
pub const PROTO_ATOM_FULL_BYTES: usize = 784;
/// Legacy alias for callers inspecting parametric head state bytes.
pub const STEIN_HEAD_BYTES: usize = PROTO_HEAD_BYTES;
/// Bytes of one `(list_slot, g)` evaluated synthetic parametric token (`SteinTok` in `src/hip_paged.hip`).
pub const STEIN_TOK_BYTES: usize = 1_552;
/// Total VRAM bytes for the shared model-wide FP16 cone-centered `e-means` codebook
/// `[n_full_slots][NKV][PROTO_K + 1][HD]` (`PROTO_K` unit centroids + 1 cone mean `mu_K`).
pub fn proto_codebook_bytes(n_full_slots: usize) -> usize {
    n_full_slots * NKV * (crate::proto_mem::PROTO_K + 1) * crate::engine::HD * 2
}
/// Maximum runtime number of per-stream GPU 2-hop Gaussian Splat buckets (`SUBQ_K_MAX` in `src/hip_e8.hip`).
pub const SUBQ_K_MAX: usize = 1024;
/// Legacy default bucket count constant (256 at 64k–256k ctx; runtime `subq_k_for_pages` grows as `O(sqrt(N))`).
pub const SUBQ_K: usize = 256;
/// Default candidate page threshold activating GPU 2-hop SubQ2 (`2048` pages = `64K` tok; `INK_SUBQ_MIN_PAGES=0` disables).
pub const SUBQ_DEFAULT_MIN_PAGES: usize = 2048;
/// Page-level outlier skeleton entries per `(slot, g)` (exact-scored in Hop-2).
pub const SUBQ_SKEL_M: usize = 64;
/// Default Hop-1 splat probes per GQA query head at `K = 256` (scales `8/12/16/20` with `K = 128/256/512/1024`).
pub const SUBQ_DEFAULT_PROBE: usize = 12;
/// Minimum unindexed trailing pages scanned flat alongside the GPU 2-hop CSR index before rebuild (`8192` tok).
pub const SUBQ_TAIL_SLACK: usize = 256;

/// Runtime power-of-2 bucket count `K(N)` scaling as `O(sqrt(N))` from 16k through 1M+ tokens:
/// `< 2048` pages (< 64K): `128`; `< 8192` (64K–256K): `256`; `< 32768` (256K–1M): `512`; `>= 32768` (1M+): `1024`.
#[inline]
pub fn subq_k_for_pages(n_cand: usize) -> usize {
    if n_cand < 2048 { 128 }
    else if n_cand < 8192 { 256 }
    else if n_cand < 32768 { 512 }
    else { SUBQ_K_MAX }
}

/// Geometric tail slack before rebuilding a `SubQIndex` (25% of indexed pages, clamped to `[256, 1024]`):
/// eliminates linear rebuild storms as context grows from 16K to 1M tokens (~7 builds total).
#[inline]
pub fn subq_tail_slack(idx_nc: usize) -> usize {
    (idx_nc / 4).clamp(SUBQ_TAIL_SLACK, 1024)
}

/// Per-head Hop-1 probe count scaled sublinearly with runtime `K` and with `top_k > 64`
/// (unless overridden via `INK_SUBQ_PROBE`). Caps at `32` (full Wave32 bitonic top-32 heap).
#[inline]
pub fn subq_probe_for_k(base_probe: u32, k: usize, top_k: usize, explicit: bool) -> u32 {
    if explicit || base_probe == 0 {
        return base_probe.min(32);
    }
    let base = match k {
        0..=128 => 8,
        129..=256 => base_probe.min(32),
        257..=512 => 16,
        _ => 20,
    };
    if top_k > 64 {
        ((base as usize * top_k).div_ceil(64) as u32).min(32)
    } else {
        base.min(32)
    }
}

/// Reusable GPU scratch bytes for `e-means v2` codebook + stream mean `[n_full_slots][NKV][k + 1][HD]` fp16.
pub fn subq_cb_bytes_for(n_full_slots: usize, k: usize) -> usize {
    n_full_slots * NKV * (k + 1) * crate::engine::HD * 2
}
/// Reusable GPU scratch bytes at default `SUBQ_K`.
pub fn subq_cb_bytes(n_full_slots: usize) -> usize { subq_cb_bytes_for(n_full_slots, SUBQ_K) }
/// Per-active-stream persistent GPU bytes for `mu_k` + `var_k` + `off` + `skel` at bucket count `k`.
pub fn subq_splat_fixed_bytes_for(n_full_slots: usize, k: usize) -> usize {
    let vec_b = n_full_slots * NKV * k * crate::engine::HD * 2;
    let off_b = n_full_slots * NKV * (k + 1) * 4;
    let skel_b = n_full_slots * NKV * SUBQ_SKEL_M * 4;
    vec_b * 2 + off_b + skel_b
}
/// Per-active-stream persistent GPU bytes at default `SUBQ_K`.
pub fn subq_splat_fixed_bytes(n_full_slots: usize) -> usize { subq_splat_fixed_bytes_for(n_full_slots, SUBQ_K) }
/// Bit 31 of `sel_off`: marks per-KV-group independent page lists (`SEL + base + g * n_sel`).
pub const SEL_PER_GROUP_BIT: u32 = 0x8000_0000;
/// Legacy alias for callers inspecting descriptor size (`E8_DESC_BYTES`).
pub const QUEST_SUM_BYTES: usize = E8_DESC_BYTES;
/// Legacy alias for score chunk size (`E8_SCORE_CHUNK`).
pub const QUEST_SCORE_CHUNK: usize = E8_SCORE_CHUNK;
/// Default number of always-kept initial sink pages (page 0 = tokens 0..31)
pub const DEFAULT_SINK_PAGES: usize = 1;
/// Default number of always-kept trailing recent pages: the model's relative-bias horizon
/// (`EXT` = 1024 tokens = 32 pages). Inside it attention is position-dependent; beyond it
/// `inkling2_loop` is NoPE and the far field is what the sparse selection + atom fold cover.
pub const DEFAULT_RECENT_PAGES: usize = crate::engine::EXT / crate::paged::KV_BLK;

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

/// Total VRAM bytes for the always-resident Platonic E8 descriptor table `[n_pages][n_full_slots][NKV]`.
pub fn e8_desc_table_bytes(n_full_slots: usize, n_pages: usize) -> usize {
    n_pages * n_full_slots * NKV * E8_DESC_BYTES
}

/// Legacy alias for `e8_desc_table_bytes`.
pub fn summary_table_bytes(n_full_slots: usize, n_pages: usize) -> usize {
    e8_desc_table_bytes(n_full_slots, n_pages)
}

/// Exact Round-Robin selection across `n_heads` per-head score columns (`head_scores` laid out as
/// `[n_cand][n_heads]`), deduplicating across heads so low-magnitude sharp retrieval heads are never
/// starved by high-magnitude diffuse heads. Used by the `--kv-disk` CPU cold-staging path (`n_heads = 24`).
/// Returns `(SparseSelection, tcut)` where `tcut[h]` is head `h`'s exact Round-Robin cutoff score `+ 1.0`.
pub fn select_mapped_rr_dual(
    sinks: &[u32],
    cands: &[u32],
    recent: &[u32],
    cfg: SparseCfg,
    head_scores: &[f32],
    n_heads: usize,
) -> (SparseSelection, Vec<f32>) {
    assert!(n_heads > 0, "n_heads must be > 0");
    assert_eq!(head_scores.len(), cands.len() * n_heads, "per-head score length mismatch");
    if !cfg.enabled() || cands.len() <= cfg.top_k {
        let mut active = Vec::with_capacity(sinks.len() + cands.len() + recent.len());
        active.extend_from_slice(sinks);
        active.extend_from_slice(cands);
        active.extend_from_slice(recent);
        return (SparseSelection { active, prefetch: Vec::new() }, vec![1e30f32; n_heads]);
    }
    let mut ranked: Vec<Vec<(usize, f32)>> = (0..n_heads)
        .map(|h| {
            let mut v: Vec<(usize, f32)> = (0..cands.len())
                .filter_map(|ci| {
                    let s = head_scores[ci * n_heads + h];
                    s.is_finite().then_some((ci, s))
                })
                .collect();
            v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| cands[a.0].cmp(&cands[b.0])));
            v
        })
        .collect();
    let k_act = cfg.top_k.min(cands.len());
    let k_pf = cfg.wide_k().min(cands.len()).saturating_sub(k_act);
    let mut taken = vec![false; cands.len()];
    let mut ptr = vec![0usize; n_heads];
    let mut act_ptr = vec![0usize; n_heads];
    let mut act_cands = Vec::with_capacity(k_act);
    let mut pf_cands = Vec::with_capacity(k_pf);
    while act_cands.len() < k_act || pf_cands.len() < k_pf {
        let mut progressed = false;
        for h in 0..n_heads {
            if act_cands.len() >= k_act && pf_cands.len() >= k_pf {
                break;
            }
            let filling_act = act_cands.len() < k_act;
            while ptr[h] < ranked[h].len() {
                let (ci, _) = ranked[h][ptr[h]];
                ptr[h] += 1;
                if filling_act {
                    act_ptr[h] = ptr[h];
                }
                if !taken[ci] {
                    taken[ci] = true;
                    if filling_act {
                        act_cands.push(cands[ci]);
                    } else {
                        pf_cands.push(cands[ci]);
                    }
                    progressed = true;
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }
    let tcut: Vec<f32> = (0..n_heads)
        .map(|h| {
            let r = &mut ranked[h];
            if r.is_empty() {
                1e30f32
            } else {
                let idx = act_ptr[h].max(1).min(r.len()) - 1;
                r[idx].1 + 1.0
            }
        })
        .collect();
    let mut active = Vec::with_capacity(sinks.len() + act_cands.len() + recent.len());
    active.extend_from_slice(sinks);
    active.extend_from_slice(&act_cands);
    active.extend_from_slice(recent);
    active.sort_unstable();
    pf_cands.sort_unstable();
    (SparseSelection { active, prefetch: pf_cands }, tcut)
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

    /// The dense window must cover the model's relative-bias horizon: inside `EXT` attention is
    /// position-dependent (not NoPE), so those keys must never be folded into the sparse background.
    #[test]
    fn default_recent_window_is_the_rel_bias_horizon() {
        assert_eq!(DEFAULT_RECENT_PAGES * KV_BLK, crate::engine::EXT);
    }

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

    #[test]
    fn select_mapped_rr_dual_prevents_head_starvation_and_tracks_tcut() {
        // Head 0 is a diffuse high-magnitude head (+50..+55 on pages 1..6), while
        // Head 1 is a sharp retrieval head with a needle on page 6 (+5.0 vs +0.1 elsewhere).
        // Global max-pooling starves head 1 completely; Round-Robin picks page 6 on round 0!
        let cfg = SparseCfg { top_k: 2, prefetch_k: 4, sink_pages: 1, recent_pages: 1 };
        let sinks = [0u32];
        let cands = [1u32, 2, 3, 4, 5, 6];
        let recent = [7u32];
        let mut head_scores = Vec::new();
        for (i, _) in cands.iter().enumerate() {
            let h0 = 55.0 - i as f32; // page 1 highest (55), page 2 (54), ..., page 6 (50)
            let h1 = if i == 5 { 5.0 } else { 0.1 }; // page 6 needle!
            head_scores.push(h0);
            head_scores.push(h1);
        }
        let (sel, tcut) = select_mapped_rr_dual(&sinks, &cands, &recent, cfg, &head_scores, 2);
        assert_eq!(sel.active, vec![0, 1, 6, 7], "Round-Robin must pick both head 0's #1 (page 1) and head 1's needle (page 6)");
        assert_eq!(sel.prefetch.len(), 2);
        assert!(sel.active.iter().all(|p| !sel.prefetch.contains(p)));
        assert!((tcut[0] - 56.0).abs() < 1e-5, "head 0 cutoff = 55.0 + 1.0");
        assert!((tcut[1] - 6.0).abs() < 1e-5, "head 1 cutoff = 5.0 + 1.0");
    }

    #[test]
    fn platonic_e8_240_root_bijection_and_wht8_orthonormality() {
        // Mirror `E8_PAIR_I/J/MAP` + `e8_dot_root` + `e8_snap8_lane` in `src/hip_e8.hip`!
        let mut pairs = Vec::with_capacity(28);
        let mut pair_map = [0u8; 64];
        for i in 0..8usize {
            for j in (i + 1)..8usize {
                let p = pairs.len() as u8;
                pairs.push((i, j));
                pair_map[i * 8 + j] = p;
                pair_map[j * 8 + i] = p;
            }
        }
        assert_eq!(pairs.len(), 28);
        let root_vec = |idx: usize| -> [f32; 8] {
            let mut v = [0.0f32; 8];
            if idx < 112 {
                let (i, j) = pairs[idx >> 2];
                v[i] = if (idx & 2) != 0 { -1.0 } else { 1.0 };
                v[j] = if (idx & 1) != 0 { -1.0 } else { 1.0 };
            } else {
                let b = (idx - 112) as u32;
                let mask = b | ((b.count_ones() & 1) << 7);
                for k in 0..8 {
                    v[k] = if ((mask >> k) & 1) != 0 { -0.5 } else { 0.5 };
                }
            }
            v
        };
        let mut all_roots = Vec::with_capacity(240);
        for idx in 0..240 {
            let r = root_vec(idx);
            let n2: f32 = r.iter().map(|x| x * x).sum();
            assert!((n2 - 2.0).abs() < 1e-6, "root {idx} norm^2 = {n2} != 2");
            all_roots.push(r);
        }
        // All 240 roots must be pairwise distinct!
        for a in 0..240 {
            for b in (a + 1)..240 {
                assert_ne!(all_roots[a], all_roots[b], "duplicate E8 root {a} == {b}");
            }
        }
        // Analytical Conway-Sloane snap must match brute-force 240-root argmax on deterministic pseudo-random vectors!
        let snap8 = |x: [f32; 8]| -> usize {
            let mut neg_mask = 0u32;
            let mut sum_ax = 0.0f32;
            let mut min_ax = f32::INFINITY;
            let mut min_sub = 0usize;
            let mut max1_ax = -1.0f32;
            let mut max1_sub = 0usize;
            for sub in 0..8 {
                let ax = x[sub].abs();
                if x[sub] < 0.0 { neg_mask |= 1u32 << sub; }
                sum_ax += ax;
                if ax < min_ax { min_ax = ax; min_sub = sub; }
                if ax > max1_ax { max1_ax = ax; max1_sub = sub; }
            }
            let odd = (neg_mask.count_ones() & 1) != 0;
            let h_mask = if odd { neg_mask ^ (1u32 << min_sub) } else { neg_mask };
            let dh = 0.5 * if odd { sum_ax - 2.0 * min_ax } else { sum_ax };
            let h_idx = 112 + (h_mask & 0x7F) as usize;
            let mut max2_ax = -1.0f32;
            let mut max2_sub = 0usize;
            for sub in 0..8 {
                if sub == max1_sub { continue; }
                let ax = x[sub].abs();
                if ax > max2_ax { max2_ax = ax; max2_sub = sub; }
            }
            let dd = max1_ax + max2_ax;
            let a = max1_sub.min(max2_sub);
            let b = max1_sub.max(max2_sub);
            let sa = (neg_mask >> a) & 1;
            let sb = (neg_mask >> b) & 1;
            let d_idx = ((pair_map[a * 8 + b] as usize) << 2) | ((sa as usize) << 1) | (sb as usize);
            if dd > dh { d_idx } else { h_idx }
        };
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..512 {
            let mut x = [0.0f32; 8];
            for k in 0..8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                x[k] = ((seed >> 33) as i32 as f32) / (1i64 << 30) as f32;
            }
            let got = snap8(x);
            let got_dot: f32 = (0..8).map(|k| x[k] * all_roots[got][k]).sum();
            let best_dot = all_roots.iter()
                .map(|r| (0..8).map(|k| x[k] * r[k]).sum::<f32>())
                .fold(f32::NEG_INFINITY, f32::max);
            assert!((best_dot - got_dot).abs() < 1e-5, "snap8 missed optimal root: got {got_dot} vs best {best_dot}");
        }
        // WHT-8 involution & inner product preservation
        let wht8 = |mut v: [f32; 8]| -> [f32; 8] {
            for step in [1usize, 2, 4] {
                let mut nxt = [0.0f32; 8];
                for i in 0..8 {
                    let o = v[i ^ step];
                    nxt[i] = if (i & step) != 0 { o - v[i] } else { v[i] + o };
                }
                v = nxt;
            }
            let s = (8.0f32).sqrt().recip();
            for x in &mut v { *x *= s; }
            v
        };
        let a = [1.5, -2.25, 0.75, 4.0, -0.5, 3.125, -1.75, 0.25];
        let b = [-0.5, 1.0, 2.5, -1.25, 3.0, -0.75, 0.5, 2.0];
        let ha = wht8(a);
        let hb = wht8(b);
        let hha = wht8(ha);
        for k in 0..8 {
            assert!((hha[k] - a[k]).abs() < 1e-5, "WHT-8 not involutive at {k}");
        }
        let dot_nat: f32 = (0..8).map(|k| a[k] * b[k]).sum();
        let dot_rot: f32 = (0..8).map(|k| ha[k] * hb[k]).sum();
        assert!((dot_nat - dot_rot).abs() < 1e-4, "WHT-8 not orthonormal: {dot_nat} vs {dot_rot}");
    }

    #[test]
    fn subq_probe_scales_with_k_and_top_k() {
        // Unchanged defaults for top_k <= 64
        assert_eq!(subq_probe_for_k(12, 128, 32, false), 8);
        assert_eq!(subq_probe_for_k(12, 256, 64, false), 12);
        assert_eq!(subq_probe_for_k(12, 512, 64, false), 16);
        assert_eq!(subq_probe_for_k(12, 1024, 64, false), 20);
        // Scaling upward for top_k > 64 (fixes k=128 regression on K=1024)
        assert_eq!(subq_probe_for_k(12, 1024, 96, false), 30);
        assert_eq!(subq_probe_for_k(12, 1024, 128, false), 32);
        assert_eq!(subq_probe_for_k(12, 512, 128, false), 32);
        // Explicit override honored up to Wave32 top-32 cap
        assert_eq!(subq_probe_for_k(28, 1024, 64, true), 28);
        assert_eq!(subq_probe_for_k(40, 1024, 64, true), 32);
    }
}
