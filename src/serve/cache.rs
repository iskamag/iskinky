use std::collections::{HashMap, HashSet};

use crate::engine::{Engine, EXT};
use crate::paged::KV_BLK;

// ============================================================================
// Unified Content-Addressed NoPE KV Map (GPU VRAM <-> Host RAM / .ikv)
//
// Inkling-2-Mini's 8 full-attention layers are 100% NoPE (position-free), so
// every cached KV sequence — mounted `.ikv` cartridges, position-free chunks,
// and exact-prefix continuations — lives in ONE unified content-addressed map
// (`entries: HashMap<CacheId, CacheEntry>`) with O(1) inverted-index lookup.
// An exact prefix is merely the special case of a cached NoPE entry carrying
// an optional trailing SWA + 3-tap conv seam (`seam: Some(...)`).
// ============================================================================

/// Compute the page-aligned bounded SWA replay start position for NoPE chunk reuse.
/// All pages strictly before `replay_start` sit > `EXT` (1024) tokens behind `prompt_len`, so
/// their SWA keys are never read by the trailing frontier or subsequent decode steps; only their
/// 8 NoPE full-attention pages are needed.
pub fn nope_replay_start(prompt_len: usize, matched_chunk_tokens: usize) -> usize {
    let matched_aligned = (matched_chunk_tokens / KV_BLK) * KV_BLK;
    let frontier_lo = (prompt_len.saturating_sub(EXT) / KV_BLK) * KV_BLK;
    frontier_lo.min(matched_aligned)
}

pub const DEFAULT_HOST_CACHE_MIB: usize = 6144;
pub(super) const MIN_STITCH_LEN: usize = 2 * KV_BLK;
pub(super) const STITCH_ANCHOR: usize = 16;

pub(super) type CacheId = u64;

pub(super) fn default_host_cache_bytes() -> usize {
    let mib = std::env::var("INK_HOST_CACHE_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_HOST_CACHE_MIB);
    mib.saturating_mul(1 << 20)
}

/// Trailing SWA window + 3-tap conv seam + optional exact-hit logits attached to a GPU NoPE entry
/// (supports zero-replay continuation at pos 0 when `pos0_valid` is true, and zero-replay tail
/// pasting at arbitrary offsets when matched to the end of the entry).
pub(super) struct GpuSeam {
    pub(super) swa_pids: Vec<(usize, u32)>,
    pub(super) cs_seam: Vec<u8>,
    /// Cached final-token logits + (loop_cd_bits, loop_cd_pass) for exact full-prompt hits.
    pub(super) first_logits: Option<(Vec<f32>, u32, usize)>,
    /// Set to `Some(prompt.len())` for decode-end captures (`prompt + output`) so Host-RAM spill
    /// can safely replace only its own superseded `prompt` entry without touching shared system prompts.
    pub(super) parent_prompt_len: Option<usize>,
    /// True when this entry was prefilled from pos 0 with no stripped BOS sink (eligible for
    /// bit-exact pos-0 `find_prefix` / `find_prefix_any_tier` hits). False for BOS-stripped `.ikv`
    /// cartridges or non-zero-start slices, which still paste their trailing SWA+CS seam via
    /// arbitrary-offset stitching!
    pub(super) pos0_valid: bool,
}

impl GpuSeam {
    pub(super) fn swa_pages_lp0_check_gpu(&self) -> Option<usize> {
        let lp0 = self.swa_pids.first()?.0;
        for (i, &(lp, _)) in self.swa_pids.iter().enumerate() {
            if lp != lp0 + i {
                return None;
            }
        }
        Some(lp0)
    }
}

/// Host-RAM spilled counterpart of `GpuSeam` (also used by mounted `.ikv` v2 cartridges).
pub(super) struct HostSeam {
    pub(super) swa_pages: Vec<(usize, Vec<u8>)>,
    pub(super) cs_seam: Vec<u8>,
    pub(super) first_logits: Option<(Vec<f32>, u32, usize)>,
    pub(super) parent_prompt_len: Option<usize>,
    pub(super) pos0_valid: bool,
}

impl HostSeam {
    pub(super) fn swa_pages_lp0_check_host(&self) -> Option<usize> {
        let lp0 = self.swa_pages.first()?.0;
        for (i, (lp, _)) in self.swa_pages.iter().enumerate() {
            if *lp != lp0 + i {
                return None;
            }
        }
        Some(lp0)
    }
}

/// Storage tier of a unified NoPE KV entry (either GPU-pinned `pid`s or Host-RAM raw page bytes).
pub(super) enum CacheTier {
    Gpu {
        full_pids: Vec<u32>,
        seam: Option<GpuSeam>,
    },
    Host {
        full_pages: Vec<Vec<u8>>,
        seam: Option<HostSeam>,
        bytes: usize,
    },
}

/// One unified cached NoPE KV entry (position-free full-attention pages, optionally with a
/// trailing SWA + 3-tap conv seam). `pinned` and `label` live on the entry so mounted `.ikv`
/// cartridges retain their pinned identity across GPU promotion <-> Host-RAM spill!
pub(super) struct CacheEntry {
    pub(super) id: CacheId,
    pub(super) tokens: Vec<u32>,
    pub(super) tier: CacheTier,
    pub(super) pinned: bool,
    #[allow(dead_code)]
    pub(super) label: String,
    pub(super) last_used: u64,
}

impl CacheEntry {
    pub(super) fn is_gpu(&self) -> bool {
        matches!(self.tier, CacheTier::Gpu { .. })
    }

    pub(super) fn has_seam(&self) -> bool {
        match &self.tier {
            CacheTier::Gpu { seam, .. } => seam.is_some(),
            CacheTier::Host { seam, .. } => seam.is_some(),
        }
    }

    pub(super) fn has_pos0_seam(&self) -> bool {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => s.pos0_valid,
            CacheTier::Host { seam: Some(s), .. } => s.pos0_valid,
            _ => false,
        }
    }

    pub(super) fn first_logits_meta(&self) -> Option<(u32, usize)> {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => s.first_logits.as_ref().map(|&(_, cb, cp)| (cb, cp)),
            CacheTier::Host { seam: Some(s), .. } => s.first_logits.as_ref().map(|&(_, cb, cp)| (cb, cp)),
            _ => None,
        }
    }

    pub(super) fn gpu_pids(&self) -> Option<(&[u32], Option<&GpuSeam>)> {
        match &self.tier {
            CacheTier::Gpu { full_pids, seam } => Some((full_pids.as_slice(), seam.as_ref())),
            CacheTier::Host { .. } => None,
        }
    }

    pub(super) fn host_pages(&self) -> Option<(&[Vec<u8>], Option<&HostSeam>)> {
        match &self.tier {
            CacheTier::Host { full_pages, seam, .. } => Some((full_pages.as_slice(), seam.as_ref())),
            CacheTier::Gpu { .. } => None,
        }
    }
}

pub(super) struct NopeChunkMatch {
    pub(super) chunk_ids: Vec<CacheId>,
    pub(super) replay_start: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StitchedSpan {
    pub(super) src_id: CacheId,
    pub(super) src_is_gpu: bool,
    pub(super) src_off: usize,
    pub(super) dst_off: usize,
    pub(super) len: usize,
    /// True when the span reaches the exact end of a seam-carrying entry (e.g. `.ikv` v2) and
    /// can paste its trailing SWA window + 3-tap conv seam directly with zero SWA replay!
    pub(super) use_tail_seam: bool,
}

pub(super) fn rolling_hash_init(toks: &[u32]) -> u64 {
    let mut h = 0u64;
    for &t in toks {
        h = h.wrapping_mul(1_000_003).wrapping_add(t as u64 + 1);
    }
    h
}

/// FNV-1a 64-bit hash over a full token sequence (with length mixed in).
fn hash_tokens_full(toks: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (toks.len() as u64);
    for &t in toks {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(super) struct ChunkCache {
    pub(super) entries: HashMap<CacheId, CacheEntry>,
    /// Inverted index: 16-token rolling anchor hash -> `Vec<(entry_id, src_offset)>` across all
    /// complete 32-token blocks of every GPU & Host entry (O(prompt_len) span matching!).
    anchor_index: HashMap<u64, Vec<(CacheId, usize)>>,
    /// Exact full-sequence token hash -> entry IDs (O(1) dedup & parent lookup).
    exact_index: HashMap<u64, Vec<CacheId>>,
    /// Opening 16-token rolling hash -> entry IDs with `tokens.len() >= STITCH_ANCHOR`.
    head_index: HashMap<u64, Vec<CacheId>>,
    /// Rare short entries (`tokens.len() < STITCH_ANCHOR`) for prefix/seam lookup.
    short_ids: Vec<CacheId>,

    pub(super) gpu_seam_count: usize,
    pub(super) gpu_chunk_count: usize,
    pub(super) host_seam_count: usize,
    pub(super) host_chunk_count: usize,

    pub(super) host_budget_bytes: usize,
    pub(super) host_used_bytes: usize,
    pub(super) host_spills: usize,
    pub(super) host_promotions: usize,
    pub(super) mounted_ikv: usize,
    pub(super) next_id: CacheId,
    pub(super) clock: u64,
    pub(super) evictions: usize,
}

impl ChunkCache {
    pub(super) fn new() -> ChunkCache {
        ChunkCache {
            entries: HashMap::new(),
            anchor_index: HashMap::new(),
            exact_index: HashMap::new(),
            head_index: HashMap::new(),
            short_ids: Vec::new(),
            gpu_seam_count: 0,
            gpu_chunk_count: 0,
            host_seam_count: 0,
            host_chunk_count: 0,
            host_budget_bytes: default_host_cache_bytes(),
            host_used_bytes: 0,
            host_spills: 0,
            host_promotions: 0,
            mounted_ikv: 0,
            next_id: 1,
            clock: 0,
            evictions: 0,
        }
    }

    pub(super) fn get(&self, id: CacheId) -> Option<&CacheEntry> {
        self.entries.get(&id)
    }

    fn adjust_counts(&mut self, tier: &CacheTier, delta: isize) {
        let upd = |c: &mut usize, d: isize| {
            if d > 0 {
                *c += d as usize;
            } else {
                *c = c.saturating_sub((-d) as usize);
            }
        };
        match tier {
            CacheTier::Gpu { seam: Some(_), .. } => upd(&mut self.gpu_seam_count, delta),
            CacheTier::Gpu { seam: None, .. } => upd(&mut self.gpu_chunk_count, delta),
            CacheTier::Host { seam: Some(_), .. } => upd(&mut self.host_seam_count, delta),
            CacheTier::Host { seam: None, .. } => upd(&mut self.host_chunk_count, delta),
        }
    }

    fn index_entry(&mut self, id: CacheId, tokens: &[u32]) {
        // 1. Exact full-sequence hash
        let eh = hash_tokens_full(tokens);
        self.exact_index.entry(eh).or_default().push(id);

        // 2. Opening 16-token head index (for O(1) prefix-seam and contiguous-chunk lookup)
        if tokens.len() >= STITCH_ANCHOR {
            let hh = rolling_hash_init(&tokens[..STITCH_ANCHOR]);
            self.head_index.entry(hh).or_default().push(id);
        } else {
            self.short_ids.push(id);
        }

        // 3. Inverted 16-token stride anchor index across complete 32-token full-attention blocks
        let slen = (tokens.len() / KV_BLK) * KV_BLK;
        if slen >= MIN_STITCH_LEN {
            let mut s = 0usize;
            while s + STITCH_ANCHOR <= slen {
                let ah = rolling_hash_init(&tokens[s..s + STITCH_ANCHOR]);
                let bucket = self.anchor_index.entry(ah).or_default();
                if bucket.len() < 64 {
                    bucket.push((id, s));
                }
                s += STITCH_ANCHOR;
            }
        }
    }

    fn unindex_entry(&mut self, id: CacheId, tokens: &[u32]) {
        let eh = hash_tokens_full(tokens);
        if let Some(v) = self.exact_index.get_mut(&eh) {
            v.retain(|&x| x != id);
            if v.is_empty() {
                self.exact_index.remove(&eh);
            }
        }
        if tokens.len() >= STITCH_ANCHOR {
            let hh = rolling_hash_init(&tokens[..STITCH_ANCHOR]);
            if let Some(v) = self.head_index.get_mut(&hh) {
                v.retain(|&x| x != id);
                if v.is_empty() {
                    self.head_index.remove(&hh);
                }
            }
        } else {
            self.short_ids.retain(|&x| x != id);
        }
        let slen = (tokens.len() / KV_BLK) * KV_BLK;
        if slen >= MIN_STITCH_LEN {
            let mut s = 0usize;
            while s + STITCH_ANCHOR <= slen {
                let ah = rolling_hash_init(&tokens[s..s + STITCH_ANCHOR]);
                if let Some(v) = self.anchor_index.get_mut(&ah) {
                    v.retain(|&(eid, _)| eid != id);
                    if v.is_empty() {
                        self.anchor_index.remove(&ah);
                    }
                }
                s += STITCH_ANCHOR;
            }
        }
    }

    fn insert_entry(&mut self, tokens: Vec<u32>, tier: CacheTier, pinned: bool, label: String, last_used: u64) -> CacheId {
        let id = self.next_id;
        self.next_id += 1;
        self.adjust_counts(&tier, 1);
        self.index_entry(id, &tokens);
        self.entries.insert(id, CacheEntry { id, tokens, tier, pinned, label, last_used });
        id
    }

    fn remove_entry(&mut self, id: CacheId) -> Option<CacheEntry> {
        let e = self.entries.remove(&id)?;
        self.adjust_counts(&e.tier, -1);
        self.unindex_entry(id, &e.tokens);
        Some(e)
    }

    /// Insert a GPU-resident position-free NoPE chunk (no trailing SWA seam).
    pub(super) fn insert_gpu_chunk(&mut self, tokens: Vec<u32>, full_pids: Vec<u32>) -> CacheId {
        self.clock += 1;
        let clk = self.clock;
        self.insert_entry(tokens, CacheTier::Gpu { full_pids, seam: None }, false, String::new(), clk)
    }

    /// Insert a GPU-resident NoPE entry with a position-0 continuation seam (prefix special case).
    pub(super) fn insert_gpu_seam(
        &mut self,
        tokens: Vec<u32>,
        full_pids: Vec<u32>,
        swa_pids: Vec<(usize, u32)>,
        cs_seam: Vec<u8>,
        first_logits: Option<(Vec<f32>, u32, usize)>,
        parent_prompt_len: Option<usize>,
    ) -> CacheId {
        self.insert_gpu_seam_ex(tokens, full_pids, swa_pids, cs_seam, first_logits, parent_prompt_len, true, false, String::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_gpu_seam_ex(
        &mut self,
        tokens: Vec<u32>,
        full_pids: Vec<u32>,
        swa_pids: Vec<(usize, u32)>,
        cs_seam: Vec<u8>,
        first_logits: Option<(Vec<f32>, u32, usize)>,
        parent_prompt_len: Option<usize>,
        pos0_valid: bool,
        pinned: bool,
        label: String,
    ) -> CacheId {
        self.clock += 1;
        let clk = self.clock;
        self.insert_entry(
            tokens,
            CacheTier::Gpu {
                full_pids,
                seam: Some(GpuSeam { swa_pids, cs_seam, first_logits, parent_prompt_len, pos0_valid }),
            },
            pinned,
            label,
            clk,
        )
    }

    /// O(1) lookup of an exact token sequence matching a predicate.
    fn find_exact_id<F>(&self, tokens: &[u32], mut pred: F) -> Option<CacheId>
    where
        F: FnMut(&CacheEntry) -> bool,
    {
        let eh = hash_tokens_full(tokens);
        let ids = self.exact_index.get(&eh)?;
        for &id in ids {
            if let Some(e) = self.entries.get(&id) {
                if e.tokens.as_slice() == tokens && pred(e) {
                    return Some(id);
                }
            }
        }
        None
    }

    pub(super) fn set_host_budget_bytes(&mut self, budget: usize) {
        self.host_budget_bytes = budget;
        if budget == 0 {
            let unpinned_host: Vec<CacheId> = self
                .entries
                .values()
                .filter(|e| !e.pinned && matches!(e.tier, CacheTier::Host { .. }))
                .map(|e| e.id)
                .collect();
            for id in unpinned_host {
                if let Some(e) = self.remove_entry(id) {
                    if let CacheTier::Host { bytes, .. } = e.tier {
                        self.host_used_bytes = self.host_used_bytes.saturating_sub(bytes);
                    }
                }
            }
        } else {
            let _ = self.host_evict_to(budget, false);
        }
    }

    /// Evict LRU entries from Host RAM until `host_used_bytes <= target_bytes`.
    /// Never evicts `pinned` `.ikv` cartridges unless `allow_pinned` is true.
    pub(super) fn host_evict_to(&mut self, target_bytes: usize, allow_pinned: bool) -> bool {
        while self.host_used_bytes > target_bytes {
            let mut victim: Option<(CacheId, u64)> = None;
            for e in self.entries.values() {
                if matches!(e.tier, CacheTier::Host { .. }) {
                    if e.pinned && !allow_pinned {
                        continue;
                    }
                    if victim.map_or(true, |(_, t)| e.last_used < t) {
                        victim = Some((e.id, e.last_used));
                    }
                }
            }
            let Some((vid, _)) = victim else {
                return false;
            };
            if let Some(removed) = self.remove_entry(vid) {
                if let CacheTier::Host { bytes, .. } = removed.tier {
                    self.host_used_bytes = self.host_used_bytes.saturating_sub(bytes);
                    if removed.pinned {
                        self.mounted_ikv = self.mounted_ikv.saturating_sub(1);
                    }
                }
            }
        }
        true
    }

    pub(super) fn host_make_room(&mut self, need: usize, allow_pinned: bool) -> bool {
        if self.host_budget_bytes == 0 && !allow_pinned {
            return false;
        }
        let budget = self.host_budget_bytes;
        if !allow_pinned && need > budget {
            return false;
        }
        let target = budget.saturating_sub(need);
        self.host_evict_to(target, allow_pinned)
    }

    /// Insert a host-resident NoPE chunk (no trailing SWA seam) at 0 VRAM cost.
    #[cfg(test)]
    pub(super) fn insert_host_chunk(&mut self, tokens: Vec<u32>, full_pages: Vec<Vec<u8>>, label: String, pinned: bool) -> bool {
        self.insert_host_chunk_with_seam(tokens, full_pages, None, label, pinned)
    }

    /// Insert a host-resident NoPE chunk or `.ikv` cartridge (optionally with a trailing SWA + CS
    /// seam!) at 0 VRAM cost.
    pub(super) fn insert_host_chunk_with_seam(
        &mut self,
        tokens: Vec<u32>,
        full_pages: Vec<Vec<u8>>,
        seam: Option<HostSeam>,
        label: String,
        pinned: bool,
    ) -> bool {
        if tokens.is_empty() || tokens.len() % KV_BLK != 0 || full_pages.len() != tokens.len() / KV_BLK {
            return false;
        }
        let has_new_seam = seam.is_some();
        if let Some(eid) = self.find_exact_id(&tokens, |e| matches!(e.tier, CacheTier::Host { .. })) {
            let need_replace = self.entries.get(&eid).is_some_and(|e| match &e.tier {
                CacheTier::Host { seam: None, .. } => has_new_seam,
                CacheTier::Host { seam: Some(ex), .. } => {
                    seam.as_ref().is_some_and(|ns| ns.pos0_valid && !ex.pos0_valid)
                }
                _ => false,
            });
            if !need_replace {
                self.clock += 1;
                let clk = self.clock;
                if let Some(existing) = self.entries.get_mut(&eid) {
                    if pinned && !existing.pinned {
                        existing.pinned = true;
                        if !label.is_empty() {
                            existing.label = label;
                        }
                        self.mounted_ikv += 1;
                    }
                    existing.last_used = clk;
                }
                return true;
            }
            if let Some(old) = self.remove_entry(eid) {
                if let CacheTier::Host { bytes, .. } = old.tier {
                    self.host_used_bytes = self.host_used_bytes.saturating_sub(bytes);
                }
                if old.pinned {
                    self.mounted_ikv = self.mounted_ikv.saturating_sub(1);
                }
            }
        }
        let seam_bytes = seam.as_ref().map_or(0, |s| {
            s.swa_pages.iter().map(|(_, p)| p.len()).sum::<usize>() + s.cs_seam.len()
        });
        let bytes: usize = full_pages.iter().map(|p| p.len()).sum::<usize>() + seam_bytes + tokens.len() * 4;
        if !pinned && !self.host_make_room(bytes, false) {
            return false;
        }
        if pinned && self.host_budget_bytes > 0 && self.host_used_bytes + bytes > self.host_budget_bytes {
            let _ = self.host_evict_to(self.host_budget_bytes.saturating_sub(bytes), false);
        }
        self.clock += 1;
        let clk = self.clock;
        self.insert_entry(
            tokens,
            CacheTier::Host { full_pages, seam, bytes },
            pinned,
            label,
            clk,
        );
        self.host_used_bytes += bytes;
        if pinned {
            self.mounted_ikv += 1;
        }
        true
    }

    /// O(1)-bucketed exact-prefix seam lookup across GPU (if `gpu_only`) or GPU + Host tiers.
    /// Returns `Some((id, on_host, exact))`, preferring longer matches and GPU on ties.
    fn find_seam_match(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize, gpu_only: bool) -> Option<(CacheId, bool, bool)> {
        if prompt.is_empty() {
            return None;
        }
        let mut best: Option<(CacheId, bool, usize, bool)> = None; // (id, on_host, len, exact)
        let mut check_id = |id: CacheId| {
            let Some(e) = self.entries.get(&id) else { return };
            if !e.has_pos0_seam() {
                return;
            }
            let on_host = !e.is_gpu();
            if gpu_only && on_host {
                return;
            }
            let elen = e.tokens.len();
            if elen == 0 || elen > prompt.len() {
                return;
            }
            if &prompt[..elen] != e.tokens.as_slice() {
                return;
            }
            let exact = elen == prompt.len();
            if exact {
                let ok_logits = e.first_logits_meta().is_some_and(|(cb, cp)| cb == cd_bits && cp == cd_pass);
                if !ok_logits {
                    return;
                }
            }
            let better = match best {
                None => true,
                Some((_, b_host, blen, _)) => elen > blen || (elen == blen && !on_host && b_host),
            };
            if better {
                best = Some((id, on_host, elen, exact));
            }
        };

        for &id in &self.short_ids {
            check_id(id);
        }
        if prompt.len() >= STITCH_ANCHOR {
            let hh = rolling_hash_init(&prompt[..STITCH_ANCHOR]);
            if let Some(ids) = self.head_index.get(&hh) {
                for &id in ids {
                    check_id(id);
                }
            }
        }
        best.map(|(id, on_host, _, exact)| (id, on_host, exact))
    }

    /// Exact-prefix seam match on GPU tier only (O(1) bucket lookup).
    pub(super) fn find_prefix(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize) -> Option<(CacheId, bool)> {
        self.find_seam_match(prompt, cd_bits, cd_pass, true).map(|(id, _, exact)| (id, exact))
    }

    /// Exact-prefix seam match across BOTH GPU VRAM and Host-RAM tiers (O(1) bucket lookup).
    /// Returns `Some((on_host, id, exact))`, preferring GPU on equal match length.
    pub(super) fn find_prefix_any_tier(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize) -> Option<(bool, CacheId, bool)> {
        self.find_seam_match(prompt, cd_bits, cd_pass, false)
            .map(|(id, on_host, exact)| (on_host, id, exact))
    }

    /// Promote a Host-RAM seam entry back into GPU VRAM (keeping the same logical content, returning
    /// its GPU `CacheId`). Caller must ensure `eng.paged` has enough free SWA and full pages.
    pub(super) fn promote_host_prefix(&mut self, eng: &Engine, host_id: CacheId) -> CacheId {
        let removed = self.remove_entry(host_id).expect("promote_host_prefix: missing host entry");
        let (full_pages, seam, bytes) = match removed.tier {
            CacheTier::Host { full_pages, seam: Some(s), bytes, .. } => (full_pages, s, bytes),
            _ => panic!("promote_host_prefix called on non-host-seam entry"),
        };
        self.host_used_bytes = self.host_used_bytes.saturating_sub(bytes);
        let (full_pids, swa_pids) = {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            let mut fp = Vec::with_capacity(full_pages.len());
            for _ in 0..full_pages.len() {
                fp.push(p.full.alloc());
            }
            let mut sp = Vec::with_capacity(seam.swa_pages.len());
            for &(lp, _) in &seam.swa_pages {
                sp.push((lp, p.swa.alloc()));
            }
            (fp, sp)
        };
        eng.gpu.sync();
        for (&pid, raw) in full_pids.iter().zip(&full_pages) {
            eng.write_page_all_slots_raw(1, pid, raw);
        }
        for (&(_, pid), (_, raw)) in swa_pids.iter().zip(&seam.swa_pages) {
            eng.write_page_all_slots_raw(0, pid, raw);
        }
        let gid = self.insert_gpu_seam_ex(
            removed.tokens,
            full_pids,
            swa_pids,
            seam.cs_seam,
            seam.first_logits,
            seam.parent_prompt_len,
            seam.pos0_valid,
            removed.pinned,
            removed.label,
        );
        self.host_promotions += 1;
        gid
    }

    /// Greedily match a contiguous sequence of GPU cached NoPE full-slot chunks from offset 0 of
    /// `prompt` using O(1) `head_index` lookups. Returns `Some` only when `replay_start > 0`.
    pub(super) fn match_nope_chunks(&self, prompt: &[u32]) -> Option<NopeChunkMatch> {
        if self.gpu_chunk_count == 0 || prompt.len() <= EXT {
            return None;
        }
        let mut off = 0usize;
        let mut ids = Vec::new();
        while off + STITCH_ANCHOR <= prompt.len() {
            let rem = &prompt[off..];
            let hh = rolling_hash_init(&rem[..STITCH_ANCHOR]);
            let Some(cands) = self.head_index.get(&hh) else { break };
            let mut best: Option<(CacheId, usize)> = None;
            for &id in cands {
                let Some(e) = self.entries.get(&id) else { continue };
                if !matches!(e.tier, CacheTier::Gpu { seam: None, .. }) {
                    continue;
                }
                let clen = e.tokens.len();
                if clen > 0 && clen <= rem.len() && &rem[..clen] == e.tokens.as_slice() {
                    if best.map_or(true, |(_, bl)| clen > bl) {
                        best = Some((id, clen));
                    }
                }
            }
            let Some((cid, clen)) = best else { break };
            ids.push(cid);
            off += clen;
        }
        let replay_start = nope_replay_start(prompt.len(), off);
        if replay_start == 0 {
            return None;
        }
        Some(NopeChunkMatch { chunk_ids: ids, replay_start })
    }

    /// Cross-user, arbitrary-offset NoPE full-attention span matcher across ALL unified entries
    /// (GPU & Host, mounted `.ikv` cartridges, chunks, and seam-attached entries).
    ///
    /// Uses the inverted `anchor_index` so lookup cost is strictly `O(prompt.len())` regardless of
    /// how many thousands of `.ikv` cartridges or conversations are cached!
    /// Seam-carrying page-aligned entries (e.g. `.ikv` v2) can match all the way up to
    /// `prompt.len() - 1` when the match reaches the cartridge's exact end, pasting the trailing
    /// SWA + CS seam directly with zero SWA replay!
    pub(super) fn match_nope_spans(&self, prompt: &[u32], start_pos: usize, swa_replay: usize) -> Vec<StitchedSpan> {
        let nope_limit = prompt.len().saturating_sub(swa_replay);
        let seam_limit = prompt.len().saturating_sub(1);
        let has_any_seam = self.gpu_seam_count > 0 || self.host_seam_count > 0;
        let scan_limit = if has_any_seam { seam_limit.max(nope_limit) } else { nope_limit };
        if scan_limit < start_pos + MIN_STITCH_LEN || self.anchor_index.is_empty() {
            return Vec::new();
        }
        let window_len = scan_limit - start_pos;
        if window_len < STITCH_ANCHOR {
            return Vec::new();
        }

        let mut pow = 1u64;
        for _ in 1..STITCH_ANCHOR {
            pow = pow.wrapping_mul(1_000_003);
        }

        let mut candidates: Vec<StitchedSpan> = Vec::new();
        // Deduplicate repeated extensions along the same `(entry_id, src_off - dst_off)` diagonal.
        let mut seen_diags: HashSet<(CacheId, isize)> = HashSet::new();

        let mut h = rolling_hash_init(&prompt[start_pos..start_pos + STITCH_ANCHOR]);
        let mut p = start_pos;
        while p + STITCH_ANCHOR <= scan_limit {
            if let Some(hits) = self.anchor_index.get(&h) {
                for &(eid, s) in hits {
                    let diag = (s as isize) - (p as isize);
                    if seen_diags.contains(&(eid, diag)) {
                        continue;
                    }
                    let Some(entry) = self.entries.get(&eid) else { continue };
                    let has_tail_seam = entry.has_seam() && entry.tokens.len() % KV_BLK == 0;
                    let ext_limit = if has_tail_seam { seam_limit } else { nope_limit };
                    if p + STITCH_ANCHOR > ext_limit {
                        continue;
                    }
                    let slen = (entry.tokens.len() / KV_BLK) * KV_BLK;
                    if s + STITCH_ANCHOR > slen {
                        continue;
                    }
                    let toks = entry.tokens.as_slice();
                    if toks[s..s + STITCH_ANCHOR] != prompt[p..p + STITCH_ANCHOR] {
                        continue;
                    }
                    seen_diags.insert((eid, diag));
                    // Extend left
                    let mut ls = s;
                    let mut lp = p;
                    while ls > 0 && lp > start_pos && toks[ls - 1] == prompt[lp - 1] {
                        ls -= 1;
                        lp -= 1;
                    }
                    // Extend right
                    let mut rs = s + STITCH_ANCHOR;
                    let mut rp = p + STITCH_ANCHOR;
                    while rs < slen && rp < ext_limit && toks[rs] == prompt[rp] {
                        rs += 1;
                        rp += 1;
                    }
                    let use_tail_seam = has_tail_seam && rs == entry.tokens.len();
                    if !use_tail_seam && rp > nope_limit {
                        if lp >= nope_limit {
                            continue;
                        }
                        let trim = rp - nope_limit;
                        rs -= trim;
                    }
                    let len = rs - ls;
                    if len >= MIN_STITCH_LEN {
                        candidates.push(StitchedSpan {
                            src_id: eid,
                            src_is_gpu: entry.is_gpu(),
                            src_off: ls,
                            dst_off: lp,
                            len,
                            use_tail_seam,
                        });
                    }
                }
            }
            if p + STITCH_ANCHOR == scan_limit {
                break;
            }
            let out = (prompt[p] as u64 + 1).wrapping_mul(pow);
            h = h
                .wrapping_sub(out)
                .wrapping_mul(1_000_003)
                .wrapping_add(prompt[p + STITCH_ANCHOR] as u64 + 1);
            p += 1;
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        // Prefer longest spans; on ties prefer tail-seam > GPU > Host, then page-aligned > unaligned.
        candidates.sort_by(|a, b| {
            b.len
                .cmp(&a.len)
                .then_with(|| b.use_tail_seam.cmp(&a.use_tail_seam))
                .then_with(|| b.src_is_gpu.cmp(&a.src_is_gpu))
                .then_with(|| {
                    let al_a = a.src_off % KV_BLK == 0 && a.dst_off % KV_BLK == 0;
                    let al_b = b.src_off % KV_BLK == 0 && b.dst_off % KV_BLK == 0;
                    al_b.cmp(&al_a)
                })
                .then_with(|| a.dst_off.cmp(&b.dst_off))
        });

        // Greedily accept non-overlapping spans (trimmed to fit if needed).
        let mut chosen: Vec<StitchedSpan> = Vec::new();
        for mut c in candidates {
            let mut blocked = false;
            for ch in &chosen {
                let c_end = c.dst_off + c.len;
                let ch_end = ch.dst_off + ch.len;
                if c.dst_off < ch_end && c_end > ch.dst_off {
                    if c.dst_off >= ch.dst_off && c_end <= ch_end {
                        blocked = true;
                        break;
                    }
                    if c.dst_off < ch.dst_off {
                        c.len = ch.dst_off - c.dst_off;
                        c.use_tail_seam = false;
                    } else {
                        let shift = ch_end - c.dst_off;
                        c.src_off += shift;
                        c.dst_off = ch_end;
                        c.len = c.len.saturating_sub(shift);
                    }
                }
            }
            if !blocked && !c.use_tail_seam && c.dst_off + c.len > nope_limit {
                c.len = nope_limit.saturating_sub(c.dst_off);
            }
            if !blocked && c.len >= MIN_STITCH_LEN {
                chosen.push(c);
                if chosen.len() >= 8 {
                    break;
                }
            }
        }
        chosen.sort_by_key(|s| s.dst_off);
        chosen
    }

    pub(super) fn touch(&mut self, id: CacheId) {
        self.clock += 1;
        if let Some(e) = self.entries.get_mut(&id) {
            e.last_used = self.clock;
        }
    }

    pub(super) fn contains_exact_prefix(&self, tokens: &[u32]) -> bool {
        self.find_exact_id(tokens, |e| matches!(e.tier, CacheTier::Gpu { seam: Some(_), .. })).is_some()
    }

    pub(super) fn contains_exact_chunk(&self, tokens: &[u32]) -> bool {
        self.find_exact_id(tokens, |e| matches!(e.tier, CacheTier::Gpu { seam: None, .. })).is_some()
    }

    /// Lowest-index tie-breaking argmax matching GPU `k_argmax_b1`/`k_argmax_b2`.
    pub(super) fn argmax_low_tie(lg: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    /// Pick which GPU cache entry to evict (`Some(CacheId)`), preferring entries that will
    /// actually return at least one page (`refs == 1`) while skipping protected `CacheId`s.
    pub(super) fn pick_lru_evict<F>(&self, skip_ids: &[CacheId], mut pid_refs: F) -> Option<CacheId>
    where
        F: FnMut(usize, u32) -> u32,
    {
        if self.gpu_seam_count == 0 && self.gpu_chunk_count == 0 {
            return None;
        }
        let mut best_freeing: Option<(CacheId, u64)> = None;
        let mut best_any: Option<(CacheId, u64)> = None;
        for e in self.entries.values() {
            let CacheTier::Gpu { ref full_pids, ref seam } = e.tier else { continue };
            if skip_ids.contains(&e.id) {
                continue;
            }
            let frees = full_pids.iter().any(|&pid| pid_refs(1, pid) == 1)
                || seam.as_ref().is_some_and(|s| s.swa_pids.iter().any(|&(_, pid)| pid_refs(0, pid) == 1));
            if frees && best_freeing.map_or(true, |(_, t)| e.last_used < t) {
                best_freeing = Some((e.id, e.last_used));
            }
            if best_any.map_or(true, |(_, t)| e.last_used < t) {
                best_any = Some((e.id, e.last_used));
            }
        }
        best_freeing.or(best_any).map(|(id, _)| id)
    }

    /// Evict the least-recently-used GPU cache entry across the unified map (skipping protected
    /// `CacheId`s), spilling its raw pages into Host RAM before unpinning so evicted agent
    /// contexts & chunks promote back in ~1–2 ms!
    pub(super) fn evict_one_lru(&mut self, eng: &Engine, skip_ids: &[CacheId]) -> bool {
        let victim_id = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            self.pick_lru_evict(skip_ids, |kind, pid| p.pid_refs(kind, pid))
        };
        let Some(vid) = victim_id else { return false };

        let (n_swa_slots, n_full_slots) = eng.paged_slot_counts();
        let swa_stride = n_swa_slots * eng.kind_page_bytes(0);
        let full_stride = n_full_slots * eng.kind_page_bytes(1);

        let removed = self.remove_entry(vid).expect("evict_one_lru: missing victim");
        let (full_pids, seam) = match removed.tier {
            CacheTier::Gpu { full_pids, seam } => (full_pids, seam),
            CacheTier::Host { .. } => unreachable!(),
        };

        if let Some(seam) = seam {
            let bytes = full_pids.len() * full_stride
                + seam.swa_pids.len() * swa_stride
                + seam.cs_seam.len()
                + removed.tokens.len() * 4;
            // Safe surgical deduplication in Host RAM for seam-attached entries:
            if let Some(hid) = self.find_exact_id(&removed.tokens, |e| matches!(e.tier, CacheTier::Host { seam: Some(_), .. })) {
                if let Some(existing) = self.entries.get_mut(&hid) {
                    if let CacheTier::Host { seam: Some(ref mut hs), .. } = existing.tier {
                        if hs.first_logits.is_none() && seam.first_logits.is_some() {
                            hs.first_logits = seam.first_logits;
                        }
                        if seam.pos0_valid {
                            hs.pos0_valid = true;
                        }
                    }
                    if removed.pinned && !existing.pinned {
                        existing.pinned = true;
                        if !removed.label.is_empty() {
                            existing.label = removed.label;
                        }
                    }
                    existing.last_used = existing.last_used.max(removed.last_used);
                }
            } else if removed.pinned {
                // Pinned mounted `.ikv` cartridges ALWAYS spill back to Host RAM intact!
                if self.host_budget_bytes > 0 && self.host_used_bytes + bytes > self.host_budget_bytes {
                    let _ = self.host_evict_to(self.host_budget_bytes.saturating_sub(bytes), false);
                }
                eng.gpu.sync();
                let full_pages: Vec<Vec<u8>> = full_pids
                    .iter()
                    .map(|&pid| eng.read_page_all_slots_raw(1, pid))
                    .collect();
                let swa_pages: Vec<(usize, Vec<u8>)> = seam
                    .swa_pids
                    .iter()
                    .map(|&(lp, pid)| (lp, eng.read_page_all_slots_raw(0, pid)))
                    .collect();
                self.insert_entry(
                    removed.tokens,
                    CacheTier::Host {
                        full_pages,
                        seam: Some(HostSeam {
                            swa_pages,
                            cs_seam: seam.cs_seam,
                            first_logits: seam.first_logits,
                            parent_prompt_len: seam.parent_prompt_len,
                            pos0_valid: seam.pos0_valid,
                        }),
                        bytes,
                    },
                    true,
                    removed.label,
                    removed.last_used,
                );
                self.host_used_bytes += bytes;
                self.host_spills += 1;
            } else {
                let superseded_by_own_decode = self.entries.values().any(|hp| {
                    matches!(hp.tier, CacheTier::Host { seam: Some(ref hs), .. } if hs.parent_prompt_len == Some(removed.tokens.len()))
                        && hp.tokens.starts_with(&removed.tokens)
                });
                let superseded_by_gpu = self.entries.values().any(|gp| {
                    matches!(gp.tier, CacheTier::Gpu { seam: Some(_), .. })
                        && gp.tokens.len() > removed.tokens.len()
                        && gp.tokens.starts_with(&removed.tokens)
                });
                if self.host_budget_bytes > 0 && !superseded_by_own_decode && !superseded_by_gpu {
                    let parent_id = seam.parent_prompt_len.and_then(|plen| {
                        self.find_exact_id(&removed.tokens[..plen], |e| {
                            !e.pinned && matches!(e.tier, CacheTier::Host { seam: Some(_), .. })
                        })
                    });
                    let reclaim = parent_id.map_or(0, |pid| match self.entries.get(&pid) {
                        Some(CacheEntry { tier: CacheTier::Host { bytes: b, .. }, .. }) => *b,
                        _ => 0,
                    });
                    let net_need = bytes.saturating_sub(reclaim);
                    if bytes <= self.host_budget_bytes && self.host_make_room(net_need, false) {
                        if let Some(plen) = seam.parent_prompt_len {
                            if let Some(pid) = self.find_exact_id(&removed.tokens[..plen], |e| {
                                !e.pinned && matches!(e.tier, CacheTier::Host { seam: Some(_), .. })
                            }) {
                                if let Some(old) = self.remove_entry(pid) {
                                    if let CacheTier::Host { bytes: ob, .. } = old.tier {
                                        self.host_used_bytes = self.host_used_bytes.saturating_sub(ob);
                                    }
                                }
                            }
                        }
                        eng.gpu.sync();
                        let full_pages: Vec<Vec<u8>> = full_pids
                            .iter()
                            .map(|&pid| eng.read_page_all_slots_raw(1, pid))
                            .collect();
                        let swa_pages: Vec<(usize, Vec<u8>)> = seam
                            .swa_pids
                            .iter()
                            .map(|&(lp, pid)| (lp, eng.read_page_all_slots_raw(0, pid)))
                            .collect();
                        self.insert_entry(
                            removed.tokens,
                            CacheTier::Host {
                                full_pages,
                                seam: Some(HostSeam {
                                    swa_pages,
                                    cs_seam: seam.cs_seam,
                                    first_logits: seam.first_logits,
                                    parent_prompt_len: seam.parent_prompt_len,
                                    pos0_valid: seam.pos0_valid,
                                }),
                                bytes,
                            },
                            false,
                            removed.label,
                            removed.last_used,
                        );
                        self.host_used_bytes += bytes;
                        self.host_spills += 1;
                    }
                }
            }
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            for &(_, pid) in &seam.swa_pids {
                p.unpin_pid(0, pid);
            }
            for &pid in &full_pids {
                p.unpin_pid(1, pid);
            }
        } else {
            if (removed.pinned || self.host_budget_bytes > 0)
                && self.find_exact_id(&removed.tokens, |e| matches!(e.tier, CacheTier::Host { seam: None, .. })).is_none()
            {
                let bytes = full_pids.len() * full_stride + removed.tokens.len() * 4;
                let ok = if removed.pinned {
                    if self.host_budget_bytes > 0 && self.host_used_bytes + bytes > self.host_budget_bytes {
                        let _ = self.host_evict_to(self.host_budget_bytes.saturating_sub(bytes), false);
                    }
                    true
                } else {
                    self.host_make_room(bytes, false)
                };
                if ok {
                    eng.gpu.sync();
                    let full_pages: Vec<Vec<u8>> = full_pids
                        .iter()
                        .map(|&pid| eng.read_page_all_slots_raw(1, pid))
                        .collect();
                    self.insert_entry(
                        removed.tokens,
                        CacheTier::Host { full_pages, seam: None, bytes },
                        removed.pinned,
                        removed.label,
                        removed.last_used,
                    );
                    self.host_used_bytes += bytes;
                    self.host_spills += 1;
                }
            }
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            for &pid in &full_pids {
                p.unpin_pid(1, pid);
            }
        }
        self.evictions += 1;
        true
    }

    pub(super) fn clear(&mut self, eng: &Engine) {
        let mut pg = eng.paged.borrow_mut();
        if let Some(p) = pg.as_mut() {
            for (_, e) in self.entries.drain() {
                if let CacheTier::Gpu { full_pids, seam } = e.tier {
                    if let Some(s) = seam {
                        for &(_, pid) in &s.swa_pids {
                            p.unpin_pid(0, pid);
                        }
                    }
                    for &pid in &full_pids {
                        p.unpin_pid(1, pid);
                    }
                }
            }
        } else {
            self.entries.clear();
        }
        self.anchor_index.clear();
        self.exact_index.clear();
        self.head_index.clear();
        self.short_ids.clear();
        self.gpu_seam_count = 0;
        self.gpu_chunk_count = 0;
        self.host_seam_count = 0;
        self.host_chunk_count = 0;
        self.host_used_bytes = 0;
        self.mounted_ikv = 0;
    }
}
