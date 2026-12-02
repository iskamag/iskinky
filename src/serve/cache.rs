use std::collections::HashMap;

use crate::engine::{Engine, EXT};
use crate::paged::KV_BLK;

// ============================================================================
// Phase 3d ChunkCache (exact-prefix + position-free NoPE full-slot chunks)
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

pub(super) fn default_host_cache_bytes() -> usize {
    let mib = std::env::var("INK_HOST_CACHE_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_HOST_CACHE_MIB);
    mib.saturating_mul(1 << 20)
}

pub(super) struct PrefixEntry {
    pub(super) tokens: Vec<u32>,
    pub(super) full_pids: Vec<u32>,
    pub(super) swa_pids: Vec<(usize, u32)>,
    pub(super) cs_seam: Vec<u8>,
    /// Cached final-token logits + (loop_cd_bits, loop_cd_pass) for exact full-prompt hits.
    pub(super) first_logits: Option<(Vec<f32>, u32, usize)>,
    /// Set to `Some(prompt.len())` for decode-end captures (`prompt + output`) so Host-RAM spill
    /// can safely replace only its own superseded `prompt` entry without touching shared system prompts.
    pub(super) parent_prompt_len: Option<usize>,
    pub(super) last_used: u64,
}

/// Host-RAM spilled exact-prefix entry (raw page bytes across all slots, lossless for fp16/kv8/kv4).
pub(super) struct HostPrefixEntry {
    pub(super) tokens: Vec<u32>,
    pub(super) full_pages: Vec<Vec<u8>>,
    pub(super) swa_pages: Vec<(usize, Vec<u8>)>,
    pub(super) cs_seam: Vec<u8>,
    pub(super) first_logits: Option<(Vec<f32>, u32, usize)>,
    pub(super) parent_prompt_len: Option<usize>,
    pub(super) bytes: usize,
    pub(super) last_used: u64,
}

/// Position-independent NoPE chunk entry: pins ONLY the 8 full-attention pages (zero SWA pages).
pub(super) struct NopeChunkEntry {
    pub(super) tokens: Vec<u32>,
    pub(super) full_pids: Vec<u32>,
    pub(super) last_used: u64,
}

/// Host-RAM NoPE chunk or mounted `.ikv` cartridge (zero GPU VRAM until hit!).
pub(super) struct HostNopeChunkEntry {
    pub(super) tokens: Vec<u32>,
    pub(super) full_pages: Vec<Vec<u8>>,
    pub(super) bytes: usize,
    pub(super) last_used: u64,
    pub(super) pinned: bool,
    #[allow(dead_code)]
    pub(super) label: String,
}

pub(super) struct NopeChunkMatch {
    pub(super) chunk_indices: Vec<usize>,
    pub(super) replay_start: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NopeSourceRef {
    GpuChunk(usize),
    HostChunk(usize),
    GpuPrefix(usize),
    HostPrefix(usize),
}

impl NopeSourceRef {
    pub(super) fn is_gpu(self) -> bool {
        matches!(self, NopeSourceRef::GpuChunk(_) | NopeSourceRef::GpuPrefix(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StitchedSpan {
    pub(super) src: NopeSourceRef,
    pub(super) src_off: usize,
    pub(super) dst_off: usize,
    pub(super) len: usize,
}

pub(super) fn rolling_hash_init(toks: &[u32]) -> u64 {
    let mut h = 0u64;
    for &t in toks {
        h = h.wrapping_mul(1_000_003).wrapping_add(t as u64 + 1);
    }
    h
}

pub(super) struct ChunkCache {
    pub(super) prefixes: Vec<PrefixEntry>,
    pub(super) chunks: Vec<NopeChunkEntry>,
    pub(super) host_prefixes: Vec<HostPrefixEntry>,
    pub(super) host_chunks: Vec<HostNopeChunkEntry>,
    pub(super) host_budget_bytes: usize,
    pub(super) host_used_bytes: usize,
    pub(super) host_spills: usize,
    pub(super) host_promotions: usize,
    pub(super) mounted_ikv: usize,
    pub(super) clock: u64,
    pub(super) evictions: usize,
}

impl ChunkCache {
    pub(super) fn new() -> ChunkCache {
        ChunkCache {
            prefixes: Vec::new(),
            chunks: Vec::new(),
            host_prefixes: Vec::new(),
            host_chunks: Vec::new(),
            host_budget_bytes: default_host_cache_bytes(),
            host_used_bytes: 0,
            host_spills: 0,
            host_promotions: 0,
            mounted_ikv: 0,
            clock: 0,
            evictions: 0,
        }
    }

    pub(super) fn set_host_budget_bytes(&mut self, budget: usize) {
        self.host_budget_bytes = budget;
        if budget == 0 {
            self.host_prefixes.clear();
            self.host_chunks.retain(|c| c.pinned);
            self.host_used_bytes = self.host_chunks.iter().map(|c| c.bytes).sum();
        } else {
            let _ = self.host_evict_to(budget, false);
        }
    }

    /// Evict LRU entries from Host RAM until `host_used_bytes <= target_bytes`.
    /// Never evicts `pinned` `.ikv` cartridges unless `allow_pinned` is true.
    pub(super) fn host_evict_to(&mut self, target_bytes: usize, allow_pinned: bool) -> bool {
        while self.host_used_bytes > target_bytes {
            let mut victim: Option<(bool, usize, u64)> = None; // (is_chunk, idx, last_used)
            for (i, e) in self.host_prefixes.iter().enumerate() {
                if victim.map_or(true, |(_, _, t)| e.last_used < t) {
                    victim = Some((false, i, e.last_used));
                }
            }
            for (i, c) in self.host_chunks.iter().enumerate() {
                if c.pinned && !allow_pinned { continue; }
                if victim.map_or(true, |(_, _, t)| c.last_used < t) {
                    victim = Some((true, i, c.last_used));
                }
            }
            let Some((is_chunk, idx, _)) = victim else {
                return false;
            };
            if is_chunk {
                let c = self.host_chunks.swap_remove(idx);
                self.host_used_bytes = self.host_used_bytes.saturating_sub(c.bytes);
            } else {
                let e = self.host_prefixes.swap_remove(idx);
                self.host_used_bytes = self.host_used_bytes.saturating_sub(e.bytes);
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

    /// Insert a host-resident NoPE chunk (e.g. a mounted `.ikv` cartridge or slice) at 0 VRAM cost.
    pub(super) fn insert_host_chunk(&mut self, tokens: Vec<u32>, full_pages: Vec<Vec<u8>>, label: String, pinned: bool) -> bool {
        if tokens.is_empty() || tokens.len() % KV_BLK != 0 || full_pages.len() != tokens.len() / KV_BLK {
            return false;
        }
        if let Some(existing) = self.host_chunks.iter_mut().find(|c| c.tokens == tokens) {
            if pinned && !existing.pinned {
                existing.pinned = true;
                if !label.is_empty() {
                    existing.label = label;
                }
                self.mounted_ikv += 1;
            }
            self.clock += 1;
            existing.last_used = self.clock;
            return true;
        }
        let bytes: usize = full_pages.iter().map(|p| p.len()).sum::<usize>() + tokens.len() * 4;
        if !pinned && !self.host_make_room(bytes, false) {
            return false;
        }
        if pinned && self.host_budget_bytes > 0 && self.host_used_bytes + bytes > self.host_budget_bytes {
            let _ = self.host_evict_to(self.host_budget_bytes.saturating_sub(bytes), false);
        }
        self.clock += 1;
        let clk = self.clock;
        self.host_chunks.push(HostNopeChunkEntry {
            tokens,
            full_pages,
            bytes,
            last_used: clk,
            pinned,
            label,
        });
        self.host_used_bytes += bytes;
        if pinned {
            self.mounted_ikv += 1;
        }
        true
    }

    /// Exact-prefix match on GPU tier only (used by unit tests and fast path).
    pub(super) fn find_prefix(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize) -> Option<(usize, bool)> {
        let mut best: Option<(usize, usize, bool)> = None; // (idx, len, exact)
        for (i, e) in self.prefixes.iter().enumerate() {
            let elen = e.tokens.len();
            if elen == 0 || elen > prompt.len() { continue; }
            if &prompt[..elen] != e.tokens.as_slice() { continue; }
            let exact = elen == prompt.len();
            if exact {
                let ok_logits = e.first_logits.as_ref().is_some_and(|&(_, cb, cp)| cb == cd_bits && cp == cd_pass);
                if !ok_logits { continue; }
            }
            if best.map_or(true, |(_, blen, _)| elen > blen) {
                best = Some((i, elen, exact));
            }
        }
        best.map(|(i, _, exact)| (i, exact))
    }

    /// Exact-prefix match across BOTH GPU VRAM and Host-RAM spill tier.
    /// Returns `Some((on_host, idx, exact))`, preferring GPU on equal match length.
    pub(super) fn find_prefix_any_tier(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize) -> Option<(bool, usize, bool)> {
        let mut best: Option<(bool, usize, usize, bool)> = None; // (on_host, idx, len, exact)
        for (i, e) in self.prefixes.iter().enumerate() {
            let elen = e.tokens.len();
            if elen == 0 || elen > prompt.len() { continue; }
            if &prompt[..elen] != e.tokens.as_slice() { continue; }
            let exact = elen == prompt.len();
            if exact {
                let ok_logits = e.first_logits.as_ref().is_some_and(|&(_, cb, cp)| cb == cd_bits && cp == cd_pass);
                if !ok_logits { continue; }
            }
            if best.map_or(true, |(_, _, blen, _)| elen > blen) {
                best = Some((false, i, elen, exact));
            }
        }
        for (i, e) in self.host_prefixes.iter().enumerate() {
            let elen = e.tokens.len();
            if elen == 0 || elen > prompt.len() { continue; }
            if &prompt[..elen] != e.tokens.as_slice() { continue; }
            let exact = elen == prompt.len();
            if exact {
                let ok_logits = e.first_logits.as_ref().is_some_and(|&(_, cb, cp)| cb == cd_bits && cp == cd_pass);
                if !ok_logits { continue; }
            }
            // Strictly greater than GPU match so GPU always wins ties!
            if best.map_or(true, |(_, _, blen, _)| elen > blen) {
                best = Some((true, i, elen, exact));
            }
        }
        best.map(|(on_host, i, _, exact)| (on_host, i, exact))
    }

    /// Promote a Host-RAM spilled prefix back into GPU VRAM `self.prefixes`.
    /// Caller must ensure `eng.paged` has at least `hp.swa_pages.len()` free SWA pages and
    /// `hp.full_pages.len()` free full pages.
    pub(super) fn promote_host_prefix(&mut self, eng: &Engine, host_idx: usize) -> usize {
        let hp = self.host_prefixes.swap_remove(host_idx);
        self.host_used_bytes = self.host_used_bytes.saturating_sub(hp.bytes);
        let (full_pids, swa_pids) = {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            let mut fp = Vec::with_capacity(hp.full_pages.len());
            for _ in 0..hp.full_pages.len() {
                fp.push(p.full.alloc());
            }
            let mut sp = Vec::with_capacity(hp.swa_pages.len());
            for &(lp, _) in &hp.swa_pages {
                sp.push((lp, p.swa.alloc()));
            }
            (fp, sp)
        };
        eng.gpu.sync();
        for (&pid, raw) in full_pids.iter().zip(&hp.full_pages) {
            eng.write_page_all_slots_raw(1, pid, raw);
        }
        for (&(_, pid), (_, raw)) in swa_pids.iter().zip(&hp.swa_pages) {
            eng.write_page_all_slots_raw(0, pid, raw);
        }
        self.clock += 1;
        let clk = self.clock;
        self.prefixes.push(PrefixEntry {
            tokens: hp.tokens,
            full_pids,
            swa_pids,
            cs_seam: hp.cs_seam,
            first_logits: hp.first_logits,
            parent_prompt_len: hp.parent_prompt_len,
            last_used: clk,
        });
        self.host_promotions += 1;
        self.prefixes.len() - 1
    }

    /// Greedily match a contiguous sequence of GPU cached NoPE full-slot chunks from offset 0 of `prompt`.
    /// Returns `Some` only when `replay_start > 0` (at least one full-attention page can be reused
    /// zero-compute outside the trailing 1024-token SWA boundary).
    pub(super) fn match_nope_chunks(&self, prompt: &[u32]) -> Option<NopeChunkMatch> {
        if self.chunks.is_empty() || prompt.len() <= EXT { return None; }
        let mut off = 0usize;
        let mut indices = Vec::new();
        while off < prompt.len() {
            let rem = &prompt[off..];
            let mut best: Option<(usize, usize)> = None;
            for (i, c) in self.chunks.iter().enumerate() {
                let clen = c.tokens.len();
                if clen > 0 && clen <= rem.len() && &rem[..clen] == c.tokens.as_slice() {
                    if best.map_or(true, |(_, bl)| clen > bl) {
                        best = Some((i, clen));
                    }
                }
            }
            let Some((ci, clen)) = best else { break };
            indices.push(ci);
            off += clen;
        }
        let replay_start = nope_replay_start(prompt.len(), off);
        if replay_start == 0 { return None; }
        Some(NopeChunkMatch { chunk_indices: indices, replay_start })
    }

    /// Cross-user, arbitrary-offset NoPE full-attention span matcher across ALL cached sources
    /// (`chunks`, `host_chunks` / `.ikv` cartridges, `prefixes`, and `host_prefixes`).
    ///
    /// Searches `prompt[start_pos .. prompt.len().saturating_sub(swa_replay)]` using a 16-token
    /// stride anchor index so matching works at ANY offset (even non-32-aligned private prefixes!).
    pub(super) fn match_nope_spans(&self, prompt: &[u32], start_pos: usize, swa_replay: usize) -> Vec<StitchedSpan> {
        let stitch_limit = prompt.len().saturating_sub(swa_replay);
        if stitch_limit < start_pos + MIN_STITCH_LEN {
            return Vec::new();
        }
        let window_len = stitch_limit - start_pos;
        if window_len < STITCH_ANCHOR {
            return Vec::new();
        }

        // Hash prompt anchors at stride `STITCH_ANCHOR` (16 tokens). Any match >= 64 tokens must
        // contain at least three aligned 16-token prompt anchors!
        let mut anchors: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut p = start_pos;
        while p + STITCH_ANCHOR <= stitch_limit {
            let h = rolling_hash_init(&prompt[p..p + STITCH_ANCHOR]);
            let b = anchors.entry(h).or_default();
            if b.len() < 16 {
                b.push(p);
            }
            p += STITCH_ANCHOR;
        }
        if anchors.is_empty() {
            return Vec::new();
        }

        let mut pow = 1u64;
        for _ in 1..STITCH_ANCHOR {
            pow = pow.wrapping_mul(1_000_003);
        }

        let mut candidates: Vec<StitchedSpan> = Vec::new();
        let mut scan_source = |src: NopeSourceRef, toks: &[u32]| {
            // Only scan complete full-attention pages of the source (`len / 32 * 32`).
            let slen = (toks.len() / KV_BLK) * KV_BLK;
            if slen < MIN_STITCH_LEN {
                return;
            }
            let mut h = rolling_hash_init(&toks[..STITCH_ANCHOR]);
            let mut s = 0usize;
            while s + STITCH_ANCHOR <= slen {
                if let Some(p_offs) = anchors.get(&h) {
                    let mut best_end_s = s;
                    for &po in p_offs {
                        if toks[s..s + STITCH_ANCHOR] != prompt[po..po + STITCH_ANCHOR] {
                            continue;
                        }
                        // Extend left
                        let mut ls = s;
                        let mut lp = po;
                        while ls > 0 && lp > start_pos && toks[ls - 1] == prompt[lp - 1] {
                            ls -= 1;
                            lp -= 1;
                        }
                        // Extend right
                        let mut rs = s + STITCH_ANCHOR;
                        let mut rp = po + STITCH_ANCHOR;
                        while rs < slen && rp < stitch_limit && toks[rs] == prompt[rp] {
                            rs += 1;
                            rp += 1;
                        }
                        let len = rs - ls;
                        if len >= MIN_STITCH_LEN {
                            candidates.push(StitchedSpan {
                                src,
                                src_off: ls,
                                dst_off: lp,
                                len,
                            });
                            best_end_s = best_end_s.max(rs);
                        }
                    }
                    if best_end_s > s {
                        s = best_end_s;
                        if s + STITCH_ANCHOR <= slen {
                            h = rolling_hash_init(&toks[s..s + STITCH_ANCHOR]);
                        }
                        continue;
                    }
                }
                if s + STITCH_ANCHOR == slen {
                    break;
                }
                let out = (toks[s] as u64 + 1).wrapping_mul(pow);
                h = h.wrapping_sub(out).wrapping_mul(1_000_003).wrapping_add(toks[s + STITCH_ANCHOR] as u64 + 1);
                s += 1;
            }
        };

        for (i, c) in self.chunks.iter().enumerate() {
            scan_source(NopeSourceRef::GpuChunk(i), &c.tokens);
        }
        for (i, c) in self.host_chunks.iter().enumerate() {
            scan_source(NopeSourceRef::HostChunk(i), &c.tokens);
        }
        for (i, e) in self.prefixes.iter().enumerate() {
            scan_source(NopeSourceRef::GpuPrefix(i), &e.tokens);
        }
        for (i, e) in self.host_prefixes.iter().enumerate() {
            scan_source(NopeSourceRef::HostPrefix(i), &e.tokens);
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        // Prefer longest spans; on ties prefer GPU > Host, then page-aligned zero-copy > unaligned.
        candidates.sort_by(|a, b| {
            b.len.cmp(&a.len)
                .then_with(|| b.src.is_gpu().cmp(&a.src.is_gpu()))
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
            // Skip or trim against already-chosen spans.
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
                    } else {
                        let shift = ch_end - c.dst_off;
                        c.src_off += shift;
                        c.dst_off = ch_end;
                        c.len = c.len.saturating_sub(shift);
                    }
                }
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

    pub(super) fn touch_prefix(&mut self, idx: usize) {
        self.clock += 1;
        self.prefixes[idx].last_used = self.clock;
    }

    pub(super) fn touch_chunk(&mut self, idx: usize) {
        self.clock += 1;
        self.chunks[idx].last_used = self.clock;
    }

    pub(super) fn touch_host_chunk(&mut self, idx: usize) {
        self.clock += 1;
        self.host_chunks[idx].last_used = self.clock;
    }

    pub(super) fn touch_host_prefix(&mut self, idx: usize) {
        self.clock += 1;
        self.host_prefixes[idx].last_used = self.clock;
    }

    pub(super) fn contains_exact_prefix(&self, tokens: &[u32]) -> bool {
        self.prefixes.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    pub(super) fn contains_exact_chunk(&self, tokens: &[u32]) -> bool {
        self.chunks.iter().any(|e| e.tokens.as_slice() == tokens)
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

    /// Pick which cache entry to evict (`Some((is_chunk, idx))`), preferring entries that will
    /// actually return at least one page (`refs == 1`) while skipping protected indices.
    pub(super) fn pick_lru_evict<F>(&self, skip_prefixes: &[usize], skip_chunks: &[usize], mut pid_refs: F) -> Option<(bool, usize)>
    where
        F: FnMut(usize, u32) -> u32,
    {
        if self.prefixes.is_empty() && self.chunks.is_empty() { return None; }
        let mut best_freeing: Option<(bool, usize, u64)> = None;
        let mut best_any: Option<(bool, usize, u64)> = None;
        for (i, e) in self.prefixes.iter().enumerate() {
            if skip_prefixes.contains(&i) { continue; }
            let frees = e.swa_pids.iter().any(|&(_, pid)| pid_refs(0, pid) == 1)
                || e.full_pids.iter().any(|&pid| pid_refs(1, pid) == 1);
            if frees && best_freeing.map_or(true, |(_, _, t)| e.last_used < t) {
                best_freeing = Some((false, i, e.last_used));
            }
            if best_any.map_or(true, |(_, _, t)| e.last_used < t) {
                best_any = Some((false, i, e.last_used));
            }
        }
        for (i, c) in self.chunks.iter().enumerate() {
            if skip_chunks.contains(&i) { continue; }
            let frees = c.full_pids.iter().any(|&pid| pid_refs(1, pid) == 1);
            if frees && best_freeing.map_or(true, |(_, _, t)| c.last_used < t) {
                best_freeing = Some((true, i, c.last_used));
            }
            if best_any.map_or(true, |(_, _, t)| c.last_used < t) {
                best_any = Some((true, i, c.last_used));
            }
        }
        best_freeing.or(best_any).map(|(is_chunk, idx, _)| (is_chunk, idx))
    }

    /// Evict the least-recently-used GPU cache entry across both prefix and NoPE chunk entries
    /// (skipping protected indices), spilling its raw pages into Host RAM (`host_prefixes`/`host_chunks`)
    /// before unpinning so evicted agent contexts & chunks promote back in ~1–2 ms!
    pub(super) fn evict_one_lru(&mut self, eng: &Engine, skip_prefixes: &[usize], skip_chunks: &[usize]) -> bool {
        let victim = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            self.pick_lru_evict(skip_prefixes, skip_chunks, |kind, pid| p.pid_refs(kind, pid))
        };
        let Some((is_chunk, idx)) = victim else { return false };

        let (n_swa_slots, n_full_slots) = eng.paged_slot_counts();
        let swa_stride = n_swa_slots * eng.kind_page_bytes(0);
        let full_stride = n_full_slots * eng.kind_page_bytes(1);

        if is_chunk {
            let c = self.chunks.swap_remove(idx);
            if self.host_budget_bytes > 0 && !self.host_chunks.iter().any(|hc| hc.tokens == c.tokens) {
                let bytes = c.full_pids.len() * full_stride + c.tokens.len() * 4;
                if self.host_make_room(bytes, false) {
                    eng.gpu.sync();
                    let full_pages: Vec<Vec<u8>> = c.full_pids.iter()
                        .map(|&pid| eng.read_page_all_slots_raw(1, pid))
                        .collect();
                    self.host_chunks.push(HostNopeChunkEntry {
                        tokens: c.tokens,
                        full_pages,
                        bytes,
                        last_used: c.last_used,
                        pinned: false,
                        label: String::new(),
                    });
                    self.host_used_bytes += bytes;
                    self.host_spills += 1;
                }
            }
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            for &pid in &c.full_pids { p.unpin_pid(1, pid); }
        } else {
            let e = self.prefixes.swap_remove(idx);
            // Safe surgical deduplication in Host RAM:
            // 1. Exact duplicate already in Host RAM -> upgrade `first_logits` if newly available.
            // 2. Superseded turn-1 prompt whose exact decode-end extension (`parent_prompt_len == Some(e.tokens.len())`)
            //    is already in Host RAM -> skip spilling duplicate.
            // 3. Decode-end capture (`parent_prompt_len == Some(plen)`) -> only replace its OWN exact parent
            //    `e.tokens[..plen]` AFTER verifying `bytes` fits in Host RAM (never touches shared system prompts!).
            if let Some(existing) = self.host_prefixes.iter_mut().find(|hp| hp.tokens == e.tokens) {
                if existing.first_logits.is_none() && e.first_logits.is_some() {
                    existing.first_logits = e.first_logits;
                }
                existing.last_used = existing.last_used.max(e.last_used);
            } else {
                let superseded_by_own_decode = self.host_prefixes.iter().any(|hp| {
                    hp.parent_prompt_len == Some(e.tokens.len()) && hp.tokens.starts_with(&e.tokens)
                });
                let superseded_by_gpu = self.prefixes.iter().any(|gp| {
                    gp.tokens.len() > e.tokens.len() && gp.tokens.starts_with(&e.tokens)
                });
                if self.host_budget_bytes > 0 && !superseded_by_own_decode && !superseded_by_gpu {
                    let bytes = e.full_pids.len() * full_stride
                        + e.swa_pids.len() * swa_stride
                        + e.cs_seam.len()
                        + e.tokens.len() * 4;
                    let parent_idx = e.parent_prompt_len.and_then(|plen| {
                        self.host_prefixes.iter().position(|hp| hp.tokens.as_slice() == &e.tokens[..plen])
                    });
                    let reclaim = parent_idx.map_or(0, |pi| self.host_prefixes[pi].bytes);
                    let net_need = bytes.saturating_sub(reclaim);
                    if bytes <= self.host_budget_bytes && self.host_make_room(net_need, false) {
                        // Re-find parent after `host_make_room` (which may have `swap_remove`d entries).
                        if let Some(plen) = e.parent_prompt_len {
                            if let Some(pi) = self.host_prefixes.iter().position(|hp| hp.tokens.as_slice() == &e.tokens[..plen]) {
                                let old = self.host_prefixes.swap_remove(pi);
                                self.host_used_bytes = self.host_used_bytes.saturating_sub(old.bytes);
                            }
                        }
                        eng.gpu.sync();
                        let full_pages: Vec<Vec<u8>> = e.full_pids.iter()
                            .map(|&pid| eng.read_page_all_slots_raw(1, pid))
                            .collect();
                        let swa_pages: Vec<(usize, Vec<u8>)> = e.swa_pids.iter()
                            .map(|&(lp, pid)| (lp, eng.read_page_all_slots_raw(0, pid)))
                            .collect();
                        self.host_prefixes.push(HostPrefixEntry {
                            tokens: e.tokens,
                            full_pages,
                            swa_pages,
                            cs_seam: e.cs_seam,
                            first_logits: e.first_logits,
                            parent_prompt_len: e.parent_prompt_len,
                            bytes,
                            last_used: e.last_used,
                        });
                        self.host_used_bytes += bytes;
                        self.host_spills += 1;
                    }
                }
            }
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().expect("paged pool");
            for &(_, pid) in &e.swa_pids { p.unpin_pid(0, pid); }
            for &pid in &e.full_pids { p.unpin_pid(1, pid); }
        }
        self.evictions += 1;
        true
    }

    pub(super) fn clear(&mut self, eng: &Engine) {
        let mut pg = eng.paged.borrow_mut();
        if let Some(p) = pg.as_mut() {
            for e in self.prefixes.drain(..) {
                for &(_, pid) in &e.swa_pids { p.unpin_pid(0, pid); }
                for &pid in &e.full_pids { p.unpin_pid(1, pid); }
            }
            for c in self.chunks.drain(..) {
                for &pid in &c.full_pids { p.unpin_pid(1, pid); }
            }
        } else {
            self.prefixes.clear();
            self.chunks.clear();
        }
        self.host_prefixes.clear();
        self.host_chunks.clear();
        self.host_used_bytes = 0;
    }
}

