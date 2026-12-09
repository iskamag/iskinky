use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::engine::{Engine, PrefillOpts, EXT, NKV};
use crate::ikv::{IkvHeader, IkvMode, IkvTailSeam, IKV_ALIGN, IKV_FLAG_HAS_DESC, IKV_VERSION};
use crate::kv_native::Tier;
use crate::kvcache_disk::hash_tokens;
use crate::paged::{KV_BLK, INVALID};
use crate::shared_kv::{Aperture, CtxId, CtxInfo, KvError, KvStats, Mount, Publish};
use crate::sparse::E8_DESC_BYTES;

static SPILL_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn align_up_ikv(n: usize) -> usize {
    (n + IKV_ALIGN - 1) & !(IKV_ALIGN - 1)
}

fn write_span_to_ikv(
    eng: &Engine,
    path: &Path,
    tokens: &[u32],
    content_len: usize,
    full_pages: &[Vec<u8>],
    e8_descs: Option<&[Vec<u8>]>,
    seam: Option<&HostSeam>,
    label: &str,
) -> Result<(usize, bool, usize), KvError> {
    let n_pages = full_pages.len();
    if n_pages == 0 {
        return Err(KvError::EmptyRange);
    }
    let aligned_n = n_pages * KV_BLK;
    // Disk IKV is page-only: the token vector and the real content length must both cover exactly
    // every stored page. Refuse partial spans instead of fabricating filler tokens.
    if tokens.len() != aligned_n {
        return Err(KvError::TokenCount { got: tokens.len(), want: aligned_n });
    }
    if content_len != tokens.len() {
        return Err(KvError::TokenCount { got: content_len, want: tokens.len() });
    }
    let file_toks: &[u32] = tokens;
    let n_content_tokens = content_len;
    let (n_swa, n_full) = eng.paged_slot_counts();
    let page_bytes = eng.kind_page_bytes(1);
    let swa_page_bytes = eng.kind_page_bytes(0);
    let payload_off = IKV_ALIGN + align_up_ikv(aligned_n * 4);
    let payload_end = payload_off + n_pages * (n_full * page_bytes);

    let ikv_seam = seam.and_then(|s| {
        if !s.swa_pages.is_empty() && s.cs_seam.len() == crate::engine::CS_SEQ * 4 {
            Some(IkvTailSeam {
                swa_pages: s.swa_pages.clone(),
                cs_seam: s.cs_seam.clone(),
            })
        } else {
            None
        }
    });
    let wrote_seam = ikv_seam.is_some();
    let wrote_swa_pages = ikv_seam.as_ref().map_or(0, |s| s.swa_pages.len());
    let (n_swa_pages, n_swa_slots, swa_pb_hdr, cs_bytes, seam_off, after_seam) = match &ikv_seam {
        Some(s) => {
            let so = align_up_ikv(payload_end);
            let seam_len = s.swa_pages.len() * (4 + n_swa * swa_page_bytes) + s.cs_seam.len();
            (
                s.swa_pages.len() as u32,
                n_swa as u32,
                swa_page_bytes as u32,
                s.cs_seam.len() as u32,
                so as u64,
                so + seam_len,
            )
        }
        None => (0, 0, 0, 0, 0, payload_end),
    };
    let desc_slice = e8_descs.filter(|ds| ds.len() == n_pages);
    let (flags, desc_off, desc_bytes) = if desc_slice.is_some() {
        (
            IKV_FLAG_HAS_DESC,
            align_up_ikv(after_seam) as u64,
            (n_pages * n_full * NKV * E8_DESC_BYTES) as u64,
        )
    } else {
        (0, 0, 0)
    };
    let bos_stripped = if seam.is_some_and(|s| s.pos0_valid) { 0 } else { 1 };
    let hdr = IkvHeader {
        version: IKV_VERSION,
        mode: IkvMode::from_engine(eng),
        bos_stripped,
        n_tokens: aligned_n as u32,
        n_content_tokens: n_content_tokens as u32,
        n_pages: n_pages as u32,
        n_full: n_full as u32,
        page_bytes: page_bytes as u32,
        flags,
        n_cold_pages: 0,
        model_fp: eng.model_fingerprint(),
        token_hash: hash_tokens(file_toks),
        payload_off: payload_off as u64,
        n_swa_pages,
        n_swa_slots,
        swa_page_bytes: swa_pb_hdr,
        cs_bytes,
        seam_off,
        desc_off,
        desc_bytes,
        label: label.to_string(),
    };
    if let Err(e) = crate::ikv::write_ikv_file(path, &hdr, file_toks, full_pages, ikv_seam.as_ref(), desc_slice) {
        let _ = std::fs::remove_file(path);
        return Err(KvError::Io(format!("write {}: {e}", path.display())));
    }
    let len = std::fs::metadata(path)
        .map(|m| m.len() as usize)
        .unwrap_or(payload_end);
    Ok((len, wrote_seam, wrote_swa_pages))
}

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
#[derive(Clone)]
pub(super) struct GpuSeam {
    pub(super) swa_pids: Vec<(usize, u32)>,
    pub(super) cs_seam: Vec<u8>,
    /// Cached final-token logits + (loop_cd_bits, loop_cd_pass) for exact full-prompt hits.
    pub(super) first_logits: Option<(Vec<f32>, u32, usize)>,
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
#[derive(Clone)]
pub(super) struct HostSeam {
    pub(super) swa_pages: Vec<(usize, Vec<u8>)>,
    pub(super) cs_seam: Vec<u8>,
    pub(super) first_logits: Option<(Vec<f32>, u32, usize)>,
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

/// Storage tier of a unified NoPE KV entry (GPU-pinned `pid`s, Host-RAM page bytes, or `.ikv` on disk).
#[derive(Clone)]
pub(super) enum CacheTier {
    Gpu {
        full_pids: Vec<u32>,
        seam: Option<GpuSeam>,
    },
    Host {
        full_pages: Vec<Vec<u8>>,
        e8_descs: Option<Vec<Vec<u8>>>,
        seam: Option<HostSeam>,
        bytes: usize,
    },
    Disk {
        path: PathBuf,
        has_seam: bool,
        swa_pages: usize,
        first_logits: Option<(Vec<f32>, u32, usize)>,
        pos0_valid: bool,
        bytes: usize,
    },
}

/// One unified cached NoPE KV entry (position-free full-attention pages, optionally with a
/// trailing SWA + 3-tap conv seam). `pinned` and `label` live on the entry so mounted `.ikv`
/// cartridges retain their pinned identity across GPU promotion <-> Host-RAM spill!
#[derive(Clone)]
pub struct CacheEntry {
    pub id: CacheId,
    pub tokens: Vec<u32>,
    /// Unpadded content token length (`<= tokens.len()`; `< tokens.len()` for `.ikv` v5 with baked tail padding).
    pub(super) content_len: usize,
    /// Leading cold tokens `[0..squad_cold_tokens)` packed as per-head NoPE Semantic Squads (`0` if chronological).
    pub(super) squad_cold_tokens: usize,
    /// Content-identity vector: vision positions carry hashed embeddings, not placeholder ids.
    pub keys: Vec<u32>,
    pub(super) tier: CacheTier,
    /// Resident VRAM footprint when on `CacheTier::Gpu` (0 when unknown in GPU-free unit tests).
    pub(super) vram_bytes: usize,
    pub(super) pinned: bool,
    pub(super) label: String,
    pub(super) last_used: u64,
    /// Control lane (`Publish::Zero`/`Header` are synthetic; `Copy` is private real pages).
    pub kind: Publish,
    /// live claims: leases + mounts. A published context is never LRU-evicted while > 0.
    pub(super) refs: usize,
    pub(super) leases: usize,
    /// scheduler clock at which an unattached context expires (`0` = never)
    pub(super) ttl: u64,
    pub(super) sender: String,
    pub(super) summary: String,
}

impl CacheEntry {
    /// The full-attention pids of a GPU entry (`&[]` for a host/disk-tier entry).
    pub fn full(&self) -> &[u32] {
        match &self.tier {
            CacheTier::Gpu { full_pids, .. } => full_pids,
            CacheTier::Host { .. } | CacheTier::Disk { .. } => &[],
        }
    }
    /// The captured sliding-window pages `(logical page, pid)`, if any.
    pub fn swa(&self) -> &[(usize, u32)] {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => &s.swa_pids,
            _ => &[],
        }
    }
    /// The captured 3-tap conv seam, if any (in memory on GPU/Host; empty while on Disk).
    pub fn cs(&self) -> &[u8] {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => &s.cs_seam,
            CacheTier::Host { seam: Some(s), .. } => &s.cs_seam,
            _ => &[],
        }
    }
    pub fn len(&self) -> usize { self.tokens.len() }
    pub fn refcount(&self) -> usize { self.refs }
    pub fn leases(&self) -> usize { self.leases }
    /// Full-attention pages of the span's token range. A tier is storage, not geometry, so a Host
    /// or Disk entry answers the same as its GPU twin (`full()` is empty there because it holds no pids).
    pub fn page_count(&self) -> usize { self.tokens.len() / KV_BLK }
    pub fn pages(&self) -> usize { self.full().len() }
    pub fn n_pages(&self) -> usize { self.full().len() + self.swa().len() }
    /// The text a reader is shown before its own turn.
    pub fn notice(&self) -> String {
        format!("[shared context from {}: {} tokens, id {}]\n{}\n", self.sender, self.tokens.len(), self.id, self.summary)
    }

    pub(super) fn is_gpu(&self) -> bool {
        matches!(self.tier, CacheTier::Gpu { .. })
    }

    pub(super) fn has_seam(&self) -> bool {
        match &self.tier {
            CacheTier::Gpu { seam, .. } => seam.is_some(),
            CacheTier::Host { seam, .. } => seam.is_some(),
            CacheTier::Disk { has_seam, .. } => *has_seam,
        }
    }

    pub(super) fn has_pos0_seam(&self) -> bool {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => s.pos0_valid,
            CacheTier::Host { seam: Some(s), .. } => s.pos0_valid,
            CacheTier::Disk { has_seam: true, pos0_valid, .. } => *pos0_valid,
            _ => false,
        }
    }

    pub(super) fn has_first_logits(&self) -> bool {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => s.first_logits.is_some(),
            CacheTier::Host { seam: Some(s), .. } => s.first_logits.is_some(),
            CacheTier::Disk { first_logits, .. } => first_logits.is_some(),
            _ => false,
        }
    }

    pub(super) fn first_logits_meta(&self) -> Option<(u32, usize)> {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => s.first_logits.as_ref().map(|&(_, cb, cp)| (cb, cp)),
            CacheTier::Host { seam: Some(s), .. } => s.first_logits.as_ref().map(|&(_, cb, cp)| (cb, cp)),
            CacheTier::Disk { first_logits, .. } => first_logits.as_ref().map(|&(_, cb, cp)| (cb, cp)),
            _ => None,
        }
    }

    pub(super) fn gpu_pids(&self) -> Option<(&[u32], Option<&GpuSeam>)> {
        match &self.tier {
            CacheTier::Gpu { full_pids, seam } => Some((full_pids.as_slice(), seam.as_ref())),
            CacheTier::Host { .. } | CacheTier::Disk { .. } => None,
        }
    }

    pub fn tier(&self) -> Tier {
        match self.tier {
            CacheTier::Gpu { .. } => Tier::Vram,
            CacheTier::Host { .. } => Tier::Host,
            CacheTier::Disk { .. } => Tier::Disk,
        }
    }

    pub(super) fn tier_bytes(&self) -> usize {
        match &self.tier {
            CacheTier::Gpu { .. } => self.vram_bytes,
            CacheTier::Host { bytes, .. } | CacheTier::Disk { bytes, .. } => *bytes,
        }
    }

    pub(super) fn swa_page_count(&self) -> usize {
        match &self.tier {
            CacheTier::Gpu { seam: Some(s), .. } => s.swa_pids.len(),
            CacheTier::Host { seam: Some(s), .. } => s.swa_pages.len(),
            CacheTier::Disk { swa_pages, .. } => *swa_pages,
            _ => 0,
        }
    }

    pub(super) fn promote_page_need(&self) -> (usize, usize) {
        match &self.tier {
            CacheTier::Gpu { .. } => (0, 0),
            CacheTier::Host { full_pages, seam, .. } => {
                (full_pages.len(), seam.as_ref().map_or(0, |s| s.swa_pages.len()))
            }
            CacheTier::Disk { swa_pages, .. } => (self.tokens.len().div_ceil(KV_BLK), *swa_pages),
        }
    }

    #[allow(dead_code)]
    pub(super) fn host_pages(&self) -> Option<(&[Vec<u8>], Option<&HostSeam>)> {
        match &self.tier {
            CacheTier::Host { full_pages, seam, .. } => Some((full_pages.as_slice(), seam.as_ref())),
            CacheTier::Gpu { .. } | CacheTier::Disk { .. } => None,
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
    /// The span's rows were computed under a different parent chain, so they are not what this
    /// prompt would have computed: mounting them is an *injection* (a peer or a cartridge), not a
    /// cache hit. NoPE makes the row relocatable; it does not make it history-independent.
    pub(super) injected: bool,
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

pub struct ChunkCache {
    pub(super) entries: HashMap<CacheId, CacheEntry>,
    /// Identity is the pages: `(full-attention pids, kind)`. Publishing the same live pages twice
    /// interns; a different stream with the same tokens has different pids and is a different span.
    pub(super) by_pages: HashMap<(Vec<u32>, Publish), CacheId>,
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
    pub(super) disk_seam_count: usize,
    pub(super) disk_chunk_count: usize,

    pub(super) host_budget_bytes: usize,
    pub(super) host_used_bytes: usize,
    pub(super) host_spills: usize,
    pub(super) host_promotions: usize,
    pub(super) disk_used_bytes: usize,
    pub(super) disk_spills: usize,
    pub(super) disk_promotions: usize,
    pub(super) spill_dir: Option<(PathBuf, bool)>,
    pub(super) mounted_ikv: usize,
    pub(super) next_id: CacheId,
    pub(super) clock: u64,
    pub(super) evictions: usize,
    pub(super) kv_counters: KvStats,
}

impl Drop for ChunkCache {
    fn drop(&mut self) {
        for e in self.entries.values() {
            if let CacheTier::Disk { path, .. } = &e.tier {
                let _ = std::fs::remove_file(path);
            }
        }
        if let Some((ref dir, true)) = self.spill_dir {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// Deferred SWA + conv-state replay for a mounted `Near` span whose trailing window was not
/// carried by a stored seam. Executed packed via `prefill_packed_ex` (`skip_full = true`) inside
/// `step_unified` / `step_prefill` so concurrent decoding peers never stall on a `B = 1` replay!
#[derive(Clone, Copy, Debug)]
pub struct DeferredReplay {
    pub r0: usize,
    pub end: usize,
    pub zero_cs: bool,
    pub floor: usize,
    pub set_min_kpos: Option<usize>,
}

impl ChunkCache {
    pub fn tick(&mut self) -> u64 { self.clock += 1; self.clock }
    pub fn now(&self) -> u64 { self.clock }
    pub fn new() -> ChunkCache {
        ChunkCache {
            entries: HashMap::new(),
            by_pages: HashMap::new(),
            anchor_index: HashMap::new(),
            exact_index: HashMap::new(),
            head_index: HashMap::new(),
            short_ids: Vec::new(),
            gpu_seam_count: 0,
            gpu_chunk_count: 0,
            host_seam_count: 0,
            host_chunk_count: 0,
            disk_seam_count: 0,
            disk_chunk_count: 0,
            host_budget_bytes: default_host_cache_bytes(),
            host_used_bytes: 0,
            host_spills: 0,
            host_promotions: 0,
            disk_used_bytes: 0,
            disk_spills: 0,
            disk_promotions: 0,
            spill_dir: None,
            mounted_ikv: 0,
            next_id: 1,
            clock: 0,
            evictions: 0,
            kv_counters: KvStats::default(),
        }
    }

    pub fn get(&self, id: CacheId) -> Option<&CacheEntry> {
        self.entries.get(&id)
    }
    pub fn live(&self) -> usize { self.entries.len() }

    fn ensure_spill_dir(&mut self) -> Result<PathBuf, KvError> {
        if let Some((ref dir, _)) = self.spill_dir {
            return Ok(dir.clone());
        }
        let (dir, owns_dir) = if let Ok(v) = std::env::var("INK_KV_SPILL_DIR") {
            (PathBuf::from(v), false)
        } else {
            let seq = SPILL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            (std::env::temp_dir().join(format!("inkling-kv-spill-{}-{seq}", std::process::id())), true)
        };
        std::fs::create_dir_all(&dir)
            .map_err(|e| KvError::Io(format!("create spill dir {}: {e}", dir.display())))?;
        self.spill_dir = Some((dir.clone(), owns_dir));
        Ok(dir)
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
            CacheTier::Disk { has_seam: true, .. } => upd(&mut self.disk_seam_count, delta),
            CacheTier::Disk { has_seam: false, .. } => upd(&mut self.disk_chunk_count, delta),
        }
    }

    fn index_entry(&mut self, id: CacheId, tokens: &[u32], pinned: bool) {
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
        let min_idx = if pinned { KV_BLK } else { MIN_STITCH_LEN };
        if slen >= min_idx {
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

    fn unindex_entry(&mut self, id: CacheId, tokens: &[u32], pinned: bool) {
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
        let min_idx = if pinned { KV_BLK } else { MIN_STITCH_LEN };
        if slen >= min_idx {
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

    fn insert_entry(&mut self, tokens: Vec<u32>, keys: Vec<u32>, tier: CacheTier, kind: Publish, pinned: bool, label: String, last_used: u64) -> CacheId {
        assert_eq!(tokens.len(), keys.len(), "cache tokens and identity keys differ in length");
        let id = self.next_id;
        self.next_id += 1;
        self.adjust_counts(&tier, 1);
        // Control-lane spans (`Zero`/`Header`) must never enter real-content lookup indexes (§6).
        if matches!(kind, Publish::Share | Publish::Copy) {
            self.index_entry(id, &keys, pinned);
        }
        let content_len = tokens.len();
        self.entries.insert(id, CacheEntry {
            id, tokens, content_len, squad_cold_tokens: 0, keys, tier, vram_bytes: 0, pinned, label, last_used,
            kind, refs: 0, leases: 0, ttl: 0,
            sender: String::new(), summary: String::new(),
        });
        id
    }

    pub(super) fn set_vram_bytes(&mut self, id: CacheId, eng: &Engine) {
        if let Some(e) = self.entries.get_mut(&id) {
            if let CacheTier::Gpu { ref full_pids, ref seam } = e.tier {
                e.vram_bytes = full_pids.len() * kv_page_bytes(eng, 1)
                    + seam.as_ref().map_or(0, |s| s.swa_pids.len() * kv_page_bytes(eng, 0) + s.cs_seam.len());
            }
        }
    }

    fn remove_entry(&mut self, id: CacheId) -> Option<CacheEntry> {
        let e = self.entries.remove(&id)?;
        self.adjust_counts(&e.tier, -1);
        if matches!(e.kind, Publish::Share | Publish::Copy) {
            self.unindex_entry(id, &e.keys, e.pinned);
        }
        if e.pinned {
            self.mounted_ikv = self.mounted_ikv.saturating_sub(1);
        }
        match &e.tier {
            CacheTier::Host { bytes, .. } => {
                self.host_used_bytes = self.host_used_bytes.saturating_sub(*bytes);
            }
            CacheTier::Disk { path, bytes, .. } => {
                self.disk_used_bytes = self.disk_used_bytes.saturating_sub(*bytes);
                let _ = std::fs::remove_file(path);
            }
            CacheTier::Gpu { full_pids, .. } => {
                if self.by_pages.get(&(full_pids.clone(), e.kind)).copied() == Some(id) {
                    self.by_pages.remove(&(full_pids.clone(), e.kind));
                }
            }
        }
        Some(e)
    }

    /// Insert a GPU-resident position-free NoPE chunk (no trailing SWA seam).
    pub(super) fn insert_gpu_chunk(&mut self, tokens: Vec<u32>, full_pids: Vec<u32>) -> CacheId {
        self.clock += 1;
        let clk = self.clock;
        self.insert_entry(tokens.clone(), tokens, CacheTier::Gpu { full_pids, seam: None }, Publish::Share, false, String::new(), clk)
    }

    /// Insert a GPU-resident NoPE entry with a position-0 continuation seam (prefix special case).
    pub(super) fn insert_gpu_seam(
        &mut self,
        tokens: Vec<u32>,
        full_pids: Vec<u32>,
        swa_pids: Vec<(usize, u32)>,
        cs_seam: Vec<u8>,
        first_logits: Option<(Vec<f32>, u32, usize)>,
    ) -> CacheId {
        self.insert_gpu_seam_ex(tokens, full_pids, swa_pids, cs_seam, first_logits, true, false, String::new())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert_gpu_seam_with_keys(
        &mut self,
        tokens: Vec<u32>,
        keys: Vec<u32>,
        full_pids: Vec<u32>,
        swa_pids: Vec<(usize, u32)>,
        cs_seam: Vec<u8>,
        first_logits: Option<(Vec<f32>, u32, usize)>,
        pos0_valid: bool,
        pinned: bool,
        label: String,
    ) -> CacheId {
        self.clock += 1;
        let clk = self.clock;
        self.insert_entry(
            tokens,
            keys,
            CacheTier::Gpu {
                full_pids,
                seam: Some(GpuSeam { swa_pids, cs_seam, first_logits, pos0_valid }),
            },
            Publish::Share,
            pinned,
            label,
            clk,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_gpu_seam_ex(
        &mut self,
        tokens: Vec<u32>,
        full_pids: Vec<u32>,
        swa_pids: Vec<(usize, u32)>,
        cs_seam: Vec<u8>,
        first_logits: Option<(Vec<f32>, u32, usize)>,
        pos0_valid: bool,
        pinned: bool,
        label: String,
    ) -> CacheId {
        let keys = tokens.clone();
        self.insert_gpu_seam_with_keys(
            tokens,
            keys,
            full_pids,
            swa_pids,
            cs_seam,
            first_logits,
            pos0_valid,
            pinned,
            label,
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
                if e.keys.as_slice() == tokens && pred(e) {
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
                .filter(|e| !e.pinned && e.leases == 0 && matches!(e.tier, CacheTier::Host { .. }))
                .map(|e| e.id)
                .collect();
            for id in unpinned_host {
                let _ = self.remove_entry(id);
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
                    if !allow_pinned && (e.pinned || e.leases > 0) {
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
            let _ = self.remove_entry(vid);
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
    #[cfg(test)]
    pub(super) fn insert_host_chunk_with_seam(
        &mut self,
        tokens: Vec<u32>,
        full_pages: Vec<Vec<u8>>,
        seam: Option<HostSeam>,
        label: String,
        pinned: bool,
    ) -> bool {
        let content_len = tokens.len();
        self.insert_host_chunk_full(tokens, content_len, 0, full_pages, None, seam, label, pinned)
    }

    /// Insert a host-resident `.ikv` v5 cartridge or slice carrying optional baked tail padding
    /// (`content_len < tokens.len()`), per-head NoPE Semantic Squads (`squad_cold_tokens`), and
    /// precomputed 96-byte Platonic E8 descriptors (`e8_descs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert_host_chunk_full(
        &mut self,
        tokens: Vec<u32>,
        content_len: usize,
        squad_cold_tokens: usize,
        full_pages: Vec<Vec<u8>>,
        e8_descs: Option<Vec<Vec<u8>>>,
        seam: Option<HostSeam>,
        label: String,
        pinned: bool,
    ) -> bool {
        if tokens.is_empty() || tokens.len() % KV_BLK != 0 || full_pages.len() != tokens.len() / KV_BLK {
            return false;
        }
        let content_len = content_len.min(tokens.len());
        let has_new_seam = seam.is_some();
        let has_new_descs = e8_descs.is_some();
        if let Some(eid) = self.find_exact_id(&tokens, |e| matches!(e.tier, CacheTier::Host { .. })) {
            let need_replace = self.entries.get(&eid).is_some_and(|e| match &e.tier {
                CacheTier::Host { seam: None, e8_descs: ex_d, .. } => {
                    has_new_seam || (has_new_descs && ex_d.is_none()) || e.squad_cold_tokens != squad_cold_tokens
                }
                CacheTier::Host { seam: Some(ex), e8_descs: ex_d, .. } => {
                    seam.as_ref().is_some_and(|ns| ns.pos0_valid && !ex.pos0_valid)
                        || (has_new_descs && ex_d.is_none())
                        || e.squad_cold_tokens != squad_cold_tokens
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
            let _ = self.remove_entry(eid);
        }
        let seam_bytes = seam.as_ref().map_or(0, |s| {
            s.swa_pages.iter().map(|(_, p)| p.len()).sum::<usize>() + s.cs_seam.len()
        });
        let desc_bytes = e8_descs.as_ref().map_or(0, |ds| ds.iter().map(|d| d.len()).sum::<usize>());
        let bytes: usize = full_pages.iter().map(|p| p.len()).sum::<usize>()
            + desc_bytes
            + seam_bytes
            + tokens.len() * 4;
        if !pinned && !self.host_make_room(bytes, false) {
            return false;
        }
        if pinned && self.host_budget_bytes > 0 && self.host_used_bytes + bytes > self.host_budget_bytes {
            let _ = self.host_evict_to(self.host_budget_bytes.saturating_sub(bytes), false);
        }
        self.clock += 1;
        let clk = self.clock;
        let keys = tokens.clone();
        let eid = self.insert_entry(
            tokens,
            keys,
            CacheTier::Host { full_pages, e8_descs, seam, bytes },
            Publish::Share,
            pinned,
            label,
            clk,
        );
        if let Some(e) = self.entries.get_mut(&eid) {
            e.content_len = content_len;
            e.squad_cold_tokens = squad_cold_tokens;
        }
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
            if !matches!(e.kind, Publish::Share | Publish::Copy) || !e.has_pos0_seam() {
                return;
            }
            let on_host = !e.is_gpu();
            if gpu_only && on_host {
                return;
            }
            let elen = e.keys.len();
            if elen == 0 || elen > prompt.len() {
                return;
            }
            if &prompt[..elen] != e.keys.as_slice() {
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

    /// A cached entry sharing the longest run with `prompt` at any offset: `(id, run tokens)`.
    ///
    /// The opening is only one alignment: an edit may change the head and keep the suffix, so the
    /// lookup walks every prompt window through `anchor_index` and extends each verified match both
    /// ways. `head_index` still covers entries too short to be strided. An entry that cannot be
    /// materialised (`Host` without a seam) is not an ancestor: the store has no way to bring it
    /// back. A full prefix is `find_prefix`'s job; this is the *edit* case, where the prompt
    /// diverges inside an entry and SCR can relocate the surviving spans.
    pub(super) fn find_ancestor(&self, prompt: &[u32]) -> Option<(CacheId, usize)> {
        if prompt.len() < STITCH_ANCHOR { return None; }

        // A run equal in length is a tie: prefer one that reaches the entry's tail (its seam can be
        // pasted instead of replaying the window), then the resident tier (a Host hit needs a
        // promotion), then more content to relocate.
        fn better(entries: &HashMap<CacheId, CacheEntry>, best: Option<(CacheId, usize, bool)>,
                  id: CacheId, run: usize, tail: bool) -> bool {
            let Some((bid, brun, btail)) = best else { return true };
            if run != brun { return run > brun; }
            if tail != btail { return tail; }
            let (blen, bgpu) = entries.get(&bid).map_or((0, false), |e| (e.keys.len(), e.is_gpu()));
            let (clen, cgpu) = entries.get(&id).map_or((0, false), |e| (e.keys.len(), e.is_gpu()));
            (cgpu && !bgpu) || (cgpu == bgpu && clen > blen)
        }

        let mut best: Option<(CacheId, usize, bool)> = None;
        let mut consider = |id: CacheId, run: usize, tail: bool| {
            let Some(e) = self.entries.get(&id) else { return };
            if !matches!(e.kind, Publish::Share | Publish::Copy) || run < STITCH_ANCHOR || !(e.is_gpu() || e.has_seam()) { return; }
            if better(&self.entries, best, id, run, tail) { best = Some((id, run, tail)); }
        };

        // Opening match: the only run a short entry (< MIN_STITCH_LEN) can offer.
        let hh = rolling_hash_init(&prompt[..STITCH_ANCHOR]);
        if let Some(ids) = self.head_index.get(&hh) {
            for &id in ids.iter().take(16) {
                let Some(e) = self.entries.get(&id) else { continue };
                let n = e.keys.len().min(prompt.len());
                let mut k = 0;
                while k < n && e.keys[k] == prompt[k] { k += 1; }
                consider(id, k, k == e.keys.len());
            }
        }

        // Any offset: `anchor_index` holds every 16-token window of every entry's page-aligned
        // prefix, so a surviving run is found even when the opening differs.
        if prompt.len() >= MIN_STITCH_LEN && !self.anchor_index.is_empty() {
            let mut pow = 1u64;
            for _ in 1..STITCH_ANCHOR { pow = pow.wrapping_mul(1_000_003); }
            let mut seen: HashSet<(CacheId, isize)> = HashSet::new();
            let mut h = rolling_hash_init(&prompt[..STITCH_ANCHOR]);
            let mut p = 0usize;
            loop {
                if let Some(hits) = self.anchor_index.get(&h) {
                    for &(id, s) in hits {
                        // One extension per (entry, alignment): every window of the same run hits
                        // the same diagonal.
                        let diag = s as isize - p as isize;
                        if !seen.insert((id, diag)) { continue; }
                        let Some(e) = self.entries.get(&id) else { continue };
                        let toks = e.keys.as_slice();
                        if s + STITCH_ANCHOR > toks.len()
                            || toks[s..s + STITCH_ANCHOR] != prompt[p..p + STITCH_ANCHOR] { continue; }
                        let mut ls = s;
                        let mut lp = p;
                        while ls > 0 && lp > 0 && toks[ls - 1] == prompt[lp - 1] { ls -= 1; lp -= 1; }
                        let mut rs = s + STITCH_ANCHOR;
                        let mut rp = p + STITCH_ANCHOR;
                        while rs < toks.len() && rp < prompt.len() && toks[rs] == prompt[rp] { rs += 1; rp += 1; }
                        consider(id, rp - lp, rs == toks.len());
                    }
                }
                if p + STITCH_ANCHOR == prompt.len() { break; }
                let out = (prompt[p] as u64 + 1).wrapping_mul(pow);
                h = h.wrapping_sub(out).wrapping_mul(1_000_003)
                    .wrapping_add(prompt[p + STITCH_ANCHOR] as u64 + 1);
                p += 1;
            }
        }
        best.map(|(id, run, _)| (id, run))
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

    /// Promote a Host-RAM or Disk-tier seam entry back into GPU VRAM in place, preserving its
    /// `CacheId`, leases, and indexes. Caller must ensure `eng.paged` has enough free SWA and full pages.
    pub(super) fn promote_host_prefix(&mut self, eng: &Engine, host_id: CacheId) -> CacheId {
        self.promote(eng, host_id).expect("promote_host_prefix: promote failed");
        self.touch(host_id);
        host_id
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
                if !matches!(e.kind, Publish::Share | Publish::Copy)
                    || !matches!(e.tier, CacheTier::Gpu { seam: None, .. })
                {
                    continue;
                }
                let clen = e.keys.len();
                if clen > 0 && clen <= rem.len() && &rem[..clen] == e.keys.as_slice() {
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
    pub(super) fn match_nope_spans(&self, prompt: &[u32], start_pos: usize, swa_replay: usize,
                                   allow_injected: bool) -> Vec<StitchedSpan> {
        self.match_nope_spans_ex(prompt, start_pos, swa_replay, allow_injected, 0)
    }

    pub(super) fn match_nope_spans_ex(&self, prompt: &[u32], start_pos: usize, swa_replay: usize,
                                      allow_injected: bool, bpe_slack: usize) -> Vec<StitchedSpan> {
        let nope_limit = prompt.len().saturating_sub(swa_replay);
        let seam_limit = prompt.len().saturating_sub(1);
        let has_any_seam = self.gpu_seam_count > 0 || self.host_seam_count > 0 || self.disk_seam_count > 0;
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
                    if !matches!(entry.kind, Publish::Share | Publish::Copy) { continue; }
                    let has_tail_seam = entry.has_seam() && entry.keys.len() % KV_BLK == 0;
                    let ext_limit = if has_tail_seam { seam_limit } else { nope_limit };
                    if p + STITCH_ANCHOR > ext_limit {
                        continue;
                    }
                    let slen = (entry.keys.len() / KV_BLK) * KV_BLK;
                    if s + STITCH_ANCHOR > slen {
                        continue;
                    }
                    let toks = entry.keys.as_slice();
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
                    let use_tail_seam = has_tail_seam && rs == entry.keys.len();
                    if !use_tail_seam && rp > nope_limit {
                        if lp >= nope_limit {
                            continue;
                        }
                        let trim = rp - nope_limit;
                        rs -= trim;
                    }
                    // Squad integrity: cold pages `[0..squad_cold_tokens)` are permuted per-head,
                    // so only whole-squad matches (`ls == 0` covering all cold/content tokens) or
                    // post-squad chronological tail matches (`ls >= squad_cold_tokens`) are valid!
                    // During `stitch_pad` pre-scan (`bpe_slack > 0`), allow 1..=2 boundary tokens
                    // merged by BPE (e.g. `\n` + `\n` -> `\n\n`) to be repaired before actual stitch.
                    let slack = if entry.pinned { bpe_slack } else { 0 };
                    if entry.squad_cold_tokens > 0 {
                        let whole_sq = ls <= slack
                            && (rs >= entry.squad_cold_tokens || rs + slack >= entry.content_len);
                        let after_sq = ls >= entry.squad_cold_tokens;
                        if !whole_sq && !after_sq {
                            continue;
                        }
                    }
                    let len = rs - ls;
                    let full_content_match = ls <= slack
                        && entry.pinned
                        && entry.content_len >= KV_BLK
                        && rs + slack >= entry.content_len;
                    if len >= MIN_STITCH_LEN || full_content_match {
                        // same path <=> the entry reproduces the prompt up to the span start.
                        // Explicitly mounted `.ikv` cartridges (`entry.pinned`) are mounted specifically
                        // for arbitrary-offset span reuse and never require `INK_SPAN_INJECT=1`.
                        let injected = !(ls == lp && toks[..ls] == prompt[..lp]);
                        if injected && !allow_injected && !entry.pinned { continue; }
                        candidates.push(StitchedSpan {
                            src_id: eid,
                            src_is_gpu: entry.is_gpu(),
                            src_off: ls,
                            dst_off: lp,
                            len,
                            use_tail_seam,
                            injected,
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
            let full_content = self.entries.get(&c.src_id).is_some_and(|e| {
                let sl = if e.pinned { bpe_slack } else { 0 };
                e.pinned && e.content_len >= KV_BLK && c.src_off <= sl && c.src_off + c.len + sl >= e.content_len
            });
            let squad_ok = self.entries.get(&c.src_id).map_or(true, |e| {
                if e.squad_cold_tokens == 0 {
                    true
                } else {
                    let sl = if e.pinned { bpe_slack } else { 0 };
                    (c.src_off <= sl
                        && (c.src_off + c.len >= e.squad_cold_tokens
                            || c.src_off + c.len + sl >= e.content_len))
                        || c.src_off >= e.squad_cold_tokens
                }
            });
            if !blocked && squad_ok && (c.len >= MIN_STITCH_LEN || full_content) {
                chosen.push(c);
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
            if e.refs > 0 || e.leases > 0 {
                continue; // a published/mounted context owns its pages
            }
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
            CacheTier::Host { .. } | CacheTier::Disk { .. } => unreachable!(),
        };

        if let Some(seam) = seam {
            let bytes = full_pids.len() * full_stride
                + seam.swa_pids.len() * swa_stride
                + seam.cs_seam.len()
                + removed.tokens.len() * 4;
            // Safe surgical deduplication in Host RAM for seam-attached entries (keyed by content `keys`):
            if let Some(hid) = self.find_exact_id(&removed.keys, |e| matches!(e.tier, CacheTier::Host { seam: Some(_), .. })) {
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
                let keys = removed.keys.clone();
                self.insert_entry(
                    removed.tokens,
                    keys,
                    CacheTier::Host {
                        full_pages,
                        e8_descs: None,
                        seam: Some(HostSeam {
                            swa_pages,
                            cs_seam: seam.cs_seam,
                            first_logits: seam.first_logits,
                            pos0_valid: seam.pos0_valid,
                        }),
                        bytes,
                    },
                    removed.kind,
                    true,
                    removed.label,
                    removed.last_used,
                );
                self.host_used_bytes += bytes;
                self.host_spills += 1;
            } else {
                // A host entry that merely starts with this one (the decode end of a turn whose prompt
                // this is, or vice versa) does NOT supersede it: prefix reuse matches the whole entry,
                // and the prompt is the start of a retry or of a branch that diverges after it. Spill
                // both and let the host budget's LRU decide.
                if self.host_budget_bytes > 0 {
                    if bytes <= self.host_budget_bytes && self.host_make_room(bytes, false) {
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
                        let keys = removed.keys.clone();
                        self.insert_entry(
                            removed.tokens,
                            keys,
                            CacheTier::Host {
                                full_pages,
                                e8_descs: None,
                                seam: Some(HostSeam {
                                    swa_pages,
                                    cs_seam: seam.cs_seam,
                                    first_logits: seam.first_logits,
                                    pos0_valid: seam.pos0_valid,
                                }),
                                bytes,
                            },
                            removed.kind,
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
                && self.find_exact_id(&removed.keys, |e| matches!(e.tier, CacheTier::Host { seam: None, .. })).is_none()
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
                    let keys = removed.keys.clone();
                    self.insert_entry(
                        removed.tokens,
                        keys,
                        CacheTier::Host { full_pages, e8_descs: None, seam: None, bytes },
                        removed.kind,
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
                match e.tier {
                    CacheTier::Gpu { full_pids, seam } => {
                        if let Some(s) = seam {
                            for &(_, pid) in &s.swa_pids {
                                p.unpin_pid(0, pid);
                            }
                        }
                        for &pid in &full_pids {
                            p.unpin_pid(1, pid);
                        }
                    }
                    CacheTier::Disk { path, .. } => {
                        let _ = std::fs::remove_file(path);
                    }
                    CacheTier::Host { .. } => {}
                }
            }
        } else {
            for (_, e) in self.entries.drain() {
                if let CacheTier::Disk { path, .. } = e.tier {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        self.by_pages.clear();
        self.anchor_index.clear();
        self.exact_index.clear();
        self.head_index.clear();
        self.short_ids.clear();
        self.gpu_seam_count = 0;
        self.gpu_chunk_count = 0;
        self.host_seam_count = 0;
        self.host_chunk_count = 0;
        self.disk_seam_count = 0;
        self.disk_chunk_count = 0;
        self.host_used_bytes = 0;
        self.disk_used_bytes = 0;
        self.mounted_ikv = 0;
    }
}

// ============================================================================
// Published spans: the same entries and index as the cache, with refcounted mounts and leases.
// Identity is the pages (pid list + kind); a shared page is immutable while `refs > 1` (COW).

fn kv_page_bytes(eng: &Engine, kind: usize) -> usize {
    let (n_swa, n_full) = eng.paged_slot_counts();
    (if kind == 0 { n_swa } else { n_full }) * eng.kind_page_bytes(kind)
}

fn kv_alloc_page(eng: &Engine, kind: usize) -> Result<u32, KvError> {
    let mut pg = eng.paged.borrow_mut();
    let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
    if p.free_pages(kind) == 0 { return Err(KvError::OutOfRange { what: "free pages", value: 0, max: 0 }); }
    Ok(if kind == 0 { p.swa.pages.alloc() } else { p.full.pages.alloc() })
}

fn kv_reserve_pages(eng: &Engine, kind: usize, n: usize) -> Result<(), KvError> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
    let free = p.free_pages(kind);
    if free < n { return Err(KvError::OutOfRange { what: "free pages", value: n, max: free }); }
    Ok(())
}

fn kv_release_pages(eng: &Engine, full: &[u32], swa: &[(usize, u32)]) {
    let mut pg = eng.paged.borrow_mut();
    let Some(p) = pg.as_mut() else { return };
    for &pid in full { p.full.pages.release(pid); }
    for &(_, pid) in swa { p.swa.pages.release(pid); }
}

impl ChunkCache {
    /// Publish a span whose content identity differs from its logical token ids (vision overrides
    /// replace the overridden positions in `keys`). Direct callers without overrides use
    /// [`Self::publish`], which passes `tokens` as the identity.
    pub fn publish_native(&mut self, eng: &Engine, src: usize, tokens: &[u32], keys: &[u32],
                          start: usize, end: usize, sender: &str, summary: &str, ttl: u64,
                          kind: Publish, seam: bool) -> Result<CtxId, KvError> {
        if keys.len() != tokens.len() {
            return Err(KvError::TokenCount { got: keys.len(), want: tokens.len() });
        }
        self.publish_inner(eng, src, tokens, keys, start, end, sender, summary, ttl, kind, seam)
    }

    pub fn publish(&mut self, eng: &Engine, src: usize, tokens: &[u32], start: usize, end: usize,
                   sender: &str, summary: &str, ttl: u64, kind: Publish, seam: bool)
                   -> Result<CtxId, KvError> {
        self.publish_inner(eng, src, tokens, tokens, start, end, sender, summary, ttl, kind, seam)
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_inner(&mut self, eng: &Engine, src: usize, tokens: &[u32], keys: &[u32], start: usize, end: usize,
                     sender: &str, summary: &str, ttl: u64, kind: Publish, seam: bool)
                     -> Result<CtxId, KvError> {
        if end <= start { return Err(KvError::EmptyRange); }
        if start % KV_BLK != 0 { return Err(KvError::Misaligned { what: "context start", value: start }); }
        if end % KV_BLK != 0 { return Err(KvError::Misaligned { what: "context end", value: end }); }
        if tokens.len() != end - start { return Err(KvError::TokenCount { got: tokens.len(), want: end - start }); }
        let base = start / KV_BLK;
        let np = (end - start) / KV_BLK;
        let swa_lo = (end.saturating_sub(eng.swa_window()) / KV_BLK).max(base);
        let swa_hi = (end - 1) / KV_BLK;
        let (mut full, mut swa, mut cs) = (Vec::with_capacity(np), Vec::new(), Vec::new());
        if kind != Publish::Zero {
            let n_pos = {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
                p.seqs[src].n_pos
            };
            if end > n_pos { return Err(KvError::BeyondStream { end, n_pos }); }
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            for lp in base..base + np {
                let idx = p.seqs[src].full.index_of(lp);
                if p.seqs[src].full.page_of[idx] != lp as i64 || p.seqs[src].full.entries[idx] == INVALID {
                    return Err(KvError::Unmapped { stream: src, page: lp });
                }
                full.push(p.seqs[src].full.entries[idx]);
            }
            if seam {
                for lp in swa_lo..=swa_hi {
                    let idx = p.seqs[src].swa.index_of(lp);
                    if p.seqs[src].swa.page_of[idx] == lp as i64 && p.seqs[src].swa.entries[idx] != INVALID {
                        swa.push((lp - base, p.seqs[src].swa.entries[idx]));
                    }
                }
            }
            drop(pg);
            if seam { cs = eng.snapshot_stream_cs(src); }
        }
        let (full, swa, cs) = match kind {
            Publish::Share => {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
                for &pid in &full { p.pin_pid(1, pid); }
                for &(_, pid) in &swa { p.pin_pid(0, pid); }
                (full, swa, cs)
            }
            Publish::Copy => {
                kv_reserve_pages(eng, 1, full.len())?;
                kv_reserve_pages(eng, 0, swa.len())?;
                let mut out_full = Vec::with_capacity(full.len());
                for &pid in &full { let dst = kv_alloc_page(eng, 1)?; eng.copy_page_rows(1, pid, dst); out_full.push(dst); }
                let mut out_swa = Vec::with_capacity(swa.len());
                for &(lp, pid) in &swa { let dst = kv_alloc_page(eng, 0)?; eng.copy_page_rows(0, pid, dst); out_swa.push((lp, dst)); }
                (out_full, out_swa, cs)
            }
            Publish::Header | Publish::Zero => {
                let win: Vec<usize> = if !seam {
                    Vec::new()
                } else if swa.is_empty() {
                    (swa_lo..=swa_hi).map(|lp| lp - base).collect()
                } else {
                    swa.iter().map(|&(lp, _)| lp).collect()
                };
                kv_reserve_pages(eng, 1, np)?;
                kv_reserve_pages(eng, 0, win.len())?;
                let keep_first = kind == Publish::Header && !full.is_empty();
                let mut out_full = Vec::with_capacity(np);
                for k in 0..np {
                    let dst = kv_alloc_page(eng, 1)?;
                    if keep_first && k == 0 {
                        eng.copy_page_rows(1, full[0], dst);
                    } else {
                        let z = vec![0u8; kv_page_bytes(eng, 1)];
                        eng.write_page_all_slots_raw(1, dst, &z);
                    }
                    out_full.push(dst);
                }
                let zeros = vec![0u8; kv_page_bytes(eng, 0)];
                let mut out_swa = Vec::with_capacity(win.len());
                for lp in win {
                    let dst = kv_alloc_page(eng, 0)?;
                    eng.write_page_all_slots_raw(0, dst, &zeros);
                    out_swa.push((lp, dst));
                }
                let n = if seam { crate::engine::CS_SEQ * 4 } else { 0 };
                (out_full, out_swa, vec![0u8; n])
            }
        };
        let vram_bytes = full.len() * kv_page_bytes(eng, 1)
            + swa.len() * kv_page_bytes(eng, 0)
            + cs.len();
        if let Some(&id) = self.by_pages.get(&(full.clone(), kind)) {
            let upgrade_seam = self.entries.get(&id).is_some_and(|e| e.is_gpu() && e.cs().is_empty() && !cs.is_empty());
            if upgrade_seam {
                // Keep the newly pinned `swa` pids for the upgraded seam; release only the duplicate `full` pins
                // and any previously held `swa_pids` from the old seam.
                kv_release_pages(eng, &full, &[]);
                let mut old_swa: Vec<(usize, u32)> = Vec::new();
                let mut added_seam = false;
                if let Some(e) = self.entries.get_mut(&id) {
                    e.refs += 1;
                    e.leases += 1;
                    if let CacheTier::Gpu { seam, .. } = &mut e.tier {
                        let old_fl = seam.as_ref().and_then(|s| s.first_logits.clone());
                        let old_pos0 = seam.as_ref().is_some_and(|s| s.pos0_valid);
                        if let Some(prev) = seam.take() {
                            old_swa = prev.swa_pids;
                        } else {
                            added_seam = true;
                        }
                        *seam = Some(GpuSeam {
                            swa_pids: swa,
                            cs_seam: cs,
                            first_logits: old_fl,
                            pos0_valid: old_pos0,
                        });
                        e.vram_bytes = vram_bytes;
                    }
                }
                if !old_swa.is_empty() {
                    kv_release_pages(eng, &[], &old_swa);
                }
                if added_seam {
                    self.gpu_chunk_count = self.gpu_chunk_count.saturating_sub(1);
                    self.gpu_seam_count += 1;
                }
                self.kv_counters.published += 1;
                return Ok(id);
            } else {
                kv_release_pages(eng, &full, &swa);
                if let Some(e) = self.entries.get_mut(&id) {
                    e.refs += 1;
                    e.leases += 1;
                    self.kv_counters.published += 1;
                    return Ok(id);
                }
            }
        }
        self.clock += 1;
        let clk = self.clock;
        let seam_pages = if swa.is_empty() && cs.is_empty() {
            None
        } else {
            Some(GpuSeam { swa_pids: swa, cs_seam: cs, first_logits: None, pos0_valid: false })
        };
        self.by_pages.insert((full.clone(), kind), self.next_id);
        let keys = if keys.is_empty() { tokens.to_vec() } else { keys.to_vec() };
        let id = self.insert_entry(tokens.to_vec(), keys, CacheTier::Gpu { full_pids: full, seam: seam_pages }, kind, false, String::new(), clk);
        if let Some(e) = self.entries.get_mut(&id) {
            e.vram_bytes = vram_bytes;
            e.refs = 1;
            e.leases = 1;
            e.sender = sender.into();
            e.summary = summary.into();
            e.ttl = if ttl == 0 { 0 } else { self.clock + ttl };
        }
        self.kv_counters.published += 1;
        if kind == Publish::Copy { self.kv_counters.copied += 1; }
        if matches!(kind, Publish::Zero | Publish::Header) { self.kv_counters.zeroed += 1; }
        Ok(id)
    }

    /// Store the publisher's next-token logits on a GPU entry, so a plan may end on a mount and
    /// sample its first token.
    pub(super) fn set_first_logits(&mut self, id: CtxId, fl: (Vec<f32>, u32, usize)) -> Result<(), KvError> {
        let e = self.entries.get_mut(&id).ok_or(KvError::UnknownCtx(id))?;
        match &mut e.tier {
            CacheTier::Gpu { seam, .. } => {
                let s = seam.get_or_insert_with(|| GpuSeam {
                    swa_pids: Vec::new(), cs_seam: Vec::new(), first_logits: None, pos0_valid: false,
                });
                s.first_logits = Some(fl);
                Ok(())
            }
            CacheTier::Host { .. } | CacheTier::Disk { .. } => Err(KvError::NoPagedKv),
        }
    }

    pub fn attach(&mut self, eng: &Engine, reader: usize, id: CtxId, at: usize, gain: usize,
                  aperture: Aperture) -> Result<Mount, KvError> {
        self.attach_impl(eng, reader, id, 0, 0, at, gain, aperture, None, false).map(|(m, _)| m)
    }
    pub fn attach_ordered(&mut self, eng: &Engine, reader: usize, id: CtxId, at: usize, gain: usize,
                          aperture: Aperture, order: Option<&[usize]>) -> Result<Mount, KvError> {
        self.attach_impl(eng, reader, id, 0, 0, at, gain, aperture, order, false).map(|(m, _)| m)
    }
    pub fn attach_range(&mut self, eng: &Engine, reader: usize, id: CtxId, from_page: usize, pages: usize,
                        at: usize, gain: usize, aperture: Aperture) -> Result<Mount, KvError> {
        self.attach_impl(eng, reader, id, from_page, pages, at, gain, aperture, None, false).map(|(m, _)| m)
    }
    /// Like `attach_range`, but defers any required SWA + conv-state window replay to the scheduler's
    /// packed `step_unified` / `step_prefill` pass (`skip_full = true`) instead of blocking `B = 1`.
    pub fn attach_range_deferred(&mut self, eng: &Engine, reader: usize, id: CtxId, from_page: usize, pages: usize,
                                 at: usize, gain: usize, aperture: Aperture) -> Result<(Mount, Option<DeferredReplay>), KvError> {
        self.attach_impl(eng, reader, id, from_page, pages, at, gain, aperture, None, true)
    }
    #[allow(clippy::too_many_arguments)]
    fn attach_impl(&mut self, eng: &Engine, reader: usize, id: CtxId, from_page: usize, pages: usize,
                   at: usize, gain: usize, aperture: Aperture, order: Option<&[usize]>, defer_replay: bool)
        -> Result<(Mount, Option<DeferredReplay>), KvError>
    {
        let res = self.attach_inner(eng, reader, id, from_page, pages, at, gain, aperture, order, defer_replay);
        match &res {
            Ok(_) => self.kv_counters.attached += 1,
            Err(_) => self.kv_counters.denied += 1,
        }
        res
    }
    #[allow(clippy::too_many_arguments)]
    fn attach_inner(&mut self, eng: &Engine, reader: usize, id: CtxId, from_page: usize, pages: usize,
                    at: usize, gain: usize, aperture: Aperture, order: Option<&[usize]>, defer_replay: bool)
        -> Result<(Mount, Option<DeferredReplay>), KvError>
    {
        // Validate all arguments BEFORE promoting a Host/Disk span so rejected attaches never
        // mutate residency or unlink spill files.
        let (np_all, from, np, len, end, base, perm, reaches_tail, replay, needs_promote) = {
            let e = self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?;
            let np_all = e.page_count();
            let from = from_page.min(np_all);
            let np = if pages == 0 { np_all - from } else { pages };
            if gain == 0 { return Err(KvError::OutOfRange { what: "gain", value: 0, max: 1 }); }
            if at % KV_BLK != 0 { return Err(KvError::Misaligned { what: "attach position", value: at }); }
            if np == 0 || from + np > np_all {
                return Err(KvError::OutOfRange { what: "attach pages", value: from + np, max: np_all });
            }
            let len = np * KV_BLK;
            let end = at + len * gain;
            if end > eng.max_ctx { return Err(KvError::OutOfRange { what: "attached end", value: end, max: eng.max_ctx }); }
            let cap = { let pg = eng.paged.borrow(); let p = pg.as_ref().ok_or(KvError::NoPagedKv)?; p.full.n_pages };
            let base = at / KV_BLK;
            if base + np * gain > cap {
                return Err(KvError::OutOfRange { what: "attached pages", value: base + np * gain, max: cap });
            }
            let perm: Vec<usize> = match order {
                Some(o) => {
                    assert_eq!(o.len(), np, "attach order must cover every page of the range");
                    let mut seen = vec![false; np];
                    for &x in o { assert!(x < np && !seen[x], "attach order is not a permutation"); seen[x] = true; }
                    o.to_vec()
                }
                None => (0..np).collect(),
            };
            if e.tokens.len() < (from + np) * KV_BLK {
                return Err(KvError::TokenCount { got: e.tokens.len(), want: (from + np) * KV_BLK });
            }
            // an unaligned entry's seam ends past its last full page: a page-granular range of it never
            // reaches the tail that seam belongs to (§2), so it replays instead of pasting it.
            // Likewise, a span published without a seam (`seam: false`) replays its trailing window
            // on a `Near` mount (and costs zero SWA VRAM while stored).
            let reaches_tail = from + np == np_all && e.tokens.len() == np_all * KV_BLK;
            let has_window = reaches_tail && e.has_seam() && e.swa_page_count() > 0;
            let replay = if aperture == Aperture::Near && !has_window { (len * gain).min(eng.swa_window()) } else { 0 };
            if replay > 0 && !matches!(e.kind, Publish::Share | Publish::Copy) {
                return Err(KvError::MidRangeControl(id));
            }
            (np_all, from, np, len, end, base, perm, reaches_tail, replay, !e.is_gpu())
        };
        if needs_promote {
            self.promote(eng, id)?;
        }
        let e = self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?;
        let (full_all, seam) = e.gpu_pids().ok_or(KvError::NoPagedKv)?;
        debug_assert!(full_all.len() >= np_all);
        let full: Vec<u32> = full_all[from..from + np].to_vec();
        let swa: Vec<(usize, u32)> = seam.map(|s| s.swa_pids.clone()).unwrap_or_default();
        let cs: Vec<u8> = seam.map(|s| s.cs_seam.clone()).unwrap_or_default();
        // the range's tokens in the order its pages are mapped, so the stream's token buffer and
        // think state describe what it reads
        let mut range_toks = Vec::with_capacity(len * gain);
        for _ in 0..gain {
            for &src_page in &perm {
                // `perm` indexes the range's pages; the tokens are the span's, from `from_page` on
                let lo = (from + src_page) * KV_BLK;
                range_toks.extend_from_slice(&e.tokens[lo..lo + KV_BLK]);
            }
        }
        let (frontier, floor) = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
            (p.seqs[reader].n_pos, p.seqs[reader].swa_min_kpos)
        };
        // a replay longer than the window leaves the range's head without rows: nothing below `r0`
        // is populated from here on, which is what the stream's floor says
        let r0 = end - replay;
        if replay > 0 {
            let need = {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().ok_or(KvError::NoPagedKv)?;
                let tab = &p.seqs[reader].swa;
                (r0 / KV_BLK..(end - 1) / KV_BLK + 1)
                    .filter(|&pg| tab.page_of[tab.index_of(pg)] != pg as i64)
                    .count()
            };
            kv_reserve_pages(eng, 0, need)?;
        }
        let mut refs = Vec::with_capacity(np * gain + swa.len());
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
            for g in 0..gain {
                for (k, &src_page) in perm.iter().enumerate() {
                    let lp = base + g * np + k;
                    let pid = full[src_page];
                    p.share_page(reader, 1, lp, pid);
                    refs.push((1usize, lp, pid));
                }
            }
            if aperture == Aperture::Near && reaches_tail && !swa.is_empty() {
                let last = base + gain * np;
                let first = last.saturating_sub(eng.swa_keep_pages() - 1).max(base);
                for q in first..last {
                    let local = from + (q - base) % np;
                    if let Some(&(_, pid)) = swa.iter().find(|&&(lp, _)| lp == local) {
                        p.share_page(reader, 0, q, pid);
                        refs.push((0usize, q, pid));
                    }
                }
            }
            if end > p.seqs[reader].n_pos { p.seqs[reader].n_pos = end; }
        }
        eng.set_tokens_on(reader, at, &range_toks);
        let mut deferred_replay: Option<DeferredReplay> = None;
        if replay > 0 {
            if defer_replay {
                deferred_replay = Some(DeferredReplay {
                    r0,
                    end,
                    zero_cs: r0 != frontier,
                    floor,
                    set_min_kpos: (replay < len * gain).then_some(r0),
                });
            } else {
                self.replay_window(eng, reader, &range_toks[len * gain - replay..], r0, frontier, floor);
                if replay < len * gain { eng.set_swa_min_kpos(reader, r0); }
            }
        }
        let seam_installed = aperture == Aperture::Near && reaches_tail && !cs.is_empty();
        if seam_installed { eng.restore_stream_cs(reader, &cs); }
        eng.sync_stream_tables(reader);
        if let Some(e) = self.entries.get_mut(&id) { e.refs += 1; }
        Ok((Mount { id, reader, at, len: len * gain, pages: np * gain, aperture, tail: reaches_tail,
                    seam: seam_installed, replay, refs }, deferred_replay))
    }

    /// Rebuild what a mount that stops short of its span's tail cannot carry: the sliding window and
    /// the conv state at the mount's end. `toks` is the tail of the mounted range (≤ `EXT` tokens,
    /// ending at `r0 + toks.len()`); it runs through the prefill with the full-attention writes
    /// skipped, so the mounted rows stay and only the window is written. `floor` is the stream's
    /// oldest populated window row, which the replay may read and never goes below. At the frontier
    /// (`r0 == frontier`) the replay continues the stream's conv state; inside the range there is
    /// none, so it starts cold (the seam is three taps deep).
    fn replay_window(&self, eng: &Engine, reader: usize, toks: &[u32], r0: usize, frontier: usize, floor: usize) {
        let end = r0 + toks.len();
        if r0 != frontier { eng.zero_cs_stream(reader); }
        eng.ensure_batch(toks.len().min(eng.chunk));
        let opts = PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: floor };
        let mut p0 = r0;
        let mut last = None;
        while p0 < end {
            let t = (end - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            eng.encode_prefill_ex(reader, &cb, p0, t, false, false, opts);
            cb.commit();
            last = Some(cb);
            p0 += t;
        }
        if let Some(cb) = last { cb.waitUntilCompleted(); }
    }

    pub fn detach(&mut self, eng: &Engine, m: &Mount) {
        {
            let mut pg = eng.paged.borrow_mut();
            let Some(p) = pg.as_mut() else { return };
            for &(kind, page, pid) in m.refs.iter().rev() {
                let tab = if kind == 0 { &mut p.seqs[m.reader].swa } else { &mut p.seqs[m.reader].full };
                let idx = tab.index_of(page);
                if tab.page_of[idx] == page as i64 && tab.entries[idx] == pid {
                    let _ = tab.unset(page);
                    if kind == 0 { p.swa.pages.release(pid); } else { p.full.pages.release(pid); }
                }
            }
        }
        eng.sync_stream_tables(m.reader);
        self.kv_counters.detached += 1;
        let free = match self.entries.get_mut(&m.id) {
            Some(e) => { e.refs = e.refs.saturating_sub(1); e.refs == 0 }
            None => false,
        };
        if free {
            if let Some(e) = self.remove_entry(m.id) {
                kv_release_pages(eng, e.full(), e.swa());
            }
        }
    }

    pub fn release(&mut self, eng: &Engine, id: CtxId) -> Result<(), KvError> {
        let e = self.entries.get_mut(&id).ok_or(KvError::UnknownCtx(id))?;
        if e.leases == 0 { return Err(KvError::AlreadyReleased(id)); }
        e.leases -= 1;
        e.refs -= 1;
        self.kv_counters.released += 1;
        if e.refs == 0 {
            let e = self.remove_entry(id).unwrap();
            kv_release_pages(eng, e.full(), e.swa());
        }
        Ok(())
    }

    pub fn expire(&mut self, eng: &Engine, now: u64) -> Vec<CtxId> {
        let due: Vec<CtxId> = self.entries.values()
            .filter(|e| e.ttl != 0 && e.ttl <= now && e.refs == e.leases)
            .map(|e| e.id).collect();
        for id in &due {
            if let Some(e) = self.remove_entry(*id) {
                kv_release_pages(eng, e.full(), e.swa());
            }
        }
        self.kv_counters.expired += due.len() as u64;
        due
    }

    /// Move an unmounted span's rows from VRAM to Host RAM. Leases, refcounts, the span id and the
    /// token index stay unchanged; only the storage tier of the value changes.
    pub fn demote(&mut self, eng: &Engine, id: CtxId) -> Result<(), KvError> {
        self.demote_to(eng, id, Tier::Host)
    }

    /// Move an unmounted span's rows to `target` (`Tier::Host` or `Tier::Disk`). Leases, refcounts,
    /// the span id, and all token indexes stay unchanged; only storage residency changes.
    pub fn demote_to(&mut self, eng: &Engine, id: CtxId, target: Tier) -> Result<(), KvError> {
        let (cur_tier, mounted, tokens, label, kind) = {
            let entry = self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?;
            (entry.tier(), entry.refs != entry.leases, entry.tokens.clone(), entry.label.clone(), entry.kind)
        };
        if cur_tier == target {
            return Ok(());
        }
        if target == Tier::Vram {
            return self.promote(eng, id);
        }
        if mounted {
            let e = self.entries.get(&id).unwrap();
            return Err(KvError::OutOfRange { what: "mounts on span", value: e.refs - e.leases, max: 0 });
        }

        match (cur_tier, target) {
            (Tier::Vram, Tier::Host) => {
                let (full_pids, seam, swa_pids, bytes) = {
                    let entry = self.entries.get(&id).unwrap();
                    let (full_pids, seam) = match &entry.tier {
                        CacheTier::Gpu { full_pids, seam } => (full_pids.clone(), seam.clone()),
                        _ => unreachable!(),
                    };
                    let (n_swa, n_full) = eng.paged_slot_counts();
                    let swa_pids: Vec<(usize, u32)> = seam.as_ref().map(|s| s.swa_pids.clone()).unwrap_or_default();
                    let bytes = full_pids.len() * n_full * eng.kind_page_bytes(1)
                        + swa_pids.len() * n_swa * eng.kind_page_bytes(0)
                        + seam.as_ref().map_or(0, |s| s.cs_seam.len())
                        + entry.tokens.len() * 4;
                    (full_pids, seam, swa_pids, bytes)
                };
                if !self.host_make_room(bytes, false) {
                    return Err(KvError::OutOfRange {
                        what: "host cache bytes",
                        value: bytes,
                        max: self.host_budget_bytes.saturating_sub(self.host_used_bytes),
                    });
                }
                eng.gpu.sync();
                let full_pages: Vec<Vec<u8>> = full_pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect();
                let host_seam = seam.map(|s| HostSeam {
                    swa_pages: s.swa_pids.iter().map(|&(lp, pid)| (lp, eng.read_page_all_slots_raw(0, pid))).collect(),
                    cs_seam: s.cs_seam,
                    first_logits: s.first_logits,
                    pos0_valid: s.pos0_valid,
                });
                let old_tier = self.entries.get(&id).unwrap().tier.clone();
                let new_tier = CacheTier::Host { full_pages, e8_descs: None, seam: host_seam, bytes };
                self.adjust_counts(&old_tier, -1);
                self.adjust_counts(&new_tier, 1);
                self.host_used_bytes += bytes;
                self.host_spills += 1;
                let e = self.entries.get_mut(&id).unwrap();
                e.tier = new_tier;
                e.vram_bytes = 0;
                if let CacheTier::Gpu { full_pids: old, .. } = &old_tier {
                    if self.by_pages.get(&(old.clone(), kind)).copied() == Some(id) {
                        self.by_pages.remove(&(old.clone(), kind));
                    }
                }
                kv_release_pages(eng, &full_pids, &swa_pids);
                Ok(())
            }
            (Tier::Host, Tier::Disk) => {
                let (full_pages, e8_descs, host_seam, old_bytes, content_len) = {
                    let e = self.entries.get(&id).unwrap();
                    match &e.tier {
                        CacheTier::Host { full_pages, e8_descs, seam, bytes } => {
                            (full_pages.clone(), e8_descs.clone(), seam.clone(), *bytes, e.content_len)
                        }
                        _ => unreachable!(),
                    }
                };
                let dir = self.ensure_spill_dir()?;
                self.clock += 1;
                let path = dir.join(format!("span-{id}-{}.ikv", self.clock));
                let (disk_bytes, wrote_seam, wrote_swa_pages) = write_span_to_ikv(
                    eng,
                    &path,
                    &tokens,
                    content_len,
                    &full_pages,
                    e8_descs.as_deref(),
                    host_seam.as_ref(),
                    &label,
                )?;
                let (first_logits, pos0_valid) = match host_seam {
                    Some(s) => (s.first_logits, s.pos0_valid),
                    None => (None, false),
                };
                let old_tier = self.entries.get(&id).unwrap().tier.clone();
                let new_tier = CacheTier::Disk {
                    path,
                    has_seam: wrote_seam,
                    swa_pages: wrote_swa_pages,
                    first_logits,
                    pos0_valid,
                    bytes: disk_bytes,
                };
                self.adjust_counts(&old_tier, -1);
                self.adjust_counts(&new_tier, 1);
                self.host_used_bytes = self.host_used_bytes.saturating_sub(old_bytes);
                self.disk_used_bytes += disk_bytes;
                self.disk_spills += 1;
                self.entries.get_mut(&id).unwrap().tier = new_tier;
                Ok(())
            }
            (Tier::Vram, Tier::Disk) => {
                let (full_pids, seam, swa_pids) = {
                    let entry = self.entries.get(&id).unwrap();
                    let (full_pids, seam) = match &entry.tier {
                        CacheTier::Gpu { full_pids, seam } => (full_pids.clone(), seam.clone()),
                        _ => unreachable!(),
                    };
                    let swa_pids: Vec<(usize, u32)> = seam.as_ref().map(|s| s.swa_pids.clone()).unwrap_or_default();
                    (full_pids, seam, swa_pids)
                };
                eng.gpu.sync();
                let full_pages: Vec<Vec<u8>> = full_pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect();
                let host_seam = seam.map(|s| HostSeam {
                    swa_pages: s.swa_pids.iter().map(|&(lp, pid)| (lp, eng.read_page_all_slots_raw(0, pid))).collect(),
                    cs_seam: s.cs_seam,
                    first_logits: s.first_logits,
                    pos0_valid: s.pos0_valid,
                });
                let dir = self.ensure_spill_dir()?;
                self.clock += 1;
                let path = dir.join(format!("span-{id}-{}.ikv", self.clock));
                let content_len = self.entries.get(&id).unwrap().content_len;
                let (disk_bytes, wrote_seam, wrote_swa_pages) =
                    write_span_to_ikv(eng, &path, &tokens, content_len, &full_pages, None, host_seam.as_ref(), &label)?;
                let (first_logits, pos0_valid) = match host_seam {
                    Some(s) => (s.first_logits, s.pos0_valid),
                    None => (None, false),
                };
                let old_tier = self.entries.get(&id).unwrap().tier.clone();
                let new_tier = CacheTier::Disk {
                    path,
                    has_seam: wrote_seam,
                    swa_pages: wrote_swa_pages,
                    first_logits,
                    pos0_valid,
                    bytes: disk_bytes,
                };
                self.adjust_counts(&old_tier, -1);
                self.adjust_counts(&new_tier, 1);
                self.disk_used_bytes += disk_bytes;
                self.disk_spills += 1;
                let e = self.entries.get_mut(&id).unwrap();
                e.tier = new_tier;
                e.vram_bytes = 0;
                if let CacheTier::Gpu { full_pids: old, .. } = &old_tier {
                    if self.by_pages.get(&(old.clone(), kind)).copied() == Some(id) {
                        self.by_pages.remove(&(old.clone(), kind));
                    }
                }
                kv_release_pages(eng, &full_pids, &swa_pids);
                Ok(())
            }
            (Tier::Disk, Tier::Host) => {
                let (path, has_seam, first_logits, pos0_valid, disk_bytes) = match &self.entries.get(&id).unwrap().tier {
                    CacheTier::Disk { path, has_seam, first_logits, pos0_valid, bytes, .. } => {
                        (path.clone(), *has_seam, first_logits.clone(), *pos0_valid, *bytes)
                    }
                    _ => unreachable!(),
                };
                let cart = crate::ikv::load_ikv(&path)
                    .map_err(|e| KvError::Io(format!("read {}: {e}", path.display())))?;
                cart.validate_for_engine(eng).map_err(KvError::Io)?;
                let host_seam = match cart.seam {
                    Some(s) => Some(HostSeam {
                        swa_pages: s.swa_pages,
                        cs_seam: s.cs_seam,
                        first_logits,
                        pos0_valid,
                    }),
                    None if has_seam || first_logits.is_some() => Some(HostSeam {
                        swa_pages: Vec::new(),
                        cs_seam: Vec::new(),
                        first_logits,
                        pos0_valid,
                    }),
                    None => None,
                };
                let seam_bytes = host_seam.as_ref().map_or(0, |s| {
                    s.swa_pages.iter().map(|(_, p)| p.len()).sum::<usize>() + s.cs_seam.len()
                });
                let desc_bytes = cart.descs.as_ref().map_or(0, |ds| ds.iter().map(|d| d.len()).sum::<usize>());
                let bytes: usize = cart.pages.iter().map(|p| p.len()).sum::<usize>() + desc_bytes + seam_bytes + tokens.len() * 4;
                if !self.host_make_room(bytes, false) {
                    return Err(KvError::OutOfRange {
                        what: "host cache bytes",
                        value: bytes,
                        max: self.host_budget_bytes.saturating_sub(self.host_used_bytes),
                    });
                }
                let old_tier = self.entries.get(&id).unwrap().tier.clone();
                let new_tier = CacheTier::Host { full_pages: cart.pages, e8_descs: cart.descs, seam: host_seam, bytes };
                self.adjust_counts(&old_tier, -1);
                self.adjust_counts(&new_tier, 1);
                self.disk_used_bytes = self.disk_used_bytes.saturating_sub(disk_bytes);
                self.host_used_bytes += bytes;
                self.disk_promotions += 1;
                self.entries.get_mut(&id).unwrap().tier = new_tier;
                let _ = std::fs::remove_file(&path);
                Ok(())
            }
            _ => unreachable!(),
        }
    }

    /// Promote a Host-RAM or Disk-tier span back into VRAM in place: same id, leases, mounts
    /// (none) and indexes. Caller owns the page budget; a failed promotion leaves the entry untouched.
    pub fn promote(&mut self, eng: &Engine, id: CtxId) -> Result<(), KvError> {
        let entry = self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?;
        if entry.is_gpu() { return Ok(()); }
        let (full_pages, e8_descs, host_seam, from_disk, old_bytes, disk_path) = match &entry.tier {
            CacheTier::Host { full_pages, e8_descs, seam, bytes } => {
                (full_pages.clone(), e8_descs.clone(), seam.clone(), false, *bytes, None)
            }
            CacheTier::Disk { path, has_seam, first_logits, pos0_valid, bytes, .. } => {
                let cart = crate::ikv::load_ikv(path)
                    .map_err(|e| KvError::Io(format!("read {}: {e}", path.display())))?;
                cart.validate_for_engine(eng).map_err(KvError::Io)?;
                let hs = match cart.seam {
                    Some(s) => Some(HostSeam {
                        swa_pages: s.swa_pages,
                        cs_seam: s.cs_seam,
                        first_logits: first_logits.clone(),
                        pos0_valid: *pos0_valid,
                    }),
                    None if *has_seam || first_logits.is_some() => Some(HostSeam {
                        swa_pages: Vec::new(),
                        cs_seam: Vec::new(),
                        first_logits: first_logits.clone(),
                        pos0_valid: *pos0_valid,
                    }),
                    None => None,
                };
                (cart.pages, cart.descs, hs, true, *bytes, Some(path.clone()))
            }
            CacheTier::Gpu { .. } => unreachable!(),
        };
        let swa_pages: Vec<(usize, Vec<u8>)> = host_seam.as_ref().map(|s| s.swa_pages.clone()).unwrap_or_default();
        kv_reserve_pages(eng, 1, full_pages.len())?;
        kv_reserve_pages(eng, 0, swa_pages.len())?;
        let (full_pids, swa_pids) = {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
            let fp: Vec<u32> = (0..full_pages.len()).map(|_| p.full.alloc()).collect();
            let sp: Vec<(usize, u32)> = swa_pages.iter().map(|&(lp, _)| (lp, p.swa.alloc())).collect();
            (fp, sp)
        };
        eng.gpu.sync();
        for (&pid, raw) in full_pids.iter().zip(&full_pages) {
            eng.write_page_all_slots_raw(1, pid, raw);
        }
        if let Some(ref descs) = e8_descs {
            eng.write_page_e8_descs_raw(&full_pids, descs);
        }
        for (&(_, pid), (_, raw)) in swa_pids.iter().zip(&swa_pages) {
            eng.write_page_all_slots_raw(0, pid, raw);
        }
        let vram_bytes = full_pids.len() * kv_page_bytes(eng, 1)
            + swa_pids.len() * kv_page_bytes(eng, 0)
            + host_seam.as_ref().map_or(0, |s| s.cs_seam.len());
        let old_tier = self.entries.get(&id).unwrap().tier.clone();
        let gpu_seam = host_seam.map(|s| GpuSeam {
            swa_pids, cs_seam: s.cs_seam, first_logits: s.first_logits, pos0_valid: s.pos0_valid,
        });
        let new_tier = CacheTier::Gpu { full_pids: full_pids.clone(), seam: gpu_seam };
        self.adjust_counts(&old_tier, -1);
        self.adjust_counts(&new_tier, 1);
        if from_disk {
            self.disk_used_bytes = self.disk_used_bytes.saturating_sub(old_bytes);
            self.disk_promotions += 1;
            if let Some(p) = disk_path {
                let _ = std::fs::remove_file(p);
            }
        } else {
            self.host_used_bytes = self.host_used_bytes.saturating_sub(old_bytes);
            self.host_promotions += 1;
        }
        let e = self.entries.get_mut(&id).unwrap();
        e.tier = new_tier;
        e.vram_bytes = vram_bytes;
        self.by_pages.insert((full_pids, e.kind), id);
        Ok(())
    }

    /// Longest prefix of `tokens` held as real content, regardless of cached logits. Use this for
    /// content lookup; `find_prefix` additionally requires a seam/logits for an exact-prompt hit.
    /// Edit a context: replace `at..at + remove` with `insert`, keep every surviving page, and
    /// publish the result. The old context is untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn edit(&mut self, eng: &Engine, scratch: usize, id: CtxId, at: usize, remove: usize,
                insert: &[u32], sender: &str, summary: &str, ttl: u64, cfg: crate::scr::ScrConfig)
                -> Result<CtxId, KvError> {
        if !self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?.is_gpu() {
            self.promote(eng, id)?;
        }
        let (e_tokens, e_keys, e_full, e_swa, e_cs) = {
            let e = self.entries.get(&id).ok_or(KvError::UnknownCtx(id))?;
            (e.tokens.clone(), e.keys.clone(), e.full().to_vec(), e.swa().to_vec(), e.cs().to_vec())
        };
        if at > e_tokens.len() || at + remove > e_tokens.len() {
            return Err(KvError::OutOfRange { what: "edit range", value: at + remove, max: e_tokens.len() });
        }
        let mut new_tokens = Vec::with_capacity(e_tokens.len() - remove + insert.len());
        new_tokens.extend_from_slice(&e_tokens[..at]);
        new_tokens.extend_from_slice(insert);
        new_tokens.extend_from_slice(&e_tokens[at + remove..]);
        let aligned = (new_tokens.len() / KV_BLK) * KV_BLK;
        if aligned == 0 { return Err(KvError::EmptyRange); }
        if aligned >= eng.max_ctx {
            return Err(KvError::OutOfRange { what: "edited length", value: aligned, max: eng.max_ctx });
        }
        new_tokens.truncate(aligned);
        eng.reset_stream(scratch);
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().ok_or(KvError::NoPagedKv)?;
            for (logical, &pid) in e_full.iter().enumerate() {
                if (logical + 1) * KV_BLK > e_tokens.len() { break; }
                p.share_page(scratch, 1, logical, pid);
            }
            for &(lp, pid) in &e_swa { p.share_page(scratch, 0, lp, pid); }
            p.seqs[scratch].n_pos = e_tokens.len();
        }
        eng.restore_stream_cs(scratch, &e_cs);
        eng.sync_stream_tables(scratch);
        let _ = eng.scr_apply(scratch, &e_tokens, &new_tokens, cfg);
        let mut new_keys = Vec::with_capacity(new_tokens.len());
        new_keys.extend_from_slice(&e_keys[..at.min(e_keys.len())]);
        new_keys.extend_from_slice(insert);
        if at + remove < e_keys.len() { new_keys.extend_from_slice(&e_keys[at + remove..]); }
        new_keys.truncate(aligned);
        let out = self.publish_native(eng, scratch, &new_tokens, &new_keys, 0, aligned, sender, summary, ttl, Publish::Share, true);
        eng.reset_stream(scratch);
        out
    }

    pub fn find_content_prefix(&self, tokens: &[u32]) -> Option<(CacheId, usize)> {
        let mut best: Option<(CacheId, usize)> = None;
        for e in self.entries.values() {
            if !matches!(e.kind, Publish::Share | Publish::Copy) { continue; }
            let n = e.keys.len();
            if n == 0 || n > tokens.len() { continue; }
            if &tokens[..n] == e.keys.as_slice() && best.map_or(true, |(_, b)| n > b) {
                best = Some((e.id, n));
            }
        }
        best
    }

    pub fn find_by_pages(&self, full: &[u32], kind: Publish) -> Option<&CacheEntry> {
        self.by_pages.get(&(full.to_vec(), kind)).and_then(|id| self.entries.get(id))
    }

    pub fn info(&self, id: CtxId) -> Option<CtxInfo> {
        self.entries.get(&id).map(|e| CtxInfo {
            id: e.id, sender: e.sender.clone(), summary: e.summary.clone(), tokens: e.tokens.len(),
            pages: e.page_count(), refcount: e.refs, leases: e.leases, ttl: e.ttl, kind: e.kind,
            tier: e.tier(), bytes: e.tier_bytes(), has_seam: e.has_seam(),
            has_first_logits: e.has_first_logits(),
        })
    }

    pub fn list(&self) -> Vec<CtxInfo> {
        self.entries.values().map(|e| CtxInfo {
            id: e.id, sender: e.sender.clone(), summary: e.summary.clone(), tokens: e.tokens.len(),
            pages: e.page_count(), refcount: e.refs, leases: e.leases, ttl: e.ttl, kind: e.kind,
            tier: e.tier(), bytes: e.tier_bytes(), has_seam: e.has_seam(),
            has_first_logits: e.has_first_logits(),
        }).collect()
    }

    pub fn kv_stats(&mut self) -> KvStats {
        KvStats {
            live: self.entries.len(),
            live_pages: self.entries.values().filter(|e| e.is_gpu()).map(|e| e.full().len() + e.swa().len()).sum(),
            attached_ctx: self.entries.values().filter(|e| e.refs > e.leases).count(),
            live_cs_bytes: self.entries.values().map(|e| e.cs().len()).sum(),
            ..self.kv_counters
        }
    }
}

#[cfg(test)]
mod ancestor_tests {
    use super::*;

    fn toks(n: usize, base: u32) -> Vec<u32> { (0..n).map(|i| base + i as u32).collect() }

    /// A GPU-resident entry (fake pids: the lookup never touches the pool).
    fn gpu_entry(c: &mut ChunkCache, tokens: Vec<u32>) -> CacheId {
        let pages = tokens.len() / KV_BLK;
        c.insert_gpu_seam(tokens, (0..pages).map(|i| i as u32).collect(), Vec::new(), Vec::new(), None)
    }

    fn seamed_host(c: &mut ChunkCache, tokens: Vec<u32>) -> CacheId {
        let pages = tokens.len() / KV_BLK;
        let seam = HostSeam { swa_pages: Vec::new(), cs_seam: Vec::new(), first_logits: None, pos0_valid: true };
        assert!(c.insert_host_chunk_with_seam(tokens.clone(), vec![vec![0u8; 8]; pages], Some(seam), String::new(), false));
        c.entries.values().find(|e| e.tokens == tokens).map(|e| e.id).expect("inserted host entry")
    }

    #[test]
    fn reuse_ignores_the_opening() {
        let mut c = ChunkCache::new();
        let ancestor = toks(128, 1_000);
        let id = gpu_entry(&mut c, ancestor.clone());
        // the first page is different; everything from token 32 on is the ancestor's
        let mut prompt = toks(64, 9_000);
        prompt.extend_from_slice(&ancestor[32..]);
        assert_eq!(c.find_ancestor(&prompt), Some((id, 96)));
    }

    #[test]
    fn reuse_finds_a_middle_run() {
        let mut c = ChunkCache::new();
        let middle = toks(96, 5_000);
        let mut ancestor = toks(64, 1_000);
        ancestor.extend_from_slice(&middle);
        ancestor.extend(toks(64, 2_000));
        let id = gpu_entry(&mut c, ancestor);
        let mut prompt = toks(64, 8_000);
        prompt.extend_from_slice(&middle);
        prompt.extend(toks(64, 7_000));
        assert_eq!(c.find_ancestor(&prompt), Some((id, 96)));
    }

    #[test]
    fn a_short_entry_is_found_through_its_opening() {
        let mut c = ChunkCache::new();
        // 32 tokens: below MIN_STITCH_LEN, so only `head_index` has it
        let ancestor = toks(32, 1_000);
        let id = gpu_entry(&mut c, ancestor.clone());
        let mut prompt = ancestor.clone();
        prompt.extend(toks(40, 9_000));
        assert_eq!(c.find_ancestor(&prompt), Some((id, 32)));
    }

    #[test]
    fn a_tie_prefers_the_entry_whose_run_reaches_its_tail() {
        let mut c = ChunkCache::new();
        let shared = toks(64, 1_000);
        let short = gpu_entry(&mut c, shared.clone());
        let mut longer = shared.clone();
        longer.extend(toks(64, 2_000));
        let long = gpu_entry(&mut c, longer);
        let mut prompt = toks(32, 9_000);
        prompt.extend_from_slice(&shared);
        prompt.extend(toks(32, 7_000));
        let (found, run) = c.find_ancestor(&prompt).expect("a run");
        // same run either way; the short entry's run is its tail, so its seam is pasteable
        assert_eq!((found, run), (short, 64));
        assert_ne!(short, long);
    }

    #[test]
    fn a_host_entry_without_a_seam_is_not_an_ancestor() {
        let mut c = ChunkCache::new();
        let ancestor = toks(128, 1_000);
        let pages = ancestor.len() / KV_BLK;
        assert!(c.insert_host_chunk(ancestor.clone(), vec![vec![0u8; 8]; pages], String::new(), false));
        let mut prompt = toks(64, 9_000);
        prompt.extend_from_slice(&ancestor[32..]);
        assert_eq!(c.find_ancestor(&prompt), None, "an entry that cannot be materialised must not win");
    }

    #[test]
    fn a_seamed_host_entry_is_an_ancestor() {
        let mut c = ChunkCache::new();
        let ancestor = toks(128, 1_000);
        let id = seamed_host(&mut c, ancestor.clone());
        let mut prompt = toks(64, 9_000);
        prompt.extend_from_slice(&ancestor[32..]);
        assert_eq!(c.find_ancestor(&prompt), Some((id, 96)));
    }

    #[test]
    fn control_lane_spans_never_match_real_content_lookups() {
        let mut c = ChunkCache::new();
        let ctrl_toks = toks(128, 3_000);
        let pages = ctrl_toks.len() / KV_BLK;
        let seam = Some(GpuSeam { swa_pids: Vec::new(), cs_seam: Vec::new(), first_logits: None, pos0_valid: true });
        let _zid = c.insert_entry(
            ctrl_toks.clone(),
            ctrl_toks.clone(),
            CacheTier::Gpu { full_pids: (0..pages as u32).collect(), seam: seam.clone() },
            Publish::Zero,
            false,
            String::new(),
            1,
        );
        let _hid = c.insert_entry(
            ctrl_toks.clone(),
            ctrl_toks.clone(),
            CacheTier::Gpu { full_pids: (pages as u32..2 * pages as u32).collect(), seam: None },
            Publish::Header,
            false,
            String::new(),
            2,
        );
        let mut prompt = ctrl_toks.clone();
        prompt.extend(toks(64, 9_000));
        assert_eq!(c.find_prefix(&prompt, 0, 0), None);
        assert_eq!(c.find_prefix_any_tier(&prompt, 0, 0), None);
        assert_eq!(c.find_ancestor(&prompt), None);
        assert!(c.match_nope_chunks(&prompt).is_none());
        assert!(c.match_nope_spans(&prompt, 0, 32, true).is_empty());
        assert_eq!(c.find_content_prefix(&prompt), None);
    }
}
