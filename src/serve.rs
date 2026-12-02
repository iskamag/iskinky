//! Multi-stream paged serving engine, scheduler, prefix cache, and HTTP server
//! (docs/multi-stream.md, Phases 3c + 3d).
//!
//! Architecture:
//! - Single GPU stream, host-side scheduling loop (`PagedBatchEngine`).
//! - States: `Queued -> Prefilling -> Decoding -> Done` (or `Cancelled`).
//! - FCFS admission with strict reservation-tracked zero-overcommit against `PagedKv`.
//! - Chunked & packed prefill (`Engine::prefill_packed`) interleaved with batched decode
//!   (`Engine::step_batch_seqs`): at most one prefill chunk between decode steps to bound
//!   inter-token latency.
//! - GPU argmax and GPU top-k/top-p sampling (no full-logits D2H transfer during decode).
//! - Phase 3d refcounted prefix sharing + COW (`k_page_copy`) + NoPE full-slot sharing
//!   (asserts `rope.dimension_count == 0`), with LRU eviction before admission rejection.

use crate::cpu_decode::{CpuDecoder, CpuModel, CpuStreamState};
use crate::engine::{BatchSample, Engine, PackedSeg, PrefillOpts, EXT, MVB_NT};
use crate::hip::CmdBuf;
use crate::ikv::{IkvCartridge, IkvHeader};
use crate::multistream::{json_escape, parse_json, JVal};
use crate::paged::{seq_page_demand, swa_pages, INVALID, KV_BLK};
use crate::sampler::Sampler;
use crate::scr::RowReloc;
use crate::specdec::{propose_ngram, verify_greedy, verify_rejection_deterministic_lazy, verify_rejection_stochastic_lazy, SpecCfg, SpecStats};
use crate::tokenizer::Tokenizer;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Public request / outcome / stats types
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqState {
    Queued,
    Prefilling,
    Decoding,
    Done,
    Cancelled,
}

#[derive(Clone, Debug)]
pub struct ServeReq {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sample: BatchSample,
    pub seed: u64,
    pub eos: Option<u32>,
}

impl ServeReq {
    pub fn greedy(prompt: Vec<u32>, max_new: usize, eos: Option<u32>) -> ServeReq {
        ServeReq { prompt, max_new, sample: BatchSample::greedy(), seed: 0, eos }
    }
}

#[derive(Clone, Debug)]
pub struct SeqOutcome {
    pub id: u64,
    pub state: SeqState,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
}

#[derive(Clone, Debug, Default)]
pub struct StepEvent {
    pub did_prefill: bool,
    pub did_decode: bool,
    pub prefill_tokens: usize,
    pub decode_batch: usize,
    /// `(req_id, emitted_token)` produced on this step (from finishing prefill or decode).
    pub emitted: Vec<(u64, u32)>,
    /// Requests that transitioned to `Done` on this step.
    pub finished: Vec<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ServeStats {
    pub admitted: u64,
    pub rejected: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub queued: usize,
    pub prefilling: usize,
    pub decoding: usize,
    pub done: usize,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub gen_tokens: usize,
    pub prefill_chunks: usize,
    pub decode_steps: usize,
    pub peak_batch: usize,
    pub prefix_hits: usize,
    pub prefix_entries: usize,
    pub prefix_evictions: usize,
    pub chunk_hits: usize,
    pub chunk_entries: usize,
    pub chunk_reused_tokens: usize,
    pub host_spills: usize,
    pub host_promotions: usize,
    pub host_prefix_entries: usize,
    pub host_chunk_entries: usize,
    pub host_cache_bytes: usize,
    pub mounted_ikv: usize,
    pub free_swa_pages: usize,
    pub free_full_pages: usize,
    pub total_swa_pages: usize,
    pub total_full_pages: usize,
    pub reserved_swa_pages: usize,
    pub reserved_full_pages: usize,
    pub cpu_demotions: usize,
    pub cpu_promotions: usize,
    pub cpu_decode_tokens: usize,
    pub spec: SpecStats,
    pub prompt_time: Duration,
    pub gen_time: Duration,
}

// ============================================================================
// Pure scheduler & reservation model (unit-testable without a GPU)
// ============================================================================

/// Pure admission & interleaving tracker used both by `PagedBatchEngine` and by GPU-free unit tests.
#[derive(Clone, Debug)]
pub struct AdmissionTracker {
    pub max_batch: usize,
    pub max_ctx: usize,
    pub chunk: usize,
    pub swa_cap: usize,
    pub full_cap: usize,
    pub last_was_prefill: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ActiveDemand {
    pub prompt_len: usize,
    pub max_new: usize,
    pub is_prefilling: bool,
    pub held_swa: usize,
    pub held_full: usize,
    /// True if the sequence shares an unaligned tail page that will COW (+1 page) on next write.
    pub needs_cow_tail: bool,
}

impl AdmissionTracker {
    pub fn new(max_batch: usize, max_ctx: usize, chunk: usize, swa_cap: usize, full_cap: usize) -> AdmissionTracker {
        AdmissionTracker { max_batch, max_ctx, chunk, swa_cap, full_cap, last_was_prefill: false }
    }

    /// Static validation on `admit()`: reject requests that can never fit even on an empty pool.
    pub fn validate_request(&self, prompt_len: usize, max_new: usize) -> Result<(), String> {
        if prompt_len == 0 {
            return Err("empty prompt".into());
        }
        let total = prompt_len.saturating_add(max_new);
        if total > self.max_ctx {
            return Err(format!("request length {total} (prompt {prompt_len} + max_new {max_new}) exceeds max_ctx {}", self.max_ctx));
        }
        let (swa_d, full_d) = seq_page_demand(total);
        let pf_extra = Self::prefill_swa_extra(prompt_len, self.chunk);
        if swa_d + pf_extra > self.swa_cap {
            return Err(format!("request needs {} SWA pages (incl. {pf_extra} prefill slack), pool has {}", swa_d + pf_extra, self.swa_cap));
        }
        if full_d > self.full_cap {
            return Err(format!("request needs {full_d} full pages, pool has {}", self.full_cap));
        }
        Ok(())
    }

    /// Transient extra SWA pages needed during a single prefill chunk when `prompt_len > EXT`.
    pub fn prefill_swa_extra(prompt_len: usize, chunk: usize) -> usize {
        if prompt_len <= EXT { return 0; }
        let peak = prompt_len.div_ceil(KV_BLK).min(swa_pages(chunk));
        let (dec_swa, _) = seq_page_demand(prompt_len);
        peak.saturating_sub(dec_swa)
    }

    /// Remaining unallocated `(swa, full)` pages already promised to `active` sequences, plus
    /// summed transient SWA slack across all active prefilling sequences with `prompt_len > EXT`.
    pub fn reserved_remaining(&self, active: &[ActiveDemand]) -> (usize, usize) {
        let mut rem_swa = 0usize;
        let mut rem_full = 0usize;
        let mut pf_extra = 0usize;
        for a in active {
            let total = a.prompt_len + a.max_new;
            let (swa_d, full_d) = seq_page_demand(total);
            let cow = usize::from(a.needs_cow_tail);
            rem_swa += swa_d.saturating_sub(a.held_swa) + cow;
            rem_full += full_d.saturating_sub(a.held_full) + cow;
            if a.is_prefilling {
                pf_extra += Self::prefill_swa_extra(a.prompt_len, self.chunk);
            }
        }
        (rem_swa + pf_extra, rem_full)
    }

    /// Check if a candidate request (with optional `shared_swa`/`shared_full` pages already pinned
    /// in the pool and `cow_tail` if prefix match is unaligned) fits without overcommitting.
    #[allow(clippy::too_many_arguments)]
    pub fn can_admit(
        &self,
        active: &[ActiveDemand],
        free_swa: usize,
        free_full: usize,
        prompt_len: usize,
        max_new: usize,
        shared_swa: usize,
        shared_full: usize,
        cow_tail: bool,
    ) -> bool {
        if active.len() >= self.max_batch { return false; }
        let total = prompt_len + max_new;
        let (swa_d, full_d) = seq_page_demand(total);
        let cow = usize::from(cow_tail);
        let need_swa = swa_d.saturating_sub(shared_swa) + cow;
        let need_full = full_d.saturating_sub(shared_full) + cow;

        let mut rem_swa = 0usize;
        let mut rem_full = 0usize;
        let mut pf_extra = Self::prefill_swa_extra(prompt_len, self.chunk);
        for a in active {
            let atot = a.prompt_len + a.max_new;
            let (aswa, afull) = seq_page_demand(atot);
            let acow = usize::from(a.needs_cow_tail);
            rem_swa += aswa.saturating_sub(a.held_swa) + acow;
            rem_full += afull.saturating_sub(a.held_full) + acow;
            if a.is_prefilling {
                pf_extra += Self::prefill_swa_extra(a.prompt_len, self.chunk);
            }
        }
        free_swa >= rem_swa + need_swa + pf_extra && free_full >= rem_full + need_full
    }

    /// Decide whether the next step runs a prefill chunk (`true`) or a batched decode (`false`).
    /// Enforces: at most 1 prefill chunk between decode steps when any sequence is decoding.
    pub fn pick_prefill(&self, has_prefilling: bool, has_decoding: bool) -> Option<bool> {
        match (has_prefilling, has_decoding) {
            (false, false) => None,
            (true, false) => Some(true),
            (false, true) => Some(false),
            (true, true) => Some(!self.last_was_prefill),
        }
    }
}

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
const MIN_STITCH_LEN: usize = 2 * KV_BLK;
const STITCH_ANCHOR: usize = 16;

fn default_host_cache_bytes() -> usize {
    let mib = std::env::var("INK_HOST_CACHE_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_HOST_CACHE_MIB);
    mib.saturating_mul(1 << 20)
}

struct PrefixEntry {
    tokens: Vec<u32>,
    full_pids: Vec<u32>,
    swa_pids: Vec<(usize, u32)>,
    cs_seam: Vec<u8>,
    /// Cached final-token logits + (loop_cd_bits, loop_cd_pass) for exact full-prompt hits.
    first_logits: Option<(Vec<f32>, u32, usize)>,
    /// Set to `Some(prompt.len())` for decode-end captures (`prompt + output`) so Host-RAM spill
    /// can safely replace only its own superseded `prompt` entry without touching shared system prompts.
    parent_prompt_len: Option<usize>,
    last_used: u64,
}

/// Host-RAM spilled exact-prefix entry (raw page bytes across all slots, lossless for fp16/kv8/kv4).
struct HostPrefixEntry {
    tokens: Vec<u32>,
    full_pages: Vec<Vec<u8>>,
    swa_pages: Vec<(usize, Vec<u8>)>,
    cs_seam: Vec<u8>,
    first_logits: Option<(Vec<f32>, u32, usize)>,
    parent_prompt_len: Option<usize>,
    bytes: usize,
    last_used: u64,
}

/// Position-independent NoPE chunk entry: pins ONLY the 8 full-attention pages (zero SWA pages).
struct NopeChunkEntry {
    tokens: Vec<u32>,
    full_pids: Vec<u32>,
    last_used: u64,
}

/// Host-RAM NoPE chunk or mounted `.ikv` cartridge (zero GPU VRAM until hit!).
struct HostNopeChunkEntry {
    tokens: Vec<u32>,
    full_pages: Vec<Vec<u8>>,
    bytes: usize,
    last_used: u64,
    pinned: bool,
    #[allow(dead_code)]
    label: String,
}

struct NopeChunkMatch {
    chunk_indices: Vec<usize>,
    replay_start: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NopeSourceRef {
    GpuChunk(usize),
    HostChunk(usize),
    GpuPrefix(usize),
    HostPrefix(usize),
}

impl NopeSourceRef {
    fn is_gpu(self) -> bool {
        matches!(self, NopeSourceRef::GpuChunk(_) | NopeSourceRef::GpuPrefix(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StitchedSpan {
    src: NopeSourceRef,
    src_off: usize,
    dst_off: usize,
    len: usize,
}

fn rolling_hash_init(toks: &[u32]) -> u64 {
    let mut h = 0u64;
    for &t in toks {
        h = h.wrapping_mul(1_000_003).wrapping_add(t as u64 + 1);
    }
    h
}

struct ChunkCache {
    prefixes: Vec<PrefixEntry>,
    chunks: Vec<NopeChunkEntry>,
    host_prefixes: Vec<HostPrefixEntry>,
    host_chunks: Vec<HostNopeChunkEntry>,
    host_budget_bytes: usize,
    host_used_bytes: usize,
    host_spills: usize,
    host_promotions: usize,
    mounted_ikv: usize,
    clock: u64,
    evictions: usize,
}

impl ChunkCache {
    fn new() -> ChunkCache {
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

    fn set_host_budget_bytes(&mut self, budget: usize) {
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
    fn host_evict_to(&mut self, target_bytes: usize, allow_pinned: bool) -> bool {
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

    fn host_make_room(&mut self, need: usize, allow_pinned: bool) -> bool {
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
    fn insert_host_chunk(&mut self, tokens: Vec<u32>, full_pages: Vec<Vec<u8>>, label: String, pinned: bool) -> bool {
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
    fn find_prefix(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize) -> Option<(usize, bool)> {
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
    fn find_prefix_any_tier(&self, prompt: &[u32], cd_bits: u32, cd_pass: usize) -> Option<(bool, usize, bool)> {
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
    fn promote_host_prefix(&mut self, eng: &Engine, host_idx: usize) -> usize {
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
    fn match_nope_chunks(&self, prompt: &[u32]) -> Option<NopeChunkMatch> {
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
    fn match_nope_spans(&self, prompt: &[u32], start_pos: usize, swa_replay: usize) -> Vec<StitchedSpan> {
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

    fn touch_prefix(&mut self, idx: usize) {
        self.clock += 1;
        self.prefixes[idx].last_used = self.clock;
    }

    fn touch_chunk(&mut self, idx: usize) {
        self.clock += 1;
        self.chunks[idx].last_used = self.clock;
    }

    fn touch_host_chunk(&mut self, idx: usize) {
        self.clock += 1;
        self.host_chunks[idx].last_used = self.clock;
    }

    fn touch_host_prefix(&mut self, idx: usize) {
        self.clock += 1;
        self.host_prefixes[idx].last_used = self.clock;
    }

    fn contains_exact_prefix(&self, tokens: &[u32]) -> bool {
        self.prefixes.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    fn contains_exact_chunk(&self, tokens: &[u32]) -> bool {
        self.chunks.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    /// Lowest-index tie-breaking argmax matching GPU `k_argmax_b1`/`k_argmax_b2`.
    fn argmax_low_tie(lg: &[f32]) -> u32 {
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
    fn pick_lru_evict<F>(&self, skip_prefixes: &[usize], skip_chunks: &[usize], mut pid_refs: F) -> Option<(bool, usize)>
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
    fn evict_one_lru(&mut self, eng: &Engine, skip_prefixes: &[usize], skip_chunks: &[usize]) -> bool {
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

    fn clear(&mut self, eng: &Engine) {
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

// ============================================================================
// PagedBatchEngine (Phases 3c + 3d)
// ============================================================================

/// Optional hard thinking-token budget enforced inside `PagedBatchEngine`:
/// once a sequence emits `max_tokens` inside `<|content_thinking|>`, the engine injects
/// `force_close_toks` (e.g. `<|end_message|><|message_model|><|content_text|>`) so the model
/// transitions cleanly into its final answer / tool call instead of looping.
#[derive(Clone, Debug)]
pub struct ThinkingBudget {
    pub max_tokens: usize,
    pub think_start_tok: u32,
    pub end_msg_tok: u32,
    pub force_close_toks: Vec<u32>,
}

struct ThinkingBudgetState {
    cfg: ThinkingBudget,
    in_thinking: bool,
    used: usize,
}

impl ThinkingBudgetState {
    fn from_opt(cfg: Option<ThinkingBudget>) -> Option<Self> {
        cfg.map(|c| Self { cfg: c, in_thinking: false, used: 0 })
    }

    /// Observe one emitted token; returns `true` when the hard thinking budget is reached while
    /// still inside `<|content_thinking|>` and needs forced close injection.
    fn observe(&mut self, tok: u32) -> bool {
        if tok == self.cfg.think_start_tok {
            self.in_thinking = true;
            false
        } else if tok == self.cfg.end_msg_tok {
            self.in_thinking = false;
            false
        } else if self.in_thinking {
            self.used += 1;
            self.used >= self.cfg.max_tokens
        } else {
            false
        }
    }

    fn near_limit(&self) -> bool {
        self.in_thinking && self.used + 1 >= self.cfg.max_tokens
    }
}

struct QueuedReq {
    id: u64,
    req: ServeReq,
    skips: usize,
    thinking_budget: Option<ThinkingBudget>,
    embd_overrides: Vec<(usize, Vec<f32>)>,
    /// Content-addressed cache-key tokens (present when `embd_overrides` is non-empty; bit 31 = 1 on vision positions).
    cache_keys: Option<Vec<u32>>,
}

impl QueuedReq {
    fn cache_keys(&self) -> &[u32] {
        self.cache_keys.as_deref().unwrap_or(&self.req.prompt)
    }
}

struct ActiveSeq {
    id: u64,
    slot: usize,
    state: SeqState,
    prompt: Vec<u32>,
    max_new: usize,
    sample: BatchSample,
    seed: u64,
    eos: Option<u32>,
    /// Tokens already committed in KV/CS for this sequence.
    n_past: usize,
    /// Tokens reused from PrefixCache (never recomputed).
    cached_prefix_tokens: usize,
    /// True if `n_past` sits mid-page on a shared page (will COW on next write).
    needs_cow_tail: bool,
    /// Generated tokens so far.
    output: Vec<u32>,
    /// Optional explicit prefix split point `P` (multiple of 32) to cache once reached.
    cache_split_at: Option<usize>,
    /// Lower SWA key position bound when prefilling after NoPE full-slot chunk assembly (0 = disabled).
    swa_min_kpos: usize,
    /// Optional hard thinking-token budget tracker.
    thinking_budget: Option<ThinkingBudgetState>,
    /// Content-addressed cache-key tokens for multimodal prompts (`None` for text-only prompts).
    cache_keys: Option<Vec<u32>>,
}

impl ActiveSeq {
    fn cache_keys(&self) -> &[u32] {
        self.cache_keys.as_deref().unwrap_or(&self.prompt)
    }
}

/// Background CPU decode worker spawned when a GPU decode stream is demoted during a long prefill.
/// Signals `stop` to finish its current token cleanly and hand back its updated `CpuStreamState`
/// so the scheduler can immediately promote it back to the GPU!
struct CpuOffloadWorker {
    id: u64,
    prompt: Vec<u32>,
    max_new: usize,
    sample: BatchSample,
    seed: u64,
    eos: Option<u32>,
    cached_prefix_tokens: usize,
    prev_output: Vec<u32>,
    thinking_budget: Option<ThinkingBudgetState>,
    cache_keys: Option<Vec<u32>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<(CpuStreamState, Vec<u32>, bool)>>,
}

/// CPU-decoded stream whose worker has finished/stopped cleanly and is waiting for GPU KV pages
/// or a free stream slot before calling `promote_stream_to_gpu` (prevents page-pool OOM panics
/// when concurrent swarm streams temporarily occupy the pages freed during demotion).
struct ParkedCpuStream {
    id: u64,
    prompt: Vec<u32>,
    max_new: usize,
    sample: BatchSample,
    seed: u64,
    eos: Option<u32>,
    cached_prefix_tokens: usize,
    output: Vec<u32>,
    thinking_budget: Option<ThinkingBudgetState>,
    cache_keys: Option<Vec<u32>>,
    state: CpuStreamState,
}

/// In-flight pipelined `B == 1` GPU decode step (matches `Session::generate`'s 2-step pipeline so
/// the GPU stays 100% busy while the host streams tokens, parses SSE, and checks the request queue).
struct InflightB1 {
    req_id: u64,
    slot: usize,
    pos: usize,
    cb: CmdBuf,
}

/// Multi-stream paged serving engine with FCFS no-overcommit scheduler, packed prefill,
/// GPU sampling, Phase 3d `ChunkCache` (exact-prefix sharing + COW + NoPE full-slot chunks),
/// and optional dynamic CPU↔GPU decode demotion/promotion for prefill/decode asymmetry.
pub struct PagedBatchEngine<'a> {
    pub eng: &'a Engine,
    tracker: AdmissionTracker,
    prefix_sharing: bool,
    chunk_reuse: bool,
    chunk_swa_replay: usize,
    cpu_offload: bool,
    prefill_demote_thresh: usize,
    cpu_model: Option<Arc<CpuModel>>,
    cpu_worker: Option<CpuOffloadWorker>,
    pending_promote: Option<ParkedCpuStream>,
    inflight_b1: Option<InflightB1>,
    spec: SpecCfg,
    chunk_cache: ChunkCache,
    next_id: u64,
    free_slots: VecDeque<usize>,
    queue: VecDeque<QueuedReq>,
    active: Vec<ActiveSeq>,
    done: BTreeMap<u64, SeqOutcome>,
    stats: ServeStats,
}

impl<'a> Drop for PagedBatchEngine<'a> {
    fn drop(&mut self) {
        if let Some(inf) = self.inflight_b1.take() {
            inf.cb.waitUntilCompleted();
        }
        if let Some(mut cw) = self.cpu_worker.take() {
            cw.stop.store(true, Ordering::Release);
            if let Some(h) = cw.handle.take() {
                let _ = h.join();
            }
        }
        self.eng.gpu.sync();
        for a in self.active.drain(..) {
            self.eng.reset_stream(a.slot);
        }
        self.chunk_cache.clear(self.eng);
    }
}

impl<'a> PagedBatchEngine<'a> {
    /// Create a new multi-stream scheduler on a paged `Engine`.
    /// `max_batch` is clamped to `1..=eng.streams.min(MVB_NT)`.
    pub fn new(eng: &'a Engine, max_batch: usize) -> PagedBatchEngine<'a> {
        assert!(eng.paged_decode(), "PagedBatchEngine requires a paged Engine (LoadOpts.page_budget or INK_PAGED_KV=1)");
        assert!(!eng.tier_on(), "PagedBatchEngine cannot combine with the single-stream disk tier");
        eng.assert_nope("PagedBatchEngine");
        let mb = max_batch.clamp(1, eng.streams.min(MVB_NT));
        let (swa_cap, full_cap) = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (p.swa.n_pages, p.full.n_pages)
        };
        let free_slots: VecDeque<usize> = (0..mb).collect();
        PagedBatchEngine {
            eng,
            tracker: AdmissionTracker::new(mb, eng.max_ctx, eng.chunk, swa_cap, full_cap),
            prefix_sharing: true,
            chunk_reuse: false,
            chunk_swa_replay: EXT,
            cpu_offload: false,
            prefill_demote_thresh: 256,
            cpu_model: None,
            cpu_worker: None,
            pending_promote: None,
            inflight_b1: None,
            spec: SpecCfg::default(),
            chunk_cache: ChunkCache::new(),
            next_id: 1,
            free_slots,
            queue: VecDeque::new(),
            active: Vec::new(),
            done: BTreeMap::new(),
            stats: ServeStats::default(),
        }
    }

    /// Enable dynamic CPU↔GPU decode demotion during long prefills (`>= prefill_demote_thresh` tokens)
    /// with automatic promotion back to the GPU as soon as the GPU finishes prefilling (or has a free slot).
    pub fn with_cpu_offload(mut self, enabled: bool, prefill_demote_thresh: usize) -> Self {
        self.set_cpu_offload(enabled, prefill_demote_thresh);
        self
    }

    pub fn set_cpu_offload(&mut self, enabled: bool, prefill_demote_thresh: usize) {
        self.prefill_demote_thresh = prefill_demote_thresh.max(1);
        if enabled {
            if self.cpu_model.is_none() {
                self.cpu_model = CpuModel::from_engine(self.eng).map(Arc::new);
            }
            self.cpu_offload = self.cpu_model.is_some();
        } else {
            self.cpu_offload = false;
        }
    }

    /// Enable lossless n-gram lookup speculative decoding (`--spec-lookup`) when a single sequence
    /// is actively decoding (`B == 1`); seamlessly switches to batched decode when `B >= 2`.
    pub fn with_spec(mut self, cfg: SpecCfg) -> Self {
        self.spec = cfg;
        self
    }

    pub fn set_spec(&mut self, cfg: SpecCfg) {
        self.spec = cfg;
    }

    /// Enable or disable automatic Phase 3d exact-prefix sharing & caching (default: enabled).
    pub fn with_prefix_sharing(mut self, enabled: bool) -> Self {
        self.prefix_sharing = enabled;
        self
    }

    pub fn set_prefix_sharing(&mut self, enabled: bool) {
        self.prefix_sharing = enabled;
    }

    /// Enable or disable opt-in NoPE full-slot chunk reuse + bounded 1024-token SWA replay
    /// (default: false; exact-prefix reuse stays bit-exact, while NoPE chunk reuse assembles
    /// position-free full-attention pages for chunks > 1024 tokens behind the frontier).
    pub fn with_chunk_reuse(mut self, enabled: bool) -> Self {
        self.chunk_reuse = enabled;
        self
    }

    pub fn set_chunk_reuse(&mut self, enabled: bool) {
        self.chunk_reuse = enabled;
    }

    /// Configure the trailing SWA replay window (tokens) preserved after stitched NoPE chunks / `.ikv`
    /// cartridges (default: `EXT = 1024` for strict SWA window parity; smaller values e.g. `128..256`
    /// allow stitching even on shorter prompts at slight SWA approximation).
    pub fn with_chunk_swa_replay(mut self, replay_tokens: usize) -> Self {
        self.set_chunk_swa_replay(replay_tokens);
        self
    }

    pub fn set_chunk_swa_replay(&mut self, replay_tokens: usize) {
        self.chunk_swa_replay = replay_tokens.clamp(KV_BLK, EXT);
    }

    /// Configure the Host-RAM spill cache budget in MiB (default: `4096` MiB or `INK_HOST_CACHE_MIB`;
    /// `0` disables Host-RAM spilling of evicted GPU cache entries).
    pub fn with_host_cache_mib(mut self, mib: usize) -> Self {
        self.set_host_cache_mib(mib);
        self
    }

    pub fn set_host_cache_mib(&mut self, mib: usize) {
        self.chunk_cache.set_host_budget_bytes(mib.saturating_mul(1 << 20));
    }

    /// Mount an `.ikv` cartridge from disk into the Host-RAM NoPE chunk cache (0 GPU VRAM until hit!).
    /// Automatically enables `chunk_reuse` so prompts referencing this file reuse its full-attention pages.
    pub fn mount_ikv(&mut self, path: &Path) -> Result<IkvHeader, String> {
        self.eng.assert_nope("mount_ikv");
        let cart = crate::ikv::load_ikv(path).map_err(|e| format!("load {}: {e}", path.display()))?;
        let hdr = cart.header.clone();
        self.mount_ikv_cartridge(cart)?;
        Ok(hdr)
    }

    /// Mount an already-loaded `IkvCartridge` into the Host-RAM NoPE chunk cache (0 GPU VRAM until hit!).
    pub fn mount_ikv_cartridge(&mut self, cart: IkvCartridge) -> Result<(), String> {
        self.eng.assert_nope("mount_ikv_cartridge");
        cart.validate_for_engine(self.eng)?;
        if !self.chunk_cache.insert_host_chunk(cart.tokens, cart.pages, cart.header.label, true) {
            return Err("invalid or unaligned .ikv cartridge".into());
        }
        self.chunk_reuse = true;
        Ok(())
    }

    /// Mount a token-range slice `[start_tok .. end_tok)` (snapped inward to 32-token pages) of an
    /// `.ikv` cartridge from disk for ranged file reads (`sed`/line-range) with zero recomputation!
    pub fn mount_ikv_slice(&mut self, path: &Path, start_tok: usize, end_tok: usize) -> Result<usize, String> {
        self.eng.assert_nope("mount_ikv_slice");
        let cart = crate::ikv::load_ikv(path).map_err(|e| format!("load {}: {e}", path.display()))?;
        cart.validate_for_engine(self.eng)?;
        let (toks, pages) = cart.slice_tokens_aligned(start_tok, end_tok)
            .ok_or_else(|| format!("empty aligned slice [{start_tok}..{end_tok}) in {}", path.display()))?;
        let n = toks.len();
        let label = format!("{}[{start_tok}..{end_tok}]", cart.header.label);
        if !self.chunk_cache.insert_host_chunk(toks, pages, label, true) {
            return Err(format!("failed to insert .ikv slice [{start_tok}..{end_tok})"));
        }
        self.chunk_reuse = true;
        Ok(n)
    }

    /// Enqueue a new generation request (FCFS). Rejects immediately with `Err` if the request's
    /// total demand (`prompt + max_new`) exceeds `max_ctx` or the pool capacity (no overcommit).
    pub fn admit(&mut self, req: ServeReq) -> Result<u64, String> {
        self.admit_with_thinking_budget(req, None)
    }

    /// Like `admit`, with an optional hard thinking-token budget (`ThinkingBudget`).
    pub fn admit_with_thinking_budget(&mut self, req: ServeReq, thinking_budget: Option<ThinkingBudget>) -> Result<u64, String> {
        self.admit_multimodal(req, thinking_budget, Vec::new())
    }

    /// Like `admit_with_thinking_budget`, with optional per-position vision embedding overrides.
    pub fn admit_multimodal(
        &mut self,
        req: ServeReq,
        thinking_budget: Option<ThinkingBudget>,
        embd_overrides: Vec<(usize, Vec<f32>)>,
    ) -> Result<u64, String> {
        if let Err(e) = self.tracker.validate_request(req.prompt.len(), req.max_new) {
            self.stats.rejected += 1;
            return Err(e);
        }
        let id = self.next_id;
        self.next_id += 1;
        let cache_keys = if embd_overrides.is_empty() {
            None
        } else {
            Some(crate::vision::build_vision_cache_keys(&req.prompt, &embd_overrides))
        };
        self.queue.push_back(QueuedReq { id, req, skips: 0, thinking_budget, embd_overrides, cache_keys });
        self.stats.admitted += 1;
        Ok(id)
    }

    /// Cancel a queued or active request and immediately release its pages and stream slot.
    pub fn cancel(&mut self, id: u64) -> bool {
        if let Some(pos) = self.queue.iter().position(|q| q.id == id) {
            let q = self.queue.remove(pos).unwrap();
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens: Vec::new(),
                prompt_tokens: q.req.prompt.len(), cached_prefix_tokens: 0,
            });
            self.stats.cancelled += 1;
            return true;
        }
        if let Some(pos) = self.active.iter().position(|a| a.id == id) {
            if self.inflight_b1.as_ref().is_some_and(|inf| inf.req_id == id) {
                if let Some(inf) = self.inflight_b1.take() {
                    inf.cb.waitUntilCompleted();
                }
            }
            let a = self.active.remove(pos);
            self.eng.gpu.sync();
            self.eng.reset_stream(a.slot);
            self.free_slots.push_back(a.slot);
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens: a.output,
                prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
            });
            self.stats.cancelled += 1;
            return true;
        }
        if self.cpu_worker.as_ref().is_some_and(|cw| cw.id == id) {
            let mut cw = self.cpu_worker.take().unwrap();
            cw.stop.store(true, Ordering::Release);
            let mut tokens = cw.prev_output;
            if let Some(h) = cw.handle.take() {
                if let Ok((_, extra, _)) = h.join() {
                    tokens.extend_from_slice(&extra);
                }
            }
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens,
                prompt_tokens: cw.prompt.len(), cached_prefix_tokens: cw.cached_prefix_tokens,
            });
            self.stats.cancelled += 1;
            return true;
        }
        if self.pending_promote.as_ref().is_some_and(|p| p.id == id) {
            let p = self.pending_promote.take().unwrap();
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens: p.output,
                prompt_tokens: p.prompt.len(), cached_prefix_tokens: p.cached_prefix_tokens,
            });
            self.stats.cancelled += 1;
            return true;
        }
        false
    }

    /// Explicitly prefill and pin an exact prefix into the `ChunkCache` (asserts `rope_dim == 0`).
    /// Requires at least one free stream slot.
    pub fn pin_prefix(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.eng.assert_nope("pin_prefix");
        if tokens.is_empty() { return Err("empty prefix".into()); }
        if tokens.len() >= self.eng.max_ctx {
            return Err(format!("prefix length {} >= max_ctx {}", tokens.len(), self.eng.max_ctx));
        }
        if self.chunk_cache.contains_exact_prefix(tokens) { return Ok(()); }
        let slot = self.free_slots.pop_front().ok_or_else(|| "no free stream slot for pin_prefix".to_string())?;
        self.eng.gpu.sync();
        self.eng.reset_stream(slot);
        self.eng.set_tokens_on(slot, 0, tokens);
        self.eng.ensure_batch(tokens.len().min(self.eng.chunk));
        let mut p0 = 0usize;
        while p0 < tokens.len() {
            let t = (tokens.len() - p0).min(self.eng.chunk);
            let last = p0 + t == tokens.len();
            let seg = PackedSeg { seq: slot, p0, len: t, want_logits: last, sample: BatchSample::greedy(), swa_min_kpos: 0 };
            self.eng.prefill_packed(&[seg]).waitUntilCompleted();
            p0 += t;
        }
        self.eng.paged_finish_prefill_on(slot);
        let first_logits = Some((
            self.eng.logits().to_vec(),
            self.eng.loop_cd.get().to_bits(),
            self.eng.loop_cd_pass.get(),
        ));
        self.capture_prefix_from_slot(slot, tokens, first_logits, None);
        self.eng.reset_stream(slot);
        self.free_slots.push_back(slot);
        Ok(())
    }

    /// Prefill a standalone page-aligned chunk (`tokens.len() % KV_BLK == 0`) and pin ONLY its
    /// 8 NoPE full-attention pages into `ChunkCache` (zero SWA pages pinned; asserts `rope_dim == 0`).
    /// The chunk can then be assembled at arbitrary page-aligned positions via page-table edits
    /// when `with_chunk_reuse(true)` is enabled.
    pub fn pin_chunk(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.eng.assert_nope("pin_chunk");
        if tokens.is_empty() || tokens.len() % KV_BLK != 0 {
            return Err(format!("NoPE chunk length {} must be a positive multiple of {KV_BLK}", tokens.len()));
        }
        if tokens.len() >= self.eng.max_ctx {
            return Err(format!("chunk length {} >= max_ctx {}", tokens.len(), self.eng.max_ctx));
        }
        if self.chunk_cache.contains_exact_chunk(tokens) { return Ok(()); }
        let slot = self.free_slots.pop_front().ok_or_else(|| "no free stream slot for pin_chunk".to_string())?;
        self.eng.gpu.sync();
        self.eng.reset_stream(slot);
        self.eng.set_tokens_on(slot, 0, tokens);
        self.eng.ensure_batch(tokens.len().min(self.eng.chunk));
        let mut p0 = 0usize;
        while p0 < tokens.len() {
            let t = (tokens.len() - p0).min(self.eng.chunk);
            let seg = PackedSeg { seq: slot, p0, len: t, want_logits: false, sample: BatchSample::greedy(), swa_min_kpos: 0 };
            self.eng.prefill_packed(&[seg]).waitUntilCompleted();
            p0 += t;
        }
        self.eng.paged_finish_prefill_on(slot);
        let n_full = tokens.len() / KV_BLK;
        let full_pids = {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let mut fp = Vec::with_capacity(n_full);
            for logical in 0..n_full {
                let idx = p.seqs[slot].full.index_of(logical);
                assert_eq!(p.seqs[slot].full.page_of[idx], logical as i64, "missing full page {logical}");
                let pid = p.seqs[slot].full.entries[idx];
                p.pin_pid(1, pid);
                fp.push(pid);
            }
            fp
        };
        // Immediately release all SWA pages and stream state — only the full-attention pages stay pinned!
        self.eng.reset_stream(slot);
        self.free_slots.push_back(slot);
        self.chunk_cache.clock += 1;
        let clk = self.chunk_cache.clock;
        self.chunk_cache.chunks.push(NopeChunkEntry {
            tokens: tokens.to_vec(),
            full_pids,
            last_used: clk,
        });
        Ok(())
    }

    pub fn has_work(&self) -> bool {
        !self.queue.is_empty() || !self.active.is_empty() || self.cpu_worker.is_some() || self.pending_promote.is_some()
    }

    pub fn take_done(&mut self, id: u64) -> Option<SeqOutcome> {
        self.done.remove(&id)
    }

    /// Pending prefill tokens across active prefilling sequences (capped at one chunk).
    fn pending_prefill_tokens(&self) -> usize {
        self.active.iter()
            .filter(|a| a.state == SeqState::Prefilling)
            .map(|a| a.prompt.len().saturating_sub(a.n_past))
            .sum::<usize>()
            .min(self.eng.chunk)
    }

    /// Demote one active GPU decoding stream to a background `CpuDecoder` thread so it keeps
    /// generating tokens concurrently while the GPU executes a long prefill chunk.
    fn maybe_demote_for_prefill(&mut self, prefill_tokens: usize) {
        if !self.cpu_offload || prefill_tokens < self.prefill_demote_thresh
            || self.cpu_worker.is_some() || self.pending_promote.is_some()
        {
            return;
        }
        let Some(model) = self.cpu_model.as_ref().cloned() else { return };
        // Pick an active decoding stream with remaining tokens to generate.
        let Some(idx) = self.active.iter().position(|a| {
            a.state == SeqState::Decoding && !a.output.is_empty() && a.output.len() < a.max_new
        }) else { return };

        let a = self.active.remove(idx);
        let next_tok = *a.output.last().unwrap();
        let cpu_state = self.eng.demote_stream_to_cpu(a.slot, next_tok);
        self.free_slots.push_back(a.slot);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let loop_cd = self.eng.loop_cd.get();
        let loop_cd_pass = self.eng.loop_cd_pass.get();
        let max_ctx = self.eng.max_ctx;
        let max_new = a.max_new;
        let already = a.output.len();
        let eos = a.eos;
        let sample = a.sample;
        let seed = a.seed.wrapping_add(already as u64 * 0x9E37_79B9_7F4A_7C15);
        let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(6).min(6);

        let handle = std::thread::spawn(move || {
            let mut dec = CpuDecoder::new(Arc::clone(&model), nthreads);
            let mut st = cpu_state;
            let mut smp = if sample.is_greedy() {
                None
            } else {
                Some(Sampler::new(sample.temp, sample.top_k, sample.top_p, model.softcap, seed))
            };
            let mut emitted = Vec::new();
            let mut finished = false;
            while !stop_bg.load(Ordering::Acquire) {
                if already + emitted.len() >= max_new || st.n_pos + 1 >= max_ctx {
                    finished = true;
                    break;
                }
                let in_tok = st.next_tok;
                let (am, lg) = dec.step(&mut st, in_tok, loop_cd, loop_cd_pass);
                let out_tok = match smp.as_mut() {
                    Some(s) => s.sample(lg),
                    None => am,
                };
                st.next_tok = out_tok;
                emitted.push(out_tok);
                if eos == Some(out_tok) || already + emitted.len() >= max_new || st.n_pos + 1 >= max_ctx {
                    finished = true;
                    break;
                }
            }
            (st, emitted, finished)
        });

        self.cpu_worker = Some(CpuOffloadWorker {
            id: a.id,
            prompt: a.prompt,
            max_new: a.max_new,
            sample: a.sample,
            seed: a.seed,
            eos: a.eos,
            cached_prefix_tokens: a.cached_prefix_tokens,
            prev_output: a.output,
            thinking_budget: a.thinking_budget,
            cache_keys: a.cache_keys,
            stop,
            handle: Some(handle),
        });
        self.stats.cpu_demotions += 1;
    }

    /// Ensure GPU paged pool has at least `(need_swa, need_full)` free pages (evicting LRU cache
    /// entries if needed). Returns `true` iff promotion can proceed without exhausting the pool.
    fn reserve_gpu_pages_for_promote(&mut self, need_swa: usize, need_full: usize) -> bool {
        loop {
            let (fs, ff) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                (p.free_pages(0), p.free_pages(1))
            };
            if fs >= need_swa && ff >= need_full {
                return true;
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &[], &[]) {
                return false;
            }
            self.stats.prefix_evictions += 1;
        }
    }

    fn finish_promote_parked(&mut self, p: ParkedCpuStream, ev: &mut StepEvent) {
        let slot = self.free_slots.pop_front().expect("promote requires free GPU slot");
        self.eng.promote_stream_to_gpu(slot, &p.state);
        self.eng.set_tokens_on(slot, p.state.n_pos, &[p.state.next_tok]);
        self.eng.set_stream_rng(slot, p.seed.wrapping_add(p.output.len() as u64 * 0x9E37_79B9_7F4A_7C15));
        self.active.push(ActiveSeq {
            id: p.id,
            slot,
            state: SeqState::Decoding,
            prompt: p.prompt,
            max_new: p.max_new,
            sample: p.sample,
            seed: p.seed,
            eos: p.eos,
            n_past: p.state.n_pos,
            cached_prefix_tokens: p.cached_prefix_tokens,
            needs_cow_tail: false,
            output: p.output,
            cache_split_at: None,
            swa_min_kpos: p.state.swa_min_kpos,
            thinking_budget: p.thinking_budget,
            cache_keys: p.cache_keys,
        });
        let promote_idx = self.active.len() - 1;
        if self.maybe_force_close_thinking(promote_idx, ev) {
            let a = self.active.remove(promote_idx);
            self.eng.reset_stream(a.slot);
            self.free_slots.push_back(a.slot);
            ev.finished.push(a.id);
            self.done.insert(a.id, SeqOutcome {
                id: a.id, state: SeqState::Done, tokens: a.output,
                prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
            });
            self.stats.completed += 1;
        }
        self.stats.cpu_promotions += 1;
    }

    /// Promote any parked or background CPU-decoding stream right back onto the GPU whenever no
    /// long prefill is pending, a GPU stream slot is free, and enough GPU KV pages are available.
    fn try_promote_from_cpu(&mut self, ev: &mut StepEvent) {
        if let Some(parked) = self.pending_promote.take() {
            let need_swa = parked.state.swa_pages.len();
            let need_full = parked.state.full_pages.len();
            if !self.free_slots.is_empty() && self.reserve_gpu_pages_for_promote(need_swa, need_full) {
                self.finish_promote_parked(parked, ev);
            } else {
                self.pending_promote = Some(parked);
                return;
            }
        }
        if self.cpu_worker.is_none() {
            return;
        }
        // Keep decoding on CPU while another long GPU prefill chunk is immediately queued.
        let long_pf_pending = self.pending_prefill_tokens() >= self.prefill_demote_thresh;
        let finished_bg = self.cpu_worker.as_ref().and_then(|w| w.handle.as_ref()).is_some_and(|h| h.is_finished());
        if long_pf_pending && !finished_bg {
            return;
        }
        if !finished_bg && self.free_slots.is_empty() {
            return;
        }
        // Before interrupting an active CPU worker, check if the GPU pool even has a reasonable
        // chance of fitting its pages so it keeps making forward progress on CPU if active swarm
        // streams currently hold the pool.
        if !finished_bg {
            let est_pos = self.cpu_worker.as_ref().map_or(0, |w| w.prompt.len() + w.prev_output.len() + 1);
            let est_full = est_pos.div_ceil(crate::paged::KV_BLK);
            let est_swa = est_full.min(crate::paged::SWA_PAGES);
            if !self.reserve_gpu_pages_for_promote(est_swa, est_full) {
                return;
            }
        }

        let mut cw = self.cpu_worker.take().unwrap();
        cw.stop.store(true, Ordering::Release);
        let (st, extra, finished) = cw.handle.take().unwrap().join().expect("cpu decode worker panicked");

        let mut output = cw.prev_output;
        let mut tb = cw.thinking_budget;
        for &tok in &extra {
            output.push(tok);
            if let Some(t) = tb.as_mut() {
                let _ = t.observe(tok);
            }
            ev.emitted.push((cw.id, tok));
        }
        self.stats.cpu_decode_tokens += extra.len();
        self.stats.gen_tokens += extra.len();

        if finished || output.len() >= cw.max_new || st.n_pos + 1 >= self.eng.max_ctx {
            ev.finished.push(cw.id);
            self.done.insert(cw.id, SeqOutcome {
                id: cw.id,
                state: SeqState::Done,
                tokens: output,
                prompt_tokens: cw.prompt.len(),
                cached_prefix_tokens: cw.cached_prefix_tokens,
            });
            self.stats.completed += 1;
            return;
        }

        let parked = ParkedCpuStream {
            id: cw.id,
            prompt: cw.prompt,
            max_new: cw.max_new,
            sample: cw.sample,
            seed: cw.seed,
            eos: cw.eos,
            cached_prefix_tokens: cw.cached_prefix_tokens,
            output,
            thinking_budget: tb,
            cache_keys: cw.cache_keys,
            state: st,
        };
        let need_swa = parked.state.swa_pages.len();
        let need_full = parked.state.full_pages.len();
        if !self.free_slots.is_empty() && self.reserve_gpu_pages_for_promote(need_swa, need_full) {
            self.finish_promote_parked(parked, ev);
        } else {
            self.pending_promote = Some(parked);
        }
    }

    /// Drain any in-flight pipelined `B == 1` GPU decode step cleanly, emitting its token and
    /// updating `ActiveSeq` (or completing & capturing multi-turn prefix if EOS/max_new hit).
    fn drain_inflight_b1(&mut self, ev: &mut StepEvent) {
        let Some(inf) = self.inflight_b1.take() else { return };
        let t0 = Instant::now();
        inf.cb.waitUntilCompleted();
        let tok = self.eng.read_token_dev_on(inf.slot, inf.pos + 1);
        let Some(ai) = self.active.iter().position(|a| a.id == inf.req_id) else { return };
        let finished = {
            let a = &mut self.active[ai];
            a.n_past = inf.pos + 1;
            a.needs_cow_tail = false;
            a.output.push(tok);
            ev.emitted.push((a.id, tok));
            let hit_eos = a.eos == Some(tok);
            if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
                a.state = SeqState::Done;
                true
            } else {
                false
            }
        };
        if finished {
            let a = self.active.remove(ai);
            if self.prefix_sharing
                && a.swa_min_kpos == 0
                && a.n_past > a.prompt.len()
                && a.n_past >= KV_BLK
                && a.prompt.len() + a.output.len() == a.n_past + 1
            {
                let mut full_toks = Vec::with_capacity(a.n_past);
                full_toks.extend_from_slice(a.cache_keys());
                full_toks.extend_from_slice(&a.output[..a.n_past - a.prompt.len()]);
                self.capture_prefix_from_slot(a.slot, &full_toks, None, Some(a.prompt.len()));
            }
            self.eng.reset_stream(a.slot);
            self.free_slots.push_back(a.slot);
            ev.finished.push(a.id);
            self.done.insert(a.id, SeqOutcome {
                id: a.id, state: SeqState::Done, tokens: a.output,
                prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
            });
            self.stats.completed += 1;
        }
        ev.did_decode = true;
        ev.decode_batch = 1;
        self.stats.gen_tokens += 1;
        self.stats.decode_steps += 1;
        self.stats.peak_batch = self.stats.peak_batch.max(1);
        self.stats.gen_time += t0.elapsed();
    }

    /// Execute one scheduler step:
    /// 1. Admit FCFS requests while slots and page budget allow (evicting LRU cache entries if needed).
    /// 2. Promote any CPU-offloaded decode stream back to the GPU when no long prefill blocks it.
    /// 3. Run either ONE packed/chunked prefill step (demoting a GPU decode stream to CPU concurrently
    ///    if the prefill is long and `--cpu-offload` is enabled) OR ONE decode step (2-step GPU-pipelined
    ///    single-stream fast path at `B == 1`, batched `step_batch_seqs` at `B >= 2`).
    pub fn step(&mut self) -> StepEvent {
        let mut admit_ev = StepEvent::default();
        if self.inflight_b1.is_some()
            && (!self.queue.is_empty() || self.active.len() != 1 || self.cpu_worker.is_some() || self.pending_promote.is_some())
        {
            self.drain_inflight_b1(&mut admit_ev);
        }
        if self.inflight_b1.is_none() {
            self.try_promote_from_cpu(&mut admit_ev);
            self.try_admit_fcfs(&mut admit_ev);
        }

        let has_prefilling = self.active.iter().any(|a| a.state == SeqState::Prefilling);
        let has_decoding = self.active.iter().any(|a| a.state == SeqState::Decoding);
        let Some(do_prefill) = self.tracker.pick_prefill(has_prefilling, has_decoding) else {
            return admit_ev;
        };

        let mut step_ev = if do_prefill {
            self.tracker.last_was_prefill = true;
            let ev = self.step_prefill(&mut admit_ev);
            // Right after a prefill chunk finishes, promote the CPU stream back to GPU if no more long prefill waits!
            self.try_promote_from_cpu(&mut admit_ev);
            ev
        } else {
            self.tracker.last_was_prefill = false;
            self.step_decode()
        };
        if !admit_ev.emitted.is_empty() {
            admit_ev.emitted.append(&mut step_ev.emitted);
            step_ev.emitted = admit_ev.emitted;
        }
        if !admit_ev.finished.is_empty() {
            admit_ev.finished.append(&mut step_ev.finished);
            step_ev.finished = admit_ev.finished;
        }
        step_ev
    }

    /// Drain all queued and active requests to completion and return outcomes sorted by `req_id`.
    pub fn run(&mut self) -> Vec<SeqOutcome> {
        while self.has_work() {
            self.step();
        }
        let ids: Vec<u64> = self.done.keys().copied().collect();
        ids.into_iter().filter_map(|id| self.done.remove(&id)).collect()
    }

    pub fn stats(&self) -> ServeStats {
        let (free_swa, free_full, tot_swa, tot_full) = {
            let pg = self.eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (p.free_pages(0), p.free_pages(1), p.swa.n_pages, p.full.n_pages)
        };
        let demands = self.active_demands();
        let (res_swa, res_full) = self.tracker.reserved_remaining(&demands);
        ServeStats {
            queued: self.queue.len(),
            prefilling: self.active.iter().filter(|a| a.state == SeqState::Prefilling).count(),
            decoding: self.active.iter().filter(|a| a.state == SeqState::Decoding).count(),
            done: self.done.len(),
            prefix_entries: self.chunk_cache.prefixes.len(),
            prefix_evictions: self.chunk_cache.evictions,
            chunk_entries: self.chunk_cache.chunks.len(),
            host_spills: self.chunk_cache.host_spills,
            host_promotions: self.chunk_cache.host_promotions,
            host_prefix_entries: self.chunk_cache.host_prefixes.len(),
            host_chunk_entries: self.chunk_cache.host_chunks.len(),
            host_cache_bytes: self.chunk_cache.host_used_bytes,
            mounted_ikv: self.chunk_cache.mounted_ikv,
            free_swa_pages: free_swa,
            free_full_pages: free_full,
            total_swa_pages: tot_swa,
            total_full_pages: tot_full,
            reserved_swa_pages: res_swa,
            reserved_full_pages: res_full,
            ..self.stats
        }
    }

    // ------------------------------------------------------------------------ internals

    fn active_demands(&self) -> Vec<ActiveDemand> {
        let pg = self.eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        self.active.iter().map(|a| {
            let held_swa = p.seqs[a.slot].swa.entries.iter().filter(|&&x| x != INVALID).count();
            let held_full = p.seqs[a.slot].full.entries.iter().filter(|&&x| x != INVALID).count();
            ActiveDemand {
                prompt_len: a.prompt.len(),
                max_new: a.max_new,
                is_prefilling: a.state == SeqState::Prefilling,
                held_swa,
                held_full,
                needs_cow_tail: a.needs_cow_tail,
            }
        }).collect()
    }

    /// Bounded cache-affinity pick for multi-agent swarms: if the head-of-line request has NO
    /// GPU-hot prefix hit and has been skipped `< 2` times, prefer a queued request (within the first
    /// 8 queued) that ALREADY matches a GPU-resident prefix so we reuse its hot VRAM pages before
    /// eviction spills them. Does NOT mutate `skips` until admission actually succeeds.
    fn pick_next_queue_index(&self, cd_bits: u32, cd_pass: usize) -> usize {
        if !self.prefix_sharing || self.queue.len() <= 1 || self.chunk_cache.prefixes.is_empty() {
            return 0;
        }
        if self.queue[0].skips >= 2 {
            return 0;
        }
        if self.chunk_cache.find_prefix(self.queue[0].cache_keys(), cd_bits, cd_pass).is_some() {
            return 0;
        }
        let scan = self.queue.len().min(8);
        let mut best: Option<(usize, usize)> = None; // (q_idx, match_len)
        for qi in 1..scan {
            if let Some((pidx, _)) = self.chunk_cache.find_prefix(self.queue[qi].cache_keys(), cd_bits, cd_pass) {
                let mlen = self.chunk_cache.prefixes[pidx].tokens.len();
                if best.map_or(true, |(_, bl)| mlen > bl) {
                    best = Some((qi, mlen));
                }
            }
        }
        best.map_or(0, |(qi, _)| qi)
    }

    /// Check if queued request `q_idx` fits in the paged pool (evicting unprotected LRU cache
    /// entries to Host RAM if needed). Accounts accurately for prefix sharing, Host-RAM prefix
    /// promotion, SWA re-allocation after NoPE stitching, and 2-page streaming reloc scratch.
    fn try_fit_queued(&mut self, q_idx: usize, cd_bits: u32, cd_pass: usize) -> bool {
        loop {
            // Recompute cache matches & credits on EVERY iteration so `swap_remove` during eviction
            // never leaves protected indices or shared-page credits stale.
            let head = &self.queue[q_idx];
            let keys = head.cache_keys();
            let pm_any = if self.prefix_sharing && !keys.is_empty() {
                self.chunk_cache.find_prefix_any_tier(keys, cd_bits, cd_pass)
            } else { None };
            let pm_gpu = pm_any.and_then(|(on_host, idx, exact)| if !on_host { Some((idx, exact)) } else { None });
            let cm = if pm_any.is_none() && self.chunk_reuse {
                self.chunk_cache.match_nope_chunks(keys)
            } else { None };
            let is_exact = pm_any.is_some_and(|(_, _, exact)| exact);
            let p0 = match pm_any {
                Some((false, idx, _)) => self.chunk_cache.prefixes[idx].tokens.len(),
                Some((true, idx, _)) => self.chunk_cache.host_prefixes[idx].tokens.len(),
                None => 0,
            };
            let spans = if !is_exact && cm.is_none() && self.chunk_reuse {
                self.chunk_cache.match_nope_spans(keys, p0, self.chunk_swa_replay)
            } else {
                Vec::new()
            };

            let (shared_swa, shared_full, cow_tail) = if let Some((idx, _)) = pm_gpu {
                let e = &self.chunk_cache.prefixes[idx];
                // If stitching runs after a GPU prefix, `attach_stitched_prompt` clears SWA and
                // allocates a fresh SWA window while `prefixes[idx]` still pins the old SWA pages.
                let s_swa = if spans.is_empty() { e.swa_pids.len() } else { 0 };
                (s_swa, e.full_pids.len(), e.tokens.len() % KV_BLK != 0)
            } else if let Some(ref nm) = cm {
                (0, nm.replay_start / KV_BLK, false)
            } else {
                let cow = pm_any.map_or(false, |(on_host, idx, _)| {
                    on_host && self.chunk_cache.host_prefixes[idx].tokens.len() % KV_BLK != 0
                });
                (0, 0, cow)
            };

            // Extra transient headroom:
            // - Host prefix + stitch: `promote_host_prefix` pins `hp.swa_pages.len()` SWA pages in
            //   `ChunkCache` BEFORE `attach_stitched_prompt` allocates a fresh SWA window.
            // - Unaligned Host span: streaming `gpu_reloc_paged_rows` needs 2 temporary full pages.
            let extra_swa = match pm_any {
                Some((true, hidx, _)) if !spans.is_empty() => self.chunk_cache.host_prefixes[hidx].swa_pages.len(),
                _ => 0,
            };
            let need_host_reloc_tmp = spans.iter().any(|sp| {
                !sp.src.is_gpu() && !(sp.dst_off % KV_BLK == 0 && sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0)
            });
            let extra_full = if need_host_reloc_tmp { 2 } else { 0 };

            let demands = self.active_demands();
            let (free_swa, free_full) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                (p.free_pages(0), p.free_pages(1))
            };
            let capture_cow = self.prefix_sharing
                && head.req.prompt.len() >= KV_BLK
                && head.req.prompt.len() % KV_BLK != 0;
            if free_swa >= extra_swa
                && free_full >= extra_full
                && self.tracker.can_admit(
                    &demands,
                    free_swa - extra_swa,
                    free_full - extra_full,
                    head.req.prompt.len(),
                    head.req.max_new,
                    shared_swa,
                    shared_full,
                    cow_tail || capture_cow,
                )
            {
                return true;
            }

            // Protect every GPU cache entry referenced by this candidate before LRU eviction!
            let mut skip_p: Vec<usize> = Vec::new();
            let mut skip_c: Vec<usize> = Vec::new();
            if let Some((idx, _)) = pm_gpu { skip_p.push(idx); }
            if let Some(ref nm) = cm { skip_c.extend_from_slice(&nm.chunk_indices); }
            for sp in &spans {
                match sp.src {
                    NopeSourceRef::GpuPrefix(i) if !skip_p.contains(&i) => skip_p.push(i),
                    NopeSourceRef::GpuChunk(i) if !skip_c.contains(&i) => skip_c.push(i),
                    _ => {}
                }
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &skip_p, &skip_c) {
                // Never deadlock protecting a cache entry whose own GPU pages block admission
                // (spilling it to Host RAM frees its VRAM while keeping its KV reusable!).
                if !self.chunk_cache.evict_one_lru(self.eng, &[], &[]) {
                    return false;
                }
            }
        }
    }

    fn try_admit_fcfs(&mut self, ev: &mut StepEvent) {
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        while !self.queue.is_empty() && !self.free_slots.is_empty() {
            let mut q_idx = self.pick_next_queue_index(cd_bits, cd_pass);
            let mut fits = self.try_fit_queued(q_idx, cd_bits, cd_pass);
            if !fits && q_idx != 0 {
                // Never let an oversized GPU-hot request stall a smaller head-of-line request.
                q_idx = 0;
                fits = self.try_fit_queued(0, cd_bits, cd_pass);
            }
            if !fits { break; }
            for k in 0..q_idx {
                self.queue[k].skips += 1;
            }

            let q = self.queue.remove(q_idx).unwrap();
            let slot = self.free_slots.pop_front().unwrap();
            self.eng.reset_stream(slot);
            self.eng.set_stream_rng(slot, q.req.seed);
            if !q.embd_overrides.is_empty() {
                self.eng.set_embd_overrides(slot, &q.embd_overrides);
            }

            // Re-check cache match across GPU + Host RAM right before attaching (content-addressed for vision!).
            let pm_any = if self.prefix_sharing && !q.cache_keys().is_empty() {
                self.chunk_cache.find_prefix_any_tier(q.cache_keys(), cd_bits, cd_pass)
            } else { None };
            // If the best prefix hit sits in Host RAM, promote it straight back into GPU VRAM!
            // `try_fit_queued` already guaranteed enough free GPU pages for promotion.
            let pm2: Option<(usize, bool)> = match pm_any {
                Some((false, idx, exact)) => Some((idx, exact)),
                Some((true, hidx, exact)) => {
                    let gidx = self.chunk_cache.promote_host_prefix(self.eng, hidx);
                    Some((gidx, exact))
                }
                None => None,
            };

            // Fast path: exact full-prompt hit jumps straight to Decoding!
            if let Some((idx, true)) = pm2 {
                self.attach_cached_prefix(q, slot, idx, true, ev);
                self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
                continue;
            }

            // Fast path: contiguous offset-0 GPU NoPE chunks (zero-copy `assemble_full_pages`).
            let cm2 = if pm2.is_none() && self.chunk_reuse {
                self.chunk_cache.match_nope_chunks(q.cache_keys())
            } else { None };
            if let Some(nm) = cm2 {
                self.attach_nope_chunks(q, slot, nm);
                self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
                continue;
            }

            // General cross-user arbitrary-offset NoPE chunk / `.ikv` cartridge stitching:
            // works with OR without a preceding prefix hit `P0`, across GPU + Host RAM!
            let p0 = pm2.map_or(0, |(idx, _)| self.chunk_cache.prefixes[idx].tokens.len());
            let spans = if self.chunk_reuse {
                self.chunk_cache.match_nope_spans(q.cache_keys(), p0, self.chunk_swa_replay)
            } else {
                Vec::new()
            };
            if !spans.is_empty() {
                self.attach_stitched_prompt(q, slot, pm2.map(|(idx, _)| idx), spans);
                self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
                continue;
            }

            if let Some((idx, false)) = pm2 {
                self.attach_cached_prefix(q, slot, idx, false, ev);
            } else {
                self.eng.set_tokens_on(slot, 0, &q.req.prompt);
                self.active.push(ActiveSeq {
                    id: q.id,
                    slot,
                    state: SeqState::Prefilling,
                    prompt: q.req.prompt,
                    max_new: q.req.max_new,
                    sample: q.req.sample,
                    seed: q.req.seed,
                    eos: q.req.eos,
                    n_past: 0,
                    cached_prefix_tokens: 0,
                    needs_cow_tail: false,
                    output: Vec::new(),
                    cache_split_at: None,
                    swa_min_kpos: 0,
                    thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
                    cache_keys: q.cache_keys,
                });
            }
            self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
        }
    }

    /// Attach a prompt combining an optional cached exact prefix `0..P0` with one or more
    /// cross-user NoPE full-attention spans / `.ikv` cartridges at ARBITRARY offsets (even
    /// non-32-aligned private prefixes!). Pre-resolves all spans up front so no cache index can
    /// ever be invalidated mid-loop; uses zero-copy page sharing when aligned and streaming
    /// `gpu_reloc_paged_rows` (at most 2..5 temporary GPU pages, already budgeted by `try_fit_queued`)
    /// otherwise.
    fn attach_stitched_prompt(
        &mut self,
        q: QueuedReq,
        slot: usize,
        prefix_idx: Option<usize>,
        spans: Vec<StitchedSpan>,
    ) {
        self.eng.assert_nope("cross-user NoPE chunk stitching");
        let t0 = Instant::now();

        // Pre-resolve every span BEFORE mutating any GPU/cache state so indices cannot be invalidated.
        enum ResolvedSrc {
            GpuPids(Vec<u32>),
            HostPages(Vec<Vec<u8>>),
        }
        struct ResolvedSpan {
            src: ResolvedSrc,
            src_off_in_slice: usize,
            dst_off: usize,
            len: usize,
            aligned: bool,
        }
        let mut resolved: Vec<ResolvedSpan> = Vec::with_capacity(spans.len());
        let mut pinned_gpu_pids: Vec<u32> = Vec::new();
        for sp in &spans {
            let src_p0 = sp.src_off / KV_BLK;
            let src_p1 = (sp.src_off + sp.len).div_ceil(KV_BLK);
            let aligned = sp.dst_off % KV_BLK == 0 && sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0;
            let src = match sp.src {
                NopeSourceRef::GpuChunk(i) => {
                    self.chunk_cache.touch_chunk(i);
                    let pids = self.chunk_cache.chunks[i].full_pids[src_p0..src_p1].to_vec();
                    pinned_gpu_pids.extend_from_slice(&pids);
                    ResolvedSrc::GpuPids(pids)
                }
                NopeSourceRef::GpuPrefix(i) => {
                    self.chunk_cache.touch_prefix(i);
                    let pids = self.chunk_cache.prefixes[i].full_pids[src_p0..src_p1].to_vec();
                    pinned_gpu_pids.extend_from_slice(&pids);
                    ResolvedSrc::GpuPids(pids)
                }
                NopeSourceRef::HostChunk(i) => {
                    self.chunk_cache.touch_host_chunk(i);
                    ResolvedSrc::HostPages(self.chunk_cache.host_chunks[i].full_pages[src_p0..src_p1].to_vec())
                }
                NopeSourceRef::HostPrefix(i) => {
                    self.chunk_cache.touch_host_prefix(i);
                    ResolvedSrc::HostPages(self.chunk_cache.host_prefixes[i].full_pages[src_p0..src_p1].to_vec())
                }
            };
            resolved.push(ResolvedSpan {
                src,
                src_off_in_slice: sp.src_off % KV_BLK,
                dst_off: sp.dst_off,
                len: sp.len,
                aligned,
            });
        }
        if !pinned_gpu_pids.is_empty() {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for &pid in &pinned_gpu_pids {
                p.pin_pid(1, pid);
            }
        }

        let mut p0 = 0usize;
        if let Some(pidx) = prefix_idx {
            self.chunk_cache.touch_prefix(pidx);
            let (plen, full_pids, swa_pids, cs_seam) = {
                let e = &self.chunk_cache.prefixes[pidx];
                (e.tokens.len(), e.full_pids.clone(), e.swa_pids.clone(), e.cs_seam.clone())
            };
            {
                let mut pg = self.eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                for (logical, &pid) in full_pids.iter().enumerate() {
                    p.share_page(slot, 1, logical, pid);
                }
                for &(logical, pid) in &swa_pids {
                    p.share_page(slot, 0, logical, pid);
                }
                p.seqs[slot].n_pos = plen;
            }
            self.eng.restore_stream_cs(slot, &cs_seam);
            self.eng.sync_stream_tables(slot);
            self.stats.prefix_hits += 1;
            self.stats.cached_prefix_tokens += plen;
            p0 = plen;
        }

        self.eng.set_tokens_on(slot, p0, &q.req.prompt[p0..]);

        let clear_swa = |eng: &Engine| {
            eng.gpu.sync();
            {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                let pids: Vec<u32> = p.seqs[slot].swa.entries.iter().copied().filter(|&x| x != INVALID).collect();
                for pid in pids {
                    p.swa.release(pid);
                }
                p.seqs[slot].swa.clear();
                p.seqs[slot].last_page[0] = -1;
            }
            eng.zero_cs_stream(slot);
        };

        let mut prefilled_gap_toks = 0usize;
        let run_range = |eng: &Engine, start: usize, end: usize, opts: PrefillOpts, counter: &mut usize| {
            if start >= end {
                return;
            }
            eng.ensure_batch((end - start).min(eng.chunk));
            let mut pos = start;
            while pos < end {
                let t = (end - pos).min(eng.chunk);
                let cb = eng.gpu.cmd();
                eng.encode_prefill_ex(slot, &cb, pos, t, false, false, opts);
                cb.commit();
                cb.waitUntilCompleted();
                pos += t;
                *counter += t;
            }
        };

        let mut cur = p0;
        let mut swa_valid_from: Option<usize> = if p0 > 0 { Some(0) } else { None };
        let mut total_stitched = 0usize;

        for sp in &resolved {
            // 1. Fill any gap [cur .. sp.dst_off)
            if sp.dst_off > cur {
                if swa_valid_from.is_none() {
                    clear_swa(self.eng);
                    let warm0 = cur.saturating_sub(3);
                    if warm0 < cur {
                        run_range(
                            self.eng,
                            warm0,
                            cur,
                            PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: warm0 },
                            &mut prefilled_gap_toks,
                        );
                    }
                    swa_valid_from = Some(warm0);
                }
                run_range(
                    self.eng,
                    cur,
                    sp.dst_off,
                    PrefillOpts {
                        skip_full_kv_write: false,
                        skip_swa_kv_write: false,
                        swa_min_kpos: swa_valid_from.unwrap_or(0),
                    },
                    &mut prefilled_gap_toks,
                );
            }

            // 2. Stitch [sp.dst_off .. sp.dst_off + sp.len) into `slot`'s full-attention pages!
            let dst_p0 = sp.dst_off / KV_BLK;
            let dst_p1 = (sp.dst_off + sp.len).div_ceil(KV_BLK);

            if sp.aligned {
                let n_pg = sp.len / KV_BLK;
                match &sp.src {
                    ResolvedSrc::GpuPids(pids) => {
                        let mut pg = self.eng.paged.borrow_mut();
                        let p = pg.as_mut().unwrap();
                        for (k, &pid) in pids.iter().take(n_pg).enumerate() {
                            p.share_page(slot, 1, dst_p0 + k, pid);
                        }
                    }
                    ResolvedSrc::HostPages(host_pages) => {
                        let new_pids: Vec<u32> = {
                            let mut pg = self.eng.paged.borrow_mut();
                            let p = pg.as_mut().unwrap();
                            let mut v = Vec::with_capacity(n_pg);
                            for k in 0..n_pg {
                                let pid = p.full.alloc();
                                p.seqs[slot].full.set(dst_p0 + k, pid);
                                v.push(pid);
                            }
                            if (dst_p1 as i64 - 1) > p.seqs[slot].last_page[1] {
                                p.seqs[slot].last_page[1] = dst_p1 as i64 - 1;
                            }
                            v
                        };
                        self.eng.gpu.sync();
                        for (k, &pid) in new_pids.iter().enumerate() {
                            self.eng.write_page_all_slots_raw(1, pid, &host_pages[k]);
                        }
                        self.chunk_cache.host_promotions += 1;
                    }
                }
            } else {
                // Arbitrary non-32-aligned offset relocation via `gpu_reloc_paged_rows`!
                // Ensure destination pages [dst_p0 .. dst_p1) are allocated and uniquely owned (COW if shared).
                let mut cows: Vec<(u32, u32)> = Vec::new();
                let dst_pt: Vec<u32> = {
                    let mut pg = self.eng.paged.borrow_mut();
                    let p = pg.as_mut().unwrap();
                    for lp in dst_p0..dst_p1 {
                        let idx = p.seqs[slot].full.index_of(lp);
                        if p.seqs[slot].full.page_of[idx] == lp as i64 {
                            if let Some(pair) = p.cow(slot, 1, lp) {
                                cows.push(pair);
                            }
                        } else {
                            let pid = p.full.alloc();
                            p.seqs[slot].full.set(lp, pid);
                        }
                    }
                    if (dst_p1 as i64 - 1) > p.seqs[slot].last_page[1] {
                        p.seqs[slot].last_page[1] = dst_p1 as i64 - 1;
                    }
                    let mut pt = vec![0u32; dst_p1];
                    for lp in dst_p0..dst_p1 {
                        pt[lp] = p.seqs[slot].full.entry(lp);
                    }
                    pt
                };
                for (src_pid, dst_pid) in cows {
                    self.eng.gpu_page_copy(1, src_pid, dst_pid);
                }

                match &sp.src {
                    ResolvedSrc::GpuPids(src_pt) => {
                        let run = RowReloc { old_pos: sp.src_off_in_slice, new_pos: sp.dst_off, len: sp.len };
                        self.eng.gpu_reloc_paged_rows(1, src_pt, &dst_pt, 0, 0, &[run]);
                    }
                    ResolvedSrc::HostPages(host_slice) => {
                        // Stream-relocate Host pages in strips using at most `2` temporary GPU pages
                        // (guaranteed available by `try_fit_queued`'s `extra_full = 2` headroom!).
                        let mut done = 0usize;
                        let mut promoted = false;
                        while done < sp.len {
                            let s_pos = sp.src_off_in_slice + done;
                            let strip_len = (sp.len - done).min(KV_BLK);
                            let sp0 = s_pos / KV_BLK;
                            let sp1 = (s_pos + strip_len).div_ceil(KV_BLK);
                            let n_tmp = sp1 - sp0; // guaranteed <= 2!
                            let tmp_pids: Vec<u32> = {
                                let mut pg = self.eng.paged.borrow_mut();
                                let p = pg.as_mut().unwrap();
                                (0..n_tmp).map(|_| p.full.alloc()).collect()
                            };
                            self.eng.gpu.sync();
                            for (k, &pid) in tmp_pids.iter().enumerate() {
                                self.eng.write_page_all_slots_raw(1, pid, &host_slice[sp0 + k]);
                            }
                            let run = RowReloc {
                                old_pos: s_pos % KV_BLK,
                                new_pos: sp.dst_off + done,
                                len: strip_len,
                            };
                            self.eng.gpu_reloc_paged_rows(1, &tmp_pids, &dst_pt, 0, 0, &[run]);
                            {
                                let mut pg = self.eng.paged.borrow_mut();
                                let p = pg.as_mut().unwrap();
                                for pid in tmp_pids {
                                    p.unpin_pid(1, pid);
                                }
                            }
                            promoted = true;
                            done += strip_len;
                        }
                        if promoted {
                            self.chunk_cache.host_promotions += 1;
                        }
                    }
                }
            }

            {
                let mut pg = self.eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                p.seqs[slot].n_pos = p.seqs[slot].n_pos.max(sp.dst_off + sp.len);
            }
            self.eng.sync_stream_tables(slot);
            swa_valid_from = None;
            cur = sp.dst_off + sp.len;
            total_stitched += sp.len;
        }

        // Release temporary span source pins.
        if !pinned_gpu_pids.is_empty() {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for pid in pinned_gpu_pids {
                p.unpin_pid(1, pid);
            }
        }

        // 3. Prepare SWA/conv seam right before resuming normal chunked prefill on `[cur .. prompt.len())`.
        clear_swa(self.eng);
        let warm0 = cur.saturating_sub(3);
        if warm0 < cur {
            run_range(
                self.eng,
                warm0,
                cur,
                PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: warm0 },
                &mut prefilled_gap_toks,
            );
        }
        self.eng.set_swa_min_kpos(slot, warm0);

        self.stats.prompt_tokens += prefilled_gap_toks;
        self.stats.prompt_time += t0.elapsed();
        self.stats.chunk_hits += 1;
        self.stats.chunk_reused_tokens += total_stitched;
        self.stats.cached_prefix_tokens += total_stitched;

        self.active.push(ActiveSeq {
            id: q.id,
            slot,
            state: SeqState::Prefilling,
            prompt: q.req.prompt,
            max_new: q.req.max_new,
            sample: q.req.sample,
            seed: q.req.seed,
            eos: q.req.eos,
            n_past: cur,
            cached_prefix_tokens: p0 + total_stitched,
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            swa_min_kpos: warm0,
            thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
            cache_keys: q.cache_keys,
        });
    }

    /// Assemble position-free NoPE full-attention pages for `0..nm.replay_start` (>1024 tokens behind
    /// the frontier, zero SWA pages) and schedule bounded SWA tail replay for `nm.replay_start..prompt.len()`.
    fn attach_nope_chunks(&mut self, q: QueuedReq, slot: usize, nm: NopeChunkMatch) {
        self.eng.assert_nope("NoPE chunk reuse");
        let n_reuse_pages = nm.replay_start / KV_BLK;
        let mut full_pids = Vec::with_capacity(n_reuse_pages);
        for &ci in &nm.chunk_indices {
            self.chunk_cache.touch_chunk(ci);
            for &pid in &self.chunk_cache.chunks[ci].full_pids {
                if full_pids.len() < n_reuse_pages {
                    full_pids.push(pid);
                }
            }
        }
        assert_eq!(full_pids.len(), n_reuse_pages);
        self.eng.assemble_full_pages(slot, &full_pids);
        self.eng.set_tokens_on(slot, nm.replay_start, &q.req.prompt[nm.replay_start..]);
        self.stats.chunk_hits += 1;
        self.stats.chunk_reused_tokens += nm.replay_start;
        self.stats.cached_prefix_tokens += nm.replay_start;
        self.active.push(ActiveSeq {
            id: q.id,
            slot,
            state: SeqState::Prefilling,
            prompt: q.req.prompt,
            max_new: q.req.max_new,
            sample: q.req.sample,
            seed: q.req.seed,
            eos: q.req.eos,
            n_past: nm.replay_start,
            cached_prefix_tokens: nm.replay_start,
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            swa_min_kpos: nm.replay_start,
            thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
            cache_keys: q.cache_keys,
        });
    }

    fn attach_cached_prefix(&mut self, q: QueuedReq, slot: usize, cache_idx: usize, exact: bool, ev: &mut StepEvent) {
        self.eng.assert_nope("prefix cache reuse");
        self.chunk_cache.touch_prefix(cache_idx);
        let (plen, full_pids, swa_pids, cs_seam, first_logits) = {
            let e = &self.chunk_cache.prefixes[cache_idx];
            (
                e.tokens.len(),
                e.full_pids.clone(),
                e.swa_pids.clone(),
                e.cs_seam.clone(),
                if exact { e.first_logits.as_ref().map(|x| x.0.clone()) } else { None },
            )
        };
        {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for (logical, &pid) in full_pids.iter().enumerate() {
                p.share_page(slot, 1, logical, pid);
            }
            for &(logical, pid) in &swa_pids {
                p.share_page(slot, 0, logical, pid);
            }
            p.seqs[slot].n_pos = plen;
        }
        self.eng.restore_stream_cs(slot, &cs_seam);
        self.eng.sync_stream_tables(slot);
        let pkeys = q.cache_keys.as_deref().unwrap_or(&q.req.prompt);
        self.eng.dspark_try_reattach(slot, &pkeys[..plen], exact);
        self.stats.prefix_hits += 1;
        self.stats.cached_prefix_tokens += plen;

        let needs_cow = plen % KV_BLK != 0;
        if exact {
            // Exact full-prompt match: sample first token from cached logits and jump straight to Decoding!
            let lg = first_logits.expect("exact prefix hit requires cached logits");
            let first_tok = if q.req.sample.is_greedy() {
                ChunkCache::argmax_low_tie(&lg)
            } else {
                // Advance CPU sampler identically to GPU SplitMix64, then sync GPU RNG state for step 2+.
                let mut smp = Sampler::new(q.req.sample.temp, q.req.sample.top_k, q.req.sample.top_p, self.eng.softcap, q.req.seed);
                let t = smp.sample(&lg);
                // Advance GPU RNG once to stay in lockstep with CPU sampler's SplitMix64 state.
                let next_st = (q.req.seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add(0x9E37_79B9_7F4A_7C15);
                self.eng.set_stream_rng(slot, next_st ^ 0x9E37_79B9_7F4A_7C15);
                t
            };
            self.eng.set_tokens_on(slot, plen, &[first_tok]);
            let mut seq = ActiveSeq {
                id: q.id,
                slot,
                state: SeqState::Decoding,
                prompt: q.req.prompt,
                max_new: q.req.max_new,
                sample: q.req.sample,
                seed: q.req.seed,
                eos: q.req.eos,
                n_past: plen,
                cached_prefix_tokens: plen,
                needs_cow_tail: needs_cow,
                output: Vec::new(),
                cache_split_at: None,
                swa_min_kpos: 0,
                thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
                cache_keys: q.cache_keys,
            };
            self.stats.gen_tokens += 1;
            let hit_eos = seq.eos == Some(first_tok);
            seq.output.push(first_tok);
            if let Some(tb) = seq.thinking_budget.as_mut() {
                let _ = tb.observe(first_tok);
            }
            ev.emitted.push((seq.id, first_tok));
            if hit_eos || seq.output.len() >= seq.max_new || seq.n_past + 1 >= self.eng.max_ctx {
                self.eng.reset_stream(slot);
                self.free_slots.push_back(slot);
                ev.finished.push(seq.id);
                self.done.insert(seq.id, SeqOutcome {
                    id: seq.id, state: SeqState::Done, tokens: seq.output,
                    prompt_tokens: seq.prompt.len(), cached_prefix_tokens: seq.cached_prefix_tokens,
                });
                self.stats.completed += 1;
            } else {
                self.active.push(seq);
            }
        } else {
            // Strict prefix match: write only the suffix tokens starting at `plen`!
            self.eng.set_tokens_on(slot, plen, &q.req.prompt[plen..]);
            self.active.push(ActiveSeq {
                id: q.id,
                slot,
                state: SeqState::Prefilling,
                prompt: q.req.prompt,
                max_new: q.req.max_new,
                sample: q.req.sample,
                seed: q.req.seed,
                eos: q.req.eos,
                n_past: plen,
                cached_prefix_tokens: plen,
                needs_cow_tail: needs_cow,
                output: Vec::new(),
                cache_split_at: None,
                swa_min_kpos: 0,
                thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
                cache_keys: q.cache_keys,
            });
        }
    }

    /// Snapshot and pin `slot`'s full-attention pages, live SWA window pages, and 48-slot conv seam
    /// at its current `n_pos == tokens.len()` into `ChunkCache` (exact-prefix entry).
    fn capture_prefix_from_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        first_logits: Option<(Vec<f32>, u32, usize)>,
        parent_prompt_len: Option<usize>,
    ) {
        if tokens.is_empty() || self.chunk_cache.contains_exact_prefix(tokens) { return; }
        let plen = tokens.len();
        let (full_pids, swa_pids) = {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let n_full = plen.div_ceil(KV_BLK);
            let mut fp = Vec::with_capacity(n_full);
            for logical in 0..n_full {
                let idx = p.seqs[slot].full.index_of(logical);
                if p.seqs[slot].full.page_of[idx] != logical as i64 { return; }
                fp.push(p.seqs[slot].full.entries[idx]);
            }
            // Match `paged_finish_prefill_on`'s retirement floor `(n_pos + 1).saturating_sub(EXT) / KV_BLK`.
            let swa_lo = (plen + 1).saturating_sub(EXT) / KV_BLK;
            let swa_hi = (plen - 1) / KV_BLK;
            let mut sp = Vec::with_capacity(swa_hi + 1 - swa_lo);
            for logical in swa_lo..=swa_hi {
                let idx = p.seqs[slot].swa.index_of(logical);
                if p.seqs[slot].swa.page_of[idx] != logical as i64 { return; }
                sp.push((logical, p.seqs[slot].swa.entries[idx]));
            }
            for &pid in &fp { p.pin_pid(1, pid); }
            for &(_, pid) in &sp { p.pin_pid(0, pid); }
            (fp, sp)
        };
        let cs_seam = self.eng.snapshot_stream_cs(slot);
        self.chunk_cache.clock += 1;
        let clk = self.chunk_cache.clock;
        self.chunk_cache.prefixes.push(PrefixEntry {
            tokens: tokens.to_vec(),
            full_pids,
            swa_pids,
            cs_seam,
            first_logits,
            parent_prompt_len,
            last_used: clk,
        });
    }

    /// Detect if a prefilling sequence at `n_past == 0` shares an uncached page-aligned prefix
    /// (`>= KV_BLK`) with another active prefilling or queued sequence. If so, returns
    /// `(active_idx, aligned_prefix_len)` so we prefill & cache the shared prefix first!
    fn find_uncached_shared_prefix(&self) -> Option<(usize, usize)> {
        if !self.prefix_sharing { return None; }
        let fresh: Vec<usize> = self.active.iter().enumerate()
            .filter(|(_, a)| a.state == SeqState::Prefilling && a.n_past == 0)
            .map(|(i, _)| i)
            .collect();
        if fresh.is_empty() { return None; }
        let mut best: Option<(usize, usize)> = None;
        for &ai in &fresh {
            let p_a = self.active[ai].cache_keys();
            // Compare against other fresh active sequences and queued requests (content-addressed for vision).
            let others = self.active.iter().enumerate()
                .filter(|&(j, b)| j != ai && b.state == SeqState::Prefilling && b.n_past == 0)
                .map(|(_, b)| b.cache_keys())
                .chain(self.queue.iter().map(|q| q.cache_keys()));
            for p_b in others {
                let lcp = p_a.iter().zip(p_b).take_while(|(x, y)| x == y).count();
                let aligned = (lcp.min(p_a.len().saturating_sub(1)) / KV_BLK) * KV_BLK;
                if aligned >= KV_BLK && !self.chunk_cache.contains_exact_prefix(&p_a[..aligned]) {
                    if best.map_or(true, |(_, bl)| aligned > bl) {
                        best = Some((ai, aligned));
                    }
                }
            }
        }
        best
    }

    /// Before running a prefill chunk, check if any fresh (`n_past == 0`) active sequence can now
    /// attach a newly-cached prefix from `ChunkCache`.
    fn try_attach_fresh_active_prefixes(&mut self, ev: &mut StepEvent) {
        if !self.prefix_sharing { return; }
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].state == SeqState::Prefilling && self.active[i].n_past == 0 {
                if let Some((cidx, exact)) = self.chunk_cache.find_prefix(self.active[i].cache_keys(), cd_bits, cd_pass) {
                    let a = self.active.remove(i);
                    // Invariant: `try_admit_fcfs` already installed `embd_overrides` on `eng.embd_overrides[a.slot]`,
                    // and `attach_cached_prefix` does not reset `a.slot` unless `exact` finishes immediately.
                    let q = QueuedReq {
                        id: a.id,
                        req: ServeReq {
                            prompt: a.prompt, max_new: a.max_new, sample: a.sample, seed: a.seed, eos: a.eos,
                        },
                        skips: 0,
                        thinking_budget: a.thinking_budget.map(|t| t.cfg),
                        embd_overrides: Vec::new(),
                        cache_keys: a.cache_keys,
                    };
                    self.attach_cached_prefix(q, a.slot, cidx, exact, ev);
                    continue;
                }
            }
            i += 1;
        }
    }

    fn step_prefill(&mut self, admit_ev: &mut StepEvent) -> StepEvent {
        let t0 = Instant::now();
        self.try_attach_fresh_active_prefixes(admit_ev);

        // Re-check: attaching prefixes may have promoted all prefilling seqs straight to Decoding!
        if !self.active.iter().any(|a| a.state == SeqState::Prefilling) {
            self.tracker.last_was_prefill = false;
            if self.active.iter().any(|a| a.state == SeqState::Decoding) {
                return self.step_decode();
            }
            return StepEvent::default();
        }

        // Dynamic CPU demotion: if this prefill chunk is long and a GPU decode stream is active,
        // demote it to the background AVX2 CPU decoder BEFORE building `active_indices` so CPU
        // generates tokens concurrently while the GPU executes `prefill_packed`!
        let est_pf = self.pending_prefill_tokens();
        self.maybe_demote_for_prefill(est_pf);

        // Build packed prefill segments up to `self.eng.chunk` total tokens.
        let mut segs: Vec<PackedSeg> = Vec::new();
        let mut active_indices: Vec<usize> = Vec::new();
        let mut split_target: Option<(usize, usize)> = None;

        if let Some((ai, aligned)) = self.find_uncached_shared_prefix() {
            // Prefill this sequence up to the shared prefix boundary first so peers get a cache hit!
            let a = &mut self.active[ai];
            a.cache_split_at = Some(aligned);
            let take = aligned.min(self.eng.chunk);
            segs.push(PackedSeg {
                seq: a.slot, p0: a.n_past, len: take, want_logits: false, sample: a.sample,
                swa_min_kpos: a.swa_min_kpos,
            });
            active_indices.push(ai);
            if a.n_past + take == aligned {
                split_target = Some((ai, aligned));
            }
        } else {
            let mut budget = self.eng.chunk;
            for (i, a) in self.active.iter().enumerate() {
                if a.state != SeqState::Prefilling || budget == 0 { continue; }
                let rem = a.prompt.len() - a.n_past;
                if rem == 0 { continue; }
                // Respect an in-progress shared-prefix split target if set.
                let limit = a.cache_split_at.map_or(rem, |sp| sp.saturating_sub(a.n_past).max(1).min(rem));
                let take = limit.min(budget);
                let finishes_prompt = a.n_past + take == a.prompt.len();
                segs.push(PackedSeg {
                    seq: a.slot, p0: a.n_past, len: take,
                    want_logits: finishes_prompt, sample: a.sample,
                    swa_min_kpos: a.swa_min_kpos,
                });
                active_indices.push(i);
                if a.cache_split_at == Some(a.n_past + take) {
                    split_target = Some((i, a.n_past + take));
                }
                budget -= take;
                if a.cache_split_at.is_some() { break; }
            }
        }

        let total_t: usize = segs.iter().map(|s| s.len).sum();
        if total_t == 0 { return StepEvent::default(); }

        // Ensure free GPU SWA & full pages cover this packed prefill chunk (evicting LRU cache
        // entries before `prefill_packed` so cached prefix SWA pages never starve active prefill).
        loop {
            let (swa_need, swa_free, full_need, full_free) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().expect("paged pool");
                let sn: usize = segs.iter().map(|s| p.prefill_need_from(s.seq, 0, s.p0, s.len, s.swa_min_kpos)).sum();
                let fn_: usize = segs.iter().map(|s| p.prefill_need_from(s.seq, 1, s.p0, s.len, 0)).sum();
                (sn, p.free_pages(0), fn_, p.free_pages(1))
            };
            if swa_need <= swa_free && full_need <= full_free {
                break;
            }
            // First try retiring stale SWA pages on these segments before evicting cached prefixes.
            if swa_need > swa_free {
                self.eng.gpu.sync();
                let mut pg = self.eng.paged.borrow_mut();
                let p = pg.as_mut().expect("paged pool");
                for s in &segs {
                    let (mut lo, _) = crate::paged::prefill_range(0, s.p0, s.len);
                    if s.swa_min_kpos > 0 { lo = lo.max(s.swa_min_kpos / KV_BLK); }
                    p.retire_before(s.seq, 0, lo);
                }
                let sn2: usize = segs.iter().map(|s| p.prefill_need_from(s.seq, 0, s.p0, s.len, s.swa_min_kpos)).sum();
                if sn2 <= p.free_pages(0) && full_need <= p.free_pages(1) {
                    break;
                }
            }
            if !self.chunk_cache.evict_one_lru(&self.eng, &[], &[]) {
                break;
            }
        }

        self.eng.ensure_batch(total_t);
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        let captured_logits = if self.prefix_sharing && want_count > 0 {
            Some(self.eng.prefill_packed_with_logits(&segs))
        } else {
            self.eng.prefill_packed(&segs).waitUntilCompleted();
            None
        };
        if self.eng.dspark_enabled() && segs.len() == 1 {
            let a = &self.active[active_indices[0]];
            let s = segs[0];
            let keys = &a.cache_keys()[s.p0..s.p0 + s.len];
            self.eng.dspark_inject_taps_keys(s.seq, s.p0, s.len, keys);
        }

        let mut ev = StepEvent {
            did_prefill: true, did_decode: false, prefill_tokens: total_t, decode_batch: 0,
            emitted: Vec::new(), finished: Vec::new(),
        };
        let mut to_finish: Vec<usize> = Vec::new();
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();

        // Advance each segment's state and capture prefix cache entries where appropriate.
        let mut cache_captures: Vec<(usize, Vec<u32>, Option<(Vec<f32>, u32, usize)>)> = Vec::new();
        for (si, (&ai, &seg)) in active_indices.iter().zip(&segs).enumerate() {
            let a = &mut self.active[ai];
            a.n_past += seg.len;
            a.needs_cow_tail = false;

            if split_target == Some((ai, a.n_past)) {
                a.cache_split_at = None;
                cache_captures.push((a.slot, a.cache_keys()[..a.n_past].to_vec(), None));
            }
            if seg.want_logits {
                self.eng.paged_finish_prefill_on(a.slot);
                let first_tok = self.eng.token_at_on(a.slot, a.n_past);
                if self.prefix_sharing && a.swa_min_kpos == 0 && a.prompt.len() >= KV_BLK {
                    let fl = captured_logits.as_ref().and_then(|v| v[si].clone()).map(|lg| (lg, cd_bits, cd_pass));
                    cache_captures.push((a.slot, a.cache_keys().to_vec(), fl));
                }
                a.output.push(first_tok);
                if let Some(tb) = a.thinking_budget.as_mut() {
                    let _ = tb.observe(first_tok);
                }
                ev.emitted.push((a.id, first_tok));
                self.stats.gen_tokens += 1;
                let hit_eos = a.eos == Some(first_tok);
                if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
                    a.state = SeqState::Done;
                    to_finish.push(ai);
                } else {
                    a.state = SeqState::Decoding;
                }
            }
        }
        for (slot, toks, fl) in cache_captures {
            self.capture_prefix_from_slot(slot, &toks, fl, None);
            if toks.len() % KV_BLK != 0 {
                if let Some(a) = self.active.iter_mut().find(|a| a.slot == slot && a.state == SeqState::Decoding) {
                    a.needs_cow_tail = true;
                }
            }
        }

        // Clean up any sequences that completed on their very first token (`max_new == 1` or immediate EOS).
        to_finish.sort_unstable_by(|a, b| b.cmp(a));
        for ai in to_finish {
            let a = self.active.remove(ai);
            self.eng.reset_stream(a.slot);
            self.free_slots.push_back(a.slot);
            ev.finished.push(a.id);
            self.done.insert(a.id, SeqOutcome {
                id: a.id, state: SeqState::Done, tokens: a.output,
                prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
            });
            self.stats.completed += 1;
        }

        self.stats.prompt_tokens += total_t;
        self.stats.prefill_chunks += 1;
        self.stats.prompt_time += t0.elapsed();
        ev
    }

    /// If `self.active[ai]` just reached its hard thinking-token budget inside `<|content_thinking|>`,
    /// cleanly inject `<|end_message|><|message_model|><|content_text|>` (4-token packed prefill)
    /// so the model transitions straight into its final answer / tool call. Returns `true` if the
    /// sequence finished (EOS / max_new) during the forced transition.
    fn maybe_force_close_thinking(&mut self, ai: usize, ev: &mut StepEvent) -> bool {
        let Some(tb) = self.active[ai].thinking_budget.as_ref() else { return false };
        if !tb.in_thinking || tb.used < tb.cfg.max_tokens || tb.cfg.force_close_toks.is_empty() {
            return false;
        }
        let close_toks = tb.cfg.force_close_toks.clone();
        let slot = self.active[ai].slot;
        let p0 = self.active[ai].n_past;
        let sample = self.active[ai].sample;
        let swa_min_kpos = self.active[ai].swa_min_kpos;
        let last_tok = *self.active[ai].output.last().unwrap();
        let mut inject = Vec::with_capacity(1 + close_toks.len());
        inject.push(last_tok);
        inject.extend_from_slice(&close_toks);

        let rem_ctx = self.eng.max_ctx.saturating_sub(p0 + inject.len() + 1);
        let rem_gen = self.active[ai].max_new.saturating_sub(self.active[ai].output.len());
        let (free_swa, free_full) = {
            let pg = self.eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (p.free_pages(0), p.free_pages(1))
        };
        if rem_ctx == 0 || rem_gen <= close_toks.len() || free_swa < 1 || free_full < 1 {
            self.active[ai].thinking_budget = None;
            return false;
        }

        self.eng.set_tokens_on(slot, p0, &inject);
        self.eng.ensure_batch(inject.len());
        let seg = PackedSeg {
            seq: slot,
            p0,
            len: inject.len(),
            want_logits: true,
            sample,
            swa_min_kpos,
        };
        self.eng.prefill_packed(&[seg]).waitUntilCompleted();
        self.eng.paged_finish_prefill_on(slot);
        if self.eng.dspark_enabled() {
            self.eng.dspark_inject_taps(slot, p0, inject.len());
        }
        let next_tok = self.eng.read_token_dev_on(slot, p0 + inject.len());

        let a = &mut self.active[ai];
        a.n_past = p0 + inject.len();
        a.needs_cow_tail = false;
        a.thinking_budget = None;
        for &ct in &close_toks {
            a.output.push(ct);
            ev.emitted.push((a.id, ct));
        }
        a.output.push(next_tok);
        ev.emitted.push((a.id, next_tok));
        self.stats.gen_tokens += close_toks.len() + 1;
        let hit_eos = a.eos == Some(next_tok);
        if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
            a.state = SeqState::Done;
            true
        } else {
            false
        }
    }

    /// Evict LRU GPU cache entries (spilling to Host RAM) until every decoding sequence in
    /// `dec_idx` has enough free SWA and Full pages for its next decode step (new page allocation
    /// or mid-page COW after prefix capture). Recomputes exact needs each iteration because
    /// evicting an entry that shares a stream's tail page can drop its refcount back to 1.
    fn ensure_decode_headroom(&mut self, dec_idx: &[usize]) {
        loop {
            let (free_swa, free_full, need_swa, need_full) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                let mut ns = 0usize;
                let mut nf = 0usize;
                for &ai in dec_idx {
                    let a = &self.active[ai];
                    let page = a.n_past / KV_BLK;
                    let sq = &p.seqs[a.slot];
                    if sq.last_page[0] < page as i64 {
                        ns += 1;
                    } else {
                        let pid = sq.swa.entry(page);
                        if pid != INVALID && p.swa.pages.refs(pid) > 1 { ns += 1; }
                    }
                    if sq.last_page[1] < page as i64 {
                        nf += 1;
                    } else {
                        let pid = sq.full.entry(page);
                        if pid != INVALID && p.full.pages.refs(pid) > 1 { nf += 1; }
                    }
                }
                (p.free_pages(0), p.free_pages(1), ns, nf)
            };
            if free_swa >= need_swa && free_full >= need_full {
                break;
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &[], &[]) {
                break;
            }
            self.stats.prefix_evictions += 1;
        }
    }

    fn step_decode(&mut self) -> StepEvent {
        let t0 = Instant::now();
        // Collect all decoding sequences in deterministic req_id order.
        let mut dec_idx: Vec<usize> = self.active.iter().enumerate()
            .filter(|(_, a)| a.state == SeqState::Decoding)
            .map(|(i, _)| i)
            .collect();
        dec_idx.sort_by_key(|&i| self.active[i].id);
        if dec_idx.is_empty() { return StepEvent::default(); }

        // Ensure free GPU pages cover any mid-page COW (e.g. post-prefill prefix capture) or
        // page-boundary allocation before dispatching single-stream, speculative, or batched decode.
        self.ensure_decode_headroom(&dec_idx);

        // Single-stream lossless speculative decoding (`--dspark`, `--spec-loop`, or `--spec-lookup`) when B == 1!
        // Automatically falls back to the 2-step pipelined single-stream fast path (`step_single_sampled`)
        // on misses / unsynced streams, and to batched decode (`step_batch_seqs`) whenever B >= 2.
        if dec_idx.len() == 1 {
            let ai = dec_idx[0];
            if (self.spec.enabled() || self.eng.dspark_enabled()) && self.inflight_b1.is_none() {
                let rem_gen = self.active[ai].max_new.saturating_sub(self.active[ai].output.len());
                let rem_ctx = self.eng.max_ctx.saturating_sub(self.active[ai].n_past + 2);
                let max_d = rem_gen.saturating_sub(1).min(rem_ctx).min(crate::specdec::SPEC_MAX_VERIFY - 1);
                if max_d >= 1 && !self.active[ai].output.is_empty() {
                    // Spill older LRU GPU cache entries (keeping this sequence's own prefix hot)
                    // if needed so speculative verify gets its 2-page COW+boundary headroom.
                    loop {
                        let (fs, ff) = {
                            let pg = self.eng.paged.borrow();
                            let p = pg.as_ref().unwrap();
                            (p.free_pages(0), p.free_pages(1))
                        };
                        if fs >= 2 && ff >= 2 { break; }
                        let skip_p: Vec<usize> = self.chunk_cache.prefixes.iter().enumerate()
                            .filter(|(_, e)| e.tokens.as_slice() == self.active[ai].cache_keys())
                            .map(|(i, _)| i)
                            .collect();
                        if !self.chunk_cache.evict_one_lru(self.eng, &skip_p, &[]) {
                            break;
                        }
                        self.stats.prefix_evictions += 1;
                    }
                    let slot = self.active[ai].slot;
                    let pos = self.active[ai].n_past;
                    let last_tok = *self.active[ai].output.last().unwrap();
                    let (free_swa, free_full) = {
                        let pg = self.eng.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        (p.free_pages(0), p.free_pages(1))
                    };
                    let mut spec_res: Option<(Vec<u32>, usize, usize, usize, bool)> = None;
                    if free_swa >= 2 && free_full >= 2 {
                        let s = self.active[ai].sample;
                        let seed = self.active[ai].seed.wrapping_add(
                            (self.active[ai].output.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                        );
                        if !self.eng.dspark_is_synced(slot, pos) && self.spec.loop_enabled() {
                            let k_draft = self.spec.loop_draft.min(max_d);
                            let mut draft_smp = if s.temp <= 0.0 {
                                None
                            } else {
                                Some(Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, seed ^ 0x517C_C1B7))
                            };
                            let (drafts, draft_dists, am) = self.eng.spec_loop_round_on(
                                slot, pos, last_tok, k_draft, self.spec.loop_mode, draft_smp.as_mut(),
                            );
                            let (emitted, n_acc, n_commit) = if s.temp <= 0.0 {
                                verify_greedy(&drafts, &am)
                            } else {
                                let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, seed);
                                verify_rejection_stochastic_lazy(&drafts, draft_dists.as_ref().unwrap(), |b| self.eng.batch_logits(b), &mut smp)
                            };
                            spec_res = Some((emitted, drafts.len(), n_acc, n_commit, true));
                        } else {
                            let (drafts, draft_dists) = if self.eng.dspark_is_synced(slot, pos) {
                                self.eng.dspark_draft_block(slot, pos, last_tok, max_d, s.temp, seed)
                            } else if self.spec.max_draft > 0 {
                                let mut hist = Vec::with_capacity(self.active[ai].prompt.len() + self.active[ai].output.len());
                                hist.extend_from_slice(&self.active[ai].prompt);
                                hist.extend_from_slice(&self.active[ai].output);
                                (propose_ngram(&hist, self.spec, max_d), None)
                            } else {
                                (Vec::new(), None)
                            };
                            if !drafts.is_empty() {
                                let mut vtoks = Vec::with_capacity(1 + drafts.len());
                                vtoks.push(last_tok);
                                vtoks.extend_from_slice(&drafts);
                                let am = self.eng.verify_batch_on(slot, pos, &vtoks);
                                let (emitted, n_acc, n_commit) = if s.temp <= 0.0 {
                                    verify_greedy(&drafts, &am)
                                } else {
                                    let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, seed);
                                    if let Some(ref dists) = draft_dists {
                                        verify_rejection_stochastic_lazy(&drafts, dists, |b| self.eng.batch_logits(b), &mut smp)
                                    } else {
                                        verify_rejection_deterministic_lazy(&drafts, |b| self.eng.batch_logits(b), &mut smp)
                                    }
                                };
                                spec_res = Some((emitted, drafts.len(), n_acc, n_commit, false));
                            }
                        }
                    }
                    if let Some((emitted, n_prop, n_acc, n_commit, is_loop)) = spec_res {
                        let ntok = n_prop + 1;
                        let mut ev = StepEvent {
                            did_prefill: false, did_decode: true, prefill_tokens: 0, decode_batch: 1,
                            emitted: Vec::with_capacity(emitted.len()), finished: Vec::new(),
                        };
                        let mut finished = false;
                        let mut pushed = 0usize;
                        let mut budget_hit = false;
                        // Truncate emitted tokens at the first EOS / max_new / max_ctx / thinking-budget
                        // boundary BEFORE committing KV/CS so multi-turn prefix capture stays exact and
                        // thinking budgets never overshoot by speculative draft tokens.
                        {
                            let a = &mut self.active[ai];
                            for &tok in &emitted {
                                a.output.push(tok);
                                if let Some(tb) = a.thinking_budget.as_mut() {
                                    if tb.observe(tok) { budget_hit = true; }
                                }
                                ev.emitted.push((a.id, tok));
                                pushed += 1;
                                let hit_eos = a.eos == Some(tok);
                                if hit_eos || a.output.len() >= a.max_new || pos + pushed + 1 >= self.eng.max_ctx {
                                    a.state = SeqState::Done;
                                    finished = true;
                                    break;
                                }
                                if budget_hit {
                                    break;
                                }
                            }
                            let actual_commit = pushed.min(n_commit).max(1);
                            a.n_past = pos + actual_commit;
                            a.needs_cow_tail = false;
                        }
                        let actual_commit = pushed.min(n_commit).max(1);
                        if is_loop {
                            self.eng.commit_spec_loop_on(slot, pos, actual_commit, ntok, self.spec.loop_mode);
                        } else {
                            self.eng.commit_verify_on(slot, pos, actual_commit, ntok);
                        }
                        if !finished {
                            let a = &self.active[ai];
                            let pending = *a.output.last().unwrap();
                            self.eng.set_tokens_on(slot, a.n_past, &[pending]);
                        }

                        self.stats.spec.verify_rounds += 1;
                        self.stats.spec.draft_proposed += n_prop;
                        self.stats.spec.draft_accepted += n_acc.min(actual_commit.saturating_sub(1));
                        if !finished && budget_hit {
                            finished = self.maybe_force_close_thinking(ai, &mut ev);
                        }
                        self.stats.spec.verify_emitted += pushed;
                        if finished {
                            let a = self.active.remove(ai);
                            if self.prefix_sharing
                                && a.swa_min_kpos == 0
                                && a.n_past > a.prompt.len()
                                && a.n_past >= KV_BLK
                                && a.prompt.len() + a.output.len() == a.n_past + 1
                            {
                                let mut full_toks = Vec::with_capacity(a.n_past);
                                full_toks.extend_from_slice(a.cache_keys());
                                full_toks.extend_from_slice(&a.output[..a.n_past - a.prompt.len()]);
                                self.capture_prefix_from_slot(a.slot, &full_toks, None, Some(a.prompt.len()));
                            }
                            self.eng.reset_stream(a.slot);
                            self.free_slots.push_back(a.slot);
                            ev.finished.push(a.id);
                            self.done.insert(a.id, SeqOutcome {
                                id: a.id, state: SeqState::Done, tokens: a.output,
                                prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
                            });
                            self.stats.completed += 1;
                        }
                        self.stats.gen_tokens += pushed;
                        self.stats.decode_steps += 1;
                        self.stats.peak_batch = self.stats.peak_batch.max(1);
                        self.stats.gen_time += t0.elapsed();
                        return ev;
                    }
                    self.stats.spec.fallback_steps += 1;
                }
            }

            // Fast B == 1 single-stream GPU-pipelined decode path (`step_single_sampled` ->
            // `k_mv`/`k_moe_gu`/`k_moe_down`/`k_attn_paged*_d`, zero `k_moe_tiles_dec_b` overhead!).
            let req_id = self.active[ai].id;
            let slot = self.active[ai].slot;
            let sample = self.active[ai].sample;
            let (cur_pos, cur_cb) = match self.inflight_b1.take() {
                Some(inf) if inf.req_id == req_id => (inf.pos, inf.cb),
                Some(other) => {
                    other.cb.waitUntilCompleted();
                    let p = self.active[ai].n_past;
                    (p, self.eng.step_single_sampled(slot, p, sample))
                }
                None => {
                    let p = self.active[ai].n_past;
                    (p, self.eng.step_single_sampled(slot, p, sample))
                }
            };

            // Keep 2 GPU decode steps in flight whenever no other work or imminent stop blocks it!
            // Skip lookahead when `--spec-loop` is active, DSpark is synced for `cur_pos + 1`, or
            // `--spec-lookup` already has an n-gram match, so speculation runs immediately on the next step
            // instead of staying locked out by `self.inflight_b1.is_some()`.
            let spec_wants_next = self.spec.loop_enabled()
                || self.eng.dspark_is_synced(slot, cur_pos + 1)
                || (self.spec.max_draft > 0 && {
                    let a = &self.active[ai];
                    let mut hist = Vec::with_capacity(a.prompt.len() + a.output.len());
                    hist.extend_from_slice(&a.prompt);
                    hist.extend_from_slice(&a.output);
                    !propose_ngram(&hist, self.spec, 1).is_empty()
                });
            let budget_near = self.active[ai].thinking_budget.as_ref().is_some_and(|tb| tb.near_limit());
            let pipe_has_pages = {
                let next_page = (cur_pos + 1) / KV_BLK;
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                let sq = &p.seqs[slot];
                let need_s = usize::from(sq.last_page[0] < next_page as i64);
                let need_f = usize::from(sq.last_page[1] < next_page as i64);
                p.free_pages(0) >= need_s && p.free_pages(1) >= need_f
            };
            let can_pipe = self.queue.is_empty()
                && self.active.len() == 1
                && self.cpu_worker.is_none()
                && self.pending_promote.is_none()
                && !spec_wants_next
                && !budget_near
                && pipe_has_pages
                && self.active[ai].output.len() + 2 <= self.active[ai].max_new
                && cur_pos + 3 < self.eng.max_ctx;
            let next_cb = if can_pipe {
                Some(self.eng.step_single_sampled(slot, cur_pos + 1, sample))
            } else {
                None
            };

            cur_cb.waitUntilCompleted();
            let tok = self.eng.read_token_dev_on(slot, cur_pos + 1);

            let mut ev = StepEvent {
                did_prefill: false, did_decode: true, prefill_tokens: 0, decode_batch: 1,
                emitted: vec![(req_id, tok)], finished: Vec::new(),
            };
            let hit_eos;
            let mut budget_hit = false;
            let mut finished = {
                let a = &mut self.active[ai];
                a.n_past = cur_pos + 1;
                a.needs_cow_tail = false;
                a.output.push(tok);
                if let Some(tb) = a.thinking_budget.as_mut() {
                    budget_hit = tb.observe(tok);
                }
                hit_eos = a.eos == Some(tok);
                if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
                    a.state = SeqState::Done;
                    true
                } else {
                    false
                }
            };
            if !finished && budget_hit && next_cb.is_none() {
                finished = self.maybe_force_close_thinking(ai, &mut ev);
            }
            if finished {
                // Wait for any lookahead step before touching/resetting `slot`.
                let consumed_final = if let Some(ncb) = next_cb {
                    ncb.waitUntilCompleted();
                    true
                } else {
                    false
                };
                let a = self.active.remove(ai);
                if self.prefix_sharing && a.swa_min_kpos == 0 {
                    if !consumed_final
                        && a.n_past > a.prompt.len()
                        && a.n_past >= KV_BLK
                        && a.prompt.len() + a.output.len() == a.n_past + 1
                    {
                        let mut full_toks = Vec::with_capacity(a.n_past);
                        full_toks.extend_from_slice(a.cache_keys());
                        full_toks.extend_from_slice(&a.output[..a.n_past - a.prompt.len()]);
                        self.capture_prefix_from_slot(a.slot, &full_toks, None, Some(a.prompt.len()));
                    } else if consumed_final && !hit_eos && a.prompt.len() + a.output.len() >= KV_BLK {
                        // Lookahead step consumed the real non-EOS final token at `cur_pos + 1`!
                        let mut full_toks = Vec::with_capacity(a.prompt.len() + a.output.len());
                        full_toks.extend_from_slice(a.cache_keys());
                        full_toks.extend_from_slice(&a.output);
                        self.capture_prefix_from_slot(a.slot, &full_toks, None, Some(a.prompt.len()));
                    }
                }
                self.eng.reset_stream(a.slot);
                self.free_slots.push_back(a.slot);
                ev.finished.push(a.id);
                self.done.insert(a.id, SeqOutcome {
                    id: a.id, state: SeqState::Done, tokens: a.output,
                    prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
                });
                self.stats.completed += 1;
            } else if let Some(ncb) = next_cb {
                self.inflight_b1 = Some(InflightB1 { req_id, slot, pos: cur_pos + 1, cb: ncb });
            }
            self.stats.gen_tokens += 1;
            self.stats.decode_steps += 1;
            self.stats.peak_batch = self.stats.peak_batch.max(1);
            self.stats.gen_time += t0.elapsed();
            return ev;
        }

        let items: Vec<(usize, usize)> = dec_idx.iter().map(|&i| (self.active[i].slot, self.active[i].n_past)).collect();
        let samps: Vec<BatchSample> = dec_idx.iter().map(|&i| self.active[i].sample).collect();
        self.eng.step_batch_seqs(&items, true, Some(&samps)).waitUntilCompleted();
        let toks = self.eng.read_compact_tokens(items.len());

        let mut ev = StepEvent {
            did_prefill: false, did_decode: true, prefill_tokens: 0, decode_batch: items.len(),
            emitted: Vec::with_capacity(items.len()), finished: Vec::new(),
        };
        let mut to_finish: Vec<usize> = Vec::new();
        let mut to_close_think: Vec<usize> = Vec::new();
        for (&ai, tok) in dec_idx.iter().zip(toks) {
            let a = &mut self.active[ai];
            a.n_past += 1;
            a.needs_cow_tail = false;
            a.output.push(tok);
            let budget_hit = a.thinking_budget.as_mut().is_some_and(|tb| tb.observe(tok));
            ev.emitted.push((a.id, tok));
            let hit_eos = a.eos == Some(tok);
            if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
                a.state = SeqState::Done;
                to_finish.push(ai);
            } else if budget_hit {
                to_close_think.push(ai);
            }
        }
        for ai in to_close_think {
            if self.maybe_force_close_thinking(ai, &mut ev) {
                to_finish.push(ai);
            }
        }

        // Release pages and slots for finished sequences immediately (capturing full multi-turn
        // `prompt + committed_output` into `ChunkCache` so returning agents skip re-prefilling!).
        to_finish.sort_unstable_by(|a, b| b.cmp(a));
        for ai in to_finish {
            let a = self.active.remove(ai);
            if self.prefix_sharing
                && a.swa_min_kpos == 0
                && a.n_past > a.prompt.len()
                && a.n_past >= KV_BLK
                && a.prompt.len() + a.output.len() == a.n_past + 1
            {
                let mut full_toks = Vec::with_capacity(a.n_past);
                full_toks.extend_from_slice(a.cache_keys());
                full_toks.extend_from_slice(&a.output[..a.n_past - a.prompt.len()]);
                self.capture_prefix_from_slot(a.slot, &full_toks, None, Some(a.prompt.len()));
            }
            self.eng.reset_stream(a.slot);
            self.free_slots.push_back(a.slot);
            ev.finished.push(a.id);
            self.done.insert(a.id, SeqOutcome {
                id: a.id, state: SeqState::Done, tokens: a.output,
                prompt_tokens: a.prompt.len(), cached_prefix_tokens: a.cached_prefix_tokens,
            });
            self.stats.completed += 1;
        }

        self.stats.gen_tokens += items.len();
        self.stats.decode_steps += 1;
        self.stats.peak_batch = self.stats.peak_batch.max(items.len());
        self.stats.gen_time += t0.elapsed();
        ev
    }
}

// ============================================================================
// Zero-dependency HTTP/SSE server for `inkling serve-paged` (no persona adapter)
// ============================================================================

#[derive(Clone)]
pub struct ServeHttpCfg {
    pub port: u16,
    pub max_batch: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_effort: String,
    pub default_system: String,
    pub base_seed: u64,
    pub prefix_sharing: bool,
    pub chunk_reuse: bool,
    pub host_cache_mib: usize,
    pub ikv_paths: Vec<String>,
    pub cpu_offload: bool,
    pub spec: SpecCfg,
    pub model_id: String,
    pub vision: Option<Arc<crate::vision::VisionEncoder>>,
}

enum ClientMsg {
    Token(u32),
    Done(SeqOutcome),
    Error(String),
}

struct IncomingReq {
    req: ServeReq,
    thinking_budget: Option<ThinkingBudget>,
    embd_overrides: Vec<(usize, Vec<f32>)>,
    tx: mpsc::Sender<ClientMsg>,
    cancel_flag: Arc<std::sync::atomic::AtomicBool>,
}

enum IkvCmd {
    Mount {
        path: String,
        start_tok: Option<usize>,
        end_tok: Option<usize>,
        tx: mpsc::Sender<Result<String, String>>,
    },
    Pack {
        text: String,
        label: String,
        bos_sink: usize,
        out_path: String,
        mount: bool,
        tx: mpsc::Sender<Result<String, String>>,
    },
}

struct HttpShared {
    incoming: VecDeque<IncomingReq>,
    ikv_cmds: VecDeque<IkvCmd>,
    stats: ServeStats,
    max_ctx: usize,
    max_full_toks: usize,
    streams: usize,
    kv8: bool,
    kv4: bool,
    loop_cd: f32,
}

fn normalize_effort(effort: &str) -> String {
    match effort.trim() {
        "none" => "0".to_string(),
        "minimal" => "0.1".to_string(),
        "low" => "0.2".to_string(),
        "medium" => "0.7".to_string(),
        "high" => "0.9".to_string(),
        "xhigh" | "max" => "0.99".to_string(),
        x => {
            let n = x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99);
            if n == 0.0 { "0".to_string() } else { format!("{n}") }
        }
    }
}

fn format_chat_prompt(system: &str, effort: &str, user: &str) -> String {
    let eff = normalize_effort(effort);
    let mut s = String::new();
    if !system.is_empty() {
        s += &format!("<|message_system|><|content_text|>{system}<|end_message|>");
    }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>");
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

/// Parsed reasoning & thinking controls across OpenAI (`reasoning_effort`, `reasoning.effort`,
/// `reasoning.max_tokens`, `reasoning.exclude`), Anthropic/LiteLLM (`thinking.type`, `thinking.budget_tokens`),
/// and vLLM/llama.cpp (`chat_template_kwargs.enable_thinking`, `enable_thinking`, `include_reasoning`,
/// `max_thinking_tokens`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasoningControls {
    pub effort: String,
    pub max_thinking_tokens: Option<usize>,
    pub include_reasoning: bool,
}

fn effort_from_jval(v: &JVal) -> Option<String> {
    match v {
        JVal::Str(s) if !s.trim().is_empty() => Some(normalize_effort(s)),
        JVal::Num(n) => {
            let c = n.clamp(0.0, 0.99);
            Some(if c == 0.0 { "0".to_string() } else { format!("{c}") })
        }
        _ => None,
    }
}

pub fn parse_reasoning_controls(json: &JVal, default_effort: &str) -> ReasoningControls {
    let reasoning_obj = json.get("reasoning");
    let thinking_obj = json.get("thinking");
    let template_kwargs = json.get("chat_template_kwargs");

    let thinking_disabled = json.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false)
        || template_kwargs.and_then(|o| o.get("enable_thinking")).and_then(|v| v.as_bool()) == Some(false)
        || thinking_obj.and_then(|o| o.get("type")).and_then(|v| v.as_str()) == Some("disabled");

    let effort = if thinking_disabled {
        "0".to_string()
    } else {
        json.get("reasoning_effort")
            .or_else(|| reasoning_obj.and_then(|o| o.get("effort")))
            .or_else(|| json.get("effort"))
            .or_else(|| template_kwargs.and_then(|o| o.get("reasoning_effort")))
            .and_then(effort_from_jval)
            .unwrap_or_else(|| normalize_effort(default_effort))
    };

    let max_thinking_tokens = json.get("max_thinking_tokens")
        .or_else(|| reasoning_obj.and_then(|o| o.get("max_tokens").or_else(|| o.get("budget_tokens"))))
        .or_else(|| thinking_obj.and_then(|o| o.get("budget_tokens").or_else(|| o.get("max_tokens"))))
        .and_then(|v| v.as_f64())
        .map(|x| x.max(1.0) as usize);

    let exclude = reasoning_obj.and_then(|o| o.get("exclude")).and_then(|v| v.as_bool()).unwrap_or(false);
    let include_reasoning = json.get("include_reasoning").and_then(|v| v.as_bool()).unwrap_or(!exclude);

    ReasoningControls { effort, max_thinking_tokens, include_reasoning }
}

/// Parse OpenAI `stop` parameter (single string or array of strings).
fn parse_stop_seqs(json: &JVal) -> Vec<String> {
    match json.get("stop") {
        Some(JVal::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(JVal::Arr(arr)) => arr.iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

/// Check if `text` contains any stop string; returns earliest match byte offset.
fn find_stop_pos(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    best
}

enum ChatContentPart {
    Text(String),
    Image(String),
}

enum PromptSegment {
    Text(String),
    Image(String),
}

/// Extract ordered text and image parts from OpenAI/Anthropic/vLLM message `content`.
fn extract_message_parts(v: &JVal, allow_images: bool) -> Result<Vec<ChatContentPart>, String> {
    match v {
        JVal::Str(s) => Ok(vec![ChatContentPart::Text(s.clone())]),
        JVal::Arr(parts) => {
            let mut out = Vec::new();
            for p in parts {
                match p {
                    JVal::Str(s) => out.push(ChatContentPart::Text(s.clone())),
                    JVal::Obj(_) => {
                        let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                        if matches!(ty, "text" | "input_text") {
                            if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                                out.push(ChatContentPart::Text(t.to_string()));
                            }
                        } else if matches!(ty, "image_url" | "input_image" | "image") {
                            if !allow_images {
                                return Err("image inputs require an Inkling-2-Mini vision projector (--mmproj); no mmproj is currently loaded".to_string());
                            }
                            let url = p.get("image_url")
                                .and_then(|iu| match iu {
                                    JVal::Str(s) => Some(s.as_str()),
                                    JVal::Obj(_) => iu.get("url").and_then(|u| u.as_str()),
                                    _ => None,
                                })
                                .or_else(|| p.get("url").and_then(|u| u.as_str()))
                                .ok_or_else(|| "image part missing image_url/url string".to_string())?;
                            out.push(ChatContentPart::Image(url.to_string()));
                        }
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        _ => Ok(Vec::new()),
    }
}

fn render_openai_chat_segments(
    json: &JVal,
    default_system: &str,
    default_effort: &str,
    allow_images: bool,
) -> Result<Vec<PromptSegment>, String> {
    let msgs = json.get("messages").and_then(|v| v.as_arr()).ok_or_else(|| "missing messages".to_string())?;
    let rc_ctl = parse_reasoning_controls(json, default_effort);
    let effort_str = rc_ctl.effort;

    let mut segs: Vec<PromptSegment> = Vec::new();
    let mut cur_text = String::new();
    let flush_text = |segs: &mut Vec<PromptSegment>, cur: &mut String| {
        if !cur.is_empty() {
            segs.push(PromptSegment::Text(std::mem::take(cur)));
        }
    };

    // 1. Optional tools declaration (`<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`)
    if let Some(tools) = json.get("tools").and_then(|v| v.as_arr()) {
        if !tools.is_empty() {
            let mut specs = Vec::with_capacity(tools.len());
            for tool in tools {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let desc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let params = fn_obj.get("parameters").cloned().unwrap_or(JVal::Obj(Vec::new()));
                let ty = tool.get("type").and_then(|v| v.as_str()).unwrap_or("function");
                specs.push(JVal::Obj(vec![
                    ("description".to_string(), JVal::Str(desc.to_string())),
                    ("name".to_string(), JVal::Str(name.to_string())),
                    ("parameters".to_string(), params),
                    ("type".to_string(), JVal::Str(ty.to_string())),
                ]));
            }
            cur_text.push_str("<|message_system|>tool_declare<|content_xml|>");
            cur_text.push_str(&JVal::Arr(specs).to_json(true));
            cur_text.push_str("<|end_message|>");
        }
    }

    // Inject default_system only if the caller provided no system/developer message.
    let has_system = msgs.iter().any(|m| {
        matches!(m.get("role").and_then(|r| r.as_str()), Some("system") | Some("developer"))
    });
    if !has_system && !default_system.is_empty() {
        cur_text.push_str("<|message_system|><|content_text|>");
        cur_text.push_str(default_system);
        cur_text.push_str("<|end_message|>");
    }

    // Build tool_call_id -> function.name map for resolving `role: "tool"` headers.
    let mut call_id_to_name: BTreeMap<String, String> = BTreeMap::new();
    for m in msgs {
        if m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                for tc in tcs {
                    if let (Some(id), Some(name)) = (
                        tc.get("id").and_then(|v| v.as_str()),
                        tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()),
                    ) {
                        call_id_to_name.insert(id.to_string(), name.to_string());
                    }
                }
            }
        }
    }

    let mut effort_emitted = false;
    for m in msgs {
        let raw_role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" { "system" } else { raw_role };
        let base_tok = match role {
            "system" => "<|message_system|>",
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            other => return Err(format!("unknown message role: {other}")),
        };
        if !effort_emitted && role != "system" {
            cur_text.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            cur_text.push_str(&effort_str);
            cur_text.push_str("<|end_message|>");
            effort_emitted = true;
        }

        let mut header = base_tok.to_string();
        if role == "tool" {
            if let Some(name) = m.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                header.push_str(name);
            } else if let Some(cid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
                if let Some(name) = call_id_to_name.get(cid) {
                    header.push_str(name);
                }
            }
        } else if role == "assistant" {
            if let Some(name) = m.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                header.push_str(name);
            }
        }

        let rc = if role == "assistant" {
            m.get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        if let Some(thinking) = rc {
            cur_text.push_str(&header);
            cur_text.push_str("<|content_thinking|>");
            cur_text.push_str(thinking);
            cur_text.push_str("<|end_message|>");
        }

        let tcs = if role == "assistant" {
            m.get("tool_calls").and_then(|v| v.as_arr()).filter(|a| !a.is_empty())
        } else {
            None
        };

        if let Some(cv) = m.get("content") {
            let parts = extract_message_parts(cv, allow_images)?;
            if parts.len() == 1 {
                match &parts[0] {
                    ChatContentPart::Text(s) => {
                        if !s.is_empty() || !(role == "assistant" && (tcs.is_some() || rc.is_some())) {
                            cur_text.push_str(&header);
                            cur_text.push_str("<|content_text|>");
                            cur_text.push_str(s);
                            cur_text.push_str("<|end_message|>");
                        }
                    }
                    ChatContentPart::Image(url) => {
                        if !matches!(role, "user" | "tool") {
                            return Err("image content is only supported for user and tool messages".to_string());
                        }
                        cur_text.push_str(&header);
                        cur_text.push_str("<|content_image|>");
                        flush_text(&mut segs, &mut cur_text);
                        segs.push(PromptSegment::Image(url.clone()));
                        cur_text.push_str("<|end_message|>");
                    }
                }
            } else {
                for p in parts {
                    match p {
                        ChatContentPart::Text(s) => {
                            cur_text.push_str(&header);
                            cur_text.push_str("<|content_text|>");
                            cur_text.push_str(&s);
                            cur_text.push_str("<|end_message|>");
                        }
                        ChatContentPart::Image(url) => {
                            if !matches!(role, "user" | "tool") {
                                return Err("image content is only supported for user and tool messages".to_string());
                            }
                            cur_text.push_str(&header);
                            cur_text.push_str("<|content_image|>");
                            flush_text(&mut segs, &mut cur_text);
                            segs.push(PromptSegment::Image(url));
                            cur_text.push_str("<|end_message|>");
                        }
                    }
                }
            }
        } else if role != "assistant" || (tcs.is_none() && rc.is_none()) {
            cur_text.push_str(&header);
            cur_text.push_str("<|content_text|><|end_message|>");
        }

        if let Some(tool_calls) = tcs {
            for tc in tool_calls {
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args_val = match fn_obj.get("arguments") {
                    Some(JVal::Str(s)) => parse_json(s).unwrap_or(JVal::Obj(Vec::new())),
                    Some(v @ JVal::Obj(_)) => v.clone(),
                    _ => JVal::Obj(Vec::new()),
                };
                cur_text.push_str("<|message_model|>");
                cur_text.push_str(name);
                cur_text.push_str("<|content_invoke_tool_json|>{\"name\":");
                cur_text.push_str(&json_escape(name));
                cur_text.push_str(",\"args\":");
                cur_text.push_str(&args_val.to_json(true));
                cur_text.push_str("}<|end_message|>");
            }
        }

        if role == "assistant" {
            cur_text.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        cur_text.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        cur_text.push_str(&effort_str);
        cur_text.push_str("<|end_message|>");
    }
    flush_text(&mut segs, &mut cur_text);
    Ok(segs)
}

/// Render an OpenAI `/v1/chat/completions` JSON request to text (text-only; rejects images).
pub fn render_openai_chat_prompt(json: &JVal, default_system: &str, default_effort: &str) -> Result<String, String> {
    let segs = render_openai_chat_segments(json, default_system, default_effort, false)?;
    let mut out = String::new();
    for s in segs {
        if let PromptSegment::Text(t) = s {
            out.push_str(&t);
        }
    }
    Ok(out)
}

/// Render & tokenize an OpenAI `/v1/chat/completions` JSON request, encoding any `image_url`/
/// `input_image` parts on CPU via `vision` and returning `(prompt_tokens, embd_overrides)`.
pub fn render_openai_chat_tokens(
    json: &JVal,
    default_system: &str,
    default_effort: &str,
    tk: &Tokenizer,
    vision: Option<&crate::vision::VisionEncoder>,
) -> Result<(Vec<u32>, Vec<(usize, Vec<f32>)>), String> {
    let segs = render_openai_chat_segments(json, default_system, default_effort, vision.is_some())?;
    let placeholder_tok = tk.encode("<|unused_200054|>", true).first().copied().unwrap_or(0);
    let mut toks: Vec<u32> = Vec::new();
    let mut overrides: Vec<(usize, Vec<f32>)> = Vec::new();
    for s in segs {
        match s {
            PromptSegment::Text(t) => {
                toks.extend(tk.encode(&t, true));
            }
            PromptSegment::Image(url) => {
                let enc = vision
                    .ok_or_else(|| "image inputs require --mmproj".to_string())?
                    .encode_source(&url)?;
                let pos0 = toks.len();
                toks.resize(pos0 + enc.n_tokens, placeholder_tok);
                for i in 0..enc.n_tokens {
                    overrides.push((
                        pos0 + i,
                        enc.embds[i * enc.proj_dim..(i + 1) * enc.proj_dim].to_vec(),
                    ));
                }
            }
        }
    }
    Ok((toks, overrides))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseChannel {
    Idle,
    Header,
    Thinking,
    Text,
    ToolJson,
}

/// Incremental parser for Inkling-2-Mini's native structured output blocks:
/// - `<|message_model|><|content_thinking|>...<|end_message|>` -> `StreamDelta::Reasoning`
/// - `<|message_model|><|content_text|>...<|end_message|>` -> `StreamDelta::Content`
/// - `<|message_model|>{fn}<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>` -> `StreamDelta::ToolCall`
pub struct InklingStreamParser {
    ch: ParseChannel,
    header_buf: String,
    tool_buf: String,
    byte_buf: Vec<u8>,
    req_id: u64,
    tool_idx: usize,
}

impl InklingStreamParser {
    pub fn new(req_id: u64) -> Self {
        Self {
            ch: ParseChannel::Idle,
            header_buf: String::new(),
            tool_buf: String::new(),
            byte_buf: Vec::new(),
            req_id,
            tool_idx: 0,
        }
    }

    fn flush_utf8(&mut self, force: bool) -> String {
        if self.byte_buf.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.byte_buf) {
            Ok(s) => {
                let out = s.to_string();
                self.byte_buf.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let out = std::str::from_utf8(&self.byte_buf[..valid]).unwrap().to_string();
                    self.byte_buf.drain(..valid);
                    if force && !self.byte_buf.is_empty() {
                        let rest = String::from_utf8_lossy(&self.byte_buf).to_string();
                        self.byte_buf.clear();
                        return out + &rest;
                    }
                    out
                } else if force || e.error_len().is_some() {
                    let out = String::from_utf8_lossy(&self.byte_buf).to_string();
                    self.byte_buf.clear();
                    out
                } else {
                    String::new()
                }
            }
        }
    }

    fn finish_tool_call(&mut self) -> Option<ParsedToolCall> {
        let tail = self.flush_utf8(true);
        self.tool_buf.push_str(&tail);
        let raw = self.tool_buf.trim();
        if raw.is_empty() {
            self.tool_buf.clear();
            return None;
        }
        let parsed = parse_json(raw).ok();
        let name = parsed.as_ref()
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.header_buf.trim().to_string());
        let arguments = parsed.as_ref()
            .and_then(|v| v.get("args").or_else(|| v.get("arguments")))
            .map(|v| match v {
                JVal::Str(s) => s.clone(),
                other => other.to_json(false),
            })
            .unwrap_or_else(|| "{}".to_string());
        self.tool_buf.clear();
        self.header_buf.clear();
        if name.is_empty() {
            return None;
        }
        let id = format!("call_{}_{}", self.req_id, self.tool_idx);
        self.tool_idx += 1;
        Some(ParsedToolCall { id, name, arguments })
    }

    pub fn push_token(&mut self, piece: &[u8], is_special: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if is_special {
            let tag = String::from_utf8_lossy(piece);
            // Flush any pending bytes in the current channel before switching.
            match self.ch {
                ParseChannel::Thinking => {
                    let s = self.flush_utf8(true);
                    if !s.is_empty() { out.push(StreamDelta::Reasoning(s)); }
                }
                ParseChannel::Text => {
                    let s = self.flush_utf8(true);
                    if !s.is_empty() { out.push(StreamDelta::Content(s)); }
                }
                ParseChannel::ToolJson => {
                    if tag == "<|end_message|>" || tag == "<|content_model_end_sampling|>" {
                        if let Some(tc) = self.finish_tool_call() {
                            out.push(StreamDelta::ToolCall(tc));
                        }
                    }
                }
                _ => { self.byte_buf.clear(); }
            }
            match tag.as_ref() {
                "<|message_model|>" => {
                    self.ch = ParseChannel::Header;
                    self.header_buf.clear();
                }
                "<|content_thinking|>" => {
                    self.ch = ParseChannel::Thinking;
                }
                "<|content_text|>" => {
                    self.ch = ParseChannel::Text;
                }
                "<|content_invoke_tool_json|>" => {
                    self.ch = ParseChannel::ToolJson;
                    self.tool_buf.clear();
                }
                "<|end_message|>" | "<|content_model_end_sampling|>" => {
                    self.ch = ParseChannel::Idle;
                    self.header_buf.clear();
                }
                _ => {}
            }
            return out;
        }

        self.byte_buf.extend_from_slice(piece);
        let s = self.flush_utf8(false);
        if s.is_empty() {
            return out;
        }
        match self.ch {
            ParseChannel::Header => self.header_buf.push_str(&s),
            ParseChannel::Thinking => out.push(StreamDelta::Reasoning(s)),
            ParseChannel::Text | ParseChannel::Idle => out.push(StreamDelta::Content(s)),
            ParseChannel::ToolJson => self.tool_buf.push_str(&s),
        }
        out
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        match self.ch {
            ParseChannel::Thinking => {
                let s = self.flush_utf8(true);
                if !s.is_empty() { out.push(StreamDelta::Reasoning(s)); }
            }
            ParseChannel::Text | ParseChannel::Idle => {
                let s = self.flush_utf8(true);
                if !s.is_empty() { out.push(StreamDelta::Content(s)); }
            }
            ParseChannel::ToolJson => {
                if let Some(tc) = self.finish_tool_call() {
                    out.push(StreamDelta::ToolCall(tc));
                }
            }
            ParseChannel::Header => { self.byte_buf.clear(); }
        }
        out
    }
}

/// Start the multi-stream paged HTTP server (`inkling serve-paged`).
/// Endpoints: `GET /health`, `GET /stats`, `GET /v1/models`, `POST /generate`,
/// `POST /v1/completions`, `POST /v1/chat/completions` (full Inkling-2-Mini chat template,
/// `tools` / `tool_calls`, `reasoning_content`, and OpenAI `chat.completion.chunk` SSE streaming).
pub fn run_serve_paged(eng: &Engine, tk: Tokenizer, cfg: ServeHttpCfg) {
    let addr = format!("0.0.0.0:{}", cfg.port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("bind {addr}: {e}"));
    let max_full_toks = {
        let pg = eng.paged.borrow();
        pg.as_ref().map(|p| p.full.n_pages * KV_BLK).unwrap_or(eng.max_ctx)
    };
    eprintln!(
        "[inkling serve-paged] listening on http://{addr} (model={}, max_batch={}, max_ctx={}, kv8={}, kv4={}, loop_cd={}, prefix_sharing={}, chunk_reuse={}, host_cache_mib={}, cpu_offload={}, spec_draft={}, ikv={})",
        cfg.model_id, cfg.max_batch, eng.max_ctx, eng.kv8, eng.kv4, eng.loop_cd.get(),
        cfg.prefix_sharing, cfg.chunk_reuse, cfg.host_cache_mib, cfg.cpu_offload, cfg.spec.max_draft, cfg.ikv_paths.len()
    );

    let shared = Arc::new((
        Mutex::new(HttpShared {
            incoming: VecDeque::new(),
            ikv_cmds: VecDeque::new(),
            stats: ServeStats::default(),
            max_ctx: eng.max_ctx,
            max_full_toks,
            streams: cfg.max_batch,
            kv8: eng.kv8,
            kv4: eng.kv4,
            loop_cd: eng.loop_cd.get(),
        }),
        Condvar::new(),
    ));
    let tk_arc = Arc::new(tk);

    // Spawn HTTP acceptor thread; main thread owns the GPU & `PagedBatchEngine`.
    let sh_acc = shared.clone();
    let tk_acc = tk_arc.clone();
    let cfg_acc = cfg.clone();
    std::thread::spawn(move || {
        let mut req_counter = 0u64;
        for stream in listener.incoming().flatten() {
            req_counter += 1;
            let sh = sh_acc.clone();
            let tk = tk_acc.clone();
            let c = cfg_acc.clone();
            let seed_bump = req_counter;
            std::thread::spawn(move || handle_http_conn(stream, sh, tk, c, seed_bump));
        }
    });

    // GPU scheduler loop on the main thread.
    let mut engine = PagedBatchEngine::new(eng, cfg.max_batch)
        .with_prefix_sharing(cfg.prefix_sharing)
        .with_chunk_reuse(cfg.chunk_reuse)
        .with_host_cache_mib(cfg.host_cache_mib)
        .with_cpu_offload(cfg.cpu_offload, 256)
        .with_spec(cfg.spec);
    for p in &cfg.ikv_paths {
        match engine.mount_ikv(Path::new(p)) {
            Ok(h) => eprintln!("[inkling serve-paged] mounted .ikv {} ({} tok, {} full pages, mode={})", p, h.n_tokens, h.n_pages, h.mode.name()),
            Err(e) => eprintln!("[inkling serve-paged] warning: failed to mount .ikv {p}: {e}"),
        }
    }
    let mut clients: BTreeMap<u64, (mpsc::Sender<ClientMsg>, Arc<std::sync::atomic::AtomicBool>)> = BTreeMap::new();

    loop {
        // Drain `.ikv` mount/pack commands FIRST (prevents Pack starvation under continuous load),
        // then newly submitted HTTP inference requests.
        let mut pending_ikv: Vec<IkvCmd> = Vec::new();
        let mut pending_inc: Vec<IncomingReq> = Vec::new();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            while g.incoming.is_empty() && g.ikv_cmds.is_empty() && !engine.has_work() {
                g.stats = engine.stats();
                g = cvar.wait(g).unwrap();
            }
            while let Some(cmd) = g.ikv_cmds.pop_front() {
                pending_ikv.push(cmd);
            }
            while let Some(inc) = g.incoming.pop_front() {
                pending_inc.push(inc);
            }
        }
        for cmd in pending_ikv {
            match cmd {
                IkvCmd::Mount { path, start_tok, end_tok, tx } => {
                    let res = match (start_tok, end_tok) {
                        (Some(s), Some(e)) => engine.mount_ikv_slice(Path::new(&path), s, e).map(|n| {
                            format!("{{\"status\":\"mounted\",\"path\":{},\"tokens\":{n},\"slice\":[{s},{e}]}}\n", json_escape(&path))
                        }),
                        (None, None) => engine.mount_ikv(Path::new(&path)).map(|h| {
                            format!("{{\"status\":\"mounted\",\"path\":{},\"label\":{},\"tokens\":{},\"pages\":{},\"mode\":{}}}\n",
                                json_escape(&path), json_escape(&h.label), h.n_tokens, h.n_pages, json_escape(h.mode.name()))
                        }),
                        _ => Err("both start_tok and end_tok are required for slice mount".into()),
                    };
                    let _ = tx.send(res);
                }
                IkvCmd::Pack { text, label, bos_sink, out_path, mount, tx } => {
                    // Check slot + page budget (preserving active reservations!) before running pack_ikv_on.
                    let aligned_n = (tk_arc.encode(&text, false).len() / KV_BLK) * KV_BLK;
                    let total_in = bos_sink.saturating_add(aligned_n);
                    let total_src = total_in.div_ceil(KV_BLK);
                    let need_full = total_src + if bos_sink > 0 { aligned_n / KV_BLK } else { 0 };
                    let need_swa = seq_page_demand(total_in).0.max(swa_pages(eng.chunk).min(total_src));
                    let (res_swa, res_full) = engine.tracker.reserved_remaining(&engine.active_demands());
                    let can_fit = if engine.free_slots.is_empty() || engine.inflight_b1.is_some() {
                        false
                    } else {
                        loop {
                            let (fs, ff) = {
                                let pg = eng.paged.borrow();
                                let p = pg.as_ref().unwrap();
                                (p.free_pages(0), p.free_pages(1))
                            };
                            if fs >= res_swa + need_swa && ff >= res_full + need_full {
                                break true;
                            }
                            if !engine.chunk_cache.evict_one_lru(eng, &[], &[]) {
                                break false;
                            }
                        }
                    };
                    if can_fit {
                        let slot = engine.free_slots.pop_front().unwrap();
                        let outp = Path::new(&out_path);
                        let res = crate::ikv::pack_ikv_on(eng, slot, &tk_arc, &text, &label, bos_sink, outp)
                            .map_err(|e| e.to_string())
                            .and_then(|h| {
                                if mount {
                                    engine.mount_ikv(outp)?;
                                }
                                Ok(format!("{{\"status\":\"packed\",\"path\":{},\"label\":{},\"tokens\":{},\"pages\":{},\"bos_stripped\":{},\"mode\":{},\"mounted\":{}}}\n",
                                    json_escape(&out_path), json_escape(&h.label), h.n_tokens, h.n_pages, h.bos_stripped, json_escape(h.mode.name()), mount))
                            });
                        engine.free_slots.push_back(slot);
                        let _ = tx.send(res);
                    } else if engine.active.is_empty() {
                        let _ = tx.send(Err("insufficient paged KV capacity for pack-ikv".into()));
                    } else {
                        // Defer until an active sequence finishes and frees slots/pages.
                        let (lock, _) = &*shared;
                        lock.lock().unwrap().ikv_cmds.push_front(IkvCmd::Pack { text, label, bos_sink, out_path, mount, tx });
                    }
                }
            }
        }
        for inc in pending_inc {
            match engine.admit_multimodal(inc.req, inc.thinking_budget, inc.embd_overrides) {
                Ok(id) => { clients.insert(id, (inc.tx, inc.cancel_flag)); }
                Err(err) => { let _ = inc.tx.send(ClientMsg::Error(err)); }
            }
        }
        {
            let (lock, _) = &*shared;
            lock.lock().unwrap().stats = engine.stats();
        }

        // Cancel any requests whose HTTP client disconnected.
        let cancelled_ids: Vec<u64> = clients.iter()
            .filter(|(_, (_, cf))| cf.load(std::sync::atomic::Ordering::Relaxed))
            .map(|(&id, _)| id)
            .collect();
        for id in cancelled_ids {
            engine.cancel(id);
            clients.remove(&id);
        }

        if engine.has_work() {
            let ev = engine.step();
            let had_finish = !ev.finished.is_empty();
            for (id, tok) in ev.emitted {
                if let Some((tx, cf)) = clients.get(&id) {
                    if tx.send(ClientMsg::Token(tok)).is_err() {
                        cf.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            for id in ev.finished {
                if let Some(outcome) = engine.take_done(id) {
                    if let Some((tx, _)) = clients.remove(&id) {
                        let _ = tx.send(ClientMsg::Done(outcome));
                    }
                }
            }
            if had_finish || engine.stats.decode_steps & 15 == 0 {
                let (lock, _) = &*shared;
                lock.lock().unwrap().stats = engine.stats();
            }
        }
    }
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn read_chunked_body<R: BufRead>(reader: &mut R, limit: usize) -> Result<Vec<u8>, ()> {
    let mut out = Vec::new();
    loop {
        let mut sz_line = String::new();
        if reader.read_line(&mut sz_line).unwrap_or(0) == 0 { return Err(()); }
        let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| ())?;
        if sz == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        if out.len() + sz > limit { return Err(()); }
        let start = out.len();
        out.resize(start + sz, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ())?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

fn handle_http_conn(
    mut stream: TcpStream,
    shared: Arc<(Mutex<HttpShared>, Condvar)>,
    tk: Arc<Tokenizer>,
    cfg: ServeHttpCfg,
    seed_bump: u64,
) {
    let mut reader = BufReader::new(match stream.try_clone() { Ok(s) => s, Err(_) => return });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 { return; }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 { return; }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len = 0usize;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 { break; }
        let trimmed = line.trim();
        if trimmed.is_empty() { break; }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    if method == "OPTIONS" {
        write_http_response(&mut stream, "204 No Content", "text/plain", "");
        return;
    }

    if method == "GET" && path == "/health" {
        let g = shared.0.lock().unwrap();
        let body = format!(
            "{{\"status\":\"ok\",\"streams\":{},\"max_ctx\":{},\"kv8\":{},\"kv4\":{},\"loop_cd\":{}}}\n",
            g.streams, g.max_ctx, g.kv8, g.kv4, g.loop_cd
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let (max_ctx, model_id) = {
            let g = shared.0.lock().unwrap();
            (g.max_ctx, cfg.model_id.clone())
        };
        let def_eff = match cfg.default_effort.trim() {
            "none" | "minimal" | "low" | "medium" | "high" | "xhigh" => cfg.default_effort.trim(),
            "max" => "xhigh",
            _ => "high",
        };
        let max_out = max_ctx;
        let in_mods = if cfg.vision.is_some() { "[\"text\",\"image\"]" } else { "[\"text\"]" };
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"inkling\",\"context_length\":{max_ctx},\"context_window\":{max_ctx},\"max_model_len\":{max_ctx},\"max_output_tokens\":{max_out},\"capabilities\":{{\"reasoning_efforts\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"],\"default_reasoning_effort\":{}}},\"supported_reasoning_levels\":[\"none\",\"minimal\",\"low\",\"medium\",\"high\",\"xhigh\"],\"default_reasoning_level\":{},\"interleaved\":{{\"field\":\"reasoning_content\"}},\"modalities\":{{\"input\":{in_mods},\"output\":[\"text\"]}}}}]}}\n",
            json_escape(&model_id), json_escape(def_eff), json_escape(def_eff)
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && path == "/stats" {
        let s = shared.0.lock().unwrap().stats;
        let body = format!(
            "{{\"admitted\":{},\"rejected\":{},\"completed\":{},\"cancelled\":{},\"queued\":{},\"prefilling\":{},\"decoding\":{},\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"gen_tokens\":{},\"prefill_chunks\":{},\"decode_steps\":{},\"peak_batch\":{},\"prefix_hits\":{},\"prefix_entries\":{},\"prefix_evictions\":{},\"chunk_hits\":{},\"chunk_entries\":{},\"chunk_reused_tokens\":{},\"host_spills\":{},\"host_promotions\":{},\"host_prefix_entries\":{},\"host_chunk_entries\":{},\"host_cache_bytes\":{},\"mounted_ikv\":{},\"free_swa_pages\":{},\"total_swa_pages\":{},\"free_full_pages\":{},\"total_full_pages\":{},\"reserved_swa_pages\":{},\"reserved_full_pages\":{},\"cpu_demotions\":{},\"cpu_promotions\":{},\"cpu_decode_tokens\":{},\"spec_rounds\":{},\"spec_proposed\":{},\"spec_accepted\":{}}}\n",
            s.admitted, s.rejected, s.completed, s.cancelled, s.queued, s.prefilling, s.decoding,
            s.prompt_tokens, s.cached_prefix_tokens, s.gen_tokens, s.prefill_chunks, s.decode_steps,
            s.peak_batch, s.prefix_hits, s.prefix_entries, s.prefix_evictions,
            s.chunk_hits, s.chunk_entries, s.chunk_reused_tokens,
            s.host_spills, s.host_promotions, s.host_prefix_entries, s.host_chunk_entries,
            s.host_cache_bytes, s.mounted_ikv,
            s.free_swa_pages, s.total_swa_pages, s.free_full_pages, s.total_full_pages,
            s.reserved_swa_pages, s.reserved_full_pages,
            s.cpu_demotions, s.cpu_promotions, s.cpu_decode_tokens,
            s.spec.verify_rounds, s.spec.draft_proposed, s.spec.draft_accepted
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method != "POST" || !matches!(path, "/generate" | "/v1/completions" | "/v1/chat/completions" | "/v1/ikv/mount" | "/v1/ikv/pack") {
        write_http_response(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}\n");
        return;
    }

    const MAX_BODY: usize = 32 << 20;
    let body_bytes = if is_chunked {
        match read_chunked_body(&mut reader, MAX_BODY) {
            Ok(b) => b,
            Err(()) => {
                write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"bad chunked body\"}\n");
                return;
            }
        }
    } else {
        let mut b = vec![0u8; content_len.min(MAX_BODY)];
        if reader.read_exact(&mut b).is_err() {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"short body\"}\n");
            return;
        }
        b
    };
    let body_str = String::from_utf8_lossy(&body_bytes);
    let json = match parse_json(&body_str) {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("{{\"error\":{}}}\n", json_escape(&e));
            write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
            return;
        }
    };

    if path == "/v1/ikv/mount" {
        let Some(p) = json.get("path").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing path\"}\n");
            return;
        };
        let start_tok = json.get("start_tok").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as usize);
        let end_tok = json.get("end_tok").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as usize);
        if start_tok.is_some() != end_tok.is_some() {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"both start_tok and end_tok are required for slice mount\"}\n");
            return;
        }
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.ikv_cmds.push_back(IkvCmd::Mount { path: p.to_string(), start_tok, end_tok, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    if path == "/v1/ikv/pack" {
        let Some(out_path) = json.get("out").or_else(|| json.get("path")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing out path\"}\n");
            return;
        };
        let text = if let Some(t) = json.get("text").and_then(|v| v.as_str()) {
            t.to_string()
        } else if let Some(fp) = json.get("file").and_then(|v| v.as_str()) {
            match std::fs::read_to_string(fp) {
                Ok(s) => s,
                Err(e) => {
                    write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e.to_string())));
                    return;
                }
            }
        } else {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing text or file\"}\n");
            return;
        };
        let label = json.get("label").and_then(|v| v.as_str())
            .or_else(|| json.get("file").and_then(|v| v.as_str()))
            .unwrap_or(out_path).to_string();
        let bos_sink = json.get("bos_sink").and_then(|v| v.as_f64()).map(|x| x.max(0.0) as usize).unwrap_or(crate::ikv::DEFAULT_BOS_SINK);
        let mount = json.get("mount").and_then(|v| v.as_bool()).unwrap_or(true);
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            g.ikv_cmds.push_back(IkvCmd::Pack { text, label, bos_sink, out_path: out_path.to_string(), mount, tx });
            cvar.notify_one();
        }
        match rx.recv() {
            Ok(Ok(body)) => write_http_response(&mut stream, "200 OK", "application/json", &body),
            Ok(Err(e)) => write_http_response(&mut stream, "400 Bad Request", "application/json", &format!("{{\"error\":{}}}\n", json_escape(&e))),
            Err(_) => write_http_response(&mut stream, "500 Internal Server Error", "application/json", "{\"error\":\"scheduler closed\"}\n"),
        }
        return;
    }

    let raw = json.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let req_model = json.get("model").and_then(|v| v.as_str()).unwrap_or(&cfg.model_id).to_string();
    let rc_ctl = parse_reasoning_controls(&json, &cfg.default_effort);
    let stop_seqs = parse_stop_seqs(&json);
    let n_choices = if want_stream {
        1usize
    } else {
        json.get("n").and_then(|v| v.as_f64()).map(|x| (x.max(1.0) as usize).min(cfg.max_batch)).unwrap_or(1)
    };
    let max_new_raw = json.get("max_completion_tokens")
        .or_else(|| json.get("max_tokens"))
        .or_else(|| json.get("max_new"))
        .and_then(|v| v.as_f64())
        .map(|x| x.max(1.0) as usize)
        .unwrap_or(2048);
    let temp = json.get("temperature").or_else(|| json.get("temp"))
        .and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(cfg.default_temp);
    let top_k = json.get("top_k").and_then(|v| v.as_f64()).map(|x| x.max(1.0) as usize).unwrap_or(cfg.default_top_k);
    let top_p = json.get("top_p").and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(cfg.default_top_p);
    let seed = json.get("seed").and_then(|v| v.as_f64()).map(|x| x as u64).unwrap_or(cfg.base_seed.wrapping_add(seed_bump));

    let (prompt_toks, embd_overrides) = if path == "/v1/chat/completions" {
        match render_openai_chat_tokens(
            &json,
            &cfg.default_system,
            &cfg.default_effort,
            &tk,
            cfg.vision.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let msg = format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}\n", json_escape(&e));
                write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
                return;
            }
        }
    } else if let Some(p) = json.get("prompt").and_then(|v| v.as_str()) {
        let prompt_text = if raw { p.to_string() } else { format_chat_prompt(&cfg.default_system, &rc_ctl.effort, p) };
        (tk.encode(&prompt_text, true), Vec::new())
    } else {
        write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing prompt\"}\n");
        return;
    };
    let (max_ctx, max_full_toks) = {
        let g = shared.0.lock().unwrap();
        (g.max_ctx, g.max_full_toks)
    };
    let cap_toks = max_ctx.min(max_full_toks.saturating_sub(2 * KV_BLK));
    if prompt_toks.len() + 2 >= cap_toks {
        let msg = format!(
            "{{\"error\":{{\"message\":\"prompt length {} exceeds context limit {}\",\"type\":\"invalid_request_error\"}}}}\n",
            prompt_toks.len(), cap_toks
        );
        write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
        return;
    }
    let max_new = max_new_raw.min(cap_toks - prompt_toks.len() - 2).max(1);

    // Build optional hard thinking-token budget (`reasoning.max_tokens` / `thinking.budget_tokens`).
    let thinking_budget = rc_ctl.max_thinking_tokens.and_then(|budget| {
        let ts = tk.encode("<|content_thinking|>", true);
        let em = tk.encode("<|end_message|>", true);
        let close = tk.encode("<|end_message|><|message_model|><|content_text|>", true);
        if ts.len() == 1 && em.len() == 1 && !close.is_empty() {
            Some(ThinkingBudget {
                max_tokens: budget,
                think_start_tok: ts[0],
                end_msg_tok: em[0],
                force_close_toks: close,
            })
        } else {
            None
        }
    });

    let mut rxs = Vec::with_capacity(n_choices);
    let mut cancel_flags = Vec::with_capacity(n_choices);
    {
        let (lock, cvar) = &*shared;
        let mut g = lock.lock().unwrap();
        for ci in 0..n_choices {
            let req = ServeReq {
                prompt: prompt_toks.clone(),
                max_new,
                sample: BatchSample { temp, top_k, top_p },
                seed: seed.wrapping_add(ci as u64 * 0x9E37_79B9_7F4A_7C15),
                eos: Some(tk.eos),
            };
            let (tx, rx) = mpsc::channel();
            let cf = Arc::new(std::sync::atomic::AtomicBool::new(false));
            g.incoming.push_back(IncomingReq {
                req,
                thinking_budget: thinking_budget.clone(),
                embd_overrides: embd_overrides.clone(),
                tx,
                cancel_flag: cf.clone(),
            });
            rxs.push(rx);
            cancel_flags.push(cf);
        }
        cvar.notify_one();
    }

    let cmpl_id = format!("chatcmpl-{seed_bump}");
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1700000000);

    if want_stream {
        let rx = rxs.remove(0);
        let cancel_flag = cancel_flags.remove(0);
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if path == "/v1/chat/completions" {
            let mut parser = InklingStreamParser::new(seed_bump);
            let mut sent_role = false;
            let mut tool_count = 0usize;
            let mut reasoning_toks = 0usize;
            let mut emitted_toks = 0usize;
            let mut content_acc = String::new();
            let mut sent_up_to = 0usize;
            let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut hit_stop = false;
            let mut final_out: Option<SeqOutcome> = None;
            let send_delta = |stream: &mut TcpStream, delta_json: &str| -> bool {
                let line = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_json},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&cmpl_id), json_escape(&req_model)
                );
                stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
            };
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(t) => {
                        emitted_toks += 1;
                        let piece = tk.decode_bytes(t);
                        let is_sp = tk.is_special(t) || t == tk.eos;
                        for d in parser.push_token(&piece, is_sp) {
                            match d {
                                StreamDelta::Reasoning(s) => {
                                    reasoning_toks += 1;
                                    if !rc_ctl.include_reasoning { continue; }
                                    let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                    let dj = format!("{{{role_pfx}\"reasoning_content\":{}}}", json_escape(&s));
                                    if !send_delta(&mut stream, &dj) {
                                        cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                }
                                StreamDelta::Content(s) => {
                                    content_acc.push_str(&s);
                                    let emit_end = if !stop_seqs.is_empty() {
                                        if let Some(sp) = find_stop_pos(&content_acc, &stop_seqs) {
                                            hit_stop = true;
                                            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                            sp
                                        } else {
                                            let mut e = content_acc.len().saturating_sub(max_stop_len.saturating_sub(1));
                                            while e > sent_up_to && !content_acc.is_char_boundary(e) { e -= 1; }
                                            e
                                        }
                                    } else {
                                        content_acc.len()
                                    };
                                    if emit_end > sent_up_to {
                                        let emit_s = &content_acc[sent_up_to..emit_end];
                                        sent_up_to = emit_end;
                                        let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                        let dj = format!("{{{role_pfx}\"content\":{}}}", json_escape(emit_s));
                                        if !send_delta(&mut stream, &dj) {
                                            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return;
                                        }
                                    }
                                    if hit_stop { break; }
                                }
                                StreamDelta::ToolCall(tc) => {
                                    let idx = tool_count;
                                    tool_count += 1;
                                    let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                    let dj = format!(
                                        "{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                                        json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                                    );
                                    if !send_delta(&mut stream, &dj) {
                                        cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                        }
                        if hit_stop { break; }
                    }
                    ClientMsg::Done(out) => {
                        final_out = Some(out);
                        break;
                    }
                    ClientMsg::Error(e) => {
                        let line = format!("data: {{\"error\":{{\"message\":{}}}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                }
            }
            if !hit_stop {
                for d in parser.finish() {
                    match d {
                        StreamDelta::Reasoning(s) => {
                            if !rc_ctl.include_reasoning { continue; }
                            let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let dj = format!("{{{role_pfx}\"reasoning_content\":{}}}", json_escape(&s));
                            let _ = send_delta(&mut stream, &dj);
                        }
                        StreamDelta::Content(s) => content_acc.push_str(&s),
                        StreamDelta::ToolCall(tc) => {
                            let idx = tool_count;
                            tool_count += 1;
                            let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let dj = format!(
                                "{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                                json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                            );
                            let _ = send_delta(&mut stream, &dj);
                        }
                    }
                }
                let final_end = if !stop_seqs.is_empty() {
                    if let Some(sp) = find_stop_pos(&content_acc, &stop_seqs) {
                        hit_stop = true;
                        sp
                    } else {
                        content_acc.len()
                    }
                } else {
                    content_acc.len()
                };
                if final_end > sent_up_to {
                    let emit_s = &content_acc[sent_up_to..final_end];
                    let role_pfx = if !sent_role { "\"role\":\"assistant\"," } else { "" };
                    let dj = format!("{{{role_pfx}\"content\":{}}}", json_escape(emit_s));
                    let _ = send_delta(&mut stream, &dj);
                }
            }
            let (p_toks, c_toks, cached_toks, hit_len) = match final_out {
                Some(ref out) => (
                    out.prompt_tokens,
                    out.tokens.len(),
                    out.cached_prefix_tokens,
                    out.tokens.len() >= max_new && out.tokens.last() != Some(&tk.eos),
                ),
                None => (prompt_toks.len(), emitted_toks, 0, false),
            };
            let finish_reason = if hit_stop { "stop" } else if tool_count > 0 { "tool_calls" } else if hit_len { "length" } else { "stop" };
            let total_toks = p_toks + c_toks;
            let end_line = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{p_toks},\"completion_tokens\":{c_toks},\"total_tokens\":{total_toks},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_toks}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{reasoning_toks}}}}}}}\n\ndata: [DONE]\n\n",
                json_escape(&cmpl_id), json_escape(&req_model), json_escape(finish_reason)
            );
            let _ = stream.write_all(end_line.as_bytes());
            let _ = stream.flush();
            return;
        } else {
            let mut text_acc = String::new();
            let mut sent_up_to = 0usize;
            let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut hit_stop = false;
            let mut emitted_toks = 0usize;
            let mut final_out: Option<SeqOutcome> = None;
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(t) => {
                        emitted_toks += 1;
                        if t == tk.eos { continue; }
                        let piece = String::from_utf8_lossy(&tk.decode_bytes(t)).to_string();
                        text_acc.push_str(&piece);
                        let emit_end = if !stop_seqs.is_empty() {
                            if let Some(sp) = find_stop_pos(&text_acc, &stop_seqs) {
                                hit_stop = true;
                                cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                sp
                            } else {
                                let mut e = text_acc.len().saturating_sub(max_stop_len.saturating_sub(1));
                                while e > sent_up_to && !text_acc.is_char_boundary(e) { e -= 1; }
                                e
                            }
                        } else {
                            text_acc.len()
                        };
                        if emit_end > sent_up_to {
                            let emit_s = &text_acc[sent_up_to..emit_end];
                            sent_up_to = emit_end;
                            let line = format!("data: {{\"token\":{t},\"text\":{}}}\n\n", json_escape(emit_s));
                            if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                        if hit_stop { break; }
                    }
                    ClientMsg::Done(out) => {
                        final_out = Some(out);
                        break;
                    }
                    ClientMsg::Error(e) => {
                        let line = format!("data: {{\"error\":{}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                }
            }
            if !hit_stop && text_acc.len() > sent_up_to {
                let emit_end = find_stop_pos(&text_acc, &stop_seqs).unwrap_or(text_acc.len());
                if emit_end > sent_up_to {
                    let line = format!("data: {{\"token\":0,\"text\":{}}}\n\n", json_escape(&text_acc[sent_up_to..emit_end]));
                    let _ = stream.write_all(line.as_bytes());
                }
            }
            let (p_toks, cached_toks, gen_toks) = match final_out {
                Some(ref out) => (out.prompt_tokens, out.cached_prefix_tokens, out.tokens.len()),
                None => (prompt_toks.len(), 0, emitted_toks),
            };
            let line = format!(
                "data: {{\"done\":true,\"prompt_tokens\":{p_toks},\"cached_prefix_tokens\":{cached_toks},\"gen_tokens\":{gen_toks}}}\n\ndata: [DONE]\n\n"
            );
            let _ = stream.write_all(line.as_bytes());
            let _ = stream.flush();
            return;
        }
    } else {
        let mut outcomes: Vec<SeqOutcome> = Vec::with_capacity(n_choices);
        for rx in rxs {
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(_) => {}
                    ClientMsg::Done(outcome) => {
                        outcomes.push(outcome);
                        break;
                    }
                    ClientMsg::Error(e) => {
                        for cf in &cancel_flags {
                            cf.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let body = format!("{{\"error\":{{\"message\":{}}}}}\n", json_escape(&e));
                        write_http_response(&mut stream, "429 Too Many Requests", "application/json", &body);
                        return;
                    }
                }
            }
        }
        if outcomes.is_empty() {
            return;
        }
        let body = if path == "/v1/chat/completions" {
            let mut choices_json = Vec::with_capacity(outcomes.len());
            let mut total_completion = 0usize;
            let mut total_reasoning_toks = 0usize;
            for (ci, outcome) in outcomes.iter().enumerate() {
                let mut parser = InklingStreamParser::new(seed_bump.wrapping_add(ci as u64));
                let mut reasoning = String::new();
                let mut content = String::new();
                let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
                for &t in &outcome.tokens {
                    let piece = tk.decode_bytes(t);
                    let is_sp = tk.is_special(t) || t == tk.eos;
                    for d in parser.push_token(&piece, is_sp) {
                        match d {
                            StreamDelta::Reasoning(s) => {
                                total_reasoning_toks += 1;
                                reasoning.push_str(&s);
                            }
                            StreamDelta::Content(s) => content.push_str(&s),
                            StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                        }
                    }
                }
                for d in parser.finish() {
                    match d {
                        StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                        StreamDelta::Content(s) => content.push_str(&s),
                        StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
                let mut hit_stop = false;
                if !stop_seqs.is_empty() {
                    if let Some(sp) = find_stop_pos(&content, &stop_seqs) {
                        content.truncate(sp);
                        hit_stop = true;
                    }
                }
                let mut msg_fields = vec![format!("\"role\":\"assistant\"")];
                if rc_ctl.include_reasoning && !reasoning.is_empty() {
                    msg_fields.push(format!("\"reasoning_content\":{}", json_escape(&reasoning)));
                }
                if content.is_empty() && !tool_calls.is_empty() {
                    msg_fields.push("\"content\":null".to_string());
                } else {
                    msg_fields.push(format!("\"content\":{}", json_escape(&content)));
                }
                if !tool_calls.is_empty() {
                    let tcs_json: Vec<String> = tool_calls.iter().map(|tc| {
                        format!(
                            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                            json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                        )
                    }).collect();
                    msg_fields.push(format!("\"tool_calls\":[{}]", tcs_json.join(",")));
                }
                let finish_reason = if hit_stop { "stop" } else if !tool_calls.is_empty() { "tool_calls" } else if outcome.tokens.len() >= max_new && outcome.tokens.last() != Some(&tk.eos) { "length" } else { "stop" };
                total_completion += outcome.tokens.len();
                choices_json.push(format!(
                    "{{\"index\":{ci},\"message\":{{{}}},\"finish_reason\":{}}}",
                    msg_fields.join(","), json_escape(finish_reason)
                ));
            }
            let prompt_tokens = outcomes[0].prompt_tokens;
            let cached_tokens = outcomes[0].cached_prefix_tokens;
            let total_toks = prompt_tokens + total_completion;
            format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{total_reasoning_toks}}}}}}}\n",
                json_escape(&cmpl_id), json_escape(&req_model), choices_json.join(","),
                prompt_tokens, total_completion, total_toks, cached_tokens
            )
        } else {
            let outcome = &outcomes[0];
            let bytes: Vec<u8> = outcome.tokens.iter()
                .take_while(|&&t| t != tk.eos)
                .flat_map(|&t| tk.decode_bytes(t))
                .collect();
            let mut text = String::from_utf8_lossy(&bytes).to_string();
            if !stop_seqs.is_empty() {
                if let Some(sp) = find_stop_pos(&text, &stop_seqs) {
                    text.truncate(sp);
                }
            }
            format!(
                "{{\"text\":{},\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"gen_tokens\":{}}}\n",
                json_escape(&text), outcome.prompt_tokens, outcome.cached_prefix_tokens, outcome.tokens.len()
            )
        };
        write_http_response(&mut stream, "200 OK", "application/json", &body);
    }
}

// ============================================================================
// Pure unit tests (allocator/budget/admission/scheduler determinism & invariants)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_rejects_over_capacity_and_max_ctx() {
        // Pool: 45 SWA pages, 64 full pages (2048 total full tokens)
        let tr = AdmissionTracker::new(4, 4096, 256, 45, 64);
        assert!(tr.validate_request(0, 10).is_err());
        assert!(tr.validate_request(3000, 2000).is_err()); // > max_ctx
        assert!(tr.validate_request(1500, 600).is_err());  // 2100 -> 66 full pages > 64
        assert!(tr.validate_request(512, 128).is_ok());    // 640 -> 20 pages <= 45, 64
    }

    #[test]
    fn admission_strict_no_overcommit_tracks_unallocated_reservations() {
        // Pool has 40 full pages and 40 SWA pages; chunk=256.
        let tr = AdmissionTracker::new(4, 4096, 256, 40, 40);
        // Active seq 0 needs 30 full + 30 SWA pages total, but has only allocated 2 of each so far.
        let active = vec![ActiveDemand {
            prompt_len: 64,
            max_new: 896, // total 960 -> 30 pages
            is_prefilling: false,
            held_swa: 2,
            held_full: 2,
            needs_cow_tail: false,
        }];
        // Free pool currently has 38 SWA and 38 full pages, of which 28 are already reserved by seq 0 -> only 10 available!
        assert_eq!(tr.reserved_remaining(&active), (28, 28));
        // Seq 1 needing 12 pages MUST be blocked even though 38 > 12 raw free pages!
        assert!(!tr.can_admit(&active, 38, 38, 64, 320, 0, 0, false));
        // Seq 1 needing 10 pages (320 tokens) fits exactly!
        assert!(tr.can_admit(&active, 38, 38, 64, 256, 0, 0, false));
        // With 4 shared cached prefix pages, seq 1 needing 14 total pages (10 net new) fits!
        assert!(tr.can_admit(&active, 38, 38, 128, 320, 4, 4, false));
        // Unaligned shared prefix requires +1 COW tail page -> 11 net new > 10 -> blocked!
        assert!(!tr.can_admit(&active, 38, 38, 128, 320, 4, 4, true));
    }

    #[test]
    fn scheduler_interleaving_caps_prefill_between_decodes() {
        let mut tr = AdmissionTracker::new(4, 4096, 256, 128, 512);
        assert_eq!(tr.pick_prefill(false, false), None);
        // Only prefilling -> prefill
        assert_eq!(tr.pick_prefill(true, false), Some(true));
        tr.last_was_prefill = true;
        // Both prefilling and decoding after a prefill -> MUST decode next!
        assert_eq!(tr.pick_prefill(true, true), Some(false));
        tr.last_was_prefill = false;
        // After decode -> allowed 1 prefill chunk again
        assert_eq!(tr.pick_prefill(true, true), Some(true));
        tr.last_was_prefill = true;
        // Never two prefill chunks back-to-back while a sequence is decoding
        assert_eq!(tr.pick_prefill(true, true), Some(false));
    }

    #[test]
    fn deterministic_fcfs_simulation_and_no_starvation() {
        // Pure simulation of 12 mixed requests through AdmissionTracker + FIFO freelist:
        // verifies determinism, zero pool exhaustion, strict FCFS admission, and zero starvation.
        use crate::paged::PageFreelist;

        fn simulate(seed: u64) -> (Vec<u64>, usize, usize) {
            let mut tr = AdmissionTracker::new(4, 4096, 128, 80, 120);
            let mut swa_fl = PageFreelist::new(80);
            let mut full_fl = PageFreelist::new(120);
            let mut rng = seed;
            let mut next = || {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (rng >> 32) as usize
            };
            let mut q: VecDeque<(u64, usize, usize)> = (1..=12).map(|id| {
                let plen = 32 + (next() % 280);
                let max_new = 8 + (next() % 96);
                tr.validate_request(plen, max_new).unwrap();
                (id as u64, plen, max_new)
            }).collect();

            struct SimSeq { id: u64, plen: usize, max_new: usize, pos: usize, gen: usize, swa: Vec<u32>, full: Vec<u32> }
            let mut active: Vec<SimSeq> = Vec::new();
            let mut done_order = Vec::new();
            let mut steps = 0usize;
            let mut max_consec_prefill_with_dec = 0usize;
            let mut consec = 0usize;

            while !q.is_empty() || !active.is_empty() {
                // FCFS admission
                while let Some(&(id, plen, max_new)) = q.front() {
                    let demands: Vec<ActiveDemand> = active.iter().map(|a| ActiveDemand {
                        prompt_len: a.plen, max_new: a.max_new, is_prefilling: a.pos < a.plen,
                        held_swa: a.swa.len(), held_full: a.full.len(), needs_cow_tail: false,
                    }).collect();
                    if !tr.can_admit(&demands, swa_fl.free_count(), full_fl.free_count(), plen, max_new, 0, 0, false) {
                        break;
                    }
                    q.pop_front();
                    active.push(SimSeq { id, plen, max_new, pos: 0, gen: 0, swa: Vec::new(), full: Vec::new() });
                }

                let has_pf = active.iter().any(|a| a.pos < a.plen);
                let has_dec = active.iter().any(|a| a.pos >= a.plen);
                let do_pf = tr.pick_prefill(has_pf, has_dec).unwrap();
                if do_pf {
                    if has_dec { consec += 1; max_consec_prefill_with_dec = max_consec_prefill_with_dec.max(consec); }
                    tr.last_was_prefill = true;
                    let mut budget = tr.chunk;
                    for a in &mut active {
                        if a.pos >= a.plen || budget == 0 { continue; }
                        let take = (a.plen - a.pos).min(budget);
                        let end = a.pos + take;
                        let need_full = end.div_ceil(KV_BLK);
                        while a.full.len() < need_full { a.full.push(full_fl.alloc()); }
                        let need_swa = end.div_ceil(KV_BLK).min(swa_pages(tr.chunk));
                        while a.swa.len() < need_swa { a.swa.push(swa_fl.alloc()); }
                        a.pos = end;
                        if a.pos == a.plen { a.gen = 1; }
                        budget -= take;
                    }
                } else {
                    consec = 0;
                    tr.last_was_prefill = false;
                    for a in &mut active {
                        if a.pos < a.plen { continue; }
                        a.pos += 1;
                        a.gen += 1;
                        let need_full = a.pos.div_ceil(KV_BLK);
                        while a.full.len() < need_full { a.full.push(full_fl.alloc()); }
                        let need_swa = a.pos.div_ceil(KV_BLK).min(crate::paged::SWA_PAGES);
                        while a.swa.len() < need_swa { a.swa.push(swa_fl.alloc()); }
                    }
                }
                // Release finished sequences
                let mut i = 0;
                while i < active.len() {
                    if active[i].gen >= active[i].max_new {
                        let a = active.remove(i);
                        for p in a.swa { swa_fl.release(p); }
                        for p in a.full { full_fl.release(p); }
                        done_order.push(a.id);
                    } else {
                        i += 1;
                    }
                }
                steps += 1;
                assert!(steps < 5000, "scheduler starved");
            }
            assert_eq!(swa_fl.live(), 0, "SWA page leak");
            assert_eq!(full_fl.live(), 0, "full page leak");
            assert_eq!(done_order.len(), 12);
            (done_order, steps, max_consec_prefill_with_dec)
        }

        let r1 = simulate(0xdeadbeef);
        let r2 = simulate(0xdeadbeef);
        assert_eq!(r1, r2, "scheduler must be 100% deterministic");
        assert!(r1.2 <= 1, "at most 1 prefill chunk between decode steps, saw {}", r1.2);
    }

    #[test]
    fn chunk_cache_nope_match_and_replay_boundary() {
        // Boundary math: only pages strictly > EXT (1024) behind prompt_len are reused without SWA.
        assert_eq!(nope_replay_start(512, 512), 0);
        assert_eq!(nope_replay_start(1024, 1024), 0);
        assert_eq!(nope_replay_start(1055, 1024), 0); // 1055 - 1024 = 31 < 32
        assert_eq!(nope_replay_start(1056, 1024), 32); // 1 full page reused, 1024 replayed
        assert_eq!(nope_replay_start(1280, 256), 256); // entire 256-tok chunk reused, 1024-tok suffix replayed
        assert_eq!(nope_replay_start(1280, 128), 128); // capped by matched_chunk_tokens
        assert_eq!(nope_replay_start(1536, 1152), 512); // 512 reused (16 full pages), 1024 replayed

        // Multi-chunk greedy matching with arbitrary chunk order ([B, A] + suffix).
        let mut cc = ChunkCache::new();
        let a: Vec<u32> = (0..256).map(|i| 1000 + i).collect();
        let b: Vec<u32> = (0..128).map(|i| 2000 + i).collect();
        cc.chunks.push(NopeChunkEntry { tokens: a.clone(), full_pids: (10..18).collect(), last_used: 1 });
        cc.chunks.push(NopeChunkEntry { tokens: b.clone(), full_pids: (20..24).collect(), last_used: 2 });

        // Prompt <= EXT -> None (no page sits outside the 1024-token SWA window).
        let mut short = b.clone();
        short.extend_from_slice(&a);
        assert!(cc.match_nope_chunks(&short).is_none());

        // Prompt [B (128), A (256), suffix (1024)] = 1408 tokens -> matches B + A = 384 tokens!
        // frontier_lo = (1408 - 1024)/32*32 = 384 -> all 384 tokens (12 full pages) reused!
        let mut long = b.clone();
        long.extend_from_slice(&a);
        long.extend((0..1024).map(|i| 3000 + i));
        let m = cc.match_nope_chunks(&long).expect("should match [B, A]");
        assert_eq!(m.chunk_indices, vec![1, 0]);
        assert_eq!(m.replay_start, 384);
    }

    #[test]
    fn admission_sums_concurrent_prefill_swa_slack() {
        // Two sequences both prefilling prompts > EXT (e.g. 1280 tok, chunk=256) each need
        // prefill_swa_extra(1280, 256) = swa_pages(256) - seq_page_demand(1280).0 = 41 - 34 = 7.
        // Concurrent prefill must sum slack (14), NOT take max (7).
        let tr = AdmissionTracker::new(4, 2048, 256, 200, 200);
        let extra = AdmissionTracker::prefill_swa_extra(1280, 256);
        assert!(extra > 0, "expected positive prefill SWA slack");
        let (swa_d, full_d) = seq_page_demand(1280 + 16);
        let active = [ActiveDemand {
            prompt_len: 1280, max_new: 16, is_prefilling: true,
            held_swa: 0, held_full: 0, needs_cow_tail: false,
        }];
        let (res_swa, _) = tr.reserved_remaining(&active);
        assert_eq!(res_swa, swa_d + extra);
        // Only enough SWA pages for 2*swa_d + 1*extra -> MUST reject second concurrent prefill!
        assert!(!tr.can_admit(&active, 2 * swa_d + extra, 2 * full_d, 1280, 16, 0, 0, false));
        // Enough SWA pages for 2*swa_d + 2*extra -> MUST admit!
        assert!(tr.can_admit(&active, 2 * swa_d + 2 * extra, 2 * full_d, 1280, 16, 0, 0, false));
    }

    #[test]
    fn chunk_cache_swap_remove_eviction_keeps_protected_entry_across_rebuilds() {
        // Put the protected entry at the tail of `prefixes` (index 2). When index 0 is evicted via
        // `swap_remove`, the protected entry moves to index 0. Re-finding the protected entry on
        // every iteration (as `try_admit_fcfs` does) guarantees the second eviction removes the
        // remaining unprotected entry instead of the moved protected entry.
        let mut cc = ChunkCache::new();
        let p0 = vec![10u32; 32];
        let p1 = vec![20u32; 32];
        let p_keep = vec![30u32; 32];
        cc.prefixes.push(PrefixEntry {
            tokens: p0, full_pids: vec![0], swa_pids: vec![(0, 0)],
            cs_seam: Vec::new(), first_logits: None, parent_prompt_len: None, last_used: 1,
        });
        cc.prefixes.push(PrefixEntry {
            tokens: p1, full_pids: vec![1], swa_pids: vec![(0, 1)],
            cs_seam: Vec::new(), first_logits: None, parent_prompt_len: None, last_used: 2,
        });
        cc.prefixes.push(PrefixEntry {
            tokens: p_keep.clone(), full_pids: vec![2], swa_pids: vec![(0, 2)],
            cs_seam: Vec::new(), first_logits: Some((vec![1.0, 2.0], 0, 0)), parent_prompt_len: None, last_used: 3,
        });

        let mut query = p_keep.clone();
        query.push(99);
        for _ in 0..2 {
            let pm = cc.find_prefix(&query, 0, 0).expect("protected entry must still match");
            let victim = cc.pick_lru_evict(&[pm.0], &[], |_, _| 1).expect("unprotected victim");
            assert!(!victim.0);
            let removed = cc.prefixes.swap_remove(victim.1);
            assert_ne!(removed.tokens, p_keep, "must never evict the protected tail entry after swap_remove");
        }
        assert_eq!(cc.prefixes.len(), 1);
        assert_eq!(cc.prefixes[0].tokens, p_keep);
        assert!(cc.pick_lru_evict(&[0], &[], |_, _| 1).is_none());
    }

    #[test]
    fn greedy_argmax_tie_breaks_to_lowest_index() {
        // Must match GPU `k_argmax_b1`/`k_argmax_b2` (`>` comparison -> lowest index wins ties).
        assert_eq!(ChunkCache::argmax_low_tie(&[1.0, 5.0, 5.0, 2.0]), 1);
        assert_eq!(ChunkCache::argmax_low_tie(&[f32::NEG_INFINITY, 0.0, 0.0]), 1);
        assert_eq!(ChunkCache::argmax_low_tie(&[3.0, 3.0, 3.0]), 0);
    }

    #[test]
    fn openai_chat_template_renders_tools_and_multiturn_tool_calls() {
        let req = r#"{
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "bash", "description": "run cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}],
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "List files"},
                {"role": "assistant", "reasoning_content": "Let me run ls", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"z\":1,\"a\":\"ls\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "README.md\n"}
            ]
        }"#;
        let v = parse_json(req).unwrap();
        let rendered = render_openai_chat_prompt(&v, "", "high").unwrap();
        assert!(rendered.starts_with("<|message_system|>tool_declare<|content_xml|>"));
        assert!(rendered.contains("\"name\":\"bash\""));
        assert!(rendered.contains("<|message_system|><|content_text|>Be brief.<|end_message|>"));
        assert!(rendered.contains("<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"));
        assert!(rendered.contains("<|message_model|><|content_thinking|>Let me run ls<|end_message|>"));
        assert!(rendered.contains("<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"a\":\"ls\",\"z\":1}}<|end_message|><|content_model_end_sampling|>"));
        assert!(rendered.contains("<|message_tool|>bash<|content_text|>README.md\n<|end_message|>"));
    }

    #[test]
    fn inkling_stream_parser_splits_thinking_tool_calls_and_text() {
        let mut p = InklingStreamParser::new(7);
        let tokens: &[(&[u8], bool)] = &[
            (b"<|message_model|>", true),
            (b"<|content_thinking|>", true),
            (b"Checking ", false),
            (b"dir.", false),
            (b"<|end_message|>", true),
            (b"<|message_model|>", true),
            (b"bash", false),
            (b"<|content_invoke_tool_json|>", true),
            (b"{\"name\":\"bash\",\"args\":{\"cmd\":\"ls\"}}", false),
            (b"<|end_message|>", true),
            (b"<|message_model|>", true),
            (b"<|content_text|>", true),
            (b"Done!", false),
            (b"<|end_message|>", true),
            (b"<|content_model_end_sampling|>", true),
        ];
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tcs = Vec::new();
        for &(b, sp) in tokens {
            for d in p.push_token(b, sp) {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                    StreamDelta::ToolCall(tc) => tcs.push(tc),
                }
            }
        }
        assert_eq!(reasoning, "Checking dir.");
        assert_eq!(content, "Done!");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "bash");
        assert_eq!(tcs[0].arguments, "{\"cmd\":\"ls\"}");
    }

    #[test]
    fn host_spill_cache_budget_lru_evicts_unpinned_and_protects_ikv() {
        let mut cc = ChunkCache::new();
        // Tight host budget: 2048 bytes total.
        cc.set_host_budget_bytes(2048);

        // Pin an `.ikv` cartridge (800 bytes) — must survive transient spill evictions!
        let ikv_toks: Vec<u32> = (0..32).map(|i| 500 + i).collect();
        let ikv_pages = vec![vec![7u8; 672]]; // 672 + 128 = 800 B
        assert!(cc.insert_host_chunk(ikv_toks.clone(), ikv_pages, "doc.ikv".into(), true));
        assert_eq!(cc.mounted_ikv, 1);

        // Insert two unpinned spilled chunks (each 600 B): 800 + 600 + 600 = 2000 <= 2048.
        let c1_toks: Vec<u32> = (0..32).map(|i| 1000 + i).collect();
        let c2_toks: Vec<u32> = (0..32).map(|i| 2000 + i).collect();
        assert!(cc.insert_host_chunk(c1_toks.clone(), vec![vec![1u8; 472]], "".into(), false));
        assert!(cc.insert_host_chunk(c2_toks.clone(), vec![vec![2u8; 472]], "".into(), false));
        assert_eq!(cc.host_chunks.len(), 3);

        // Insert a third unpinned chunk (600 B) -> must evict LRU unpinned `c1` (NOT pinned `doc.ikv`!).
        let c3_toks: Vec<u32> = (0..32).map(|i| 3000 + i).collect();
        assert!(cc.insert_host_chunk(c3_toks.clone(), vec![vec![3u8; 472]], "".into(), false));
        assert!(cc.host_used_bytes <= 2048);
        assert!(cc.host_chunks.iter().any(|c| c.tokens == ikv_toks), "pinned .ikv must never be evicted by transient spill");
        assert!(!cc.host_chunks.iter().any(|c| c.tokens == c1_toks), "LRU unpinned chunk should have been evicted");
        assert!(cc.host_chunks.iter().any(|c| c.tokens == c2_toks));
        assert!(cc.host_chunks.iter().any(|c| c.tokens == c3_toks));
    }

    #[test]
    fn cross_user_nope_span_matcher_finds_unaligned_and_multi_file_matches() {
        let mut cc = ChunkCache::new();
        // User A's cached prefix has 47-token private system prompt + File X (256 tok) + suffix (128 tok).
        let file_x: Vec<u32> = (0..256).map(|i| 10_000 + i).collect();
        let file_y: Vec<u32> = (0..192).map(|i| 20_000 + i).collect();
        let mut user_a = (0..47).map(|i| 100 + i).collect::<Vec<u32>>();
        user_a.extend_from_slice(&file_x);
        user_a.extend((0..145).map(|i| 300 + i)); // total 448 = 14 * 32
        cc.prefixes.push(PrefixEntry {
            tokens: user_a,
            full_pids: (0..14).collect(),
            swa_pids: Vec::new(),
            cs_seam: Vec::new(),
            first_logits: None,
            parent_prompt_len: None,
            last_used: 1,
        });
        // Mounted `.ikv` cartridge in Host RAM for File Y (192 tok = 6 * 32).
        cc.insert_host_chunk(file_y.clone(), vec![vec![0u8; 64]; 6], "file_y.ikv".into(), true);

        // User B has a DIFFERENT 83-token private system prompt + File X (at unaligned offset 83!)
        // + 37-token glue + File Y (at unaligned offset 376!) + 1024-token trailing turn!
        let mut user_b = (0..83).map(|i| 500 + i).collect::<Vec<u32>>();
        user_b.extend_from_slice(&file_x);
        user_b.extend((0..37).map(|i| 700 + i));
        user_b.extend_from_slice(&file_y);
        user_b.extend((0..1024).map(|i| 900 + i));

        let spans = cc.match_nope_spans(&user_b, 0, EXT);
        assert_eq!(spans.len(), 2, "expected both File X (from User A) and File Y (from .ikv) to match: {spans:?}");
        assert_eq!(spans[0], StitchedSpan { src: NopeSourceRef::GpuPrefix(0), src_off: 47, dst_off: 83, len: 256 });
        assert_eq!(spans[1], StitchedSpan { src: NopeSourceRef::HostChunk(0), src_off: 0, dst_off: 83 + 256 + 37, len: 192 });
    }

    #[test]
    fn reasoning_controls_parse_openai_openrouter_anthropic_and_vllm() {
        // Default fallback
        let v = parse_json(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert_eq!(
            parse_reasoning_controls(&v, "low"),
            ReasoningControls { effort: "0.2".into(), max_thinking_tokens: None, include_reasoning: true }
        );

        // OpenAI `reasoning_effort` + `max_thinking_tokens`
        let v = parse_json(r#"{"reasoning_effort":"xhigh","max_thinking_tokens":128}"#).unwrap();
        assert_eq!(
            parse_reasoning_controls(&v, "low"),
            ReasoningControls { effort: "0.99".into(), max_thinking_tokens: Some(128), include_reasoning: true }
        );

        // OpenRouter / Responses `reasoning: {effort, max_tokens, exclude}`
        let v = parse_json(r#"{"reasoning":{"effort":"medium","max_tokens":64,"exclude":true}}"#).unwrap();
        assert_eq!(
            parse_reasoning_controls(&v, "low"),
            ReasoningControls { effort: "0.7".into(), max_thinking_tokens: Some(64), include_reasoning: false }
        );

        // Anthropic `thinking: {type: "enabled", budget_tokens: 256}` & `{type: "disabled"}`
        let v = parse_json(r#"{"thinking":{"type":"enabled","budget_tokens":256}}"#).unwrap();
        assert_eq!(
            parse_reasoning_controls(&v, "high"),
            ReasoningControls { effort: "0.9".into(), max_thinking_tokens: Some(256), include_reasoning: true }
        );
        let v = parse_json(r#"{"reasoning_effort":"high","thinking":{"type":"disabled"}}"#).unwrap();
        assert_eq!(
            parse_reasoning_controls(&v, "high"),
            ReasoningControls { effort: "0".into(), max_thinking_tokens: None, include_reasoning: true }
        );

        // vLLM `chat_template_kwargs.enable_thinking = false` and numeric effort
        let v = parse_json(r#"{"chat_template_kwargs":{"enable_thinking":false}}"#).unwrap();
        assert_eq!(parse_reasoning_controls(&v, "high").effort, "0");
        let v = parse_json(r#"{"reasoning_effort":0.35,"include_reasoning":false}"#).unwrap();
        assert_eq!(
            parse_reasoning_controls(&v, "high"),
            ReasoningControls { effort: "0.35".into(), max_thinking_tokens: None, include_reasoning: false }
        );
    }

    #[test]
    fn thinking_budget_state_tracks_channels_and_near_limit() {
        let cfg = ThinkingBudget {
            max_tokens: 3,
            think_start_tok: 100,
            end_msg_tok: 101,
            force_close_toks: vec![101, 102, 103],
        };
        let mut st = ThinkingBudgetState::from_opt(Some(cfg)).unwrap();
        assert!(!st.near_limit());
        assert!(!st.observe(50)); // outside thinking
        assert!(!st.observe(100)); // enter thinking
        assert!(!st.near_limit());
        assert!(!st.observe(10)); // 1/3
        assert!(!st.near_limit());
        assert!(!st.observe(11)); // 2/3 -> next token hits budget
        assert!(st.near_limit());
        assert!(st.observe(12));  // 3/3 -> trigger force-close!
        assert!(!st.observe(101)); // exit thinking
        assert!(!st.near_limit());
    }

    #[test]
    fn stop_seqs_and_multimodal_image_rejection() {
        let v = parse_json(r#"{"stop":["END","\n\n"]}"#).unwrap();
        let stops = parse_stop_seqs(&v);
        assert_eq!(stops, vec!["END".to_string(), "\n\n".to_string()]);
        assert_eq!(find_stop_pos("hello\n\nworld END", &stops), Some(5));
        assert_eq!(find_stop_pos("hello world", &stops), None);

        let img_req = parse_json(r#"{
            "messages": [{"role":"user","content":[{"type":"text","text":"what is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}]
        }"#).unwrap();
        let err = render_openai_chat_prompt(&img_req, "", "low").unwrap_err();
        assert!(err.contains("mmproj") || err.contains("image"), "unexpected error: {err}");

        let dis_req = parse_json(r#"{
            "thinking": {"type": "disabled"},
            "messages": [{"role":"user","content":"hi"}]
        }"#).unwrap();
        let p = render_openai_chat_prompt(&dis_req, "", "high").unwrap();
        assert!(p.contains("Thinking effort level: 0<|end_message|>"));
    }
}
