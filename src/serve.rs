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
use crate::engine::{BatchSample, Engine, PackedSeg, EXT, MVB_NT};
use crate::multistream::{json_escape, parse_json, JVal};
use crate::paged::{seq_page_demand, swa_pages, INVALID, KV_BLK};
use crate::sampler::Sampler;
use crate::specdec::{propose_ngram, verify_greedy, verify_rejection_deterministic, SpecCfg, SpecStats};
use crate::tokenizer::Tokenizer;

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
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

struct PrefixEntry {
    tokens: Vec<u32>,
    full_pids: Vec<u32>,
    swa_pids: Vec<(usize, u32)>,
    cs_seam: Vec<u8>,
    /// Cached final-token logits + (loop_cd_bits, loop_cd_pass) for exact full-prompt hits.
    first_logits: Option<(Vec<f32>, u32, usize)>,
    last_used: u64,
}

/// Position-independent NoPE chunk entry: pins ONLY the 8 full-attention pages (zero SWA pages).
struct NopeChunkEntry {
    tokens: Vec<u32>,
    full_pids: Vec<u32>,
    last_used: u64,
}

struct NopeChunkMatch {
    chunk_indices: Vec<usize>,
    replay_start: usize,
}

struct ChunkCache {
    prefixes: Vec<PrefixEntry>,
    chunks: Vec<NopeChunkEntry>,
    clock: u64,
    evictions: usize,
}

impl ChunkCache {
    fn new() -> ChunkCache {
        ChunkCache { prefixes: Vec::new(), chunks: Vec::new(), clock: 0, evictions: 0 }
    }

    /// Exact-prefix match (special case: chunk starts at pos 0 with matching predecessor -> bit-exact,
    /// zero replay). Matches either a strict prefix (`len < prompt.len()`) or an exact full-prompt hit
    /// when `first_logits` matches the engine's current `--loop-cd` settings.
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

    /// Greedily match a contiguous sequence of cached NoPE full-slot chunks from offset 0 of `prompt`.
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

    fn touch_prefix(&mut self, idx: usize) {
        self.clock += 1;
        self.prefixes[idx].last_used = self.clock;
    }

    fn touch_chunk(&mut self, idx: usize) {
        self.clock += 1;
        self.chunks[idx].last_used = self.clock;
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
    fn pick_lru_evict<F>(&self, skip_prefix: Option<usize>, skip_chunks: &[usize], mut pid_refs: F) -> Option<(bool, usize)>
    where
        F: FnMut(usize, u32) -> u32,
    {
        if self.prefixes.is_empty() && self.chunks.is_empty() { return None; }
        let mut best_freeing: Option<(bool, usize, u64)> = None;
        let mut best_any: Option<(bool, usize, u64)> = None;
        for (i, e) in self.prefixes.iter().enumerate() {
            if skip_prefix == Some(i) { continue; }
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

    /// Evict the least-recently-used cache entry across both prefix and NoPE chunk entries
    /// (skipping protected indices), preferring entries that actually free at least one page (`refs == 1`).
    fn evict_one_lru(&mut self, eng: &Engine, skip_prefix: Option<usize>, skip_chunks: &[usize]) -> bool {
        let victim = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().expect("paged pool");
            self.pick_lru_evict(skip_prefix, skip_chunks, |kind, pid| p.pid_refs(kind, pid))
        };
        let Some((is_chunk, idx)) = victim else { return false };
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().expect("paged pool");
        if is_chunk {
            let c = self.chunks.swap_remove(idx);
            for &pid in &c.full_pids { p.unpin_pid(1, pid); }
        } else {
            let e = self.prefixes.swap_remove(idx);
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
    }
}

// ============================================================================
// PagedBatchEngine (Phases 3c + 3d)
// ============================================================================

struct QueuedReq {
    id: u64,
    req: ServeReq,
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
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<(CpuStreamState, Vec<u32>, bool)>>,
}

/// Multi-stream paged serving engine with FCFS no-overcommit scheduler, packed prefill,
/// GPU sampling, Phase 3d `ChunkCache` (exact-prefix sharing + COW + NoPE full-slot chunks),
/// and optional dynamic CPU↔GPU decode demotion/promotion for prefill/decode asymmetry.
pub struct PagedBatchEngine<'a> {
    pub eng: &'a Engine,
    tracker: AdmissionTracker,
    prefix_sharing: bool,
    chunk_reuse: bool,
    cpu_offload: bool,
    prefill_demote_thresh: usize,
    cpu_model: Option<Arc<CpuModel>>,
    cpu_worker: Option<CpuOffloadWorker>,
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
            cpu_offload: false,
            prefill_demote_thresh: 256,
            cpu_model: None,
            cpu_worker: None,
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

    /// Enqueue a new generation request (FCFS). Rejects immediately with `Err` if the request's
    /// total demand (`prompt + max_new`) exceeds `max_ctx` or the pool capacity (no overcommit).
    pub fn admit(&mut self, req: ServeReq) -> Result<u64, String> {
        if let Err(e) = self.tracker.validate_request(req.prompt.len(), req.max_new) {
            self.stats.rejected += 1;
            return Err(e);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.queue.push_back(QueuedReq { id, req });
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
        self.capture_prefix_from_slot(slot, tokens, first_logits);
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
        !self.queue.is_empty() || !self.active.is_empty() || self.cpu_worker.is_some()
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
        if !self.cpu_offload || prefill_tokens < self.prefill_demote_thresh || self.cpu_worker.is_some() {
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
            stop,
            handle: Some(handle),
        });
        self.stats.cpu_demotions += 1;
    }

    /// Promote the background CPU-decoding stream right back onto the GPU whenever no long prefill
    /// is pending and a GPU stream slot is free (keeps the GPU saturated at peak tok/s!).
    fn try_promote_from_cpu(&mut self, ev: &mut StepEvent) {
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

        let mut cw = self.cpu_worker.take().unwrap();
        cw.stop.store(true, Ordering::Release);
        let (st, extra, finished) = cw.handle.take().unwrap().join().expect("cpu decode worker panicked");

        let mut output = cw.prev_output;
        for &tok in &extra {
            output.push(tok);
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

        // Ensure GPU paged pool has room for the promoted stream's pages (evict LRU cache if needed).
        let need_swa = st.swa_pages.len();
        let need_full = st.full_pages.len();
        loop {
            let (fs, ff) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                (p.free_pages(0), p.free_pages(1))
            };
            if fs >= need_swa && ff >= need_full {
                break;
            }
            if !self.chunk_cache.evict_one_lru(self.eng, None, &[]) {
                break;
            }
            self.stats.prefix_evictions += 1;
        }

        let slot = self.free_slots.pop_front().expect("promote requires free GPU slot");
        self.eng.promote_stream_to_gpu(slot, &st);
        self.eng.set_tokens_on(slot, st.n_pos, &[st.next_tok]);
        self.eng.set_stream_rng(slot, cw.seed.wrapping_add(output.len() as u64 * 0x9E37_79B9_7F4A_7C15));
        self.active.push(ActiveSeq {
            id: cw.id,
            slot,
            state: SeqState::Decoding,
            prompt: cw.prompt,
            max_new: cw.max_new,
            sample: cw.sample,
            seed: cw.seed,
            eos: cw.eos,
            n_past: st.n_pos,
            cached_prefix_tokens: cw.cached_prefix_tokens,
            needs_cow_tail: false,
            output,
            cache_split_at: None,
            swa_min_kpos: st.swa_min_kpos,
        });
        self.stats.cpu_promotions += 1;
    }

    /// Execute one scheduler step:
    /// 1. Admit FCFS requests while slots and page budget allow (evicting LRU cache entries if needed).
    /// 2. Promote any CPU-offloaded decode stream back to the GPU when no long prefill blocks it.
    /// 3. Run either ONE packed/chunked prefill step (demoting a GPU decode stream to CPU concurrently
    ///    if the prefill is long and `--cpu-offload` is enabled) OR ONE batched decode step.
    pub fn step(&mut self) -> StepEvent {
        let mut admit_ev = StepEvent::default();
        self.try_admit_fcfs(&mut admit_ev);
        self.try_promote_from_cpu(&mut admit_ev);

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

    fn try_admit_fcfs(&mut self, ev: &mut StepEvent) {
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        while !self.queue.is_empty() && !self.free_slots.is_empty() {
            let fits = loop {
                // Recompute cache matches & shared-page credits on EVERY iteration so `swap_remove`
                // during eviction can never leave `skip_p`/`skip_c` or shared-page counts stale.
                let head = self.queue.front().unwrap();
                let pm = if self.prefix_sharing {
                    self.chunk_cache.find_prefix(&head.req.prompt, cd_bits, cd_pass)
                } else { None };
                let cm = if pm.is_none() && self.chunk_reuse {
                    self.chunk_cache.match_nope_chunks(&head.req.prompt)
                } else { None };
                let (shared_swa, shared_full, cow_tail) = if let Some((idx, _)) = pm {
                    let e = &self.chunk_cache.prefixes[idx];
                    (e.swa_pids.len(), e.full_pids.len(), e.tokens.len() % KV_BLK != 0)
                } else if let Some(ref nm) = cm {
                    (0, nm.replay_start / KV_BLK, false)
                } else { (0, 0, false) };

                let demands = self.active_demands();
                let (free_swa, free_full) = {
                    let pg = self.eng.paged.borrow();
                    let p = pg.as_ref().unwrap();
                    (p.free_pages(0), p.free_pages(1))
                };
                if self.tracker.can_admit(
                    &demands, free_swa, free_full,
                    head.req.prompt.len(), head.req.max_new,
                    shared_swa, shared_full, cow_tail,
                ) {
                    break true;
                }
                // Evict unreferenced LRU cache entries before blocking FCFS admission.
                let skip_p = pm.map(|(idx, _)| idx);
                let skip_c: &[usize] = cm.as_ref().map_or(&[], |m| &m.chunk_indices);
                if !self.chunk_cache.evict_one_lru(self.eng, skip_p, skip_c) {
                    break false;
                }
            };
            if !fits { break; }

            let q = self.queue.pop_front().unwrap();
            let slot = self.free_slots.pop_front().unwrap();
            self.eng.reset_stream(slot);
            self.eng.set_stream_rng(slot, q.req.seed);

            // Re-check cache match right before attaching.
            let pm2 = if self.prefix_sharing {
                self.chunk_cache.find_prefix(&q.req.prompt, cd_bits, cd_pass)
            } else { None };
            let cm2 = if pm2.is_none() && self.chunk_reuse {
                self.chunk_cache.match_nope_chunks(&q.req.prompt)
            } else { None };

            if let Some((idx, exact)) = pm2 {
                self.attach_cached_prefix(q, slot, idx, exact, ev);
            } else if let Some(nm) = cm2 {
                self.attach_nope_chunks(q, slot, nm);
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
                });
            }
            self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
        }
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
            };
            self.stats.gen_tokens += 1;
            let hit_eos = seq.eos == Some(first_tok);
            seq.output.push(first_tok);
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
            });
        }
    }

    /// Snapshot and pin `slot`'s full-attention pages, live SWA window pages, and 48-slot conv seam
    /// at its current `n_pos == tokens.len()` into `ChunkCache` (exact-prefix entry).
    fn capture_prefix_from_slot(&mut self, slot: usize, tokens: &[u32], first_logits: Option<(Vec<f32>, u32, usize)>) {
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
            let swa_lo = plen.saturating_sub(EXT) / KV_BLK;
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
            let p_a = &self.active[ai].prompt;
            // Compare against other fresh active sequences and queued requests.
            let others = self.active.iter().enumerate()
                .filter(|&(j, b)| j != ai && b.state == SeqState::Prefilling && b.n_past == 0)
                .map(|(_, b)| b.prompt.as_slice())
                .chain(self.queue.iter().map(|q| q.req.prompt.as_slice()));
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
                if let Some((cidx, exact)) = self.chunk_cache.find_prefix(&self.active[i].prompt, cd_bits, cd_pass) {
                    let a = self.active.remove(i);
                    let q = QueuedReq {
                        id: a.id,
                        req: ServeReq {
                            prompt: a.prompt, max_new: a.max_new, sample: a.sample, seed: a.seed, eos: a.eos,
                        },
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

        self.eng.ensure_batch(total_t);
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        let captured_logits = if self.prefix_sharing && want_count > 0 {
            Some(self.eng.prefill_packed_with_logits(&segs))
        } else {
            self.eng.prefill_packed(&segs).waitUntilCompleted();
            None
        };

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
                cache_captures.push((a.slot, a.prompt[..a.n_past].to_vec(), None));
            }
            if seg.want_logits {
                self.eng.paged_finish_prefill_on(a.slot);
                let first_tok = self.eng.token_at_on(a.slot, a.n_past);
                if self.prefix_sharing && a.swa_min_kpos == 0 && a.prompt.len() >= KV_BLK {
                    let fl = captured_logits.as_ref().and_then(|v| v[si].clone()).map(|lg| (lg, cd_bits, cd_pass));
                    cache_captures.push((a.slot, a.prompt.clone(), fl));
                }
                a.output.push(first_tok);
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
            self.capture_prefix_from_slot(slot, &toks, fl);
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

    fn step_decode(&mut self) -> StepEvent {
        let t0 = Instant::now();
        // Collect all decoding sequences in deterministic req_id order.
        let mut dec_idx: Vec<usize> = self.active.iter().enumerate()
            .filter(|(_, a)| a.state == SeqState::Decoding)
            .map(|(i, _)| i)
            .collect();
        dec_idx.sort_by_key(|&i| self.active[i].id);
        if dec_idx.is_empty() { return StepEvent::default(); }

        // Single-stream lossless speculative decoding (`--spec-lookup`) when B == 1!
        // Automatically falls back to normal batched decode whenever B >= 2.
        if dec_idx.len() == 1 && self.spec.enabled() {
            let ai = dec_idx[0];
            let rem_gen = self.active[ai].max_new.saturating_sub(self.active[ai].output.len());
            let rem_ctx = self.eng.max_ctx.saturating_sub(self.active[ai].n_past + 2);
            let max_d = rem_gen.saturating_sub(1).min(rem_ctx);
            if max_d >= 1 && !self.active[ai].output.is_empty() {
                let mut hist = Vec::with_capacity(self.active[ai].prompt.len() + self.active[ai].output.len());
                hist.extend_from_slice(&self.active[ai].prompt);
                hist.extend_from_slice(&self.active[ai].output);
                let drafts = propose_ngram(&hist, self.spec, max_d);
                if !drafts.is_empty() {
                    let slot = self.active[ai].slot;
                    let pos = self.active[ai].n_past;
                    let last_tok = *self.active[ai].output.last().unwrap();
                    let mut vtoks = Vec::with_capacity(1 + drafts.len());
                    vtoks.push(last_tok);
                    vtoks.extend_from_slice(&drafts);

                    // Ensure page pool has headroom for the speculative tail before verify.
                    let (free_swa, free_full) = {
                        let pg = self.eng.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        (p.free_pages(0), p.free_pages(1))
                    };
                    if free_swa >= 2 && free_full >= 2 {
                        let am = self.eng.verify_batch_on(slot, pos, &vtoks);
                        let (emitted, n_acc, n_commit) = if self.active[ai].sample.temp <= 0.0 {
                            verify_greedy(&drafts, &am)
                        } else {
                            let s = self.active[ai].sample;
                            let seed = self.active[ai].seed.wrapping_add(
                                (self.active[ai].output.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                            );
                            let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, seed);
                            let lgs: Vec<Vec<f32>> = (0..vtoks.len()).map(|b| self.eng.batch_logits(b)).collect();
                            let refs: Vec<&[f32]> = lgs.iter().map(|v| v.as_slice()).collect();
                            verify_rejection_deterministic(&drafts, &refs, &mut smp)
                        };
                        self.eng.commit_verify_on(slot, pos, n_commit, vtoks.len());

                        self.stats.spec.verify_rounds += 1;
                        self.stats.spec.draft_proposed += drafts.len();
                        self.stats.spec.draft_accepted += n_acc;

                        let mut ev = StepEvent {
                            did_prefill: false, did_decode: true, prefill_tokens: 0, decode_batch: 1,
                            emitted: Vec::with_capacity(emitted.len()), finished: Vec::new(),
                        };
                        let mut finished = false;
                        let mut pushed = 0usize;
                        let new_n_past = pos + n_commit;
                        {
                            let a = &mut self.active[ai];
                            a.n_past = new_n_past;
                            a.needs_cow_tail = false;
                            for &tok in &emitted {
                                a.output.push(tok);
                                ev.emitted.push((a.id, tok));
                                pushed += 1;
                                let hit_eos = a.eos == Some(tok);
                                if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
                                    a.state = SeqState::Done;
                                    finished = true;
                                    break;
                                }
                            }
                            if !finished {
                                let pending = *a.output.last().unwrap();
                                self.eng.set_tokens_on(slot, a.n_past, &[pending]);
                            }
                        }
                        self.stats.spec.verify_emitted += pushed;
                        if finished {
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
                        self.stats.gen_tokens += pushed;
                        self.stats.decode_steps += 1;
                        self.stats.peak_batch = self.stats.peak_batch.max(1);
                        self.stats.gen_time += t0.elapsed();
                        return ev;
                    }
                }
                self.stats.spec.fallback_steps += 1;
            }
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
        for (&ai, tok) in dec_idx.iter().zip(toks) {
            let a = &mut self.active[ai];
            a.n_past += 1;
            a.needs_cow_tail = false;
            a.output.push(tok);
            ev.emitted.push((a.id, tok));
            let hit_eos = a.eos == Some(tok);
            if hit_eos || a.output.len() >= a.max_new || a.n_past + 1 >= self.eng.max_ctx {
                a.state = SeqState::Done;
                to_finish.push(ai);
            }
        }

        // Release pages and slots for finished sequences immediately.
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
    pub cpu_offload: bool,
    pub spec: SpecCfg,
    pub model_id: String,
}

enum ClientMsg {
    Token(u32),
    Done(SeqOutcome),
    Error(String),
}

struct IncomingReq {
    req: ServeReq,
    tx: mpsc::Sender<ClientMsg>,
    cancel_flag: Arc<std::sync::atomic::AtomicBool>,
}

struct HttpShared {
    incoming: VecDeque<IncomingReq>,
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

/// Extract text parts from OpenAI message `content` (string or `[{"type":"text","text":"..."}]`).
fn extract_message_text(v: &JVal) -> Vec<String> {
    match v {
        JVal::Str(s) => vec![s.clone()],
        JVal::Arr(parts) => {
            let mut out = Vec::new();
            for p in parts {
                match p {
                    JVal::Str(s) => out.push(s.clone()),
                    JVal::Obj(_) => {
                        let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                        if matches!(ty, "text" | "input_text") {
                            if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                                out.push(t.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Render an OpenAI `/v1/chat/completions` JSON request using Inkling-2-Mini's exact GGUF
/// `tokenizer.chat_template`: `tools` (`tool_declare<|content_xml|>`), `reasoning_effort`,
/// multi-turn `system`/`developer`/`user`/`assistant`/`tool`, `reasoning_content`, and canonical
/// sorted-key `tool_calls` (`<|content_invoke_tool_json|>`).
pub fn render_openai_chat_prompt(json: &JVal, default_system: &str, default_effort: &str) -> Result<String, String> {
    let msgs = json.get("messages").and_then(|v| v.as_arr()).ok_or_else(|| "missing messages".to_string())?;
    let effort_str = match json.get("reasoning_effort").or_else(|| json.get("effort")) {
        Some(JVal::Str(s)) => normalize_effort(s),
        Some(JVal::Num(n)) => {
            let c = n.clamp(0.0, 0.99);
            if c == 0.0 { "0".to_string() } else { format!("{c}") }
        }
        _ => normalize_effort(default_effort),
    };

    let mut out = String::new();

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
            out.push_str("<|message_system|>tool_declare<|content_xml|>");
            out.push_str(&JVal::Arr(specs).to_json(true));
            out.push_str("<|end_message|>");
        }
    }

    // Inject default_system only if the caller provided no system/developer message.
    let has_system = msgs.iter().any(|m| {
        matches!(m.get("role").and_then(|r| r.as_str()), Some("system") | Some("developer"))
    });
    if !has_system && !default_system.is_empty() {
        out.push_str("<|message_system|><|content_text|>");
        out.push_str(default_system);
        out.push_str("<|end_message|>");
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
            out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            out.push_str(&effort_str);
            out.push_str("<|end_message|>");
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
            out.push_str(&header);
            out.push_str("<|content_thinking|>");
            out.push_str(thinking);
            out.push_str("<|end_message|>");
        }

        let tcs = if role == "assistant" {
            m.get("tool_calls").and_then(|v| v.as_arr()).filter(|a| !a.is_empty())
        } else {
            None
        };

        if let Some(cv) = m.get("content") {
            let parts = extract_message_text(cv);
            if parts.len() == 1 {
                let s = &parts[0];
                if !s.is_empty() || !(role == "assistant" && (tcs.is_some() || rc.is_some())) {
                    out.push_str(&header);
                    out.push_str("<|content_text|>");
                    out.push_str(s);
                    out.push_str("<|end_message|>");
                }
            } else {
                for p in parts {
                    out.push_str(&header);
                    out.push_str("<|content_text|>");
                    out.push_str(&p);
                    out.push_str("<|end_message|>");
                }
            }
        } else if role != "assistant" || (tcs.is_none() && rc.is_none()) {
            out.push_str(&header);
            out.push_str("<|content_text|><|end_message|>");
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
                out.push_str("<|message_model|>");
                out.push_str(name);
                out.push_str("<|content_invoke_tool_json|>{\"name\":");
                out.push_str(&json_escape(name));
                out.push_str(",\"args\":");
                out.push_str(&args_val.to_json(true));
                out.push_str("}<|end_message|>");
            }
        }

        if role == "assistant" {
            out.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(&effort_str);
        out.push_str("<|end_message|>");
    }
    Ok(out)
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
        "[inkling serve-paged] listening on http://{addr} (model={}, max_batch={}, max_ctx={}, kv8={}, kv4={}, loop_cd={}, prefix_sharing={}, cpu_offload={}, spec_draft={})",
        cfg.model_id, cfg.max_batch, eng.max_ctx, eng.kv8, eng.kv4, eng.loop_cd.get(), cfg.prefix_sharing, cfg.cpu_offload, cfg.spec.max_draft
    );

    let shared = Arc::new((
        Mutex::new(HttpShared {
            incoming: VecDeque::new(),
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
        .with_cpu_offload(cfg.cpu_offload, 256)
        .with_spec(cfg.spec);
    let mut clients: BTreeMap<u64, (mpsc::Sender<ClientMsg>, Arc<std::sync::atomic::AtomicBool>)> = BTreeMap::new();

    loop {
        // Drain newly submitted HTTP requests.
        {
            let (lock, cvar) = &*shared;
            let mut g = lock.lock().unwrap();
            while g.incoming.is_empty() && !engine.has_work() {
                g.stats = engine.stats();
                g = cvar.wait(g).unwrap();
            }
            while let Some(inc) = g.incoming.pop_front() {
                match engine.admit(inc.req) {
                    Ok(id) => { clients.insert(id, (inc.tx, inc.cancel_flag)); }
                    Err(err) => { let _ = inc.tx.send(ClientMsg::Error(err)); }
                }
            }
            g.stats = engine.stats();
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
            let (lock, _) = &*shared;
            lock.lock().unwrap().stats = engine.stats();
        }
    }
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"inkling\",\"context_length\":{max_ctx},\"max_model_len\":{max_ctx}}}]}}\n",
            json_escape(&model_id)
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method == "GET" && path == "/stats" {
        let s = shared.0.lock().unwrap().stats;
        let body = format!(
            "{{\"admitted\":{},\"rejected\":{},\"completed\":{},\"cancelled\":{},\"queued\":{},\"prefilling\":{},\"decoding\":{},\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"gen_tokens\":{},\"prefill_chunks\":{},\"decode_steps\":{},\"peak_batch\":{},\"prefix_hits\":{},\"prefix_entries\":{},\"prefix_evictions\":{},\"chunk_hits\":{},\"chunk_entries\":{},\"chunk_reused_tokens\":{},\"free_swa_pages\":{},\"total_swa_pages\":{},\"free_full_pages\":{},\"total_full_pages\":{},\"reserved_swa_pages\":{},\"reserved_full_pages\":{},\"cpu_demotions\":{},\"cpu_promotions\":{},\"cpu_decode_tokens\":{},\"spec_rounds\":{},\"spec_proposed\":{},\"spec_accepted\":{}}}\n",
            s.admitted, s.rejected, s.completed, s.cancelled, s.queued, s.prefilling, s.decoding,
            s.prompt_tokens, s.cached_prefix_tokens, s.gen_tokens, s.prefill_chunks, s.decode_steps,
            s.peak_batch, s.prefix_hits, s.prefix_entries, s.prefix_evictions,
            s.chunk_hits, s.chunk_entries, s.chunk_reused_tokens,
            s.free_swa_pages, s.total_swa_pages, s.free_full_pages, s.total_full_pages,
            s.reserved_swa_pages, s.reserved_full_pages,
            s.cpu_demotions, s.cpu_promotions, s.cpu_decode_tokens,
            s.spec.verify_rounds, s.spec.draft_proposed, s.spec.draft_accepted
        );
        write_http_response(&mut stream, "200 OK", "application/json", &body);
        return;
    }

    if method != "POST" || !matches!(path, "/generate" | "/v1/completions" | "/v1/chat/completions") {
        write_http_response(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}\n");
        return;
    }

    const MAX_BODY: usize = 16 << 20;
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

    let raw = json.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let req_model = json.get("model").and_then(|v| v.as_str()).unwrap_or(&cfg.model_id).to_string();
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

    let prompt_text = if path == "/v1/chat/completions" {
        match render_openai_chat_prompt(&json, &cfg.default_system, &cfg.default_effort) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("{{\"error\":{}}}\n", json_escape(&e));
                write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
                return;
            }
        }
    } else if let Some(p) = json.get("prompt").and_then(|v| v.as_str()) {
        if raw { p.to_string() } else { format_chat_prompt(&cfg.default_system, &cfg.default_effort, p) }
    } else {
        write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing prompt\"}\n");
        return;
    };

    let prompt_toks = tk.encode(&prompt_text, true);
    let (max_ctx, max_full_toks) = {
        let g = shared.0.lock().unwrap();
        (g.max_ctx, g.max_full_toks)
    };
    let cap_toks = max_ctx.min(max_full_toks);
    if prompt_toks.len() + 2 >= cap_toks {
        let msg = format!(
            "{{\"error\":{{\"message\":\"prompt length {} exceeds context limit {}\",\"type\":\"invalid_request_error\"}}}}\n",
            prompt_toks.len(), cap_toks
        );
        write_http_response(&mut stream, "400 Bad Request", "application/json", &msg);
        return;
    }
    let max_new = max_new_raw.min(cap_toks - prompt_toks.len() - 2).max(1);

    let req = ServeReq {
        prompt: prompt_toks,
        max_new,
        sample: BatchSample { temp, top_k, top_p },
        seed,
        eos: Some(tk.eos),
    };
    let (tx, rx) = mpsc::channel();
    let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let (lock, cvar) = &*shared;
        let mut g = lock.lock().unwrap();
        g.incoming.push_back(IncomingReq { req, tx, cancel_flag: cancel_flag.clone() });
        cvar.notify_one();
    }

    let cmpl_id = format!("chatcmpl-{seed_bump}");
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1700000000);

    if want_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if path == "/v1/chat/completions" {
            let mut parser = InklingStreamParser::new(seed_bump);
            let mut sent_role = false;
            let mut tool_count = 0usize;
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
                        let piece = tk.decode_bytes(t);
                        let is_sp = tk.is_special(t) || t == tk.eos;
                        for d in parser.push_token(&piece, is_sp) {
                            let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let dj = match d {
                                StreamDelta::Reasoning(s) => format!("{{{role_pfx}\"reasoning_content\":{}}}", json_escape(&s)),
                                StreamDelta::Content(s) => format!("{{{role_pfx}\"content\":{}}}", json_escape(&s)),
                                StreamDelta::ToolCall(tc) => {
                                    let idx = tool_count;
                                    tool_count += 1;
                                    format!(
                                        "{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                                        json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                                    )
                                }
                            };
                            if !send_delta(&mut stream, &dj) {
                                cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    ClientMsg::Done(out) => {
                        for d in parser.finish() {
                            let role_pfx = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let dj = match d {
                                StreamDelta::Reasoning(s) => format!("{{{role_pfx}\"reasoning_content\":{}}}", json_escape(&s)),
                                StreamDelta::Content(s) => format!("{{{role_pfx}\"content\":{}}}", json_escape(&s)),
                                StreamDelta::ToolCall(tc) => {
                                    let idx = tool_count;
                                    tool_count += 1;
                                    format!(
                                        "{{{role_pfx}\"tool_calls\":[{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                                        json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                                    )
                                }
                            };
                            let _ = send_delta(&mut stream, &dj);
                        }
                        let finish_reason = if tool_count > 0 { "tool_calls" } else if out.tokens.len() >= max_new && out.tokens.last() != Some(&tk.eos) { "length" } else { "stop" };
                        let total_toks = out.prompt_tokens + out.tokens.len();
                        let end_line = format!(
                            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}\n\ndata: [DONE]\n\n",
                            json_escape(&cmpl_id), json_escape(&req_model), json_escape(finish_reason),
                            out.prompt_tokens, out.tokens.len(), total_toks, out.cached_prefix_tokens
                        );
                        let _ = stream.write_all(end_line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                    ClientMsg::Error(e) => {
                        let line = format!("data: {{\"error\":{{\"message\":{}}}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                }
            }
        } else {
            while let Ok(msg) = rx.recv() {
                match msg {
                    ClientMsg::Token(t) => {
                        if t == tk.eos { continue; }
                        let piece = String::from_utf8_lossy(&tk.decode_bytes(t)).to_string();
                        let line = format!("data: {{\"token\":{t},\"text\":{}}}\n\n", json_escape(&piece));
                        if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    }
                    ClientMsg::Done(out) => {
                        let line = format!(
                            "data: {{\"done\":true,\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"gen_tokens\":{}}}\n\ndata: [DONE]\n\n",
                            out.prompt_tokens, out.cached_prefix_tokens, out.tokens.len()
                        );
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                    ClientMsg::Error(e) => {
                        let line = format!("data: {{\"error\":{}}}\n\n", json_escape(&e));
                        let _ = stream.write_all(line.as_bytes());
                        let _ = stream.flush();
                        return;
                    }
                }
            }
        }
    } else {
        while let Ok(msg) = rx.recv() {
            match msg {
                ClientMsg::Token(_) => {}
                ClientMsg::Done(outcome) => {
                    let body = if path == "/v1/chat/completions" {
                        let mut parser = InklingStreamParser::new(seed_bump);
                        let mut reasoning = String::new();
                        let mut content = String::new();
                        let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
                        for &t in &outcome.tokens {
                            let piece = tk.decode_bytes(t);
                            let is_sp = tk.is_special(t) || t == tk.eos;
                            for d in parser.push_token(&piece, is_sp) {
                                match d {
                                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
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
                        let mut msg_fields = vec![format!("\"role\":\"assistant\"")];
                        if !reasoning.is_empty() {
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
                        let finish_reason = if !tool_calls.is_empty() { "tool_calls" } else if outcome.tokens.len() >= max_new && outcome.tokens.last() != Some(&tk.eos) { "length" } else { "stop" };
                        let total_toks = outcome.prompt_tokens + outcome.tokens.len();
                        format!(
                            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}\n",
                            json_escape(&cmpl_id), json_escape(&req_model), msg_fields.join(","), json_escape(finish_reason),
                            outcome.prompt_tokens, outcome.tokens.len(), total_toks, outcome.cached_prefix_tokens
                        )
                    } else {
                        let bytes: Vec<u8> = outcome.tokens.iter()
                            .take_while(|&&t| t != tk.eos)
                            .flat_map(|&t| tk.decode_bytes(t))
                            .collect();
                        let text = String::from_utf8_lossy(&bytes);
                        format!(
                            "{{\"text\":{},\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"gen_tokens\":{}}}\n",
                            json_escape(&text), outcome.prompt_tokens, outcome.cached_prefix_tokens, outcome.tokens.len()
                        )
                    };
                    write_http_response(&mut stream, "200 OK", "application/json", &body);
                    return;
                }
                ClientMsg::Error(e) => {
                    let body = format!("{{\"error\":{{\"message\":{}}}}}\n", json_escape(&e));
                    write_http_response(&mut stream, "429 Too Many Requests", "application/json", &body);
                    return;
                }
            }
        }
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
            cs_seam: Vec::new(), first_logits: None, last_used: 1,
        });
        cc.prefixes.push(PrefixEntry {
            tokens: p1, full_pids: vec![1], swa_pids: vec![(0, 1)],
            cs_seam: Vec::new(), first_logits: None, last_used: 2,
        });
        cc.prefixes.push(PrefixEntry {
            tokens: p_keep.clone(), full_pids: vec![2], swa_pids: vec![(0, 2)],
            cs_seam: Vec::new(), first_logits: Some((vec![1.0, 2.0], 0, 0)), last_used: 3,
        });

        let mut query = p_keep.clone();
        query.push(99);
        for _ in 0..2 {
            let pm = cc.find_prefix(&query, 0, 0).expect("protected entry must still match");
            let victim = cc.pick_lru_evict(Some(pm.0), &[], |_, _| 1).expect("unprotected victim");
            assert!(!victim.0);
            let removed = cc.prefixes.swap_remove(victim.1);
            assert_ne!(removed.tokens, p_keep, "must never evict the protected tail entry after swap_remove");
        }
        assert_eq!(cc.prefixes.len(), 1);
        assert_eq!(cc.prefixes[0].tokens, p_keep);
        assert!(cc.pick_lru_evict(Some(0), &[], |_, _| 1).is_none());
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
}
