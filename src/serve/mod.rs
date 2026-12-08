//! Phase 3c: ROCm paged continuous-batching scheduler, prefix/chunk KV cache,
//! OpenAI chat/tool/SSE protocol, and HTTP server (`inkling serve-paged`).

mod cache;
mod http;
mod openai;
mod scheduler;

pub use cache::{nope_replay_start, ChunkCache, DEFAULT_HOST_CACHE_MIB};
pub use http::{run_serve_paged, ServeHttpCfg};
pub use openai::{
    format_chat_prompt, parse_reasoning_controls, render_openai_chat_prompt,
    render_openai_chat_tokens, InklingStreamParser, ParsedToolCall, ReasoningControls,
};
pub use scheduler::{PagedBatchEngine, ThinkingBudget};

use std::time::Duration;

use crate::engine::{BatchSample, EXT};
use crate::kv_native::Demand;
use crate::paged::KV_BLK;
use crate::specdec::SpecStats;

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
    /// The scheduler could not serve the request (insufficient KV capacity, a mount that no longer
    /// exists); the client gets an error, not an empty completion.
    Failed,
}

/// Mount a published shared context at `at` in this request's prompt. Each context contributes its
/// own tokens, `gain` copies; the request's prompt fills the gaps, so nothing mounted is
/// re-prefilled. `at` is page-aligned. A context is mounted whole, or as `pages` pages from
/// `from_page` (`pages == 0`: through its end); a range that stops short of the tail carries no
/// seam and replays its window instead (docs/shared-kv.md §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtxAttach {
    pub id: u64,
    pub gain: usize,
    /// Logical position the context is inserted at; a multiple of `KV_BLK`.
    pub at: usize,
    /// first page of the context to mount
    pub from_page: usize,
    /// pages to mount; 0 = through the context's end
    pub pages: usize,
}

impl CtxAttach {
    pub fn new(id: u64, gain: usize, at: usize) -> CtxAttach {
        CtxAttach { id, gain: gain.max(1), at, from_page: 0, pages: 0 }
    }
    pub fn range(id: u64, gain: usize, at: usize, from_page: usize, pages: usize) -> CtxAttach {
        CtxAttach { from_page, pages, ..CtxAttach::new(id, gain, at) }
    }
}

/// Pages of a context with `page_count` pages that `c` mounts, or why it cannot: the range lies
/// inside the context and leaves it something to mount.
pub(super) fn ctx_range_pages(c: &CtxAttach, page_count: usize) -> Result<usize, String> {
    if c.from_page >= page_count {
        return Err(format!("context {} has no page {} (it has {})", c.id, c.from_page, page_count));
    }
    let pages = if c.pages == 0 { page_count - c.from_page } else { c.pages };
    if c.from_page + pages > page_count {
        return Err(format!("context {} range {}+{pages} exceeds its {page_count} pages", c.id, c.from_page));
    }
    Ok(pages)
}

#[derive(Clone, Debug)]
pub struct ServeReq {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sample: BatchSample,
    pub seed: u64,
    pub eos: Option<u32>,
    /// shared contexts, each mounted at its `at` (the reader's turn boundary)
    pub contexts: Vec<CtxAttach>,
}

impl ServeReq {
    pub fn greedy(prompt: Vec<u32>, max_new: usize, eos: Option<u32>) -> ServeReq {
        ServeReq { prompt, max_new, sample: BatchSample::greedy(), seed: 0, eos, contexts: Vec::new() }
    }
}

/// One line per finished request when `INK_SERVE_LOG` is set: without it the serve log says
/// nothing about a generation (stop vs window vs cancel), which is unworkable for debugging a
/// slow or runaway request.
pub fn serve_log_end(id: u64, prompt: usize, gen: usize, max_new: usize, why: &str, secs: f64) {
    if std::env::var_os("INK_SERVE_LOG").is_some() {
        eprintln!("[serve] req {id} done: prompt {prompt} tok, gen {gen} tok (max {max_new}), \
                   why {why}, {secs:.1}s, {tok_s:.1} tok/s",
                  tok_s = if secs > 0.0 { gen as f64 / secs } else { 0.0 });
    }
}

#[derive(Clone, Debug)]
pub struct SeqOutcome {
    pub id: u64,
    pub state: SeqState,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    /// Tokens the store supplied (cached prefix, stitched chunks/spans, or a mounted context):
    /// everything that was not computed by this request.
    pub cached_tokens: usize,
    /// Why generation stopped: `"eos"`, `"stop"`, `"length"`, `"max_ctx"`, `"cancelled"`, or `"failed"`.
    pub finish_reason: &'static str,
    /// Published span id when `publish_output` was requested and committed output covered >= 1 page.
    pub span_id: Option<crate::kv_native::SpanId>,
    /// Pages mounted from spans in this request's placement.
    pub mounted_pages: usize,
    /// Non-pad tokens prefilled for this request's placement.
    pub prefilled_tokens: usize,
    /// Pad tokens prefilled to align mounts (`Step::Pad`).
    pub padded_tokens: usize,
}

/// Options for `PagedBatchEngine::kv_serve_ex`: stop policy, sampling, and optional automatic
/// publication of the committed output range as a reusable span.
#[derive(Clone, Debug)]
pub struct KvServeOpts {
    pub max_new: usize,
    pub seed: u64,
    pub sample: BatchSample,
    pub eos: Option<u32>,
    pub stop_tokens: Vec<u32>,
    pub publish_output: bool,
    pub publish_seam: bool,
    pub publish_sender: String,
    pub publish_summary: String,
    pub publish_ttl: u64,
}

impl Default for KvServeOpts {
    fn default() -> Self {
        Self {
            max_new: 16,
            seed: 0,
            sample: BatchSample::greedy(),
            eos: None,
            stop_tokens: Vec::new(),
            publish_output: false,
            publish_seam: true,
            publish_sender: "kv".into(),
            publish_summary: String::new(),
            publish_ttl: 0,
        }
    }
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
    pub cached_tokens: usize,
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
    /// tokens mounted from a span computed under a different parent chain (an injection, not a hit)
    pub span_injected_tokens: usize,
    /// context edits served by SCR (relocated survivor + computed difference)
    pub scr_edits: u64,
    /// tokens SCR re-ran to rebuild the conv seam and the sliding window after an edit
    pub scr_replayed_tokens: usize,
    /// tokens re-run after a context range that stops short of its tail, rebuilding the sliding
    /// window and conv seam the range carries no seam for
    pub mount_replayed_tokens: usize,
    pub host_spills: usize,
    pub host_promotions: usize,
    pub host_prefix_entries: usize,
    pub host_chunk_entries: usize,
    pub host_cache_bytes: usize,
    pub disk_spills: usize,
    pub disk_promotions: usize,
    pub disk_entries: usize,
    pub disk_cache_bytes: usize,
    pub mounted_ikv: usize,
    /// Action metrics across `kv_serve` placements: mounted pages, non-pad prefilled tokens, and pad tokens.
    pub mounted_pages: usize,
    pub prefilled_tokens: usize,
    pub padded_tokens: usize,
    pub free_swa_pages: usize,
    pub free_full_pages: usize,
    pub total_swa_pages: usize,
    pub total_full_pages: usize,
    pub reserved_swa_pages: usize,
    pub reserved_full_pages: usize,
    pub cpu_demotions: usize,
    pub cpu_promotions: usize,
    pub cpu_decode_tokens: usize,
    pub proto_mem_dispatches: u64,
    pub subq_dispatches: u64,
    pub subq_builds: u64,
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
    pub swa_win: usize,
    pub swa_keep: usize,
    pub last_was_prefill: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ActiveDemand {
    pub prompt_len: usize,
    pub max_new: usize,
    /// pages this sequence must *write* for the prompt: the prompt footprint minus what the store
    /// supplied (a cached prefix, mounted context or span). Not the prompt length.
    pub written_full: usize,
    pub written_swa: usize,
    /// of those, the pages already written (`refs == 1`; a page shared by a mount is not ours).
    pub held_written_swa: usize,
    pub held_written_full: usize,
    /// True if the sequence shares an unaligned tail page that will COW (+1 page) on next write.
    pub needs_cow_tail: bool,
}

impl AdmissionTracker {
    pub fn new(max_batch: usize, max_ctx: usize, chunk: usize, swa_cap: usize, full_cap: usize) -> AdmissionTracker {
        AdmissionTracker {
            max_batch, max_ctx, chunk, swa_cap, full_cap,
            swa_win: EXT, swa_keep: crate::paged::SWA_PAGES,
            last_was_prefill: false,
        }
    }
    pub fn with_swa_window(mut self, swa_win: usize) -> Self {
        self.swa_win = swa_win;
        self.swa_keep = crate::paged::swa_keep_pages(swa_win);
        self
    }

    /// Static validation on `admit()`: reject requests that can never fit even on an empty pool.
    /// The output room this request has left: a caller asking for the whole window gets what
    /// fits rather than an error, so "output limit = context window" is expressible.
    pub fn clamp_max_new(&self, prompt_len: usize, max_new: usize) -> usize {
        clamp_max_new(self.max_ctx, prompt_len, max_new)
    }

    /// Static validation on `admit()`: reject only what a pool can never hold, regardless of cache.
    /// Transient prefill slack and the COW tail are charged by [`can_admit`] against the pages that
    /// actually have to be allocated; charging them here against the full prompt would reject
    /// requests that a cache hit makes fit.
    pub fn validate_request(&self, prompt_len: usize, max_new: usize) -> Result<(), String> {
        if prompt_len == 0 {
            return Err("empty prompt".into());
        }
        let total = prompt_len.saturating_add(max_new);
        if total > self.max_ctx {
            return Err(format!("request length {total} (prompt {prompt_len} + max_new {max_new}) exceeds max_ctx {}", self.max_ctx));
        }
        // The final footprint maps every page of the context, cache-supplied or not: a cache entry's
        // pages live in the same pool, so the pool must hold `full_d` pages no matter how they got
        // there.
        let (swa_d, full_d) = crate::paged::seq_page_demand_for(total, self.swa_keep);
        if swa_d > self.swa_cap {
            return Err(format!("request needs {swa_d} SWA pages, pool has {}", self.swa_cap));
        }
        if full_d > self.full_cap {
            return Err(format!("request needs {full_d} full pages, pool has {}", self.full_cap));
        }
        Ok(())
    }

    /// Transient extra SWA pages needed while a sequence computes `computed` tokens. This is the
    /// uncomputed suffix, not the prompt: a request that mounts a 4K context and computes 16 tokens
    /// must not be charged a whole prefill chunk's window.
    pub fn prefill_swa_extra(computed: usize, chunk: usize) -> usize {
        Self::prefill_swa_extra_for(computed, chunk, EXT)
    }

    pub fn prefill_swa_extra_for(computed: usize, chunk: usize, swa_win: usize) -> usize {
        if computed <= swa_win { return 0; }
        let swa_keep = crate::paged::swa_keep_pages(swa_win);
        let peak = computed.div_ceil(KV_BLK).min(crate::paged::swa_pages_for(swa_win, chunk));
        let (dec_swa, _) = crate::paged::seq_page_demand_for(computed, swa_keep);
        peak.saturating_sub(dec_swa)
    }

    /// Remaining unallocated `(swa, full)` pages already promised to `active` sequences, plus
    /// summed transient SWA slack across the tokens those sequences still have to compute.
    fn active_remaining_for(a: &ActiveDemand, swa_keep: usize) -> (usize, usize) {
        let cow = usize::from(a.needs_cow_tail);
        // output growth beyond the prompt's footprint
        let (p_swa, p_full) = crate::paged::seq_page_demand_for(a.prompt_len, swa_keep);
        let (t_swa, t_full) = crate::paged::seq_page_demand_for(a.prompt_len + a.max_new, swa_keep);
        (
            a.written_swa.saturating_sub(a.held_written_swa) + cow + t_swa.saturating_sub(p_swa),
            a.written_full.saturating_sub(a.held_written_full) + cow + t_full.saturating_sub(p_full),
        )
    }

    pub fn reserved_remaining(&self, active: &[ActiveDemand]) -> (usize, usize) {
        let mut rem_swa = 0usize;
        let mut rem_full = 0usize;
        for a in active {
            let (s, f) = Self::active_remaining_for(a, self.swa_keep);
            rem_swa += s;
            rem_full += f;
        }
        (rem_swa, rem_full)
    }

    /// Check a candidate against the pages the pool still has. `need` is the placement's demand —
    /// the pages this stream will *write*, already including output growth — so a mounted prefix is
    /// not charged. Active sequences keep the conservative final-footprint reservation.
    pub fn can_admit(
        &self,
        active: &[ActiveDemand],
        free_swa: usize,
        free_full: usize,
        need: Demand,
    ) -> bool {
        if active.len() >= self.max_batch { return false; }
        let (rem_swa, rem_full) = self.reserved_remaining(active);
        free_swa >= rem_swa + need.swa && free_full >= rem_full + need.full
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

/// The charge for a cached prefix of `cached_tokens` when no admission plan exists (SCR or a
/// mid-flight attach): the pages written plus the prefill peak.
pub(super) fn demand_for_prefix_for(prompt_len: usize, cached_tokens: usize, chunk: usize, swa_win: usize) -> Demand {
    let cached_pages = cached_tokens / KV_BLK;
    let prompt_pages = prompt_len.div_ceil(KV_BLK);
    let written_tokens = prompt_len.saturating_sub(cached_tokens);
    let swa_keep = crate::paged::swa_keep_pages(swa_win);
    let final_swa = crate::paged::seq_page_demand_for(prompt_len, swa_keep).0;
    let supplied_swa = (swa_keep - 1).min(cached_pages).min(final_swa);
    Demand {
        full: prompt_pages.saturating_sub(cached_pages),
        swa: final_swa.saturating_sub(supplied_swa) + AdmissionTracker::prefill_swa_extra_for(written_tokens, chunk, swa_win),
    }
}

/// Shift per-token embedding overrides from client-prompt positions to the spliced prompt's
/// positions. `ctxs` is `(at, len)` in final coordinates, ascending.
pub(super) fn shift_overrides(ctxs: &[(usize, usize)], overrides: &mut [(usize, Vec<f32>)]) {
    if ctxs.is_empty() || overrides.is_empty() { return; }
    let mut final_pos = 0usize;
    let mut client_pos = 0usize;
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(ctxs.len()); // [lo, hi), shift
    for &(at, len) in ctxs {
        let gap = at.saturating_sub(final_pos);
        spans.push((client_pos, client_pos + gap, final_pos - client_pos));
        client_pos += gap;
        final_pos = at + len;
    }
    let tail_shift = final_pos.saturating_sub(client_pos);
    for (p, _) in overrides {
        *p = match spans.iter().find(|(lo, hi, _)| *p >= *lo && *p < *hi) {
            Some((_, _, s)) => *p + *s,
            None => *p + tail_shift,
        };
    }
}

/// Insert each context's tokens (its range's) at its `at` in the request's prompt. `at` is the final
/// position (page-aligned); contexts ascend and never overlap; the prompt fills the gaps. The
/// surface mounts page-aligned contexts only: an entry with a partial last page is a captured
/// prefix, not a published context.
pub(super) fn splice_contexts(kv: &ChunkCache, prompt: &mut Vec<u32>, ctxs: &[CtxAttach], max_ctx: usize)
                              -> Result<(), String> {
    let mut out = Vec::with_capacity(prompt.len());
    let mut src = 0usize;
    let mut prev_end = 0usize;
    for c in ctxs {
        let e = kv.get(c.id).ok_or_else(|| format!("unknown context {}", c.id))?;
        let np = ctx_range_pages(c, e.page_count())?;
        let mount_len = np * KV_BLK;
        if e.tokens.len() != e.page_count() * KV_BLK {
            return Err(format!("context {} is {} tokens, not whole pages", c.id, e.tokens.len()));
        }
        let at = c.at;
        if at % KV_BLK != 0 {
            return Err(format!("context {} at {at} is not page aligned", c.id));
        }
        if at < prev_end {
            return Err("contexts must be ascending and non-overlapping".into());
        }
        let gap = at - prev_end;
        if src + gap > prompt.len() {
            return Err(format!("context {} at {at} passes the prompt's {} tokens",
                               c.id, prompt.len()));
        }
        out.extend_from_slice(&prompt[src..src + gap]);
        src += gap;
        for _ in 0..c.gain { out.extend_from_slice(&e.tokens[c.from_page * KV_BLK..(c.from_page + np) * KV_BLK]); }
        prev_end = at + mount_len * c.gain;
    }
    out.extend_from_slice(&prompt[src..]);
    if out.len() + 2 >= max_ctx {
        return Err(format!("contexts + prompt ({} tok) exceeds max_ctx {max_ctx}", out.len()));
    }
    *prompt = out;
    Ok(())
}


// ============================================================================
// Pure unit tests (allocator/budget/admission/scheduler determinism & invariants)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use super::*;
    use crate::paged::{seq_page_demand, swa_pages};
    use super::cache::*;
    use super::openai::*;
    use super::scheduler::*;
    use crate::json::parse_json;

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
            written_full: 2,
            written_swa: 2,
            held_written_swa: 2,
            held_written_full: 2,
            needs_cow_tail: false,
        }];
        // Free pool currently has 38 SWA and 38 full pages, of which 28 are already reserved by seq 0 -> only 10 available!
        assert_eq!(tr.reserved_remaining(&active), (28, 28));
        // The candidate's `Demand` is the pages it writes, so a shared prefix is already net.
        assert!(!tr.can_admit(&active, 38, 38, Demand { full: 12, swa: 12 }));
        assert!(tr.can_admit(&active, 38, 38, Demand { full: 10, swa: 10 }));
        // A COW tail page is one more written page.
        assert!(!tr.can_admit(&active, 38, 38, Demand { full: 11, swa: 11 }));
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
                        prompt_len: a.plen, max_new: a.max_new,
                        written_full: a.plen.div_ceil(KV_BLK),
                        written_swa: seq_page_demand(a.plen).0 + AdmissionTracker::prefill_swa_extra(a.plen, tr.chunk),
                        held_written_swa: a.swa.len(), held_written_full: a.full.len(),
                        needs_cow_tail: false,
                    }).collect();
                    let (swa_d, full_d) = seq_page_demand(plen + max_new);
                    let need = Demand { swa: swa_d + AdmissionTracker::prefill_swa_extra(plen, tr.chunk), full: full_d };
                    if !tr.can_admit(&demands, swa_fl.free_count(), full_fl.free_count(), need) {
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
        let id_a = cc.insert_gpu_chunk(a.clone(), (10..18).collect());
        let id_b = cc.insert_gpu_chunk(b.clone(), (20..24).collect());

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
        assert_eq!(m.chunk_ids, vec![id_b, id_a]);
        assert_eq!(m.replay_start, 384);
    }

    #[test]
    fn admission_sums_concurrent_prefill_swa_slack() {
        // Two sequences both prefilling prompts > EXT (e.g. 1280 tok, chunk=256) each need
        // prefill_swa_extra(1280, 256): the final chunk maps 40 pages (a 32-page window plus its
        // own 8), the decode footprint is 34, so 6 extra. Concurrent prefill must sum it (12),
        // NOT take max (6): the chunks are live at the same time.
        let tr = AdmissionTracker::new(4, 2048, 256, 200, 200);
        let extra = AdmissionTracker::prefill_swa_extra(1280, 256);
        assert!(extra > 0, "expected positive prefill SWA slack");
        let (swa_d, full_d) = seq_page_demand(1280 + 16);
        let active = [ActiveDemand {
            prompt_len: 1280, max_new: 16,
            written_full: 1280usize.div_ceil(KV_BLK),
            written_swa: seq_page_demand(1280).0 + extra,
            held_written_swa: 0, held_written_full: 0, needs_cow_tail: false,
        }];
        let (res_swa, _) = tr.reserved_remaining(&active);
        assert_eq!(res_swa, swa_d + extra);
        let need = Demand { swa: swa_d + extra, full: full_d };
        // Only enough SWA pages for 2*swa_d + 1*extra -> MUST reject second concurrent prefill!
        assert!(!tr.can_admit(&active, 2 * swa_d + extra, 2 * full_d, need));
        // Enough SWA pages for 2*swa_d + 2*extra -> MUST admit!
        assert!(tr.can_admit(&active, 2 * swa_d + 2 * extra, 2 * full_d, need));
    }

    #[test]
    fn a_mounted_prompt_is_charged_for_its_gap_only() {
        // 4096 tokens mounted as a context, 32 computed beside it. Charging the prompt as demand
        // would add a whole prefill chunk of SWA slack the request never allocates.
        let tr = AdmissionTracker::new(4, 8192, 512, 400, 400);
        let prompt = 4096 + 32;
        let (swa_d, full_d) = seq_page_demand(prompt + 16);
        // The mount supplies 128 full pages and its 32-page window: the request writes 2 + 2.
        let need_m = Demand { full: 2, swa: 2 };
        assert!(tr.can_admit(&[], 2, 2, need_m));
        assert!(!tr.can_admit(&[], 1, 2, need_m));
        // The same 32-token suffix with nothing supplied writes the whole footprint + slack.
        let extra = AdmissionTracker::prefill_swa_extra(prompt, 512);
        assert!(extra > 0);
        let need_f = Demand { full: full_d, swa: swa_d + extra };
        assert!(!tr.can_admit(&[], swa_d + extra - 1, full_d, need_f));
        assert!(tr.can_admit(&[], swa_d + extra, full_d, need_f));
    }

    #[test]
    fn chunk_cache_stable_id_eviction_keeps_protected_entry() {
        let mut cc = ChunkCache::new();
        let p0 = vec![10u32; 32];
        let p1 = vec![20u32; 32];
        let p_keep = vec![30u32; 32];
        let _id0 = cc.insert_gpu_seam(p0, vec![0], vec![(0, 0)], Vec::new(), None);
        let _id1 = cc.insert_gpu_seam(p1, vec![1], vec![(0, 1)], Vec::new(), None);
        let id_keep = cc.insert_gpu_seam(
            p_keep.clone(), vec![2], vec![(0, 2)], Vec::new(), Some((vec![1.0, 2.0], 0, 0)),
        );

        let mut query = p_keep.clone();
        query.push(99);
        for _ in 0..2 {
            let pm = cc.find_prefix(&query, 0, 0).expect("protected entry must still match");
            assert_eq!(pm.0, id_keep);
            let victim = cc.pick_lru_evict(&[pm.0], |_, _| 1).expect("unprotected victim");
            assert_ne!(victim, id_keep, "must never evict the protected entry");
            let removed = cc.entries.remove(&victim).unwrap();
            assert_ne!(removed.tokens, p_keep);
        }
        assert_eq!(cc.entries.len(), 1);
        assert_eq!(cc.get(id_keep).unwrap().tokens, p_keep);
        assert!(cc.pick_lru_evict(&[id_keep], |_, _| 1).is_none());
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
        assert_eq!(cc.host_chunk_count, 3);

        // Insert a third unpinned chunk (600 B) -> must evict LRU unpinned `c1` (NOT pinned `doc.ikv`!).
        let c3_toks: Vec<u32> = (0..32).map(|i| 3000 + i).collect();
        assert!(cc.insert_host_chunk(c3_toks.clone(), vec![vec![3u8; 472]], "".into(), false));
        assert!(cc.host_used_bytes <= 2048);
        assert!(cc.entries.values().any(|c| c.tokens == ikv_toks), "pinned .ikv must never be evicted by transient spill");
        assert!(!cc.entries.values().any(|c| c.tokens == c1_toks), "LRU unpinned chunk should have been evicted");
        assert!(cc.entries.values().any(|c| c.tokens == c2_toks));
        assert!(cc.entries.values().any(|c| c.tokens == c3_toks));
    }

    #[test]
    fn cross_user_nope_span_matcher_finds_unaligned_and_multi_file_matches() {
        let mut cc = ChunkCache::new();
        // User A's cached entry has 47-token private system prompt + File X (256 tok) + suffix (128 tok).
        let file_x: Vec<u32> = (0..256).map(|i| 10_000 + i).collect();
        let file_y: Vec<u32> = (0..192).map(|i| 20_000 + i).collect();
        let mut user_a = (0..47).map(|i| 100 + i).collect::<Vec<u32>>();
        user_a.extend_from_slice(&file_x);
        user_a.extend((0..145).map(|i| 300 + i)); // total 448 = 14 * 32
        let id_a = cc.insert_gpu_seam(user_a, (0..14).collect(), Vec::new(), Vec::new(), None);
        // Mounted `.ikv` cartridge in Host RAM for File Y (192 tok = 6 * 32).
        cc.insert_host_chunk(file_y.clone(), vec![vec![0u8; 64]; 6], "file_y.ikv".into(), true);
        let id_y = cc.entries.values().find(|e| e.tokens == file_y).unwrap().id;

        // Also mount 1,000 unrelated `.ikv` chunks to verify O(prompt_len) inverted-index matching!
        for k in 0..1000u32 {
            let base = 500_000 + k * 128;
            let toks: Vec<u32> = (0..128).map(|i| base + i).collect();
            assert!(cc.insert_host_chunk(toks, vec![vec![0u8; 16]; 4], format!("doc_{k}.ikv"), true));
        }

        // User B has a DIFFERENT 83-token private system prompt + File X (at unaligned offset 83!)
        // + 37-token glue + File Y (at unaligned offset 376!) + 1024-token trailing turn!
        let mut user_b = (0..83).map(|i| 500 + i).collect::<Vec<u32>>();
        user_b.extend_from_slice(&file_x);
        user_b.extend((0..37).map(|i| 700 + i));
        user_b.extend_from_slice(&file_y);
        user_b.extend((0..1024).map(|i| 900 + i));

        let spans = cc.match_nope_spans(&user_b, 0, EXT, true);
        let sound = cc.match_nope_spans(&user_b, 0, EXT, false);
        assert_eq!(
            sound,
            vec![StitchedSpan { src_id: id_y, src_is_gpu: false, src_off: 0, dst_off: 83 + 256 + 37, len: 192, use_tail_seam: false, injected: true }],
            "explicitly mounted .ikv (pinned) must match by default, while unpinned cross-user span stays gated"
        );
        assert_eq!(spans.len(), 2, "expected both File X (from User A) and File Y (from .ikv) to match: {spans:?}");
        // both spans come from a different parent chain: these are injections, not cache hits
        assert_eq!(spans[0], StitchedSpan { src_id: id_a, src_is_gpu: true, src_off: 47, dst_off: 83, len: 256, use_tail_seam: false, injected: true });
        assert_eq!(spans[1], StitchedSpan { src_id: id_y, src_is_gpu: false, src_off: 0, dst_off: 83 + 256 + 37, len: 192, use_tail_seam: false, injected: true });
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

    #[test]
    fn chunk_cache_tail_seam_matching_and_pos0_separation() {
        let mut cc = ChunkCache::new();
        let doc_a: Vec<u32> = (1000..1128).collect(); // 128 tok (4 pages, < 1024!)
        let pages_a: Vec<Vec<u8>> = (0..4).map(|i| vec![i as u8; 64]).collect();
        let seam_a = HostSeam {
            swa_pages: (0..4).map(|lp| (lp, vec![(lp + 10) as u8; 64])).collect(),
            cs_seam: vec![1u8; 32],
            first_logits: None,
            pos0_valid: false, // BOS-stripped arbitrary-offset .ikv
        };
        assert!(cc.insert_host_chunk_with_seam(doc_a.clone(), pages_a.clone(), Some(seam_a), "a.ikv".into(), true));

        // 1. BOS-stripped entry must NOT match pos-0 exact prefix lookup!
        let mut p_pos0 = doc_a.clone();
        p_pos0.extend_from_slice(&[9000, 9001, 9002]);
        assert!(cc.find_prefix_any_tier(&p_pos0, 0, 0).is_none());

        // 2. Sub-1024-tok prompt with short suffix (< 1024) MUST match a mounted `.ikv` (`pinned=true`)
        //    with `use_tail_seam = true` EVEN WHEN `allow_injected = false` (no hidden `INK_SPAN_INJECT=1`!),
        //    whereas an unpinned cross-prefix host chunk (`pinned=false`) still requires `allow_injected = true`.
        let mut p_short = vec![50u32; 73]; // unaligned prefix
        p_short.extend_from_slice(&doc_a);
        p_short.extend_from_slice(&[8000, 8001, 8002, 8003, 8004]);
        let spans = cc.match_nope_spans(&p_short, 0, EXT, false);
        assert_eq!(spans.len(), 1, "mounted .ikv (pinned) must match mid-prompt without allow_injected");
        assert!(spans[0].injected, "the cartridge span is an injection");
        assert_eq!(spans[0].dst_off, 73);
        assert_eq!(spans[0].src_off, 0);
        assert_eq!(spans[0].len, 128);
        assert!(spans[0].use_tail_seam);

        let doc_unpinned: Vec<u32> = (2000..2128).collect();
        let seam_u = HostSeam {
            swa_pages: (0..4).map(|lp| (lp, vec![(lp + 30) as u8; 64])).collect(),
            cs_seam: vec![3u8; 32],
            first_logits: None,
            pos0_valid: false,
        };
        assert!(cc.insert_host_chunk_with_seam(doc_unpinned.clone(), pages_a.clone(), Some(seam_u), String::new(), false));
        let mut p_unpinned = vec![51u32; 73];
        p_unpinned.extend_from_slice(&doc_unpinned);
        p_unpinned.extend_from_slice(&[8000, 8001, 8002, 8003, 8004]);
        assert!(cc.match_nope_spans(&p_unpinned, 0, EXT, false).is_empty(),
                "an unpinned cross-prefix chunk must still require allow_injected");
        assert_eq!(cc.match_nope_spans(&p_unpinned, 0, EXT, true).len(), 1);

        // 3. Partial match that diverges BEFORE the cartridge's end must NOT set `use_tail_seam`
        //    and must stay clamped behind `swa_replay`!
        let mut p_partial = vec![50u32; 73];
        p_partial.extend_from_slice(&doc_a[..96]); // diverges before token 128!
        p_partial.extend_from_slice(&[8000; 20]);
        assert!(cc.match_nope_spans(&p_partial, 0, EXT, false).is_empty());

        // 4. `pos0_valid = true` (.ikv packed with `bos_sink == 0`) upgrades and hits `find_prefix_any_tier`!
        let seam_a_pos0 = HostSeam {
            swa_pages: (0..4).map(|lp| (lp, vec![(lp + 20) as u8; 64])).collect(),
            cs_seam: vec![2u8; 32],
            first_logits: None,
            pos0_valid: true,
        };
        assert!(cc.insert_host_chunk_with_seam(doc_a.clone(), pages_a, Some(seam_a_pos0), "a_pos0.ikv".into(), true));
        let hit = cc.find_prefix_any_tier(&p_pos0, 0, 0).expect("pos0_valid .ikv must hit prefix cache");
        assert!(hit.0, "should hit Host tier");
        assert!(!hit.2, "strict prefix (not exact full prompt)");
    }
}

/// Room left for output: a caller that asks for the whole window gets what fits instead of an
/// error (OpenAI clamps the same way), so a battery never silently caps one arm.
pub fn clamp_max_new(max_ctx: usize, prompt_len: usize, max_new: usize) -> usize {
    max_new.min(max_ctx.saturating_sub(prompt_len + 1))
}

#[cfg(test)]
mod clamp_tests {
    use super::clamp_max_new;

    #[test]
    fn a_request_for_the_whole_window_gets_what_fits() {
        assert_eq!(clamp_max_new(32768, 100, 32768), 32667); // the window, minus the prompt
        assert_eq!(clamp_max_new(32768, 100, 50), 50);       // a smaller ask is untouched
        assert_eq!(clamp_max_new(32768, 32768, 2048), 0);    // a full prompt leaves nothing
    }
}

#[cfg(test)]
mod context_splice {
    use super::{splice_contexts, ChunkCache, CtxAttach};
    use crate::paged::KV_BLK;

    fn chunk(cc: &mut ChunkCache, tok: u32, pages: usize) -> u64 {
        cc.insert_gpu_chunk(vec![tok; pages * KV_BLK], (0..pages as u32).collect())
    }

    #[test]
    fn contexts_insert_at_their_offsets() {
        let mut cc = ChunkCache::new();
        let a = chunk(&mut cc, 10, 1);
        let b = chunk(&mut cc, 20, 2);
        let client: Vec<u32> = (0..(32 + 64 + 16)).collect();
        let mut prompt = client.clone();
        let ctxs = [CtxAttach::new(a, 1, 32), CtxAttach::new(b, 1, 128)];
        splice_contexts(&cc, &mut prompt, &ctxs, 4096).unwrap();
        assert_eq!(prompt.len(), 32 + 32 + 64 + 64 + 16, "gaps + a + b");
        assert_eq!(&prompt[..32], &client[..32]);
        assert!(prompt[32..64].iter().all(|&t| t == 10));
        assert_eq!(&prompt[64..128], &client[32..96]);
        assert!(prompt[128..192].iter().all(|&t| t == 20));
        assert_eq!(&prompt[192..], &client[96..]);
    }

    #[test]
    fn embedding_positions_shift_over_inserted_contexts() {
        let ctxs = [(32, 32), (128, 64)];
        let mut ov: Vec<(usize, Vec<f32>)> = [0, 31, 32, 64, 100, 111].into_iter().map(|p| (p, Vec::new())).collect();
        super::shift_overrides(&ctxs, &mut ov);
        let got: Vec<usize> = ov.iter().map(|(p, _)| *p).collect();
        assert_eq!(got, vec![0, 31, 64, 96, 196, 207]);
    }

    #[test]
    fn an_unaligned_entry_carries_no_near_window() {
        use crate::kv_native::SpanLookup;
        let mut cc = ChunkCache::new();
        let aligned = cc.insert_gpu_seam(vec![1; 64], vec![0, 1], vec![(0, 0)], vec![0; 16], None);
        let unaligned = cc.insert_gpu_seam(vec![1; 33], vec![0, 1], vec![(0, 0)], vec![0; 16], None);
        assert_eq!(SpanLookup::span_near(&cc, aligned), Some(1));
        assert_eq!(SpanLookup::span_near(&cc, unaligned), Some(0));
    }

    #[test]
    fn a_range_of_a_context_inserts_only_its_pages() {
        let mut cc = ChunkCache::new();
        let toks: Vec<u32> = (0..3 * KV_BLK).map(|i| 100 + i as u32).collect();
        let a = cc.insert_gpu_chunk(toks.clone(), vec![0, 1, 2]);
        let mut prompt = vec![7u32; 32 + 16];
        splice_contexts(&cc, &mut prompt, &[CtxAttach::range(a, 1, 32, 1, 1)], 4096).unwrap();
        assert_eq!(prompt.len(), 32 + KV_BLK + 16);
        assert_eq!(&prompt[32..64], &toks[32..64], "page 1 of the context, not its start");
        assert!(prompt[..32].iter().all(|&t| t == 7) && prompt[64..].iter().all(|&t| t == 7));
        // from_page alone runs through the end
        let mut through = vec![7u32; 16];
        splice_contexts(&cc, &mut through, &[CtxAttach::range(a, 1, 0, 1, 0)], 4096).unwrap();
        assert_eq!(through.len(), 2 * KV_BLK + 16);
        assert_eq!(&through[..64], &toks[32..]);
        // a range past the end, or starting beyond it, is refused before admission
        assert!(splice_contexts(&cc, &mut vec![7u32; 16], &[CtxAttach::range(a, 1, 0, 1, 3)], 4096).is_err());
        assert!(splice_contexts(&cc, &mut vec![7u32; 16], &[CtxAttach::range(a, 1, 0, 3, 1)], 4096).is_err());
        assert_eq!(super::ctx_range_pages(&CtxAttach::new(a, 1, 0), 3), Ok(3));
    }

    #[test]
    fn a_context_must_be_page_aligned_and_ascending() {
        let mut cc = ChunkCache::new();
        let a = chunk(&mut cc, 10, 1);
        let mut p = vec![1u32; 64];
        let c1 = [CtxAttach::new(a, 1, 33)];
        assert!(splice_contexts(&cc, &mut p, &c1, 4096).is_err());
        // a context may end the sequence: the publisher's logits supply the first token
        let mut p2 = vec![1u32; 32];
        let c2 = [CtxAttach::new(a, 1, 32)];
        assert!(splice_contexts(&cc, &mut p2, &c2, 4096).is_ok());
        assert_eq!(p2.len(), 64);
        // a later context overlaps an earlier one
        let mut p3 = vec![1u32; 64];
        let c3 = [CtxAttach::new(a, 1, 32), CtxAttach::new(a, 1, 32)];
        assert!(splice_contexts(&cc, &mut p3, &c3, 4096).is_err());
    }
}
