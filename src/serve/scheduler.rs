use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::shared_kv::{self, Aperture, KvStats, Mount};
use crate::cpu_decode::{CpuDecoder, CpuModel, CpuStreamState};
use crate::engine::{BatchSample, Engine, PackedSeg, PrefillOpts, EXT, MAX_BATCH};
use crate::ikv::{IkvCartridge, IkvHeader};
use crate::metal::CmdBuf;
use crate::paged::{INVALID, KV_BLK};
use crate::sampler::Sampler;
use crate::scr::RowReloc;
use crate::specdec::{
    verify_greedy, verify_rejection_deterministic_rows, verify_rejection_deterministic_topk,
    verify_rejection_stochastic_rows, verify_rejection_stochastic_topk,
    DualSamDrafter, SpecCfg, TokenSam,
};
use super::cache::*;
use super::*;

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

pub(super) struct ThinkingBudgetState {
    pub(super) cfg: ThinkingBudget,
    pub(super) in_thinking: bool,
    pub(super) used: usize,
}

impl ThinkingBudgetState {
    pub(super) fn from_opt(cfg: Option<ThinkingBudget>) -> Option<Self> {
        cfg.map(|c| Self { cfg: c, in_thinking: false, used: 0 })
    }

    /// Observe one emitted token; returns `true` when the hard thinking budget is reached while
    /// still inside `<|content_thinking|>` and needs forced close injection.
    pub(super) fn observe(&mut self, tok: u32) -> bool {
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

    pub(super) fn near_limit(&self) -> bool {
        self.in_thinking && self.used + 1 >= self.cfg.max_tokens
    }
}

pub(super) struct QueuedReq {
    pub(super) id: u64,
    pub(super) req: ServeReq,
    pub(super) skips: usize,
    pub(super) thinking_budget: Option<ThinkingBudget>,
    pub(super) embd_overrides: Vec<(usize, Vec<f32>)>,
    /// Content-addressed cache-key tokens (present when `embd_overrides` is non-empty; bit 31 = 1 on vision positions).
    pub(super) cache_keys: Option<Vec<u32>>,
    /// Pages this request writes for its prompt, from the admission plan.
    pub(super) demand: Demand,
    pub(super) stop_tokens: Vec<u32>,
    pub(super) publish_output: Option<(String, String, u64, bool)>,
    pub(super) mounted_pages: usize,
    pub(super) prefilled_tokens: usize,
    pub(super) padded_tokens: usize,
}

/// One admission plan decided by `try_fit_queued` and executed verbatim by `try_admit_fcfs`
/// without re-querying `ChunkCache`.
pub(super) enum AdmitPlan {
    PeerBus { cover_prefix: Option<(bool, CacheId, bool)> },
    Prefix { on_host: bool, id: CacheId, exact: bool },
    NopeChunks(NopeChunkMatch),
    Stitched { prefix: Option<(bool, CacheId)>, spans: Vec<StitchedSpan> },
    Fresh,
}

pub(super) struct RequestPlan {
    pub(super) demand: Demand,
    pub(super) plan: AdmitPlan,
}

/// A context range this request mounts once the prefill frontier reaches its position.
pub(super) struct PendingMount {
    pub(super) at: usize,
    pub(super) id: shared_kv::CtxId,
    pub(super) gain: usize,
    pub(super) from_page: usize,
    pub(super) pages: usize,
}

impl QueuedReq {
    pub(super) fn cache_keys(&self) -> &[u32] {
        self.cache_keys.as_deref().unwrap_or(&self.req.prompt)
    }
}

pub(super) struct ActiveSeq {
    pub(super) id: u64,
    pub(super) slot: usize,
    pub(super) state: SeqState,
    pub(super) prompt: Vec<u32>,
    pub(super) max_new: usize,
    pub(super) sample: BatchSample,
    pub(super) seed: u64,
    pub(super) eos: Option<u32>,
    /// Tokens already committed in KV/CS for this sequence.
    pub(super) n_past: usize,
    /// Tokens reused from PrefixCache (never recomputed).
    pub(super) cached_tokens: usize,
    /// Pages this sequence writes for its prompt, from its admission plan.
    pub(super) demand: Demand,
    /// True if `n_past` sits mid-page on a shared page (will COW on next write).
    pub(super) needs_cow_tail: bool,
    /// Generated tokens so far.
    pub(super) output: Vec<u32>,
    /// Optional explicit prefix split point `P` (multiple of 32) to cache once reached.
    pub(super) cache_split_at: Option<usize>,
    /// Optional hard thinking-token budget tracker.
    pub(super) thinking_budget: Option<ThinkingBudgetState>,
    /// Content-addressed cache-key tokens for multimodal prompts (`None` for text-only prompts).
    pub(super) cache_keys: Option<Vec<u32>>,
    /// O(1) Dual Suffix Automaton (prompt + generated tokens) for zero-cost verbatim speculation.
    pub(super) sam: DualSamDrafter,
    /// Read-only cursor `(state, match_len)` into `PagedBatchEngine::ikv_sam`.
    pub(super) ikv_state: usize,
    pub(super) ikv_ml: usize,
    /// shared-K/V contexts this sequence reads (detached when the slot is retired)
    pub(super) mounts: Vec<Mount>,
    /// contexts whose position the prefill has not reached yet, in ascending order
    pub(super) pending: VecDeque<PendingMount>,
    /// Deferred SWA + conv-state replay for the most recently mounted `Near` span (executed packed
    /// inside `step_unified` / `step_prefill` with `skip_full = true`).
    pub(super) pending_replay: Option<DeferredReplay>,
    /// Additional stop token ids beyond `eos`.
    pub(super) stop_tokens: Vec<u32>,
    /// If set, publish the committed page-aligned range as a reusable span on completion:
    /// `(sender, summary, ttl, capture_seam)`.
    pub(super) publish_output: Option<(String, String, u64, bool)>,
    /// Action metrics recorded for `kv_serve` placements.
    pub(super) mounted_pages: usize,
    pub(super) prefilled_tokens: usize,
    pub(super) padded_tokens: usize,
    /// Why this sequence transitioned to `SeqState::Done`.
    pub(super) finish_reason: &'static str,
    /// True if any mount came from a synthetic control lane (`Zero`/`Header`): never auto-capture into prefix cache.
    pub(super) has_control_mount: bool,
}

impl ActiveSeq {
    pub(super) fn cache_keys(&self) -> &[u32] {
        self.cache_keys.as_deref().unwrap_or(&self.prompt)
    }

    /// Check whether emitting `tok` (with committed length `next_n_past`) terminates this sequence.
    #[inline]
    pub(super) fn check_stop(&self, tok: u32, next_n_past: usize, max_ctx: usize) -> Option<&'static str> {
        if self.eos == Some(tok) {
            Some("eos")
        } else if self.stop_tokens.contains(&tok) {
            Some("stop")
        } else if self.output.len() >= self.max_new {
            Some("length")
        } else if next_n_past + 1 >= max_ctx {
            Some("max_ctx")
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn observe_sam(&mut self, tok: u32, ikv_sam: &TokenSam) {
        if !self.sam.static_sam.is_empty() || !self.sam.dynamic_sam.is_empty() {
            self.sam.observe_committed(tok);
        }
        if !ikv_sam.is_empty() {
            let (st, ml) = ikv_sam.step_cursor_ext(self.ikv_state, self.ikv_ml, tok);
            self.ikv_state = st;
            self.ikv_ml = ml;
        }
    }
}

/// Background CPU decode worker spawned when a GPU decode stream is demoted during a long prefill.
/// Signals `stop` to finish its current token cleanly and hand back its updated `CpuStreamState`
/// so the scheduler can immediately promote it back to the GPU!
pub(super) struct CpuOffloadWorker {
    pub(super) id: u64,
    pub(super) prompt: Vec<u32>,
    pub(super) max_new: usize,
    pub(super) sample: BatchSample,
    pub(super) seed: u64,
    pub(super) eos: Option<u32>,
    pub(super) stop_tokens: Vec<u32>,
    pub(super) cached_tokens: usize,
    pub(super) mounted_pages: usize,
    pub(super) prefilled_tokens: usize,
    pub(super) padded_tokens: usize,
    pub(super) prev_output: Vec<u32>,
    pub(super) cache_keys: Option<Vec<u32>>,
    pub(super) has_control_mount: bool,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) handle: Option<std::thread::JoinHandle<(CpuDecoder, CpuStreamState, Vec<u32>, Option<&'static str>, Option<ThinkingBudgetState>)>>,
}

/// CPU-decoded stream whose worker has finished/stopped cleanly and is waiting for GPU KV pages
/// or a free stream slot before calling `promote_stream_to_gpu` (prevents page-pool OOM panics
/// when concurrent swarm streams temporarily occupy the pages freed during demotion).
pub(super) struct ParkedCpuStream {
    pub(super) id: u64,
    pub(super) prompt: Vec<u32>,
    pub(super) max_new: usize,
    pub(super) sample: BatchSample,
    pub(super) seed: u64,
    pub(super) eos: Option<u32>,
    pub(super) stop_tokens: Vec<u32>,
    pub(super) cached_tokens: usize,
    pub(super) mounted_pages: usize,
    pub(super) prefilled_tokens: usize,
    pub(super) padded_tokens: usize,
    pub(super) output: Vec<u32>,
    pub(super) thinking_budget: Option<ThinkingBudgetState>,
    pub(super) cache_keys: Option<Vec<u32>>,
    pub(super) has_control_mount: bool,
    pub(super) state: CpuStreamState,
}

/// In-flight pipelined `B == 1` GPU decode step (matches `Session::generate`'s 2-step pipeline so
/// the GPU stays 100% busy while the host streams tokens, parses SSE, and checks the request queue).
pub(super) struct InflightB1 {
    pub(super) req_id: u64,
    pub(super) slot: usize,
    pub(super) pos: usize,
    pub(super) cb: CmdBuf,
    /// `--logits-dump`: the step also reduced its logits on the device
    pub(super) dumped: bool,
}

/// Multi-stream paged serving engine with FCFS no-overcommit scheduler, packed prefill,
/// GPU sampling, Phase 3d `ChunkCache` (exact-prefix sharing + COW + NoPE full-slot chunks),
/// and optional dynamic CPU↔GPU decode demotion/promotion for prefill/decode asymmetry.
pub struct PagedBatchEngine<'a> {
    pub eng: &'a Engine,
    pub(super) tracker: AdmissionTracker,
    pub(super) prefix_sharing: bool,
    pub(super) chunk_reuse: bool,
    pub(super) stitch_pad: bool,
    pub(super) chunk_swa_replay: usize,
    /// reuse spans whose rows were computed under a different prefix (a peer span or a cartridge).
    /// A reuse policy, not an authorization check: off by default so a prompt does not silently
    /// compose foreign rows; the swarm sets it deliberately.
    pub(super) span_inject: bool,
    pub(super) cpu_offload: bool,
    pub(super) prefill_demote_thresh: usize,
    pub(super) cpu_model: Option<Arc<CpuModel>>,
    pub(super) cpu_decoder: Option<CpuDecoder>,
    pub(super) cpu_worker: Option<CpuOffloadWorker>,
    pub(super) pending_promote: Option<ParkedCpuStream>,
    pub(super) inflight_b1: Option<InflightB1>,
    pub(super) spec: SpecCfg,
    /// Empirical acceptance EMA for pure-SAM multi-stream rounds (`[0]` greedy, `[1]` stochastic),
    /// keeping `--spec-lookup` ROI-gated so low-accept stochastic wide batches stay on full-speed gigadecode.
    pub(super) sam_acc_ema: [f32; 2],
    /// Shared immutable Suffix Automaton across all mounted `.ikv` cartridges (0 per-stream clone).
    pub(super) ikv_sam: TokenSam,
    pub(super) chunk_cache: ChunkCache,
    pub(super) next_id: u64,
    pub(super) free_slots: VecDeque<usize>,
    pub(super) queue: VecDeque<QueuedReq>,
    pub(super) active: Vec<ActiveSeq>,
    pub(super) done: BTreeMap<u64, SeqOutcome>,
    /// Requests the scheduler retired with an error (`SeqState::Failed`), keyed by id. Kept apart
    /// from `done` so every existing completion path is unchanged; the server turns it into a 503.
    pub(super) fail_reason: BTreeMap<u64, String>,
    pub(super) stats: ServeStats,
    /// Step events generated outside `step()` (e.g. draining `inflight_b1` during `forget`/
    /// `publish_native`/`kv_serve_ex`, or immediate frontier-mount emissions), merged into the next `step()`.
    pub(super) pending_ev: StepEvent,
    /// SCR (suffix cache reuse): reuse the surviving suffix of an edited context
    pub(super) scr: Option<crate::scr::ScrConfig>,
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
        let active: Vec<ActiveSeq> = self.active.drain(..).collect();
        for a in active {
            self.detach_bus(&a);
            self.eng.reset_stream(a.slot);
        }
        self.chunk_cache.clear(self.eng);
    }
}

impl<'a> PagedBatchEngine<'a> {
    /// Create a new multi-stream scheduler on a paged `Engine`.
    /// `max_batch` is clamped to `1..=eng.streams.min(MAX_BATCH)`.
    pub fn new(eng: &'a Engine, max_batch: usize) -> PagedBatchEngine<'a> {
        assert!(eng.paged_decode(), "PagedBatchEngine requires a paged Engine (LoadOpts.page_budget or INK_PAGED_KV=1)");
        assert!(!eng.tier_on(), "PagedBatchEngine cannot combine with the single-stream disk tier");
        eng.assert_nope("PagedBatchEngine");
        let mb = max_batch.clamp(1, eng.streams.min(MAX_BATCH));
        let (swa_cap, full_cap) = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (p.swa.n_pages, p.full.n_pages)
        };
        let free_slots: VecDeque<usize> = (0..mb).collect();
        PagedBatchEngine {
            eng,
            tracker: AdmissionTracker::new(mb, eng.max_ctx, eng.chunk, swa_cap, full_cap).with_swa_window(eng.swa_window()),
            prefix_sharing: true,
            chunk_reuse: false,
            stitch_pad: false,
            chunk_swa_replay: eng.swa_window(),
            span_inject: std::env::var("INK_SPAN_INJECT").is_ok(),
            cpu_offload: false,
            prefill_demote_thresh: 256,
            cpu_model: None,
            cpu_decoder: None,
            cpu_worker: None,
            pending_promote: None,
            inflight_b1: None,
            spec: SpecCfg::default(),
            sam_acc_ema: [0.82, 0.45],
            ikv_sam: TokenSam::new(),
            chunk_cache: ChunkCache::new(),
            next_id: 1,
            free_slots,
            queue: VecDeque::new(),
            active: Vec::new(),
            done: BTreeMap::new(),
            fail_reason: BTreeMap::new(),
            stats: ServeStats::default(),
            pending_ev: StepEvent::default(),
            scr: std::env::var("INK_SCR").ok().map(|_| crate::scr::ScrConfig {
                // Placement and relocation are page-granular: the seam can land anywhere inside a
                // 32-token page, so repair the rest of that page plus the next one (2 pages).
                repair_w: 2 * KV_BLK,
                // a mid-context edit replays its prefix so the recomputed rows are exact; the
                // trailing window still uses the bounded `EXT` replay
                swa_replay: usize::MAX,
                ..Default::default()
            }),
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

    /// Pad gaps before page-sized stitched `.ikv`/NoPE spans with the checkpoint's native
    /// `pad_token()` up to a 32-token page boundary so every mounted file attaches via zero-reloc
    /// page-aligned copy/share (zero KIVI unpack/repack, zero 2nd-pass quantization loss).
    pub fn with_stitch_pad(mut self, enabled: bool) -> Self {
        self.stitch_pad = enabled;
        self
    }

    /// SCR (suffix cache reuse) for context edits. `None` disables it.
    pub fn with_scr(mut self, cfg: Option<crate::scr::ScrConfig>) -> Self {
        self.scr = cfg;
        self
    }

    pub fn set_chunk_reuse(&mut self, enabled: bool) {
        self.chunk_reuse = enabled;
    }

    /// Configure the trailing SWA replay window (tokens) preserved after stitched NoPE chunks / `.ikv`
    /// cartridges (default: `EXT = 1024` for strict SWA window parity; smaller values e.g. `128..256`
    /// allow stitching even on shorter prompts at slight SWA approximation).
    /// Allow cross-prefix span reuse (injections). Off by default.
    pub fn with_span_inject(mut self, allow: bool) -> Self {
        self.span_inject = allow;
        self
    }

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
    /// If the cartridge carries a v2 trailing SWA + 3-tap conv seam, attaches it as a `HostSeam` so
    /// sub-1024-token files and arbitrary-offset end-of-prompt files paste with zero SWA replay!
    pub fn mount_ikv_cartridge(&mut self, cart: IkvCartridge) -> Result<(), String> {
        self.eng.assert_nope("mount_ikv_cartridge");
        cart.validate_for_engine(self.eng)?;
        let content_len = (cart.header.n_content_tokens as usize).min(cart.tokens.len());
        let squad_cold_tokens = if cart.header.has_squads() {
            cart.header.n_cold_pages as usize * KV_BLK
        } else {
            0
        };
        self.ikv_sam.add_document(&cart.tokens[..content_len]);
        let seam = cart.seam.map(|s| HostSeam {
            swa_pages: s.swa_pages,
            cs_seam: s.cs_seam,
            first_logits: None,
            pos0_valid: cart.header.bos_stripped == 0,
        });
        if !self.chunk_cache.insert_host_chunk_full(
            cart.tokens,
            content_len,
            squad_cold_tokens,
            cart.pages,
            cart.descs,
            seam,
            cart.header.label,
            true,
        ) {
            return Err("invalid or unaligned .ikv cartridge".into());
        }
        self.chunk_reuse = true;
        // `.ikv` v5 cartridges are directly copyable: auto-enable 32-token page alignment & baked
        // tail padding so every mounted cartridge copies raw pages straight into VRAM (0 KIVI reloc).
        self.stitch_pad = true;
        Ok(())
    }

    /// Mount a token-range slice `[start_tok .. end_tok)` (snapped inward to 32-token pages) of an
    /// `.ikv` cartridge from disk for ranged file reads (`sed`/line-range) with zero recomputation!
    /// Trailing slices that reach the cartridge's end also preserve its rebased SWA + CS seam.
    pub fn mount_ikv_slice(&mut self, path: &Path, start_tok: usize, end_tok: usize) -> Result<usize, String> {
        self.eng.assert_nope("mount_ikv_slice");
        let cart = crate::ikv::load_ikv(path).map_err(|e| format!("load {}: {e}", path.display()))?;
        cart.validate_for_engine(self.eng)?;
        let (toks, pages, descs, seam) = cart.slice_tokens_aligned_full(start_tok, end_tok)
            .ok_or_else(|| format!("empty aligned slice [{start_tok}..{end_tok}) in {}", path.display()))?;
        let n = toks.len();
        self.ikv_sam.add_document(&toks);
        let pos0_ok = start_tok == 0 && cart.header.bos_stripped == 0;
        let host_seam = seam.map(|s| HostSeam {
            swa_pages: s.swa_pages,
            cs_seam: s.cs_seam,
            first_logits: None,
            pos0_valid: pos0_ok,
        });
        let squad_cold_tokens = if start_tok == 0 && cart.header.has_squads() {
            (cart.header.n_cold_pages as usize * KV_BLK).min(n)
        } else {
            0
        };
        let label = format!("{}[{start_tok}..{end_tok}]", cart.header.label);
        if !self.chunk_cache.insert_host_chunk_full(toks, n, squad_cold_tokens, pages, descs, host_seam, label, true) {
            return Err(format!("failed to insert .ikv slice [{start_tok}..{end_tok})"));
        }
        self.chunk_reuse = true;
        self.stitch_pad = true;
        Ok(n)
    }

    /// Build a per-sequence `DualSamDrafter` + primed `.ikv` cursor (`O(prompt)` when speculation
    /// is enabled; empty zero-cost shell when neither `--dspark` nor `--spec-lookup` is active).
    pub(super) fn init_seq_sam(&self, prompt: &[u32], output: &[u32]) -> (DualSamDrafter, usize, usize) {
        let sam_on = self.spec.max_draft > 0 || self.eng.dspark_enabled();
        let min_m = self.spec.min_ngram.max(3);
        let max_k = crate::specdec::SPEC_MAX_VERIFY - 1;
        let mut sam = if sam_on {
            // Cap static prompt SAM to the last 32K tokens to bound build time (<3 ms) & host RAM.
            let p_slice = &prompt[prompt.len().saturating_sub(32768)..];
            DualSamDrafter::from_prompt(p_slice, min_m, max_k)
        } else {
            DualSamDrafter::new(min_m, max_k)
        };
        let (mut st, mut ml) = (0usize, 0usize);
        if sam_on && !self.ikv_sam.is_empty() {
            let tail = &prompt[prompt.len().saturating_sub(64)..];
            for &t in tail {
                (st, ml) = self.ikv_sam.step_cursor_ext(st, ml, t);
            }
        }
        if sam_on {
            for &t in output {
                sam.observe_committed(t);
                if !self.ikv_sam.is_empty() {
                    (st, ml) = self.ikv_sam.step_cursor_ext(st, ml, t);
                }
            }
        }
        (sam, st, ml)
    }

    /// Query both the sequence's `DualSamDrafter` (prompt + output) and the shared `.ikv` corpus SAM.
    /// Longest match wins; ties break in favor of the sequence's own SAM.
    pub(super) fn propose_sam(&self, ai: usize, min_match: usize, max_k: usize) -> Option<(usize, Vec<u32>)> {
        let a = &self.active[ai];
        let local = a.sam.propose(min_match, max_k);
        let ikv = if !self.ikv_sam.is_empty() {
            self.ikv_sam.propose_ext(a.ikv_state, a.ikv_ml, min_match, max_k)
        } else {
            None
        };
        match (local, ikv) {
            (Some((ll, lt)), Some((il, it))) => {
                if il > ll { Some((il, it)) } else { Some((ll, lt)) }
            }
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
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
        mut req: ServeReq,
        thinking_budget: Option<ThinkingBudget>,
        mut embd_overrides: Vec<(usize, Vec<f32>)>,
    ) -> Result<u64, String> {
        let mut supplied = 0usize;
        if !req.contexts.is_empty() {
            // `(at, len)` in final coordinates for the embedding overrides; `splice_contexts`
            // refuses a range that does not lie inside its context
            let ctx_spans: Vec<(usize, usize)> = req.contexts.iter()
                .map(|c| (c.at, self.chunk_cache.get(c.id)
                    .and_then(|e| super::ctx_range_pages(c, e.page_count()).ok())
                    .map_or(0, |np| np * KV_BLK * c.gain)))
                .collect();
            super::splice_contexts(&self.chunk_cache, &mut req.prompt, &req.contexts, self.eng.max_ctx)?;
            super::shift_overrides(&ctx_spans, &mut embd_overrides);
            supplied = ctx_spans.iter().map(|&(_, len)| len).sum();
        }
        let mut padded_tokens = 0usize;
        if self.stitch_pad
            && self.chunk_reuse
            && req.contexts.is_empty()
            && embd_overrides.is_empty()
            && !req.prompt.is_empty()
        {
            const BPE_EDGE_SLACK: usize = 2;
            let spans = self.chunk_cache.match_nope_spans_ex(
                &req.prompt,
                0,
                self.chunk_swa_replay,
                self.span_inject,
                BPE_EDGE_SLACK,
            );
            // For pinned `.ikv` v5 cartridges matched up to 0..=2 BPE-merged boundary tokens (e.g.
            // `\n` + `\n` -> `\n\n` at file delimiters), complete the exact cartridge token range
            // `[0..e.tokens.len()]` at a 32-token page boundary so attach does raw `memcpy`!
            let ikv_complete = |sp: &StitchedSpan| -> Option<(usize, usize)> {
                let e = self.chunk_cache.get(sp.src_id)?;
                if !e.pinned {
                    return None;
                }
                let sp_end = sp.src_off + sp.len;
                if sp.src_off <= BPE_EDGE_SLACK
                    && sp_end + BPE_EDGE_SLACK >= e.content_len
                    && sp_end <= e.tokens.len()
                {
                    let head_fix = sp.src_off;
                    let tail_fix = e.tokens.len() - sp_end;
                    return Some((head_fix, tail_fix));
                }
                None
            };
            let needs_stitch_pad = spans.iter().any(|sp| {
                if let Some((hf, tf)) = ikv_complete(sp) {
                    hf > 0 || tf > 0 || sp.dst_off % KV_BLK != 0
                } else {
                    sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0 && sp.dst_off % KV_BLK != 0
                }
            });
            if needs_stitch_pad {
                let pad_tok = self.eng.pad_token();
                let orig = &req.prompt;
                let max_allow = self.eng.max_ctx.saturating_sub(req.max_new);
                let mut padded = Vec::with_capacity(orig.len() + spans.len() * (2 * KV_BLK));
                let mut cursor = 0usize;
                for sp in &spans {
                    if sp.dst_off > cursor {
                        padded.extend_from_slice(&orig[cursor..sp.dst_off]);
                    }
                    let comp = ikv_complete(sp);
                    let (head_fix, tail_fix) = comp.unwrap_or((0, 0));
                    let want_align = comp.is_some() || (sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0);
                    if want_align {
                        let rem = padded.len() % KV_BLK;
                        if rem != 0 {
                            let need_pad = KV_BLK - rem;
                            let tail_left = orig.len().saturating_sub(sp.dst_off);
                            if padded.len() + need_pad + head_fix + tail_fix + tail_left <= max_allow {
                                padded.extend(std::iter::repeat_n(pad_tok, need_pad));
                                padded_tokens += need_pad;
                            }
                        }
                    }
                    if head_fix > 0 {
                        let tail_left = orig.len().saturating_sub(sp.dst_off);
                        if padded.len() + head_fix + tail_fix + tail_left <= max_allow {
                            let e = self.chunk_cache.get(sp.src_id).unwrap();
                            padded.extend_from_slice(&e.tokens[..head_fix]);
                            padded_tokens += head_fix;
                        }
                    }
                    let end = sp.dst_off + sp.len;
                    padded.extend_from_slice(&orig[sp.dst_off..end]);
                    if tail_fix > 0 {
                        let tail_left = orig.len().saturating_sub(end);
                        if padded.len() + tail_fix + tail_left <= max_allow {
                            let e = self.chunk_cache.get(sp.src_id).unwrap();
                            let sp_end = sp.src_off + sp.len;
                            padded.extend_from_slice(&e.tokens[sp_end..]);
                            padded_tokens += tail_fix;
                        }
                    }
                    cursor = end;
                }
                if cursor < orig.len() {
                    padded.extend_from_slice(&orig[cursor..]);
                }
                if padded_tokens > 0 {
                    req.prompt = padded;
                    self.stats.padded_tokens += padded_tokens;
                }
            }
        }
        req.max_new = self.tracker.clamp_max_new(req.prompt.len(), req.max_new);
        // Max-ctx still sees the whole logical stream; page demand charges only the written gaps.
        if req.prompt.len() + req.max_new > self.eng.max_ctx {
            self.stats.rejected += 1;
            return Err(format!("request length {} exceeds max_ctx {}", req.prompt.len() + req.max_new, self.eng.max_ctx));
        }
        if let Err(e) = self.tracker.validate_request(req.prompt.len() - supplied, req.max_new) {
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
        self.queue.push_back(QueuedReq {
            id,
            req,
            skips: 0,
            thinking_budget,
            embd_overrides,
            cache_keys,
            demand: Demand::default(),
            stop_tokens: Vec::new(),
            publish_output: None,
            mounted_pages: 0,
            prefilled_tokens: 0,
            padded_tokens,
        });
        self.stats.admitted += 1;
        Ok(id)
    }

    /// Unmap `[at .. at + remove)` full/SWA pages on active sequence `req_id` without shifting
    /// subsequent logical positions (hole-free sparse-attention / forget composition).
    pub fn forget(&mut self, req_id: u64, at: usize, remove: usize) -> Result<usize, String> {
        if self.inflight_b1.is_some() {
            let mut ev = StepEvent::default();
            self.drain_inflight_b1(&mut ev);
            self.pending_ev.emitted.extend(ev.emitted);
            self.pending_ev.finished.extend(ev.finished);
        }
        let a = self.active.iter().find(|a| a.id == req_id)
            .ok_or_else(|| format!("unknown or inactive request {req_id}"))?;
        if at.saturating_add(remove) > a.n_past {
            return Err(format!("forget range {at}+{remove} exceeds sequence n_past {}", a.n_past));
        }
        Ok(self.eng.forget(a.slot, at, remove))
    }

    /// Cancel a queued or active request and immediately release its pages and stream slot.
    pub fn cancel(&mut self, id: u64) -> bool {
        if let Some(pos) = self.queue.iter().position(|q| q.id == id) {
            let q = self.queue.remove(pos).unwrap();
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens: Vec::new(),
                prompt_tokens: q.req.prompt.len(), cached_tokens: 0,
                finish_reason: "cancelled", span_id: None,
                mounted_pages: q.mounted_pages, prefilled_tokens: q.prefilled_tokens, padded_tokens: q.padded_tokens,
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
            self.detach_bus(&a);
            self.eng.reset_stream(a.slot);
            self.free_slots.push_back(a.slot);
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens: a.output,
                prompt_tokens: a.prompt.len(), cached_tokens: a.cached_tokens,
                finish_reason: "cancelled", span_id: None,
                mounted_pages: a.mounted_pages, prefilled_tokens: a.prefilled_tokens, padded_tokens: a.padded_tokens,
            });
            self.stats.cancelled += 1;
            return true;
        }
        if self.cpu_worker.as_ref().is_some_and(|cw| cw.id == id) {
            let mut cw = self.cpu_worker.take().unwrap();
            cw.stop.store(true, Ordering::Release);
            let mut tokens = cw.prev_output;
            if let Some(h) = cw.handle.take() {
                if let Ok((dec, _, extra, _, _)) = h.join() {
                    self.cpu_decoder = Some(dec);
                    tokens.extend_from_slice(&extra);
                }
            }
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens,
                prompt_tokens: cw.prompt.len(), cached_tokens: cw.cached_tokens,
                finish_reason: "cancelled", span_id: None,
                mounted_pages: cw.mounted_pages, prefilled_tokens: cw.prefilled_tokens, padded_tokens: cw.padded_tokens,
            });
            self.stats.cancelled += 1;
            return true;
        }
        if self.pending_promote.as_ref().is_some_and(|p| p.id == id) {
            let p = self.pending_promote.take().unwrap();
            self.done.insert(id, SeqOutcome {
                id, state: SeqState::Cancelled, tokens: p.output,
                prompt_tokens: p.prompt.len(), cached_tokens: p.cached_tokens,
                finish_reason: "cancelled", span_id: None,
                mounted_pages: p.mounted_pages, prefilled_tokens: p.prefilled_tokens, padded_tokens: p.padded_tokens,
            });
            self.stats.cancelled += 1;
            return true;
        }
        false
    }

    /// Prefill a context on a scratch slot, publish it and reset the slot. The token vector is
    /// truncated to a whole number of pages (so the published tokens are exactly the published
    /// rows), and the returned notification is what a reader places before its own prompt.
    pub fn publish_context(&mut self, tokens: &[u32], sender: &str, summary: &str, ttl: u64, mode: &str)
        -> Result<(shared_kv::CtxId, String), String>
    {
        self.publish_native(tokens, &[], "", sender, summary, ttl, mode)
    }

    /// Token-first publication with default trailing SWA+CS seam capture (`seam = true`).
    pub fn publish_native(&mut self, tokens: &[u32], embd: &[(usize, Vec<f32>)], encoder_fp: &str,
                          sender: &str, summary: &str, ttl: u64, mode: &str)
        -> Result<(shared_kv::CtxId, String), String>
    {
        self.publish_native_ex(tokens, embd, encoder_fp, sender, summary, ttl, mode, true)
    }

    /// Token-first publication with explicit seam capture policy (`seam = false` pins full-attention
    /// NoPE pages only, costing zero SWA VRAM; readers mounting `Near` replay the window on demand).
    #[allow(clippy::too_many_arguments)]
    pub fn publish_native_ex(&mut self, tokens: &[u32], embd: &[(usize, Vec<f32>)], encoder_fp: &str,
                             sender: &str, summary: &str, ttl: u64, mode: &str, seam: bool)
        -> Result<(shared_kv::CtxId, String), String>
    {
        let aligned = (tokens.len() / KV_BLK) * KV_BLK;
        if aligned == 0 { return Err(format!("context is {} tokens, need at least {KV_BLK}", tokens.len())); }
        let t = &tokens[..aligned];
        if t.len() >= self.eng.max_ctx {
            return Err(format!("context {} tok >= max_ctx {}", t.len(), self.eng.max_ctx));
        }
        for &(pos, _) in embd {
            if pos >= t.len() { return Err(format!("embedding at {pos} is outside the published {}-token range", t.len())); }
        }
        let keys = crate::vision::build_vision_cache_keys(t, embd);
        let keys = if encoder_fp.is_empty() {
            keys
        } else {
            // Bind the encoder identity as one extra key at every overridden position.
            let mut h = 0xcbf29ce484222325u64;
            for b in encoder_fp.as_bytes() { h ^= *b as u64; h = h.wrapping_mul(0x100000001b3); }
            let mut out = keys;
            for &(pos, _) in embd {
                out[pos] ^= (h as u32) | 0x8000_0000;
            }
            out
        };
        let pm = shared_kv::Publish::parse(mode)
            .ok_or_else(|| format!("unknown publish mode {mode}"))?;
        // Drain any in-flight B=1 decode step before touching the paged pool or scratch slots.
        if self.inflight_b1.is_some() {
            let mut ev = StepEvent::default();
            self.drain_inflight_b1(&mut ev);
            self.pending_ev.emitted.extend(ev.emitted);
            self.pending_ev.finished.extend(ev.finished);
        }
        let (base_swa, base_full) = crate::paged::seq_page_demand_for(t.len(), self.eng.swa_keep_pages());
        // `Copy`/`Header` prefill on `slot` (1x) AND allocate private output pages (2x) before `slot`
        // resets; `Zero` does not prefill `slot` at all (1x only). `seam = false` allocates 0 SWA output pages.
        let out_swa = if seam { base_swa } else { 0 };
        let (need_swa, need_full) = match pm {
            shared_kv::Publish::Copy | shared_kv::Publish::Header => (base_swa + out_swa, base_full * 2),
            shared_kv::Publish::Share => (base_swa, base_full),
            shared_kv::Publish::Zero => (out_swa, base_full),
        };
        let (res_swa, res_full) = self.tracker.reserved_remaining(&self.active_demands());
        loop {
            let (fs, ff) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().ok_or_else(|| "publish_native needs paged K/V".to_string())?;
                (p.free_pages(0), p.free_pages(1))
            };
            if fs >= res_swa + need_swa && ff >= res_full + need_full {
                break;
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &[]) {
                return Err(format!(
                    "insufficient KV capacity for publish_context: needs {need_full} full + {need_swa} SWA pages"
                ));
            }
        }
        if pm == shared_kv::Publish::Zero {
            // `Zero` allocates private zero-filled pages without reading any stream slot.
            self.eng.gpu.sync();
            let id = self.chunk_cache.publish_native(self.eng, 0, t, &keys, 0, t.len(), sender, summary, ttl, pm, seam)
                .map_err(|e| e.to_string())?;
            let text = self.chunk_cache.get(id).map(|e| e.notice()).unwrap_or_default();
            return Ok((id, text));
        }
        let slot = self.free_slots.pop_front().ok_or_else(|| "no free stream slot for publish_context".to_string())?;
        self.eng.gpu.sync();
        self.eng.reset_stream(slot);
        self.eng.set_tokens_on(slot, 0, &t);
        self.eng.set_embd_overrides(slot, embd);
        self.eng.ensure_batch(t.len().min(self.eng.chunk));
        let mut p0 = 0usize;
        while p0 < t.len() {
            let n = (t.len() - p0).min(self.eng.chunk);
            let seg = PackedSeg { seq: slot, p0, len: n, want_logits: seam && p0 + n == t.len(),
                                  sample: BatchSample::greedy(), swa_min_kpos: 0 };
            self.eng.prefill_packed(&[seg]).waitUntilCompleted();
            p0 += n;
        }
        self.eng.paged_finish_prefill_on(slot);
        let res = self.chunk_cache.publish_native(self.eng, slot, t, &keys, 0, t.len(), sender, summary, ttl, pm, seam);
        let id = match res {
            Ok(id) => id,
            Err(e) => {
                self.eng.reset_stream(slot);
                self.free_slots.push_back(slot);
                return Err(e.to_string());
            }
        };
        if seam && pm == shared_kv::Publish::Share {
            let fl = (self.eng.logits().to_vec(), self.eng.loop_cd.get().to_bits(), self.eng.loop_cd_pass.get());
            if let Err(e) = self.chunk_cache.set_first_logits(id, fl) {
                self.eng.reset_stream(slot);
                self.free_slots.push_back(slot);
                return Err(e.to_string());
            }
        }
        self.eng.reset_stream(slot);
        self.free_slots.push_back(slot);
        let text = self.chunk_cache.get(id).map(|e| e.notice()).unwrap_or_default();
        Ok((id, text))
    }

    /// The pages of `c`'s range; contexts are validated by `splice_contexts` before admission.
    fn ctx_pages(&self, c: &crate::serve::CtxAttach) -> usize {
        self.chunk_cache.get(c.id).and_then(|e| super::ctx_range_pages(c, e.page_count()).ok()).unwrap_or(0)
    }

    /// The final position of the last mount (all contexts ascend).
    fn context_end(&self, ctxs: &[crate::serve::CtxAttach]) -> usize {
        ctxs.iter().map(|c| c.at + self.ctx_pages(c) * KV_BLK * c.gain).max().unwrap_or(0)
    }

    /// Contexts resolved to mount ranges, in request order.
    fn pending_mounts(&self, ctxs: &[crate::serve::CtxAttach]) -> VecDeque<PendingMount> {
        ctxs.iter().filter_map(|c| {
            let np = self.ctx_pages(c);
            (np > 0).then(|| PendingMount { at: c.at, id: c.id, gain: c.gain, from_page: c.from_page, pages: c.pages })
        }).collect()
    }

    /// Logical token length mounted by `p` (resolving `pages == 0` against the span's page count).
    fn pending_mount_len(&self, p: &PendingMount) -> usize {
        let Some(e) = self.chunk_cache.get(p.id) else { return 0; };
        let np_all = e.page_count();
        let from = p.from_page.min(np_all);
        let np = if p.pages == 0 { np_all.saturating_sub(from) } else { p.pages };
        np * KV_BLK * p.gain
    }

    /// Choose `Aperture::Far` (zero-replay full-attention mount) when a later contiguous mount in
    /// `pending[start..]` is mathematically guaranteed to overwrite the entire SWA ring and conv
    /// state (`m_end - cur_end >= 2 * swa_window`, or carries a full seam covering `>= swa_window`),
    /// avoiding dead synchronous `B = 1` SWA replays with bit-exact final KV/CS state.
    fn contiguous_mount_aperture_from(
        &self,
        pending: &VecDeque<PendingMount>,
        start: usize,
        cur_end: usize,
    ) -> Aperture {
        let swa_w = self.eng.swa_window();
        if swa_w == 0 {
            return Aperture::Near;
        }
        let mut pos = cur_end;
        for pm in pending.iter().skip(start) {
            if pm.at != pos {
                break;
            }
            let Some(e) = self.chunk_cache.get(pm.id) else { break; };
            let np_all = e.page_count();
            let from = pm.from_page.min(np_all);
            let np = if pm.pages == 0 { np_all.saturating_sub(from) } else { pm.pages };
            let m_len = np * KV_BLK * pm.gain;
            if m_len == 0 {
                break;
            }
            let m_end = pm.at + m_len;
            if m_len >= swa_w && matches!(e.kind, shared_kv::Publish::Share | shared_kv::Publish::Copy) {
                let reaches_tail = from + np == np_all && e.tokens.len() == np_all * KV_BLK;
                let has_seam = reaches_tail && e.has_seam() && e.swa_page_count() > 0;
                if (has_seam && m_end.saturating_sub(cur_end) >= swa_w)
                    || m_end.saturating_sub(cur_end) >= 2 * swa_w
                {
                    return Aperture::Far;
                }
            }
            pos = m_end;
        }
        Aperture::Near
    }

    fn contiguous_mount_aperture(&self, pending: &VecDeque<PendingMount>, cur_end: usize) -> Aperture {
        self.contiguous_mount_aperture_from(pending, 0, cur_end)
    }

    /// SCR edit path: if the prompt diverges *inside* a cached ancestor, materialise the ancestor's
    /// pages in `slot`, then relocate its surviving spans and compute only the difference. The
    /// ancestor shares a run with the prompt at any offset, not necessarily the opening. Returns
    /// `Err(q)` (leaving `q` untouched) when this is not an edit we can serve.
    fn try_scr_edit(&mut self, q: QueuedReq, slot: usize, ev: &mut StepEvent) -> Result<(), QueuedReq> {
        use crate::scr::Span;
        let Some(cfg) = self.scr else { return Err(q) };
        if !q.req.sample.is_greedy() || q.req.prompt.len() < KV_BLK { return Err(q); }
        let Some((cid, run)) = self.chunk_cache.find_ancestor(q.cache_keys()) else { return Err(q) };
        if run < cfg.min_span_len { return Err(q); }
        let Some(e) = self.chunk_cache.get(cid) else { return Err(q) };
        let old_len = e.tokens.len();
        // The plan, not a common-prefix length, decides whether this is an edit: a pure reuse
        // (prompt prefix/extension) is the ordinary prefix path's job, and a reuse after repair
        // must be worth the relocation.
        let plan = crate::scr::plan_scr(&e.tokens, &q.req.prompt, cfg);
        let diverges_inside = plan.spans.iter()
            .any(|s| matches!(s, Span::Compute { new_start, .. } if *new_start < old_len));
        if !diverges_inside || plan.reused_tokens < cfg.min_span_len { return Err(q); }
        let on_host = !e.is_gpu();
        let cid = if on_host {
            // promotion allocates the entry's pages; fall back instead of exhausting the pool
            let (need_full, need_swa) = e.promote_page_need();
            let fits = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().expect("paged pool");
                p.free_pages(1) >= need_full && p.free_pages(0) >= need_swa
            };
            if !fits { return Err(q); }
            self.chunk_cache.promote_host_prefix(self.eng, cid)
        } else { cid };
        let (old_toks, full_pids, swa_pids, cs_seam) = {
            let e = self.chunk_cache.get(cid).expect("ancestor entry missing");
            let (fp, seam) = e.gpu_pids().expect("ancestor must be GPU-resident");
            (e.tokens.clone(), fp.to_vec(),
             seam.map(|s| s.swa_pids.clone()).unwrap_or_default(),
             seam.map(|s| s.cs_seam.clone()).unwrap_or_default())
        };
        self.chunk_cache.touch(cid);

        // materialise the ancestor exactly as a prefix hit would: shared pages, no copies
        {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for (logical, &pid) in full_pids.iter().enumerate() { p.share_page(slot, 1, logical, pid); }
            for &(logical, pid) in &swa_pids { p.share_page(slot, 0, logical, pid); }
            p.seqs[slot].n_pos = old_len;
        }
        if !cs_seam.is_empty() { self.eng.restore_stream_cs(slot, &cs_seam); }
        self.eng.sync_stream_tables(slot);

        let QueuedReq {
            id, req, thinking_budget, cache_keys, stop_tokens, publish_output,
            mounted_pages, prefilled_tokens, padded_tokens, ..
        } = q;
        let new_len = req.prompt.len();
        let st = crate::scr::apply_scr_plan(self.eng, slot, &old_toks, &req.prompt, plan, cfg);
        let first_tok = st.first_token;
        let n_past = new_len;
        // the prompt is charged once; the replay work SCR must do (conv seam + SWA window) is a
        // separate counter, so `cached ⊆ prompt` stays true
        self.stats.cached_tokens += st.plan.reused_tokens;
        self.stats.prompt_tokens += new_len;
        self.stats.scr_edits += 1;
        self.stats.scr_replayed_tokens += st.prefilled_tokens;
        let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&req.prompt, &[first_tok]);
        let mut seq = ActiveSeq {
            id,
            slot,
            state: SeqState::Decoding,
            prompt: req.prompt,
            max_new: req.max_new,
            sample: req.sample,
            seed: req.seed,
            eos: req.eos,
            n_past,
            cached_tokens: st.plan.reused_tokens,
            demand: super::demand_for_prefix_for(new_len, st.plan.reused_tokens, self.eng.chunk, self.eng.swa_window()),
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            thinking_budget: ThinkingBudgetState::from_opt(thinking_budget),
            cache_keys,
            sam,
            ikv_state,
            ikv_ml,
            mounts: Vec::new(),
            pending: VecDeque::new(),
            pending_replay: None,
            stop_tokens,
            publish_output,
            mounted_pages,
            prefilled_tokens,
            padded_tokens,
            finish_reason: "",
            has_control_mount: false,
        };
        self.stats.gen_tokens += 1;
        seq.output.push(first_tok);
        if let Some(tb) = seq.thinking_budget.as_mut() { let _ = tb.observe(first_tok); }
        ev.emitted.push((seq.id, first_tok));
        if let Some(reason) = seq.check_stop(first_tok, seq.n_past, self.eng.max_ctx) {
            seq.state = SeqState::Done;
            seq.finish_reason = reason;
            self.finish_active_seq(seq, false, ev);
        } else {
            self.active.push(seq);
        }
        Ok(())
    }

    /// Unified retirement path for every completed GPU sequence: optional multi-turn prefix capture,
    /// optional `publish_output` span creation, mount detachment, stream reset, slot recycling, and
    /// `SeqOutcome` recording.
    fn finish_active_seq(&mut self, a: ActiveSeq, consumed_final: bool, ev: &mut StepEvent) {
        let reason = if a.finish_reason.is_empty() { "length" } else { a.finish_reason };
        let hit_stop = reason == "eos" || reason == "stop";
        // Skip implicit prefix-tree capture when `publish_output` is set: KV-native callers manage
        // span lifetime & seam residency explicitly via `/v1/kv/serve` + `/context/release` and
        // must not double-pin SWA pages or trigger spurious host spills.
        if self.prefix_sharing && a.publish_output.is_none() && self.eng.swa_min_kpos(a.slot) == 0 && !a.has_control_mount {
            if !consumed_final
                && a.n_past > a.prompt.len()
                && a.n_past >= KV_BLK
                && a.prompt.len() + a.output.len() == a.n_past + 1
            {
                let mut full_toks = Vec::with_capacity(a.n_past);
                full_toks.extend_from_slice(a.cache_keys());
                full_toks.extend_from_slice(&a.output[..a.n_past - a.prompt.len()]);
                self.capture_prefix_from_slot(a.slot, &full_toks, None);
            } else if consumed_final && !hit_stop && a.prompt.len() + a.output.len() >= KV_BLK {
                // Lookahead step consumed the real non-stop final token at `cur_pos + 1`.
                let mut full_toks = Vec::with_capacity(a.prompt.len() + a.output.len());
                full_toks.extend_from_slice(a.cache_keys());
                full_toks.extend_from_slice(&a.output);
                self.capture_prefix_from_slot(a.slot, &full_toks, None);
            }
        }
        let span_id = if let Some((ref sender, ref summary, ttl, seam)) = a.publish_output {
            let committed = if consumed_final {
                a.prompt.len() + a.output.len()
            } else {
                a.n_past
            };
            let aligned = (committed / KV_BLK) * KV_BLK;
            if aligned >= KV_BLK {
                let take_out = committed.saturating_sub(a.prompt.len()).min(a.output.len());
                let mut toks = Vec::with_capacity(a.prompt.len() + take_out);
                toks.extend_from_slice(&a.prompt);
                toks.extend_from_slice(&a.output[..take_out]);
                let mut keys = Vec::with_capacity(a.prompt.len() + take_out);
                keys.extend_from_slice(a.cache_keys());
                keys.extend_from_slice(&a.output[..take_out]);
                if toks.len() >= aligned {
                    self.chunk_cache.publish_native(
                        self.eng, a.slot, &toks[..aligned], &keys[..aligned],
                        0, aligned, sender, summary, ttl, shared_kv::Publish::Share, seam,
                    ).ok()
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        self.detach_bus(&a);
        self.eng.reset_stream(a.slot);
        self.free_slots.push_back(a.slot);
        ev.finished.push(a.id);
        self.done.insert(a.id, SeqOutcome {
            id: a.id,
            state: SeqState::Done,
            tokens: a.output,
            prompt_tokens: a.prompt.len(),
            cached_tokens: a.cached_tokens,
            finish_reason: reason,
            span_id,
            mounted_pages: a.mounted_pages,
            prefilled_tokens: a.prefilled_tokens,
            padded_tokens: a.padded_tokens,
        });
        self.stats.completed += 1;
    }

    /// A plan whose frontier is a mounted span: sample the publisher's next-token logits, then
    /// continue as a decoding sequence.
    fn start_after_mount(&mut self, q: QueuedReq, slot: usize, mounts: Vec<Mount>,
                         pending: VecDeque<PendingMount>, cached_tokens: usize, has_control_mount: bool,
                         ev: &mut StepEvent) {
        let Some(last_id) = mounts.last().filter(|m| m.tail).map(|m| m.id) else {
            if !mounts.is_empty() {
                return self.retire_unmountable(q, slot, mounts,
                    "a context range that stops short of its tail has no first logits".into(), ev);
            }
            return self.retire_unmountable(q, slot, mounts, "a plan cannot end on an empty mount list".into(), ev);
        };
        let fl = self.chunk_cache.get(last_id)
            .and_then(|e| e.gpu_pids())
            .and_then(|(_, seam)| seam)
            .and_then(|s| s.first_logits.clone());
        let Some((lg, _, _)) = fl else {
            return self.retire_unmountable(q, slot, mounts,
                "a context at the frontier has no first logits".into(), ev);
        };
        let first_tok = self.sample_first(slot, q.req.sample, q.req.seed, &lg);
        let plen = q.req.prompt.len();
        self.eng.set_tokens_on(slot, plen, &[first_tok]);
        let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[first_tok]);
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
            cached_tokens,
            demand: q.demand,
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
            cache_keys: q.cache_keys,
            sam,
            ikv_state,
            ikv_ml,
            mounts,
            pending,
            pending_replay: None,
            stop_tokens: q.stop_tokens,
            publish_output: q.publish_output,
            mounted_pages: q.mounted_pages,
            prefilled_tokens: q.prefilled_tokens,
            padded_tokens: q.padded_tokens,
            finish_reason: "",
            has_control_mount,
        };
        self.stats.gen_tokens += 1;
        seq.output.push(first_tok);
        if let Some(tb) = seq.thinking_budget.as_mut() { let _ = tb.observe(first_tok); }
        ev.emitted.push((seq.id, first_tok));
        if let Some(reason) = seq.check_stop(first_tok, seq.n_past, self.eng.max_ctx) {
            seq.state = SeqState::Done;
            seq.finish_reason = reason;
            self.finish_active_seq(seq, false, ev);
        } else {
            self.active.push(seq);
        }
    }

    /// Map each context at its `at`. Mounts at the frontier happen now; later ones are queued for
    /// `step_prefill`. A context released in between retires the request cleanly instead of taking
    /// the GPU thread down with it.
    pub(super) fn admit_peer_bus(&mut self, mut q: QueuedReq, slot: usize,
                                cover_prefix: Option<(bool, CacheId, bool)>,
                                ev: &mut StepEvent) {
        let ctxs = std::mem::take(&mut q.req.contexts);
        // The previous turn's span already holds every mounted page (capture pins whatever the stream
        // mapped). Reuse it instead of mounting: same rows, one attachment, and the reader's own tail
        // is not prefilled again.
        if let Some((on_host, id, exact)) = cover_prefix {
            let id = if on_host { self.chunk_cache.promote_host_prefix(self.eng, id) } else { id };
            self.attach_cached_prefix(q, slot, id, exact, ev);
            return;
        }
        let mut pending = self.pending_mounts(&ctxs);
        let mut mounts = Vec::with_capacity(ctxs.len());
        let mut n_past = 0usize;
        let mut has_control_mount = false;
        let mut pending_replay: Option<DeferredReplay> = None;
        while pending.front().is_some_and(|p| p.at == n_past) {
            let p = pending.pop_front().unwrap();
            let is_ctrl = self.chunk_cache.get(p.id)
                .is_some_and(|e| matches!(e.kind, shared_kv::Publish::Zero | shared_kv::Publish::Header));
            let aperture = self.contiguous_mount_aperture(&pending, p.at + self.pending_mount_len(&p));
            let (m, dr) = match self.chunk_cache.attach_range_deferred(self.eng, slot, p.id, p.from_page, p.pages, p.at, p.gain, aperture) {
                Ok(v) => v,
                Err(e) => return self.retire_unmountable(q, slot, mounts, e.to_string(), ev),
            };
            if let Err(e) = shared_kv::assert_mounted_dense(self.eng, &m) {
                let mut ms = mounts; ms.push(m);
                return self.retire_unmountable(q, slot, ms, e.to_string(), ev);
            }
            has_control_mount |= is_ctrl;
            n_past = p.at + m.len;
            self.stats.mount_replayed_tokens += m.replay;
            mounts.push(m);
            if dr.is_some() {
                pending_replay = dr;
                break;
            }
        }
        self.eng.set_tokens_on(slot, 0, &q.req.prompt);
        // the context supplied these tokens: they are read from shared pages, never prefilled
        self.stats.prompt_tokens += n_past;
        self.stats.cached_tokens += n_past;
        if n_past > 0 {
            self.stats.prefix_hits += 1;
        }
        if pending.is_empty() && pending_replay.is_none() && n_past == q.req.prompt.len() {
            return self.start_after_mount(q, slot, mounts, pending, n_past, has_control_mount, ev);
        }
        let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[]);
        self.active.push(ActiveSeq {
            id: q.id,
            slot,
            state: SeqState::Prefilling,
            prompt: q.req.prompt,
            max_new: q.req.max_new,
            sample: q.req.sample,
            seed: q.req.seed,
            eos: q.req.eos,
            n_past,
            cached_tokens: n_past,
            demand: q.demand,
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
            cache_keys: q.cache_keys,
            sam,
            ikv_state,
            ikv_ml,
            mounts,
            pending,
            pending_replay,
            stop_tokens: q.stop_tokens,
            publish_output: q.publish_output,
            mounted_pages: q.mounted_pages,
            prefilled_tokens: q.prefilled_tokens,
            padded_tokens: q.padded_tokens,
            finish_reason: "",
            has_control_mount,
        });
    }

    /// Undo a partial mount, free the slot and cancel the request with its reason.
    fn retire_unmountable(&mut self, q: QueuedReq, slot: usize, mounts: Vec<Mount>, why: String, ev: &mut StepEvent) {
        for m in &mounts { self.chunk_cache.detach(self.eng, m); }
        self.eng.reset_stream(slot);
        self.free_slots.push_back(slot);
        let reason = format!("context mount failed: {why}");
        let prompt_tokens = q.req.prompt.len();
        let cached = mounts.iter().map(|m| m.len).sum();
        self.fail_seq(q.id, prompt_tokens, cached, reason, ev);
    }

    fn detach_bus(&mut self, a: &ActiveSeq) {
        for m in &a.mounts { self.chunk_cache.detach(self.eng, m); }
    }

    pub fn peer_stats(&mut self) -> KvStats { self.chunk_cache.kv_stats() }
    pub fn shared_info(&self, id: shared_kv::CtxId) -> Option<shared_kv::CtxInfo> { self.chunk_cache.info(id) }
    pub fn shared_list(&self) -> Vec<shared_kv::CtxInfo> { self.chunk_cache.list() }
    pub fn release_peer(&mut self, id: shared_kv::CtxId) -> Result<(), String> {
        self.chunk_cache.release(self.eng, id).map_err(|e| e.to_string())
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
        let id = self.chunk_cache.insert_gpu_chunk(tokens.to_vec(), full_pids);
        self.chunk_cache.set_vram_bytes(id, self.eng);
        Ok(())
    }

    pub fn has_work(&self) -> bool {
        !self.queue.is_empty() || !self.active.is_empty() || self.cpu_worker.is_some() || self.pending_promote.is_some()
    }

    pub fn take_done(&mut self, id: u64) -> Option<SeqOutcome> {
        self.done.remove(&id)
    }

    /// The reason a request was retired with an error, if it was. Read alongside `take_done`.
    pub fn take_fail(&mut self, id: u64) -> Option<String> {
        self.fail_reason.remove(&id)
    }

    /// Retire a request the scheduler cannot serve with an explicit error instead of an empty
    /// completion. `ev` must be the step's event so the server drains it and reports the failure.
    pub(super) fn fail_seq(&mut self, id: u64, prompt_tokens: usize, cached_tokens: usize,
                           reason: String, ev: &mut StepEvent) {
        eprintln!("[inkling serve-paged] request {id} failed: {reason}");
        self.fail_reason.insert(id, reason);
        self.done.insert(id, SeqOutcome {
            id, state: SeqState::Failed, tokens: Vec::new(),
            prompt_tokens, cached_tokens,
            finish_reason: "failed", span_id: None,
            mounted_pages: 0, prefilled_tokens: 0, padded_tokens: 0,
        });
        self.stats.rejected += 1;
        ev.finished.push(id);
    }

    /// Pending prefill + deferred SWA replay tokens across active prefilling sequences (capped at one chunk).
    pub(super) fn pending_prefill_tokens(&self) -> usize {
        self.active.iter()
            .filter(|a| a.state == SeqState::Prefilling)
            .map(|a| a.prompt.len().saturating_sub(a.n_past) + a.pending_replay.map_or(0, |dr| dr.end - dr.r0))
            .sum::<usize>()
            .min(self.eng.chunk)
    }

    /// Demote one active GPU decoding stream to a background `CpuDecoder` thread so it keeps
    /// generating tokens concurrently while the GPU executes a long prefill chunk.
    pub(super) fn maybe_demote_for_prefill(&mut self, prefill_tokens: usize) {
        if !self.cpu_offload || prefill_tokens < self.prefill_demote_thresh
            || self.cpu_worker.is_some() || self.pending_promote.is_some()
        {
            return;
        }
        let Some(model) = self.cpu_model.as_ref().cloned() else { return };
        // Pick an active decoding stream with remaining tokens to generate (skip streams requesting
        // `publish_output` so their GPU pages remain resident for span publication on finish).
        let Some(idx) = self.active.iter().position(|a| {
            a.state == SeqState::Decoding && !a.output.is_empty() && a.output.len() < a.max_new && a.publish_output.is_none()
        }) else { return };

        let a = self.active.remove(idx);
        let next_tok = *a.output.last().unwrap();
        let cpu_state = self.eng.demote_stream_to_cpu(a.slot, next_tok);
        // the CPU copy owns the rows now; drop the cache claims the mounts held
        self.detach_bus(&a);
        self.free_slots.push_back(a.slot);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let loop_cd = self.eng.loop_cd.get();
        let loop_cd_pass = self.eng.loop_cd_pass.get();
        let max_ctx = self.eng.max_ctx;
        let max_new = a.max_new;
        let already = a.output.len();
        let eos = a.eos;
        let stop_tokens = a.stop_tokens.clone();
        let sample = a.sample;
        let seed = a.seed.wrapping_add(already as u64 * 0x9E37_79B9_7F4A_7C15);
        let nthreads = crate::cpu_moe::physical_cores().clamp(1, 16);
        let mut dec = self.cpu_decoder.take().unwrap_or_else(|| CpuDecoder::new(Arc::clone(&model), nthreads));

        let mut tb_bg = a.thinking_budget;

        let handle = std::thread::spawn(move || {
            let mut st = cpu_state;
            let mut smp = if sample.is_greedy() {
                None
            } else {
                Some(Sampler::new(sample.temp, sample.top_k, sample.top_p, model.softcap, seed))
            };
            let mut emitted = Vec::new();
            let mut finish_reason: Option<&'static str> = None;
            while !stop_bg.load(Ordering::Acquire) {
                if already + emitted.len() >= max_new {
                    finish_reason = Some("length");
                    break;
                }
                if st.n_pos + 1 >= max_ctx {
                    finish_reason = Some("max_ctx");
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
                if eos == Some(out_tok) {
                    finish_reason = Some("eos");
                    break;
                } else if stop_tokens.contains(&out_tok) {
                    finish_reason = Some("stop");
                    break;
                } else if already + emitted.len() >= max_new {
                    finish_reason = Some("length");
                    break;
                } else if st.n_pos + 1 >= max_ctx {
                    finish_reason = Some("max_ctx");
                    break;
                }
                let budget_hit = tb_bg.as_mut().is_some_and(|t| t.observe(out_tok));
                if budget_hit {
                    if let Some(tb) = tb_bg.take() {
                        let close_toks = &tb.cfg.force_close_toks;
                        let rem_ctx = max_ctx.saturating_sub(st.n_pos + close_toks.len() + 2);
                        let rem_gen = max_new.saturating_sub(already + emitted.len());
                        if !close_toks.is_empty() && rem_ctx > 0 && rem_gen > close_toks.len() {
                            // Consume `out_tok` plus `close_toks` through the CPU decoder so KV/CS stay exact.
                            let _ = dec.step(&mut st, out_tok, loop_cd, loop_cd_pass);
                            let mut next_t = out_tok;
                            for (ci, &ct) in close_toks.iter().enumerate() {
                                emitted.push(ct);
                                let (cam, clg) = dec.step(&mut st, ct, loop_cd, loop_cd_pass);
                                if ci + 1 == close_toks.len() {
                                    next_t = match smp.as_mut() {
                                        Some(s) => s.sample(clg),
                                        None => cam,
                                    };
                                }
                            }
                            st.next_tok = next_t;
                            emitted.push(next_t);
                            if eos == Some(next_t) {
                                finish_reason = Some("eos");
                                break;
                            } else if stop_tokens.contains(&next_t) {
                                finish_reason = Some("stop");
                                break;
                            } else if already + emitted.len() >= max_new {
                                finish_reason = Some("length");
                                break;
                            } else if st.n_pos + 1 >= max_ctx {
                                finish_reason = Some("max_ctx");
                                break;
                            }
                        }
                    }
                }
            }
            (dec, st, emitted, finish_reason, tb_bg)
        });

        self.cpu_worker = Some(CpuOffloadWorker {
            id: a.id,
            prompt: a.prompt,
            max_new: a.max_new,
            sample: a.sample,
            seed: a.seed,
            eos: a.eos,
            stop_tokens: a.stop_tokens,
            cached_tokens: a.cached_tokens,
            mounted_pages: a.mounted_pages,
            prefilled_tokens: a.prefilled_tokens,
            padded_tokens: a.padded_tokens,
            prev_output: a.output,
            cache_keys: a.cache_keys,
            has_control_mount: a.has_control_mount,
            stop,
            handle: Some(handle),
        });
        self.stats.cpu_demotions += 1;
    }

    /// Ensure GPU paged pool has at least `(need_swa, need_full)` free pages (evicting LRU cache
    /// entries if needed). Returns `true` iff promotion can proceed without exhausting the pool.
    pub(super) fn reserve_gpu_pages_for_promote(&mut self, need_swa: usize, need_full: usize) -> bool {
        loop {
            let (fs, ff) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                (p.free_pages(0), p.free_pages(1))
            };
            if fs >= need_swa && ff >= need_full {
                return true;
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &[]) {
                return false;
            }
            self.stats.prefix_evictions += 1;
        }
    }

    pub(super) fn finish_promote_parked(&mut self, p: ParkedCpuStream, ev: &mut StepEvent) {
        let slot = self.free_slots.pop_front().expect("promote requires free GPU slot");
        self.eng.promote_stream_to_gpu(slot, &p.state);
        self.eng.set_tokens_on(slot, p.state.n_pos, &[p.state.next_tok]);
        self.eng.set_stream_rng(slot, p.seed.wrapping_add(p.output.len() as u64 * 0x9E37_79B9_7F4A_7C15));
        let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&p.prompt, &p.output);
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
            cached_tokens: p.cached_tokens,
            demand: Demand::default(),
            needs_cow_tail: false,
            output: p.output,
            cache_split_at: None,
            thinking_budget: p.thinking_budget,
            cache_keys: p.cache_keys,
            sam,
            ikv_state,
            ikv_ml,
            mounts: Vec::new(),
            pending: VecDeque::new(),
            pending_replay: None,
            stop_tokens: p.stop_tokens,
            publish_output: None,
            mounted_pages: p.mounted_pages,
            prefilled_tokens: p.prefilled_tokens,
            padded_tokens: p.padded_tokens,
            finish_reason: "",
            has_control_mount: p.has_control_mount,
        });
        let promote_idx = self.active.len() - 1;
        if self.maybe_force_close_thinking(promote_idx, ev) {
            let a = self.active.remove(promote_idx);
            self.finish_active_seq(a, false, ev);
        }
        self.stats.cpu_promotions += 1;
    }

    /// Promote any parked or background CPU-decoding stream right back onto the GPU whenever no
    /// long prefill is pending, a GPU stream slot is free, and enough GPU KV pages are available.
    pub(super) fn try_promote_from_cpu(&mut self, ev: &mut StepEvent) {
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
            let est_swa = est_full.min(self.eng.swa_keep_pages());
            if !self.reserve_gpu_pages_for_promote(est_swa, est_full) {
                return;
            }
        }

        let mut cw = self.cpu_worker.take().unwrap();
        cw.stop.store(true, Ordering::Release);
        let (dec, st, extra, finish_reason, tb) = cw.handle.take().unwrap().join().expect("cpu decode worker panicked");
        self.cpu_decoder = Some(dec);

        let mut output = cw.prev_output;
        for &tok in &extra {
            output.push(tok);
            ev.emitted.push((cw.id, tok));
        }
        self.stats.cpu_decode_tokens += extra.len();
        self.stats.gen_tokens += extra.len();

        let done_reason = finish_reason.or_else(|| {
            if output.len() >= cw.max_new {
                Some("length")
            } else if st.n_pos + 1 >= self.eng.max_ctx {
                Some("max_ctx")
            } else {
                None
            }
        });
        if let Some(reason) = done_reason {
            ev.finished.push(cw.id);
            self.done.insert(cw.id, SeqOutcome {
                id: cw.id,
                state: SeqState::Done,
                tokens: output,
                prompt_tokens: cw.prompt.len(),
                cached_tokens: cw.cached_tokens,
                finish_reason: reason,
                span_id: None,
                mounted_pages: cw.mounted_pages,
                prefilled_tokens: cw.prefilled_tokens,
                padded_tokens: cw.padded_tokens,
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
            stop_tokens: cw.stop_tokens,
            cached_tokens: cw.cached_tokens,
            mounted_pages: cw.mounted_pages,
            prefilled_tokens: cw.prefilled_tokens,
            padded_tokens: cw.padded_tokens,
            output,
            thinking_budget: tb,
            cache_keys: cw.cache_keys,
            has_control_mount: cw.has_control_mount,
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
    pub(super) fn drain_inflight_b1(&mut self, ev: &mut StepEvent) {
        let Some(inf) = self.inflight_b1.take() else { return };
        let t0 = Instant::now();
        inf.cb.waitUntilCompleted();
        let tok = self.eng.read_token_dev_on(inf.slot, inf.pos + 1);
        // `--logits-dump`: the step's own rows, read now (before any later step reuses the scratch)
        if inf.dumped { self.eng.logit_dump_row(0, inf.pos, inf.slot, tok); }
        let Some(ai) = self.active.iter().position(|a| a.id == inf.req_id) else { return };
        let mut budget_hit = false;
        let mut finished = {
            let a = &mut self.active[ai];
            a.n_past = inf.pos + 1;
            a.needs_cow_tail = false;
            a.output.push(tok);
            a.observe_sam(tok, &self.ikv_sam);
            if let Some(tb) = a.thinking_budget.as_mut() {
                budget_hit = tb.observe(tok);
            }
            ev.emitted.push((a.id, tok));
            if let Some(reason) = a.check_stop(tok, a.n_past, self.eng.max_ctx) {
                a.state = SeqState::Done;
                a.finish_reason = reason;
                true
            } else {
                false
            }
        };
        if !finished && budget_hit {
            finished = self.maybe_force_close_thinking(ai, ev);
        }
        if finished {
            let a = self.active.remove(ai);
            self.finish_active_seq(a, false, ev);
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
        // logical clock: TTLs are counted in scheduler steps, and only unattached contexts expire
        let now = self.chunk_cache.tick();
        self.chunk_cache.expire(self.eng, now);
        let mut admit_ev = std::mem::take(&mut self.pending_ev);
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
        let use_unified = has_prefilling
            && has_decoding
            && !self.cpu_offload
            && !crate::engine::env_flag("INK_NO_UNIFIED_STEP")
            && !crate::logit_dump::enabled()
            && self.eng.loop_cd.get() == 0.0
            && self.eng.loop_kv.is_per_loop();
        let mut step_ev = if use_unified {
            self.tracker.last_was_prefill = false;
            self.step_unified(&mut admit_ev)
        } else {
            let Some(do_prefill) = self.tracker.pick_prefill(has_prefilling, has_decoding) else {
                return admit_ev;
            };
            if do_prefill {
                self.tracker.last_was_prefill = true;
                let ev = self.step_prefill(&mut admit_ev);
                // Right after a prefill chunk finishes, promote the CPU stream back to GPU if no more long prefill waits!
                self.try_promote_from_cpu(&mut admit_ev);
                ev
            } else {
                self.tracker.last_was_prefill = false;
                self.step_decode()
            }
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
            prefix_entries: self.chunk_cache.gpu_seam_count,
            prefix_evictions: self.chunk_cache.evictions,
            chunk_entries: self.chunk_cache.gpu_chunk_count,
            host_spills: self.chunk_cache.host_spills,
            host_promotions: self.chunk_cache.host_promotions,
            host_prefix_entries: self.chunk_cache.host_seam_count,
            host_chunk_entries: self.chunk_cache.host_chunk_count,
            host_cache_bytes: self.chunk_cache.host_used_bytes,
            disk_spills: self.chunk_cache.disk_spills,
            disk_promotions: self.chunk_cache.disk_promotions,
            disk_entries: self.chunk_cache.disk_seam_count + self.chunk_cache.disk_chunk_count,
            disk_cache_bytes: self.chunk_cache.disk_used_bytes,
            mounted_ikv: self.chunk_cache.mounted_ikv,
            free_swa_pages: free_swa,
            free_full_pages: free_full,
            total_swa_pages: tot_swa,
            total_full_pages: tot_full,
            reserved_swa_pages: res_swa,
            reserved_full_pages: res_full,
            proto_mem_dispatches: self.eng.proto_mem_dispatches(),
            subq_dispatches: self.eng.subq_dispatches(),
            subq_builds: self.eng.subq_builds(),
            ..self.stats
        }
    }

    // ------------------------------------------------------------------------ internals

    pub(super) fn active_demands(&self) -> Vec<ActiveDemand> {
        let pg = self.eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        self.active.iter().map(|a| {
            // a page this stream wrote has refs == 1; a page it maps from a mount or cache entry is
            // shared (refs > 1) and is not charged again.
            let (held_written_swa, held_written_full) = {
                let sq = &p.seqs[a.slot];
                let mut s = 0usize;
                for &pid in &sq.swa.entries {
                    if pid != INVALID && p.swa.pages.refs(pid) == 1 { s += 1; }
                }
                let mut f = 0usize;
                for &pid in &sq.full.entries {
                    if pid != INVALID && p.full.pages.refs(pid) == 1 { f += 1; }
                }
                (s, f)
            };
            // Once a stream finishes prefill (`SeqState::Decoding`), its prompt is completely written
            // and its transient prefill SWA slack has been retired by `paged_finish_prefill_on`:
            // only `cow + output growth` remains, never phantom prefill SWA pages!
            let (written_full, written_swa) = if a.state == SeqState::Decoding {
                (held_written_full, held_written_swa)
            } else {
                (a.demand.full, a.demand.swa)
            };
            ActiveDemand {
                prompt_len: a.prompt.len(),
                max_new: a.max_new,
                written_full,
                written_swa,
                held_written_swa,
                held_written_full,
                needs_cow_tail: a.needs_cow_tail,
            }
        }).collect()
    }

    /// Bounded cache-affinity pick for multi-agent swarms: if the head-of-line request has NO
    /// GPU-hot prefix hit and has been skipped `< 2` times, prefer a queued request (within the first
    /// 8 queued) that ALREADY matches a GPU-resident prefix so we reuse its hot VRAM pages before
    /// eviction spills them. Does NOT mutate `skips` until admission actually succeeds.
    pub(super) fn pick_next_queue_index(&self, cd_bits: u32, cd_pass: usize) -> usize {
        if !self.prefix_sharing || self.queue.len() <= 1 || self.chunk_cache.gpu_seam_count == 0 {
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
            if let Some((pid, _)) = self.chunk_cache.find_prefix(self.queue[qi].cache_keys(), cd_bits, cd_pass) {
                let mlen = self.chunk_cache.get(pid).unwrap().tokens.len();
                if best.map_or(true, |(_, bl)| mlen > bl) {
                    best = Some((qi, mlen));
                }
            }
        }
        best.map_or(0, |(qi, _)| qi)
    }

    /// Check if queued request `q_idx` fits in the paged pool (evicting unprotected LRU cache
    /// entries to Host RAM if needed), returning the exact `RequestPlan` for `try_admit_fcfs` to
    /// execute without re-querying `ChunkCache`.
    pub(super) fn try_fit_queued(&mut self, q_idx: usize, cd_bits: u32, cd_pass: usize) -> Option<RequestPlan> {
        loop {
            let head = &self.queue[q_idx];
            let keys = head.cache_keys();
            // A request that mounts contexts is resolved by the mount alone: its prompt begins with
            // rows it already shares, so prefix/span reuse would plan the same pages twice.
            let has_ctx = !head.req.contexts.is_empty();
            let ctx_end = if has_ctx { self.context_end(&head.req.contexts) } else { 0 };
            let pm_any = if self.prefix_sharing && !keys.is_empty() {
                self.chunk_cache.find_prefix_any_tier(keys, cd_bits, cd_pass)
            } else { None };
            // A cached span that covers every mounted page is the same pages: it replaces the
            // mounts, and charging both would count the context twice.
            let pm_any = if has_ctx {
                pm_any.filter(|&(_, id, _)| self.chunk_cache.get(id).is_some_and(|e| e.tokens.len() >= ctx_end))
            } else { pm_any };
            let pm_gpu = pm_any.and_then(|(on_host, id, exact)| if !on_host { Some((id, exact)) } else { None });
            let cm = if pm_any.is_none() && self.chunk_reuse && !has_ctx {
                self.chunk_cache.match_nope_chunks(keys)
            } else { None };
            let is_exact = pm_any.is_some_and(|(_, _, exact)| exact);
            let p0 = match pm_any {
                Some((_, id, _)) => self.chunk_cache.get(id).unwrap().tokens.len(),
                None => 0,
            };
            let spans = if !is_exact && cm.is_none() && self.chunk_reuse && !has_ctx {
                self.chunk_cache.match_nope_spans(keys, p0, self.chunk_swa_replay, self.span_inject)
            } else {
                Vec::new()
            };

            // an unaligned cached prefix copies its tail page on write
            let cow_tail = pm_any.map_or(false, |(_, id, _)| {
                self.chunk_cache.get(id).is_some_and(|e| e.tokens.len() % KV_BLK != 0)
            });

            // Extra transient & promotion headroom:
            // - Host/Disk prefix or context mounts: promoting them into VRAM allocates their full
            //   + SWA pages before `attach_*` runs.
            // - Aligned Host/Disk stitched spans: `attach_stitched_prompt` allocates fresh full (+ SWA)
            //   GPU pages to upload them.
            // - Host tail-seam paste / unaligned Host span: streaming reloc needs up to 2 tmp pages.
            let mut extra_swa = 0usize;
            let mut extra_full = 0usize;
            if let Some((true, hid, _)) = pm_any {
                let (pf, ps) = self.chunk_cache.get(hid).map_or((0, 0), |e| e.promote_page_need());
                extra_full += pf;
                extra_swa += ps;
            } else if has_ctx {
                let mut seen: Vec<CacheId> = Vec::new();
                for c in &head.req.contexts {
                    if seen.contains(&c.id) { continue; }
                    seen.push(c.id);
                    if let Some(e) = self.chunk_cache.get(c.id) {
                        if !e.is_gpu() {
                            let (pf, ps) = e.promote_page_need();
                            extra_full += pf;
                            extra_swa += ps;
                        }
                    }
                }
            }
            let mut host_seam_swa = 0usize;
            for sp in &spans {
                if !sp.src_is_gpu {
                    let aligned = sp.dst_off % KV_BLK == 0 && sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0;
                    if aligned {
                        extra_full += sp.len / KV_BLK;
                    }
                    if sp.use_tail_seam {
                        host_seam_swa = host_seam_swa.max(
                            self.chunk_cache.get(sp.src_id).map_or(0, |e| e.swa_page_count())
                        );
                    }
                }
            }
            if spans.iter().any(|sp| !sp.src_is_gpu && sp.use_tail_seam) {
                extra_swa += 2;
            }
            if spans.iter().any(|sp| {
                !sp.src_is_gpu && !(sp.dst_off % KV_BLK == 0 && sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0)
            }) {
                extra_full += 2;
            }

            let demands = self.active_demands();
            let (free_swa, free_full) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                (p.free_pages(0), p.free_pages(1))
            };
            let capture_cow = self.prefix_sharing
                && head.req.prompt.len() >= KV_BLK
                && head.req.prompt.len() % KV_BLK != 0;
            let cow = usize::from(cow_tail || capture_cow);
            let prompt_len = head.req.prompt.len();
            let (out_swa, out_full) = {
                let (p_swa, p_full) = crate::paged::seq_page_demand_for(prompt_len, self.eng.swa_keep_pages());
                let (t_swa, t_full) = crate::paged::seq_page_demand_for(prompt_len + head.req.max_new, self.eng.swa_keep_pages());
                (t_swa.saturating_sub(p_swa), t_full.saturating_sub(p_full))
            };
            // The placement law: charge the pages this request will *write*. A cached prefix,
            // mounted context or page-aligned stitched span is a refcount, not an allocation; an
            // unaligned stitch is a relocation that writes rows, so it is charged as written.
            let mut placement = crate::kv_native::Placement::new();
            let mut supplied = 0usize;
            if let Some((_, id, _)) = pm_any {
                // A mount is whole pages: an entry's sub-page tail is written, not mapped.
                let np = self.chunk_cache.get(id).expect("a matched prefix is resident").page_count();
                if np > 0 {
                    placement.map(&self.chunk_cache, id, 0, 0, 1).expect("a prefix starts at page 0");
                    supplied = np * KV_BLK;
                }
            } else if let Some(ref nm) = cm {
                let mut base = 0usize;
                for id in &nm.chunk_ids {
                    if base >= nm.replay_start { break; }
                    let clen = self.chunk_cache.get(*id).expect("a matched chunk is resident").page_count() * KV_BLK;
                    if clen == 0 { break; }
                    let take = clen.min(nm.replay_start - base);
                    let pages = take / KV_BLK;
                    if pages == 0 { break; }
                    if take == clen {
                        placement.map(&self.chunk_cache, *id, 0, 0, 1).expect("a chunk is whole pages");
                        base += take;
                    } else {
                        // a straddling chunk: its whole-page prefix is a mount, the rest is written
                        placement.map(&self.chunk_cache, *id, 0, pages as u32, 1).expect("whole pages");
                        base += pages * KV_BLK;
                        break;
                    }
                }
                supplied = base;
            } else if has_ctx {
                // the contexts are mounts; the prompt fills the gaps between them
                let mut cursor = 0usize;
                for c in &head.req.contexts {
                    let np = self.ctx_pages(c);
                    if np == 0 { continue; }
                    let at = c.at;
                    if at > cursor {
                        placement.append(&head.req.prompt[cursor..at]).expect("written gap");
                    }
                    placement.map(&self.chunk_cache, c.id, c.from_page as u32, c.pages as u32, c.gain as u32)
                        .expect("a context range is whole pages");
                    cursor = at + np * KV_BLK * c.gain;
                }
                if cursor < prompt_len {
                    placement.append(&head.req.prompt[cursor..]).expect("written tail");
                }
                supplied = prompt_len;
            }
            supplied = supplied.min(prompt_len);
            let mut cursor = supplied;
            for sp in &spans {
                if sp.dst_off > cursor {
                    placement.append(&head.req.prompt[cursor..sp.dst_off]).expect("written pages");
                }
                let aligned = sp.dst_off % KV_BLK == 0 && sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0;
                if aligned {
                    placement.map(&self.chunk_cache, sp.src_id, (sp.src_off / KV_BLK) as u32,
                                 (sp.len / KV_BLK) as u32, 1).expect("an aligned stitch maps whole pages");
                } else {
                    // streaming relocation writes these rows into freshly allocated pages
                    placement.append(&head.req.prompt[sp.dst_off..sp.dst_off + sp.len]).expect("written pages");
                }
                cursor = cursor.max(sp.dst_off + sp.len);
            }
            if cursor < prompt_len {
                placement.append(&head.req.prompt[cursor..]).expect("written pages");
            }
            // The ids came from this store in this function; nothing can have removed them. A
            // failure here is a construction bug, not a case to estimate around.
            let base = match placement.resolve(&self.chunk_cache) {
                Ok(r) => r.demand_for(&self.chunk_cache, self.eng.chunk, self.eng.swa_window()),
                Err(e) => panic!(
                    "candidate placement does not resolve: {e:?} ({}, prompt {prompt_len})",
                    placement.shape(&self.chunk_cache)),
            };
            // `attach_stitched_prompt` clears the stream's SWA before pasting a Host tail seam, so
            // the pasted seam occupies the stream's own SWA window rather than stacking on top of
            // `base.swa` (on top of the 2 transient strip-reloc tmp pages already in `extra_swa`).
            extra_swa += host_seam_swa.min(self.eng.swa_keep_pages()).saturating_sub(base.swa);
            let need = crate::kv_native::Demand {
                swa: base.swa + out_swa + cow,
                full: base.full + out_full + cow,
            };
            if free_swa >= extra_swa
                && free_full >= extra_full
                && self.tracker.can_admit(&demands, free_swa - extra_swa, free_full - extra_full, need)
            {
                let plan = if has_ctx {
                    AdmitPlan::PeerBus { cover_prefix: pm_any }
                } else if let Some((on_host, id, true)) = pm_any {
                    AdmitPlan::Prefix { on_host, id, exact: true }
                } else if let Some(nm) = cm {
                    AdmitPlan::NopeChunks(nm)
                } else if !spans.is_empty() {
                    AdmitPlan::Stitched {
                        prefix: pm_any.map(|(on_host, id, _)| (on_host, id)),
                        spans,
                    }
                } else if let Some((on_host, id, false)) = pm_any {
                    AdmitPlan::Prefix { on_host, id, exact: false }
                } else {
                    AdmitPlan::Fresh
                };
                return Some(RequestPlan { demand: base, plan });
            }

            // Protect every GPU cache entry referenced by this candidate before LRU eviction!
            let mut skip_ids: Vec<CacheId> = Vec::new();
            if let Some((id, _)) = pm_gpu { skip_ids.push(id); }
            if let Some(ref nm) = cm { skip_ids.extend_from_slice(&nm.chunk_ids); }
            for sp in &spans {
                if sp.src_is_gpu && !skip_ids.contains(&sp.src_id) {
                    skip_ids.push(sp.src_id);
                }
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &skip_ids) {
                // Never deadlock protecting a cache entry whose own GPU pages block admission
                // (spilling it to Host RAM frees its VRAM while keeping its KV reusable!).
                if !self.chunk_cache.evict_one_lru(self.eng, &[]) {
                    return None;
                }
            }
        }
    }

    pub(super) fn try_admit_fcfs(&mut self, ev: &mut StepEvent) {
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        while !self.queue.is_empty() && !self.free_slots.is_empty() {
            let mut q_idx = self.pick_next_queue_index(cd_bits, cd_pass);
            if self.queue[q_idx].req.contexts.iter().any(|c| self.chunk_cache.get(c.id).is_none()) {
                // a context released after enqueue: the request references something gone. Fail it
                // explicitly; never silently recompute its prompt.
                let q = self.queue.remove(q_idx).unwrap();
                self.fail_seq(q.id, q.req.prompt.len(), 0,
                    "a mounted context was released before admission".into(), ev);
                continue;
            }
            let mut fits = self.try_fit_queued(q_idx, cd_bits, cd_pass);
            if fits.is_none() && q_idx != 0 {
                // Never let an oversized GPU-hot request stall a smaller head-of-line request.
                q_idx = 0;
                fits = self.try_fit_queued(0, cd_bits, cd_pass);
            }
            if fits.is_none() {
                // Deadlock breaker: if no active streams remain and `try_fit_queued(0)` already
                // evicted all evictable cache pages, the head-of-line request is permanently
                // inadmissible on this pool — retire it cleanly instead of spinning at 100% CPU.
                if self.active.is_empty() && !self.queue.is_empty() {
                    let q = self.queue.pop_front().unwrap();
                    let reason = format!(
                        "insufficient KV capacity: prompt {} + max_new {} needs more KV pages than the pool can free",
                        q.req.prompt.len(), q.req.max_new);
                    let prompt_tokens = q.req.prompt.len();
                    self.fail_seq(q.id, prompt_tokens, 0, reason, ev);
                    continue;
                }
                break;
            }
            for k in 0..q_idx {
                self.queue[k].skips += 1;
            }

            let mut q = self.queue.remove(q_idx).unwrap();
            let req_plan = fits.unwrap();
            q.demand = req_plan.demand;
            let slot = self.free_slots.pop_front().unwrap();
            self.eng.reset_stream(slot);
            self.eng.set_stream_rng(slot, q.req.seed);
            if !q.embd_overrides.is_empty() {
                self.eng.set_embd_overrides(slot, &q.embd_overrides);
            }
            if let AdmitPlan::PeerBus { cover_prefix } = req_plan.plan {
                self.admit_peer_bus(q, slot, cover_prefix, ev);
                self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
                continue;
            }

            // SCR: an edit inside a cached ancestor -- relocate the surviving suffix, compute only the
            // difference. Needs the ancestor materialised in the slot first, so it is decided here.
            if self.scr.is_some() {
                match self.try_scr_edit(q, slot, ev) {
                    Ok(()) => {
                        self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
                        continue;
                    }
                    Err(back) => q = back,
                }
            }

            // Execute the exact plan decided by `try_fit_queued` without re-querying `ChunkCache`.
            match req_plan.plan {
                AdmitPlan::PeerBus { .. } => unreachable!(),
                AdmitPlan::Prefix { on_host, id, exact } => {
                    let id = if on_host { self.chunk_cache.promote_host_prefix(self.eng, id) } else { id };
                    self.attach_cached_prefix(q, slot, id, exact, ev);
                }
                AdmitPlan::NopeChunks(nm) => {
                    self.attach_nope_chunks(q, slot, nm);
                }
                AdmitPlan::Stitched { prefix, spans } => {
                    let prefix_id = prefix.map(|(on_host, id)| {
                        if on_host { self.chunk_cache.promote_host_prefix(self.eng, id) } else { id }
                    });
                    self.attach_stitched_prompt(q, slot, prefix_id, spans);
                }
                AdmitPlan::Fresh => {
                    self.eng.set_tokens_on(slot, 0, &q.req.prompt);
                    let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[]);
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
                        cached_tokens: 0,
                        demand: q.demand,
                        needs_cow_tail: false,
                        output: Vec::new(),
                        cache_split_at: None,
                        thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
                        cache_keys: q.cache_keys,
                        sam,
                        ikv_state,
                        ikv_ml,
                        mounts: Vec::new(),
                        pending: VecDeque::new(),
                        pending_replay: None,
                        stop_tokens: q.stop_tokens,
                        publish_output: q.publish_output,
                        mounted_pages: q.mounted_pages,
                        prefilled_tokens: q.prefilled_tokens,
                        padded_tokens: q.padded_tokens,
                        finish_reason: "",
                        has_control_mount: false,
                    });
                }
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
    pub(super) fn attach_stitched_prompt(
        &mut self,
        q: QueuedReq,
        slot: usize,
        prefix_id: Option<CacheId>,
        spans: Vec<StitchedSpan>,
    ) {
        self.eng.assert_nope("cross-user NoPE chunk stitching");
        let t0 = Instant::now();

        // Pre-resolve every span BEFORE mutating any GPU/cache state so IDs stay consistent.
        enum ResolvedSrc {
            GpuPids(Vec<u32>),
            HostPages(Vec<Vec<u8>>, Option<Vec<Vec<u8>>>),
        }
        enum ResolvedTailSeam {
            Gpu { swa_lp0: usize, swa_pids: Vec<u32>, cs_seam: Vec<u8> },
            Host { swa_lp0: usize, swa_pages: Vec<Vec<u8>>, cs_seam: Vec<u8> },
        }
        impl ResolvedTailSeam {
            fn swa_lp0(&self) -> usize {
                match self {
                    Self::Gpu { swa_lp0, .. } | Self::Host { swa_lp0, .. } => *swa_lp0,
                }
            }
            fn cs_seam(&self) -> &[u8] {
                match self {
                    Self::Gpu { cs_seam, .. } | Self::Host { cs_seam, .. } => cs_seam,
                }
            }
        }
        struct ResolvedSpan {
            src: ResolvedSrc,
            tail_seam: Option<ResolvedTailSeam>,
            entry_len: usize,
            src_off: usize,
            src_off_in_slice: usize,
            dst_off: usize,
            len: usize,
            aligned: bool,
        }
        let mut resolved: Vec<ResolvedSpan> = Vec::with_capacity(spans.len());
        let mut pinned_gpu_pids: Vec<u32> = Vec::new();
        let mut pinned_gpu_swa_pids: Vec<u32> = Vec::new();
        for sp in &spans {
            let src_p0 = sp.src_off / KV_BLK;
            let src_p1 = (sp.src_off + sp.len).div_ceil(KV_BLK);
            let aligned = sp.dst_off % KV_BLK == 0 && sp.src_off % KV_BLK == 0 && sp.len % KV_BLK == 0;
            self.chunk_cache.touch(sp.src_id);
            let e = self.chunk_cache.get(sp.src_id).expect("stitched span source missing");
            let entry_len = e.tokens.len();
            let (src, tail_seam) = match &e.tier {
                CacheTier::Gpu { full_pids, seam } => {
                    let pids = full_pids[src_p0..src_p1].to_vec();
                    pinned_gpu_pids.extend_from_slice(&pids);
                    let ts = if sp.use_tail_seam {
                        seam.as_ref().and_then(|s| {
                            let swa_lp0 = s.swa_pages_lp0_check_gpu()?;
                            let spids: Vec<u32> = s.swa_pids.iter().map(|&(_, pid)| pid).collect();
                            pinned_gpu_swa_pids.extend_from_slice(&spids);
                            Some(ResolvedTailSeam::Gpu { swa_lp0, swa_pids: spids, cs_seam: s.cs_seam.clone() })
                        })
                    } else {
                        None
                    };
                    (ResolvedSrc::GpuPids(pids), ts)
                }
                CacheTier::Host { full_pages, e8_descs, seam, .. } => {
                    let ts = if sp.use_tail_seam {
                        seam.as_ref().and_then(|s| {
                            let swa_lp0 = s.swa_pages_lp0_check_host()?;
                            let spages: Vec<Vec<u8>> = s.swa_pages.iter().map(|(_, raw)| raw.clone()).collect();
                            Some(ResolvedTailSeam::Host { swa_lp0, swa_pages: spages, cs_seam: s.cs_seam.clone() })
                        })
                    } else {
                        None
                    };
                    let ds = e8_descs.as_ref().map(|d| d[src_p0..src_p1].to_vec());
                    (ResolvedSrc::HostPages(full_pages[src_p0..src_p1].to_vec(), ds), ts)
                }
                CacheTier::Disk { path, .. } => {
                    let cart = crate::ikv::load_ikv(path).expect("stitched disk span read failed");
                    cart.validate_for_engine(self.eng).expect("stitched disk span format mismatch");
                    let ts = if sp.use_tail_seam {
                        cart.seam.and_then(|s| {
                            let lp0 = s.swa_pages.first()?.0;
                            if !s.swa_pages.iter().enumerate().all(|(i, (lp, _))| *lp == lp0 + i) {
                                return None;
                            }
                            let spages: Vec<Vec<u8>> = s.swa_pages.into_iter().map(|(_, raw)| raw).collect();
                            Some(ResolvedTailSeam::Host { swa_lp0: lp0, swa_pages: spages, cs_seam: s.cs_seam })
                        })
                    } else {
                        None
                    };
                    let ds = cart.descs.map(|d| d[src_p0..src_p1].to_vec());
                    (ResolvedSrc::HostPages(cart.pages[src_p0..src_p1].to_vec(), ds), ts)
                }
            };
            resolved.push(ResolvedSpan {
                src,
                tail_seam,
                entry_len,
                src_off: sp.src_off,
                src_off_in_slice: sp.src_off % KV_BLK,
                dst_off: sp.dst_off,
                len: sp.len,
                aligned,
            });
        }
        if !pinned_gpu_pids.is_empty() || !pinned_gpu_swa_pids.is_empty() {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for &pid in &pinned_gpu_pids {
                p.pin_pid(1, pid);
            }
            for &pid in &pinned_gpu_swa_pids {
                p.pin_pid(0, pid);
            }
        }

        let mut p0 = 0usize;
        if let Some(pid) = prefix_id {
            self.chunk_cache.touch(pid);
            let (plen, full_pids, swa_pids, cs_seam) = {
                let e = self.chunk_cache.get(pid).expect("seam entry missing");
                let (fp, seam) = e.gpu_pids().expect("seam entry must be GPU-resident");
                let s = seam.expect("seam entry must carry GpuSeam");
                (e.tokens.len(), fp.to_vec(), s.swa_pids.clone(), s.cs_seam.clone())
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
            self.stats.cached_tokens += plen;
            p0 = plen;
        }

        self.eng.set_tokens_on(slot, 0, &q.req.prompt);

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
                    ResolvedSrc::HostPages(host_pages, host_descs) => {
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
                        if let Some(descs) = host_descs {
                            self.eng.write_page_e8_descs_raw(&new_pids, &descs[..n_pg]);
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
                        let end = run.new_pos + run.len;
                        let dst_tail = Some((slot, run.new_pos, (end % KV_BLK != 0).then_some(end / KV_BLK)));
                        self.eng.gpu_reloc_paged_rows_ex(1, src_pt, &dst_pt, 0, 0, &[run], None, dst_tail);
                    }
                    ResolvedSrc::HostPages(host_slice, _) => {
                        if self.eng.kind_kivi(1) {
                            let end = sp.dst_off + sp.len;
                            let dst_tail = Some((slot, sp.dst_off, (end % KV_BLK != 0).then_some(end / KV_BLK)));
                            self.eng.reloc_kivi_from_host(
                                1,
                                host_slice,
                                &dst_pt,
                                0,
                                sp.src_off_in_slice,
                                sp.dst_off,
                                sp.len,
                                dst_tail,
                            );
                            if sp.len > 0 {
                                self.chunk_cache.host_promotions += 1;
                            }
                        } else {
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
                                let end = run.new_pos + run.len;
                                let dst_tail = Some((slot, run.new_pos, (end % KV_BLK != 0).then_some(end / KV_BLK)));
                                self.eng.gpu_reloc_paged_rows_ex(1, &tmp_pids, &dst_pt, 0, 0, &[run], None, dst_tail);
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
            }

            {
                let mut pg = self.eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                p.seqs[slot].n_pos = p.seqs[slot].n_pos.max(sp.dst_off + sp.len);
            }

            // 2b. If this span carries a trailing SWA + CS seam (e.g. `.ikv` v2), paste its
            //     trailing SWA window & conv state right now to eliminate 1024-tok SWA replay!
            if let Some(tail_seam) = &sp.tail_seam {
                let dst_end = sp.dst_off + sp.len;
                let swa_lp0 = tail_seam.swa_lp0();
                let swa_win = self.eng.swa_window();
                let seam_src_start = (sp.entry_len + 1).saturating_sub(swa_win).max(swa_lp0 * KV_BLK);
                let paste_src_start = seam_src_start.max(sp.src_off);
                let paste_len = sp.entry_len - paste_src_start;
                let paste_dst_start = dst_end - paste_len;
                let dst_swa_p0 = paste_dst_start / KV_BLK;
                let dst_swa_p1 = dst_end.div_ceil(KV_BLK);
                let keep_swa_lp = (dst_end + 1).saturating_sub(swa_win) / KV_BLK;
                let covers_full_window = paste_dst_start <= (dst_end + 1).saturating_sub(swa_win);

                if swa_valid_from.is_none() || covers_full_window {
                    clear_swa(self.eng);
                } else {
                    let mut pg = self.eng.paged.borrow_mut();
                    let p = pg.as_mut().unwrap();
                    p.retire_before(slot, 0, keep_swa_lp);
                }

                let swa_aligned = paste_dst_start % KV_BLK == 0
                    && paste_src_start % KV_BLK == 0
                    && paste_len % KV_BLK == 0;
                if swa_aligned {
                    let src_rel_p0 = paste_src_start / KV_BLK - swa_lp0;
                    let n_pg = paste_len / KV_BLK;
                    match tail_seam {
                        ResolvedTailSeam::Gpu { swa_pids, .. } => {
                            let mut pg = self.eng.paged.borrow_mut();
                            let p = pg.as_mut().unwrap();
                            for k in 0..n_pg {
                                p.share_page(slot, 0, dst_swa_p0 + k, swa_pids[src_rel_p0 + k]);
                            }
                        }
                        ResolvedTailSeam::Host { swa_pages, .. } => {
                            let new_pids: Vec<u32> = {
                                let mut pg = self.eng.paged.borrow_mut();
                                let p = pg.as_mut().unwrap();
                                let mut v = Vec::with_capacity(n_pg);
                                for k in 0..n_pg {
                                    let lp = dst_swa_p0 + k;
                                    let idx = p.seqs[slot].swa.index_of(lp);
                                    let old = p.seqs[slot].swa.entries[idx];
                                    if old != INVALID {
                                        p.swa.release(old);
                                        p.freed += 1;
                                    }
                                    let pid = p.swa.alloc();
                                    p.seqs[slot].swa.set(lp, pid);
                                    v.push(pid);
                                }
                                if (dst_swa_p1 as i64 - 1) > p.seqs[slot].last_page[0] {
                                    p.seqs[slot].last_page[0] = dst_swa_p1 as i64 - 1;
                                }
                                v
                            };
                            self.eng.gpu.sync();
                            for (k, &pid) in new_pids.iter().enumerate() {
                                self.eng.write_page_all_slots_raw(0, pid, &swa_pages[src_rel_p0 + k]);
                            }
                        }
                    }
                } else {
                    // Unaligned or 1023-row SWA tail paste via COW + `gpu_reloc_paged_rows(0, ...)`.
                    let mut cows: Vec<(u32, u32)> = Vec::new();
                    let (dst_swa_pt, dst_swa_wrap) = {
                        let mut pg = self.eng.paged.borrow_mut();
                        let p = pg.as_mut().unwrap();
                        for lp in dst_swa_p0..dst_swa_p1 {
                            let idx = p.seqs[slot].swa.index_of(lp);
                            if p.seqs[slot].swa.page_of[idx] == lp as i64 {
                                if let Some(pair) = p.cow(slot, 0, lp) {
                                    cows.push(pair);
                                }
                            } else {
                                let old = p.seqs[slot].swa.entries[idx];
                                if old != INVALID {
                                    p.swa.release(old);
                                    p.freed += 1;
                                }
                                let pid = p.swa.alloc();
                                p.seqs[slot].swa.set(lp, pid);
                            }
                        }
                        if (dst_swa_p1 as i64 - 1) > p.seqs[slot].last_page[0] {
                            p.seqs[slot].last_page[0] = dst_swa_p1 as i64 - 1;
                        }
                        (p.seqs[slot].swa.entries.clone(), p.seqs[slot].swa.wrap)
                    };
                    for (src_pid, dst_pid) in cows {
                        self.eng.gpu_page_copy(0, src_pid, dst_pid);
                    }
                    let src_rel_off = paste_src_start - swa_lp0 * KV_BLK;
                    match tail_seam {
                        ResolvedTailSeam::Gpu { swa_pids, .. } => {
                            let run = RowReloc {
                                old_pos: src_rel_off,
                                new_pos: paste_dst_start,
                                len: paste_len,
                            };
                            let end = run.new_pos + run.len;
                            let prev_swa = if swa_valid_from.is_some() && !covers_full_window { run.new_pos } else { 0 };
                            let dst_tail = Some((slot, prev_swa, (end % KV_BLK != 0).then_some(end / KV_BLK)));
                            self.eng.gpu_reloc_paged_rows_ex(0, swa_pids, &dst_swa_pt, 0, dst_swa_wrap, &[run], None, dst_tail);
                        }
                        ResolvedTailSeam::Host { swa_pages, .. } => {
                            if self.eng.kind_kivi(0) {
                                let end = paste_dst_start + paste_len;
                                let prev_swa = if swa_valid_from.is_some() && !covers_full_window { paste_dst_start } else { 0 };
                                let dst_tail = Some((slot, prev_swa, (end % KV_BLK != 0).then_some(end / KV_BLK)));
                                self.eng.reloc_kivi_from_host(
                                    0,
                                    swa_pages,
                                    &dst_swa_pt,
                                    dst_swa_wrap,
                                    src_rel_off,
                                    paste_dst_start,
                                    paste_len,
                                    dst_tail,
                                );
                            } else {
                                // Stream-relocate Host SWA pages in strips using at most `2` temporary SWA pages
                                // (guaranteed available by `try_fit_queued`'s `extra_swa` headroom!).
                                let mut done = 0usize;
                                while done < paste_len {
                                    let s_pos = src_rel_off + done;
                                    let strip_len = (paste_len - done).min(KV_BLK);
                                    let sp0 = s_pos / KV_BLK;
                                    let sp1 = (s_pos + strip_len).div_ceil(KV_BLK);
                                    let n_tmp = sp1 - sp0; // guaranteed <= 2!
                                    let tmp_pids: Vec<u32> = {
                                        let mut pg = self.eng.paged.borrow_mut();
                                        let p = pg.as_mut().unwrap();
                                        (0..n_tmp).map(|_| p.swa.alloc()).collect()
                                    };
                                    self.eng.gpu.sync();
                                    for (k, &pid) in tmp_pids.iter().enumerate() {
                                        self.eng.write_page_all_slots_raw(0, pid, &swa_pages[sp0 + k]);
                                    }
                                    let run = RowReloc {
                                        old_pos: s_pos % KV_BLK,
                                        new_pos: paste_dst_start + done,
                                        len: strip_len,
                                    };
                                    let end = run.new_pos + run.len;
                                    let prev_swa = if done > 0 || (swa_valid_from.is_some() && !covers_full_window) { run.new_pos } else { 0 };
                                    let dst_tail = Some((slot, prev_swa, (end % KV_BLK != 0).then_some(end / KV_BLK)));
                                    self.eng.gpu_reloc_paged_rows_ex(0, &tmp_pids, &dst_swa_pt, 0, dst_swa_wrap, &[run], None, dst_tail);
                                    {
                                        let mut pg = self.eng.paged.borrow_mut();
                                        let p = pg.as_mut().unwrap();
                                        for pid in tmp_pids {
                                            p.unpin_pid(0, pid);
                                        }
                                    }
                                    done += strip_len;
                                }
                            }
                        }
                    }
                }

                self.eng.restore_stream_cs(slot, tail_seam.cs_seam());
                self.eng.sync_stream_tables(slot);
                swa_valid_from = match swa_valid_from {
                    Some(prev) if !covers_full_window => Some(prev.max(keep_swa_lp * KV_BLK)),
                    _ => Some(paste_dst_start),
                };
            } else {
                self.eng.sync_stream_tables(slot);
                swa_valid_from = None;
            }
            cur = sp.dst_off + sp.len;
            total_stitched += sp.len;
        }

        // Release temporary span source pins.
        if !pinned_gpu_pids.is_empty() || !pinned_gpu_swa_pids.is_empty() {
            let mut pg = self.eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for pid in pinned_gpu_pids {
                p.unpin_pid(1, pid);
            }
            for pid in pinned_gpu_swa_pids {
                p.unpin_pid(0, pid);
            }
        }

        // 3. Prepare SWA/conv seam right before resuming normal chunked prefill on `[cur .. prompt.len())`.
        //    When the final span already pasted a trailing SWA + CS seam, reuse it directly (0 replay)!
        let final_swa_min_kpos = if let Some(v) = swa_valid_from {
            let win_lo = (cur + 1).saturating_sub(self.eng.swa_window());
            if v <= win_lo { 0 } else { v }
        } else {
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
            warm0
        };
        self.eng.set_swa_min_kpos(slot, final_swa_min_kpos);
        self.eng.sync_qualia_think_on(slot, cur);

        self.stats.prompt_tokens += prefilled_gap_toks;
        self.stats.span_injected_tokens += spans.iter().filter(|s| s.injected).map(|s| s.len).sum::<usize>();
        self.stats.prompt_time += t0.elapsed();
        self.stats.chunk_hits += 1;
        self.stats.chunk_reused_tokens += total_stitched;
        self.stats.cached_tokens += total_stitched;

        let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[]);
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
            cached_tokens: p0 + total_stitched,
            demand: q.demand,
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
            cache_keys: q.cache_keys,
            sam,
            ikv_state,
            ikv_ml,
            mounts: Vec::new(),
            pending: VecDeque::new(),
            pending_replay: None,
            stop_tokens: q.stop_tokens,
            publish_output: q.publish_output,
            mounted_pages: q.mounted_pages,
            prefilled_tokens: q.prefilled_tokens,
            padded_tokens: q.padded_tokens,
            finish_reason: "",
            has_control_mount: false,
        });
    }

    /// Assemble position-free NoPE full-attention pages for `0..nm.replay_start` (>1024 tokens behind
    /// the frontier, zero SWA pages) and schedule bounded SWA tail replay for `nm.replay_start..prompt.len()`.
    pub(super) fn attach_nope_chunks(&mut self, q: QueuedReq, slot: usize, nm: NopeChunkMatch) {
        self.eng.assert_nope("NoPE chunk reuse");
        let n_reuse_pages = nm.replay_start / KV_BLK;
        let mut full_pids = Vec::with_capacity(n_reuse_pages);
        for &cid in &nm.chunk_ids {
            self.chunk_cache.touch(cid);
            let (pids, _) = self.chunk_cache.get(cid).unwrap().gpu_pids().unwrap();
            for &pid in pids {
                if full_pids.len() < n_reuse_pages {
                    full_pids.push(pid);
                }
            }
        }
        assert_eq!(full_pids.len(), n_reuse_pages);
        self.eng.assemble_full_pages(slot, &full_pids);
        self.eng.set_swa_min_kpos(slot, nm.replay_start);
        self.eng.set_tokens_on(slot, 0, &q.req.prompt);
        self.stats.chunk_hits += 1;
        self.stats.chunk_reused_tokens += nm.replay_start;
        self.stats.cached_tokens += nm.replay_start;
        let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[]);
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
            cached_tokens: nm.replay_start,
            demand: q.demand,
            needs_cow_tail: false,
            output: Vec::new(),
            cache_split_at: None,
            thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
            cache_keys: q.cache_keys,
            sam,
            ikv_state,
            ikv_ml,
            mounts: Vec::new(),
            pending: VecDeque::new(),
            pending_replay: None,
            stop_tokens: q.stop_tokens,
            publish_output: q.publish_output,
            mounted_pages: q.mounted_pages,
            prefilled_tokens: q.prefilled_tokens,
            padded_tokens: q.padded_tokens,
            finish_reason: "",
            has_control_mount: false,
        });
    }

    /// Sample the first token from a publisher's next-token logits and put the GPU RNG in step
    /// with the CPU sampler for the following steps.
    fn sample_first(&mut self, slot: usize, sample: BatchSample, seed: u64, lg: &[f32]) -> u32 {
        if sample.is_greedy() {
            return ChunkCache::argmax_low_tie(lg);
        }
        let mut smp = Sampler::new(sample.temp, sample.top_k, sample.top_p, self.eng.softcap, seed);
        let t = smp.sample(lg);
        let next_st = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.eng.set_stream_rng(slot, next_st ^ 0x9E37_79B9_7F4A_7C15);
        t
    }

    pub(super) fn attach_cached_prefix(&mut self, q: QueuedReq, slot: usize, cache_id: CacheId, exact: bool, ev: &mut StepEvent) {
        self.eng.assert_nope("prefix cache reuse");
        self.chunk_cache.touch(cache_id);
        let (plen, full_pids, swa_pids, cs_seam, first_logits) = {
            let e = self.chunk_cache.get(cache_id).expect("cached seam entry missing");
            let (fp, seam) = e.gpu_pids().expect("cached seam entry must be GPU-resident");
            let s = seam.expect("cached seam entry must carry GpuSeam");
            (
                e.tokens.len(),
                fp.to_vec(),
                s.swa_pids.clone(),
                s.cs_seam.clone(),
                if exact { s.first_logits.as_ref().map(|x| x.0.clone()) } else { None },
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
        // Populate the full prompt tokens `0..plen` into `self.eng.toks` so thinking-gated `.qualia`
        // biases scan the true cached prefix instead of stale tokens from a previous stream on `slot`.
        self.eng.set_tokens_on(slot, 0, &q.req.prompt[..plen]);
        self.eng.sync_qualia_think_on(slot, plen);
        let pkeys = q.cache_keys.as_deref().unwrap_or(&q.req.prompt);
        self.eng.dspark_try_reattach(slot, &pkeys[..plen], exact);
        self.stats.prefix_hits += 1;
        self.stats.cached_tokens += plen;

        let needs_cow = plen % KV_BLK != 0;
        if exact {
            // Exact full-prompt match: sample first token from cached logits and jump straight to Decoding!
            let lg = first_logits.expect("exact prefix hit requires cached logits");
            let first_tok = self.sample_first(slot, q.req.sample, q.req.seed, &lg);
            self.eng.set_tokens_on(slot, plen, &[first_tok]);
            let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[first_tok]);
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
                cached_tokens: plen,
                demand: q.demand,
                needs_cow_tail: needs_cow,
                output: Vec::new(),
                cache_split_at: None,
                thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
                cache_keys: q.cache_keys,
                sam,
                ikv_state,
                ikv_ml,
                mounts: Vec::new(),
                pending: VecDeque::new(),
                pending_replay: None,
                stop_tokens: q.stop_tokens,
                publish_output: q.publish_output,
                mounted_pages: q.mounted_pages,
                prefilled_tokens: q.prefilled_tokens,
                padded_tokens: q.padded_tokens,
                finish_reason: "",
                has_control_mount: false,
            };
            self.stats.gen_tokens += 1;
            seq.output.push(first_tok);
            if let Some(tb) = seq.thinking_budget.as_mut() {
                let _ = tb.observe(first_tok);
            }
            ev.emitted.push((seq.id, first_tok));
            if let Some(reason) = seq.check_stop(first_tok, seq.n_past, self.eng.max_ctx) {
                seq.state = SeqState::Done;
                seq.finish_reason = reason;
                self.finish_active_seq(seq, false, ev);
            } else {
                self.active.push(seq);
            }
        } else {
            // Strict prefix match: write only the suffix tokens starting at `plen`!
            self.eng.set_tokens_on(slot, plen, &q.req.prompt[plen..]);
            let (sam, ikv_state, ikv_ml) = self.init_seq_sam(&q.req.prompt, &[]);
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
                cached_tokens: plen,
                demand: q.demand,
                needs_cow_tail: needs_cow,
                output: Vec::new(),
                cache_split_at: None,
                thinking_budget: ThinkingBudgetState::from_opt(q.thinking_budget),
                cache_keys: q.cache_keys,
                sam,
                ikv_state,
                ikv_ml,
                mounts: Vec::new(),
                pending: VecDeque::new(),
                pending_replay: None,
                stop_tokens: q.stop_tokens,
                publish_output: q.publish_output,
                mounted_pages: q.mounted_pages,
                prefilled_tokens: q.prefilled_tokens,
                padded_tokens: q.padded_tokens,
                finish_reason: "",
                has_control_mount: false,
            });
        }
    }

    /// Snapshot and pin `slot`'s full-attention pages, live SWA window pages, and 48-slot conv seam
    /// at its current `n_pos == tokens.len()` into `ChunkCache` (exact-prefix entry).
    pub(super) fn capture_prefix_from_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        first_logits: Option<(Vec<f32>, u32, usize)>,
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
            // Match `paged_finish_prefill_on`'s retirement floor `(n_pos + 1).saturating_sub(swa_win) / KV_BLK`.
            let swa_lo = (plen + 1).saturating_sub(self.eng.swa_window()) / KV_BLK;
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
        let id = self.chunk_cache.insert_gpu_seam(
            tokens.to_vec(),
            full_pids,
            swa_pids,
            cs_seam,
            first_logits,
        );
        self.chunk_cache.set_vram_bytes(id, self.eng);
    }

    /// Detect if a prefilling sequence at `n_past == 0` shares an uncached page-aligned prefix
    /// (`>= KV_BLK`) with another active prefilling or queued sequence. If so, returns
    /// `(active_idx, aligned_prefix_len)` so we prefill & cache the shared prefix first!
    pub(super) fn find_uncached_shared_prefix(&self) -> Option<(usize, usize)> {
        if !self.prefix_sharing { return None; }
        let fresh: Vec<usize> = self.active.iter().enumerate()
            .filter(|(_, a)| a.state == SeqState::Prefilling && a.n_past == 0 && a.pending.is_empty() && a.pending_replay.is_none())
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
    pub(super) fn try_attach_fresh_active_prefixes(&mut self, ev: &mut StepEvent) {
        if !self.prefix_sharing { return; }
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].state == SeqState::Prefilling && self.active[i].n_past == 0
                    && self.active[i].pending.is_empty() && self.active[i].pending_replay.is_none() {
                if let Some((cidx, exact)) = self.chunk_cache.find_prefix(self.active[i].cache_keys(), cd_bits, cd_pass) {
                    let a = self.active.remove(i);
                    let plen = self.chunk_cache.get(cidx).map_or(0, |e| e.tokens.len());
                    let prompt_len = a.prompt.len();
                    // Invariant: `try_admit_fcfs` already installed `embd_overrides` on `eng.embd_overrides[a.slot]`,
                    // and `attach_cached_prefix` does not reset `a.slot` unless `exact` finishes immediately.
                    let q = QueuedReq {
                        id: a.id,
                        req: ServeReq {
                            prompt: a.prompt, max_new: a.max_new, sample: a.sample, seed: a.seed, eos: a.eos,
                            contexts: Vec::new(),
                        },
                        skips: 0,
                        thinking_budget: a.thinking_budget.map(|t| t.cfg),
                        embd_overrides: Vec::new(),
                        cache_keys: a.cache_keys,
                        demand: super::demand_for_prefix_for(prompt_len, plen, self.eng.chunk, self.eng.swa_window()),
                        stop_tokens: a.stop_tokens,
                        publish_output: a.publish_output,
                        mounted_pages: a.mounted_pages,
                        prefilled_tokens: a.prefilled_tokens,
                        padded_tokens: a.padded_tokens,
                    };
                    self.attach_cached_prefix(q, a.slot, cidx, exact, ev);
                    continue;
                }
            }
            i += 1;
        }
    }

    /// Mount contexts whose `at` the prefill frontier has reached. Called before a step's segments,
    /// so a segment never crosses a mount.
    fn advance_pending_mounts(&mut self, ev: &mut StepEvent) {
        let mut i = 0;
        while i < self.active.len() {
            let mut failed: Option<String> = None;
            loop {
                let (slot, at, id, gain, from_page, pages, aperture) = {
                    let a = &self.active[i];
                    if a.state != SeqState::Prefilling || a.pending_replay.is_some() { break; }
                    let Some(p) = a.pending.front() else { break; };
                    if p.at < a.n_past {
                        failed = Some(format!("context at {} is behind the frontier {}", p.at, a.n_past));
                        break;
                    }
                    if p.at != a.n_past { break; }
                    let cur_end = p.at + self.pending_mount_len(p);
                    let ap = self.contiguous_mount_aperture_from(&a.pending, 1, cur_end);
                    (a.slot, p.at, p.id, p.gain, p.from_page, p.pages, ap)
                };
                let is_ctrl = self.chunk_cache.get(id)
                    .is_some_and(|e| matches!(e.kind, shared_kv::Publish::Zero | shared_kv::Publish::Header));
                match self.chunk_cache.attach_range_deferred(self.eng, slot, id, from_page, pages, at, gain, aperture) {
                    Ok((m, dr)) => {
                        if let Err(e) = shared_kv::assert_mounted_dense(self.eng, &m) {
                            self.chunk_cache.detach(self.eng, &m);
                            failed = Some(e.to_string());
                            break;
                        }
                        let n = m.len;
                        let a = &mut self.active[i];
                        a.has_control_mount |= is_ctrl;
                        a.n_past += n;
                        a.cached_tokens += n;
                        self.stats.mount_replayed_tokens += m.replay;
                        a.mounts.push(m);
                        a.pending.pop_front();
                        self.stats.cached_tokens += n;
                        self.stats.prompt_tokens += n;
                        if dr.is_some() {
                            a.pending_replay = dr;
                            break;
                        }
                    }
                    Err(e) => { failed = Some(e.to_string()); break; }
                }
            }
            if let Some(why) = failed {
                let a = self.active.remove(i);
                self.detach_bus(&a);
                self.eng.reset_stream(a.slot);
                self.free_slots.push_back(a.slot);
                self.fail_seq(a.id, a.prompt.len(), a.cached_tokens,
                              format!("context mount failed: {why}"), ev);
                continue;
            }
            // A plan whose last mount ends at the prompt has no written token to prefill;
            // sample the publisher's next-token logits and start decoding here.
            let done = {
                let a = &self.active[i];
                a.state == SeqState::Prefilling
                    && a.pending.is_empty()
                    && a.pending_replay.is_none()
                    && a.n_past == a.prompt.len()
            };
            if done {
                let a = self.active.remove(i);
                let has_ctrl = a.has_control_mount;
                let q = QueuedReq {
                    id: a.id,
                    req: ServeReq {
                        prompt: a.prompt, max_new: a.max_new, sample: a.sample, seed: a.seed,
                        eos: a.eos, contexts: Vec::new(),
                    },
                    skips: 0,
                    thinking_budget: a.thinking_budget.map(|t| t.cfg),
                    embd_overrides: Vec::new(),
                    cache_keys: a.cache_keys,
                    demand: a.demand,
                    stop_tokens: a.stop_tokens,
                    publish_output: a.publish_output,
                    mounted_pages: a.mounted_pages,
                    prefilled_tokens: a.prefilled_tokens,
                    padded_tokens: a.padded_tokens,
                };
                self.start_after_mount(q, a.slot, a.mounts, a.pending, a.cached_tokens, has_ctrl, ev);
                continue;
            }
            i += 1;
        }
    }

    pub(super) fn step_prefill(&mut self, admit_ev: &mut StepEvent) -> StepEvent {
        let t0 = Instant::now();
        self.try_attach_fresh_active_prefixes(admit_ev);
        self.advance_pending_mounts(admit_ev);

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

        // Build packed prefill + deferred SWA-replay segments up to `self.eng.chunk` total tokens.
        let mut segs: Vec<PackedSeg> = Vec::new();
        let mut seg_skip_full: Vec<bool> = Vec::new();
        let mut active_indices: Vec<usize> = Vec::new();
        let mut split_target: Option<(usize, usize)> = None;

        if let Some((ai, aligned)) = self.find_uncached_shared_prefix() {
            // Prefill this sequence up to the shared prefix boundary first so peers get a cache hit!
            let a = &mut self.active[ai];
            a.cache_split_at = Some(aligned);
            let take = aligned.min(self.eng.chunk);
            let floor = self.eng.swa_min_kpos(a.slot);
            segs.push(PackedSeg {
                seq: a.slot, p0: a.n_past, len: take, want_logits: false, sample: a.sample,
                swa_min_kpos: floor,
            });
            seg_skip_full.push(false);
            active_indices.push(ai);
            if a.n_past + take == aligned {
                split_target = Some((ai, aligned));
            }
        } else {
            let mut budget = self.eng.chunk;
            for (i, a) in self.active.iter_mut().enumerate() {
                if a.state != SeqState::Prefilling || budget == 0 { continue; }
                if let Some(dr) = a.pending_replay.as_mut() {
                    let rem = dr.end.saturating_sub(dr.r0);
                    let take = rem.min(budget);
                    if take > 0 {
                        if dr.zero_cs {
                            self.eng.zero_cs_stream(a.slot);
                            dr.zero_cs = false;
                        }
                        segs.push(PackedSeg {
                            seq: a.slot, p0: dr.r0, len: take, want_logits: false,
                            sample: a.sample, swa_min_kpos: dr.floor,
                        });
                        seg_skip_full.push(true);
                        active_indices.push(i);
                        budget -= take;
                    }
                    continue;
                }
                let rem = a.prompt.len() - a.n_past;
                if rem == 0 { continue; }
                // Respect an in-progress shared-prefix split target if set; never compute past a
                // context mount the plan places at a later position.
                let limit = a.pending.front().map_or(rem, |p| (p.at - a.n_past).min(rem));
                let limit = a.cache_split_at.map_or(limit, |sp| sp.saturating_sub(a.n_past).max(1).min(limit));
                let take = limit.min(budget);
                if take == 0 { continue; }
                let finishes_prompt = a.n_past + take == a.prompt.len();
                let floor = self.eng.swa_min_kpos(a.slot);
                segs.push(PackedSeg {
                    seq: a.slot, p0: a.n_past, len: take,
                    want_logits: finishes_prompt, sample: a.sample,
                    swa_min_kpos: floor,
                });
                seg_skip_full.push(false);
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
        let any_replay = seg_skip_full.iter().any(|&sf| sf);

        // Ensure free GPU SWA & full pages cover this packed prefill chunk (evicting LRU cache
        // entries before `prefill_packed` so cached prefix SWA pages never starve active prefill).
        loop {
            let (swa_need, swa_free, full_need, full_free) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().expect("paged pool");
                let sn: usize = segs.iter().map(|s| p.prefill_need(s.seq, 0, s.p0, s.len)).sum();
                let fn_: usize = segs.iter().zip(&seg_skip_full)
                    .map(|(s, &sf)| if sf { 0 } else { p.prefill_need(s.seq, 1, s.p0, s.len) }).sum();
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
                    let (mut lo, _) = crate::paged::prefill_range_win(0, s.p0, s.len, 0, self.eng.swa_window());
                    if s.swa_min_kpos > 0 { lo = lo.max(s.swa_min_kpos / KV_BLK); }
                    p.retire_before(s.seq, 0, lo);
                }
                let sn2: usize = segs.iter().map(|s| p.prefill_need(s.seq, 0, s.p0, s.len)).sum();
                if sn2 <= p.free_pages(0) && full_need <= p.free_pages(1) {
                    break;
                }
            }
            if !self.chunk_cache.evict_one_lru(&self.eng, &[]) {
                break;
            }
        }

        self.eng.ensure_batch(total_t);
        let want_count = segs.iter().filter(|s| s.want_logits).count();
        let tail = self.eng.pf_tail_tokens();
        let cheap = self.eng.pf_fast.get()
            && !any_replay
            && want_count == 0
            && active_indices.iter().zip(&segs).all(|(&ai, s)| {
                self.active[ai].prompt.len().saturating_sub(s.p0 + s.len) >= tail
            });
        self.eng.pf_cheat.set(cheap);
        let captured_logits = if self.prefix_sharing && want_count > 0 {
            Some(self.eng.prefill_packed_with_logits_ex(&segs, &seg_skip_full))
        } else {
            self.eng.prefill_packed_ex(&segs, &seg_skip_full).waitUntilCompleted();
            None
        };
        self.eng.pf_cheat.set(false);
        if self.eng.dspark_enabled() {
            let mut tap_row0 = 0usize;
            for (si, (&ai, &s)) in active_indices.iter().zip(&segs).enumerate() {
                if !seg_skip_full[si] {
                    let a = &self.active[ai];
                    let keys = &a.cache_keys()[s.p0..s.p0 + s.len];
                    self.eng.dspark_inject_taps_slice_keys(s.seq, s.p0, tap_row0, s.len, keys);
                }
                tap_row0 += s.len;
            }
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
        let mut non_replay_toks = 0usize;
        for (si, (&ai, &seg)) in active_indices.iter().zip(&segs).enumerate() {
            let a = &mut self.active[ai];
            if seg_skip_full[si] {
                if let Some(mut dr) = a.pending_replay {
                    dr.r0 += seg.len;
                    if dr.r0 >= dr.end {
                        a.pending_replay = None;
                        if let Some(mk) = dr.set_min_kpos {
                            self.eng.set_swa_min_kpos(a.slot, mk);
                        }
                    } else {
                        a.pending_replay = Some(dr);
                    }
                }
                continue;
            }
            non_replay_toks += seg.len;
            a.n_past += seg.len;
            a.needs_cow_tail = false;

            if split_target == Some((ai, a.n_past)) {
                a.cache_split_at = None;
                cache_captures.push((a.slot, a.cache_keys()[..a.n_past].to_vec(), None));
            }
            if seg.want_logits {
                self.eng.paged_finish_prefill_on(a.slot);
                let first_tok = self.eng.token_at_on(a.slot, a.n_past);
                if self.prefix_sharing && a.publish_output.is_none() && self.eng.swa_min_kpos(a.slot) == 0 && !a.has_control_mount && a.prompt.len() >= KV_BLK {
                    let fl = captured_logits.as_ref().and_then(|v| v[si].clone()).map(|lg| (lg, cd_bits, cd_pass));
                    cache_captures.push((a.slot, a.cache_keys().to_vec(), fl));
                }
                a.output.push(first_tok);
                a.observe_sam(first_tok, &self.ikv_sam);
                if let Some(tb) = a.thinking_budget.as_mut() {
                    let _ = tb.observe(first_tok);
                }
                ev.emitted.push((a.id, first_tok));
                self.stats.gen_tokens += 1;
                if let Some(reason) = a.check_stop(first_tok, a.n_past, self.eng.max_ctx) {
                    a.state = SeqState::Done;
                    a.finish_reason = reason;
                    to_finish.push(ai);
                } else {
                    a.state = SeqState::Decoding;
                }
            }
        }
        for (slot, toks, fl) in cache_captures {
            self.capture_prefix_from_slot(slot, &toks, fl);
            if toks.len() % KV_BLK != 0 {
                if let Some(a) = self.active.iter_mut().find(|a| a.slot == slot && a.state == SeqState::Decoding) {
                    a.needs_cow_tail = true;
                }
            }
        }

        // Clean up any sequences that completed on their very first token (`max_new == 1` or immediate stop).
        to_finish.sort_unstable_by(|a, b| b.cmp(a));
        for ai in to_finish {
            let a = self.active.remove(ai);
            self.finish_active_seq(a, false, &mut ev);
        }

        self.stats.prompt_tokens += non_replay_toks;
        self.stats.prefill_chunks += 1;
        self.stats.prompt_time += t0.elapsed();
        ev
    }

    /// Sarathi Unified Mixed Prefill + Decode step: packs ALL active decoding streams (`len == 1`,
    /// placed first for zero-copy contiguous LM-head input) together with chunked prefill segments
    /// filling the remaining `chunk - n_dec` budget into ONE single `prefill_packed` forward pass.
    /// Shares 1x dense GEMM + 1x MoE weight reads + streamed outer weights across prefill & decode
    /// while eliminating decode ITL stalls during overlapping multi-turn / swarm agent prefills!
    pub(super) fn step_unified(&mut self, admit_ev: &mut StepEvent) -> StepEvent {
        let t0 = Instant::now();
        self.try_attach_fresh_active_prefixes(admit_ev);
        self.advance_pending_mounts(admit_ev);

        let has_prefilling = self.active.iter().any(|a| a.state == SeqState::Prefilling);
        let has_decoding = self.active.iter().any(|a| a.state == SeqState::Decoding);
        match (has_prefilling, has_decoding) {
            (false, false) => return StepEvent::default(),
            (false, true) => {
                self.tracker.last_was_prefill = false;
                return self.step_decode();
            }
            (true, false) => {
                self.tracker.last_was_prefill = true;
                return self.step_prefill(admit_ev);
            }
            (true, true) => {}
        }

        let mut dec_idx: Vec<usize> = self.active.iter().enumerate()
            .filter(|(_, a)| a.state == SeqState::Decoding)
            .map(|(i, _)| i)
            .collect();
        dec_idx.sort_by_key(|&i| self.active[i].id);
        if dec_idx.len() >= self.eng.chunk || dec_idx.len() > MAX_BATCH {
            return self.step_decode();
        }
        self.ensure_decode_headroom(&dec_idx);

        // 1. Place decode tokens FIRST (0..n_dec) so their `fout` rows are contiguous at `b.phase_base`.
        let mut segs: Vec<PackedSeg> = Vec::with_capacity(dec_idx.len() + 4);
        let mut seg_skip_full: Vec<bool> = Vec::with_capacity(dec_idx.len() + 4);
        let mut seg_meta: Vec<(usize, bool, bool)> = Vec::with_capacity(dec_idx.len() + 4); // (active_idx, is_decode, is_replay)
        for &ai in &dec_idx {
            let a = &self.active[ai];
            segs.push(PackedSeg {
                seq: a.slot,
                p0: a.n_past,
                len: 1,
                want_logits: true,
                sample: a.sample,
                swa_min_kpos: self.eng.swa_min_kpos(a.slot),
            });
            seg_skip_full.push(false);
            seg_meta.push((ai, true, false));
        }

        // 2. Pack prefilling + deferred SWA-replay segments into the remaining chunk budget (`chunk - n_dec`).
        let mut pf_budget = self.eng.chunk - dec_idx.len();
        let mut split_target: Option<(usize, usize)> = None;
        if let Some((ai, aligned)) = self.find_uncached_shared_prefix() {
            let a = &mut self.active[ai];
            a.cache_split_at = Some(aligned);
            let take = aligned.min(pf_budget);
            if take > 0 {
                let floor = self.eng.swa_min_kpos(a.slot);
                segs.push(PackedSeg {
                    seq: a.slot, p0: a.n_past, len: take, want_logits: false, sample: a.sample,
                    swa_min_kpos: floor,
                });
                seg_skip_full.push(false);
                seg_meta.push((ai, false, false));
                if a.n_past + take == aligned {
                    split_target = Some((ai, aligned));
                }
            }
        } else {
            for (i, a) in self.active.iter_mut().enumerate() {
                if a.state != SeqState::Prefilling || pf_budget == 0 { continue; }
                if let Some(dr) = a.pending_replay.as_mut() {
                    let rem = dr.end.saturating_sub(dr.r0);
                    let take = rem.min(pf_budget);
                    if take > 0 {
                        if dr.zero_cs {
                            self.eng.zero_cs_stream(a.slot);
                            dr.zero_cs = false;
                        }
                        segs.push(PackedSeg {
                            seq: a.slot, p0: dr.r0, len: take, want_logits: false,
                            sample: a.sample, swa_min_kpos: dr.floor,
                        });
                        seg_skip_full.push(true);
                        seg_meta.push((i, false, true));
                        pf_budget -= take;
                    }
                    continue;
                }
                let rem = a.prompt.len() - a.n_past;
                if rem == 0 { continue; }
                let limit = a.pending.front().map_or(rem, |p| (p.at - a.n_past).min(rem));
                let limit = a.cache_split_at.map_or(limit, |sp| sp.saturating_sub(a.n_past).max(1).min(limit));
                let take = limit.min(pf_budget);
                if take == 0 { continue; }
                let finishes_prompt = a.n_past + take == a.prompt.len();
                let floor = self.eng.swa_min_kpos(a.slot);
                segs.push(PackedSeg {
                    seq: a.slot, p0: a.n_past, len: take,
                    want_logits: finishes_prompt, sample: a.sample,
                    swa_min_kpos: floor,
                });
                seg_skip_full.push(false);
                seg_meta.push((i, false, false));
                if a.cache_split_at == Some(a.n_past + take) {
                    split_target = Some((i, a.n_past + take));
                }
                pf_budget -= take;
                if a.cache_split_at.is_some() { break; }
            }
        }

        let pf_toks: usize = segs.iter().zip(&seg_meta).filter(|(_, &(_, is_d, _))| !is_d).map(|(s, _)| s.len).sum();
        if pf_toks == 0 {
            return self.step_decode();
        }
        let non_replay_pf_toks: usize = segs.iter().zip(&seg_meta)
            .filter(|(_, &(_, is_d, is_r))| !is_d && !is_r).map(|(s, _)| s.len).sum();
        let total_t: usize = segs.iter().map(|s| s.len).sum();
        let n_dec = dec_idx.len();

        // 3. Ensure free GPU SWA & Full pages cover both decode tokens and prefill/replay segments.
        loop {
            let (swa_need, swa_free, full_need, full_free) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().expect("paged pool");
                let sn: usize = segs.iter().zip(&seg_skip_full).map(|(s, &sf)| {
                    let pn = p.prefill_need(s.seq, 0, s.p0, s.len);
                    if !sf && s.len == 1 && pn == 1 && s.p0 == p.seqs[s.seq].n_pos {
                        let page = s.p0 / KV_BLK;
                        if page >= p.swa_keep && p.seqs[s.seq].swa.entry(page - p.swa_keep) != INVALID {
                            return 0;
                        }
                    }
                    pn
                }).sum();
                let fn_: usize = segs.iter().zip(&seg_skip_full)
                    .map(|(s, &sf)| if sf { 0 } else { p.prefill_need(s.seq, 1, s.p0, s.len) }).sum();
                (sn, p.free_pages(0), fn_, p.free_pages(1))
            };
            if swa_need <= swa_free && full_need <= full_free {
                break;
            }
            if swa_need > swa_free {
                self.eng.gpu.sync();
                let mut pg = self.eng.paged.borrow_mut();
                let p = pg.as_mut().expect("paged pool");
                for s in &segs {
                    let (mut lo, _) = crate::paged::prefill_range_win(0, s.p0, s.len, 0, self.eng.swa_window());
                    if s.swa_min_kpos > 0 { lo = lo.max(s.swa_min_kpos / KV_BLK); }
                    p.retire_before(s.seq, 0, lo);
                }
                let sn2: usize = segs.iter().zip(&seg_skip_full).map(|(s, &sf)| {
                    let pn = p.prefill_need(s.seq, 0, s.p0, s.len);
                    if !sf && s.len == 1 && pn == 1 && s.p0 == p.seqs[s.seq].n_pos {
                        let page = s.p0 / KV_BLK;
                        if page >= p.swa_keep && p.seqs[s.seq].swa.entry(page - p.swa_keep) != INVALID {
                            return 0;
                        }
                    }
                    pn
                }).sum();
                if sn2 <= p.free_pages(0) && full_need <= p.free_pages(1) {
                    break;
                }
            }
            if !self.chunk_cache.evict_one_lru(&self.eng, &[]) {
                break;
            }
        }

        // 4. Execute ONE unified forward pass for all decode + prefill + SWA replay tokens!
        self.eng.ensure_batch(total_t);
        let capture: Vec<bool> = segs.iter().zip(&seg_meta)
            .map(|(s, &(_, is_d, is_r))| !is_d && !is_r && s.want_logits && self.prefix_sharing)
            .collect();
        let captured_logits = self.eng.prefill_packed_with_select_logits_ex(&segs, &capture, &seg_skip_full);

        if self.eng.dspark_enabled() {
            let mut tap_row0 = 0usize;
            for (&(ai, is_d, is_r), &s) in seg_meta.iter().zip(&segs) {
                if is_d {
                    if self.eng.dspark_is_synced(s.seq, s.p0) {
                        self.eng.dspark_inject_taps_slice(s.seq, s.p0, tap_row0, 1);
                        self.eng.dspark_note_plain_step(s.seq);
                    }
                } else if !is_r {
                    let a = &self.active[ai];
                    let keys = &a.cache_keys()[s.p0..s.p0 + s.len];
                    self.eng.dspark_inject_taps_slice_keys(s.seq, s.p0, tap_row0, s.len, keys);
                }
                tap_row0 += s.len;
            }
        }

        let want_count = segs.iter().filter(|s| s.want_logits).count();
        let compact_toks = if want_count <= MAX_BATCH {
            Some(self.eng.read_compact_tokens(want_count))
        } else {
            None
        };

        let mut ev = StepEvent {
            did_prefill: true,
            did_decode: true,
            prefill_tokens: pf_toks,
            decode_batch: n_dec,
            emitted: Vec::with_capacity(want_count),
            finished: Vec::new(),
        };
        let mut to_finish: Vec<usize> = Vec::new();
        let mut to_close_think: Vec<usize> = Vec::new();
        let mut cache_captures: Vec<(usize, Vec<u32>, Option<(Vec<f32>, u32, usize)>)> = Vec::new();
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        let mut wi = 0usize;

        for (si, (&(ai, is_d, is_r), &seg)) in seg_meta.iter().zip(&segs).enumerate() {
            if is_d {
                let tok = compact_toks.as_ref().map_or_else(
                    || self.eng.token_at_on(seg.seq, seg.p0 + 1),
                    |ct| ct[wi],
                );
                wi += 1;
                let a = &mut self.active[ai];
                a.n_past += 1;
                a.needs_cow_tail = false;
                a.output.push(tok);
                a.observe_sam(tok, &self.ikv_sam);
                let budget_hit = a.thinking_budget.as_mut().is_some_and(|tb| tb.observe(tok));
                ev.emitted.push((a.id, tok));
                if let Some(reason) = a.check_stop(tok, a.n_past, self.eng.max_ctx) {
                    a.state = SeqState::Done;
                    a.finish_reason = reason;
                    to_finish.push(ai);
                } else if budget_hit {
                    to_close_think.push(ai);
                }
            } else if is_r {
                let a = &mut self.active[ai];
                if let Some(mut dr) = a.pending_replay {
                    dr.r0 += seg.len;
                    if dr.r0 >= dr.end {
                        a.pending_replay = None;
                        if let Some(mk) = dr.set_min_kpos {
                            self.eng.set_swa_min_kpos(a.slot, mk);
                        }
                    } else {
                        a.pending_replay = Some(dr);
                    }
                }
            } else {
                let tok_opt = if seg.want_logits {
                    let t = compact_toks.as_ref().map_or_else(
                        || self.eng.token_at_on(seg.seq, seg.p0 + seg.len),
                        |ct| ct[wi],
                    );
                    wi += 1;
                    Some(t)
                } else {
                    None
                };
                let a = &mut self.active[ai];
                a.n_past += seg.len;
                a.needs_cow_tail = false;

                if split_target == Some((ai, a.n_past)) {
                    a.cache_split_at = None;
                    cache_captures.push((a.slot, a.cache_keys()[..a.n_past].to_vec(), None));
                }
                if let Some(first_tok) = tok_opt {
                    self.eng.paged_finish_prefill_on(a.slot);
                    if self.prefix_sharing && a.publish_output.is_none() && self.eng.swa_min_kpos(a.slot) == 0 && !a.has_control_mount && a.prompt.len() >= KV_BLK {
                        let fl = captured_logits[si].clone().map(|lg| (lg, cd_bits, cd_pass));
                        cache_captures.push((a.slot, a.cache_keys().to_vec(), fl));
                    }
                    a.output.push(first_tok);
                    a.observe_sam(first_tok, &self.ikv_sam);
                    if let Some(tb) = a.thinking_budget.as_mut() {
                        let _ = tb.observe(first_tok);
                    }
                    ev.emitted.push((a.id, first_tok));
                    self.stats.gen_tokens += 1;
                    if let Some(reason) = a.check_stop(first_tok, a.n_past, self.eng.max_ctx) {
                        a.state = SeqState::Done;
                        a.finish_reason = reason;
                        to_finish.push(ai);
                    } else {
                        a.state = SeqState::Decoding;
                    }
                }
            }
        }
        for (slot, toks, fl) in cache_captures {
            self.capture_prefix_from_slot(slot, &toks, fl);
            if toks.len() % KV_BLK != 0 {
                if let Some(a) = self.active.iter_mut().find(|a| a.slot == slot && a.state == SeqState::Decoding) {
                    a.needs_cow_tail = true;
                }
            }
        }
        for ai in to_close_think {
            if self.maybe_force_close_thinking(ai, &mut ev) {
                to_finish.push(ai);
            }
        }
        to_finish.sort_unstable_by(|a, b| b.cmp(a));
        to_finish.dedup();
        for ai in to_finish {
            let a = self.active.remove(ai);
            self.finish_active_seq(a, false, &mut ev);
        }

        let dt = t0.elapsed();
        self.stats.prompt_tokens += non_replay_pf_toks;
        self.stats.prefill_chunks += 1;
        self.stats.gen_tokens += n_dec;
        self.stats.decode_steps += 1;
        self.stats.peak_batch = self.stats.peak_batch.max(n_dec);
        let pf_share = pf_toks as f64 / (total_t as f64);
        let pf_dt = dt.mul_f64(pf_share);
        self.stats.prompt_time += pf_dt;
        self.stats.gen_time += dt.saturating_sub(pf_dt);
        ev
    }

    /// If `self.active[ai]` just reached its hard thinking-token budget inside `<|content_thinking|>`,
    /// cleanly inject `<|end_message|><|message_model|><|content_text|>` (4-token packed prefill)
    /// so the model transitions straight into its final answer / tool call. Returns `true` if the
    /// sequence finished (EOS / max_new) during the forced transition.
    pub(super) fn maybe_force_close_thinking(&mut self, ai: usize, ev: &mut StepEvent) -> bool {
        let Some(tb) = self.active[ai].thinking_budget.as_ref() else { return false };
        if !tb.in_thinking || tb.used < tb.cfg.max_tokens || tb.cfg.force_close_toks.is_empty() {
            return false;
        }
        let close_toks = tb.cfg.force_close_toks.clone();
        let slot = self.active[ai].slot;
        let p0 = self.active[ai].n_past;
        let sample = self.active[ai].sample;
        let swa_min_kpos = self.eng.swa_min_kpos(slot);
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
        let need_pages = inject.len().div_ceil(KV_BLK) + 1;
        if rem_ctx == 0 || rem_gen <= close_toks.len() || free_swa < need_pages || free_full < need_pages {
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
            a.observe_sam(ct, &self.ikv_sam);
            ev.emitted.push((a.id, ct));
        }
        a.output.push(next_tok);
        a.observe_sam(next_tok, &self.ikv_sam);
        ev.emitted.push((a.id, next_tok));
        self.stats.gen_tokens += close_toks.len() + 1;
        if let Some(reason) = a.check_stop(next_tok, a.n_past, self.eng.max_ctx) {
            a.state = SeqState::Done;
            a.finish_reason = reason;
            true
        } else {
            false
        }
    }

    /// Evict LRU GPU cache entries (spilling to Host RAM) until every decoding sequence in
    /// `dec_idx` has enough free SWA and Full pages for its next decode step (new page allocation
    /// or mid-page COW after prefix capture). Recomputes exact needs each iteration because
    /// evicting an entry that shares a stream's tail page can drop its refcount back to 1.
    pub(super) fn ensure_decode_headroom(&mut self, dec_idx: &[usize]) {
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
            if !self.chunk_cache.evict_one_lru(self.eng, &[]) {
                break;
            }
            self.stats.prefix_evictions += 1;
        }
    }

    pub(super) fn step_decode(&mut self) -> StepEvent {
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
                        let skip_ids: Vec<CacheId> = self.chunk_cache.entries.values()
                            .filter(|e| e.is_gpu() && e.has_seam() && e.keys.as_slice() == self.active[ai].cache_keys())
                            .map(|e| e.id)
                            .collect();
                        if !self.chunk_cache.evict_one_lru(self.eng, &skip_ids) {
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
                    let mut spec_res: Option<(Vec<u32>, usize, usize, usize, bool, Option<(usize, u32)>)> = None;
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
                            let mut row = None;
                            let (emitted, n_acc, n_commit) = if s.temp <= 0.0 {
                                verify_greedy(&drafts, &am)
                            } else {
                                let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, seed);
                                let (r, f) = self.verify_rows(&drafts, draft_dists.as_deref(), 0, &mut smp);
                                row = f;
                                r
                            };
                            spec_res = Some((emitted, drafts.len(), n_acc, n_commit, true, row));
                        } else {
                            let sam_verbatim = self.propose_sam(ai, 8, max_d).map(|(_, toks)| toks);
                            let (drafts, draft_dists) = if let Some(toks) = sam_verbatim {
                                (toks, None)
                            } else if self.eng.dspark_is_synced(slot, pos) {
                                self.eng.dspark_draft_block(slot, pos, last_tok, max_d, s.temp, seed)
                            } else if self.spec.max_draft > 0 {
                                let k = self.spec.max_draft.min(max_d);
                                (self.propose_sam(ai, self.spec.min_ngram, k).map_or_else(Vec::new, |(_, t)| t), None)
                            } else {
                                (Vec::new(), None)
                            };
                            if !drafts.is_empty() {
                                let mut vtoks = Vec::with_capacity(1 + drafts.len());
                                vtoks.push(last_tok);
                                vtoks.extend_from_slice(&drafts);
                                let am = self.eng.verify_batch_on(slot, pos, &vtoks);
                                let mut row = None;
                                let (emitted, n_acc, n_commit) = if s.temp <= 0.0 {
                                    verify_greedy(&drafts, &am)
                                } else {
                                    let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, seed);
                                    let (r, f) = self.verify_rows(&drafts, draft_dists.as_deref(), 0, &mut smp);
                                    row = f;
                                    r
                                };
                                spec_res = Some((emitted, drafts.len(), n_acc, n_commit, false, row));
                            }
                        }
                    }
                    if let Some((emitted, n_prop, n_acc, n_commit, is_loop, dump_row)) = spec_res {
                        let ntok = n_prop + 1;
                        // `--logits-dump`: the round's own row logits, read after the round's wait
                        if let Some((slice, tok)) = dump_row {
                            self.eng.logit_dump_row(slice, pos + 1 + slice, slot, tok);
                        }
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
                                a.observe_sam(tok, &self.ikv_sam);
                                if let Some(tb) = a.thinking_budget.as_mut() {
                                    if tb.observe(tok) { budget_hit = true; }
                                }
                                ev.emitted.push((a.id, tok));
                                pushed += 1;
                                if let Some(reason) = a.check_stop(tok, pos + pushed, self.eng.max_ctx) {
                                    a.state = SeqState::Done;
                                    a.finish_reason = reason;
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
                            self.finish_active_seq(a, false, &mut ev);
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
            // `--logits-dump` needs this step's own rows: the pipelined path emits the device
            // argmax, whose distribution is never read, so each step also reduces it on the device
            // (`2k+3` floats) and `drain_inflight_b1` records it. Steps are not overlapped while dumping.
            let ldump = crate::logit_dump::enabled();
            let (cur_pos, cur_cb) = match self.inflight_b1.take() {
                Some(inf) if inf.req_id == req_id => (inf.pos, inf.cb),
                Some(other) => {
                    other.cb.waitUntilCompleted();
                    let p = self.active[ai].n_past;
                    (p, self.eng.step_single_sampled_opts(slot, p, sample, ldump))
                }
                None => {
                    let p = self.active[ai].n_past;
                    (p, self.eng.step_single_sampled_opts(slot, p, sample, ldump))
                }
            };

            // Keep 2 GPU decode steps in flight whenever no other work or imminent stop blocks it!
            // Skip lookahead when `--spec-loop` is active, DSpark is synced for `cur_pos + 1`, or
            // `--spec-lookup` already has an n-gram match, so speculation runs immediately on the next step
            // instead of staying locked out by `self.inflight_b1.is_some()`.
            let spec_wants_next = self.spec.loop_enabled()
                || self.eng.dspark_is_synced(slot, cur_pos + 1)
                || (self.spec.max_draft > 0 && self.propose_sam(ai, self.spec.min_ngram, 1).is_some())
                || (self.eng.dspark_enabled() && sample.temp <= 0.0 && self.propose_sam(ai, 8, 1).is_some());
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
            let can_pipe = !ldump
                && self.queue.is_empty()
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
            // `--logits-dump`: the step's own rows, read here (`can_pipe` is off while dumping, so
            // no later step has reused the scratch; the record below needs the row's `tok`)
            let cur_row = if ldump { self.eng.logit_stats_row(0) } else { None };

            let mut ev = StepEvent {
                did_prefill: false, did_decode: true, prefill_tokens: 0, decode_batch: 1,
                emitted: vec![(req_id, tok)], finished: Vec::new(),
            };
            let mut budget_hit = false;
            let mut finished = {
                let a = &mut self.active[ai];
                a.n_past = cur_pos + 1;
                a.needs_cow_tail = false;
                a.output.push(tok);
                a.observe_sam(tok, &self.ikv_sam);
                if let Some(ref r) = cur_row {
                    if let Some(f) = crate::logit_dump::read_row(r, cur_pos, slot, tok) { crate::logit_dump::write(&f); }
                }
                if let Some(tb) = a.thinking_budget.as_mut() {
                    budget_hit = tb.observe(tok);
                }
                if let Some(reason) = a.check_stop(tok, a.n_past, self.eng.max_ctx) {
                    a.state = SeqState::Done;
                    a.finish_reason = reason;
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
                self.finish_active_seq(a, consumed_final, &mut ev);
            } else if let Some(ncb) = next_cb {
                self.inflight_b1 = Some(InflightB1 { req_id, slot, pos: cur_pos + 1, cb: ncb, dumped: false });
            }
            self.stats.gen_tokens += 1;
            self.stats.decode_steps += 1;
            self.stats.peak_batch = self.stats.peak_batch.max(1);
            self.stats.gen_time += t0.elapsed();
            return ev;
        }

        if dec_idx.len() <= crate::engine::MAX_BATCH
            && (self.spec.max_draft > 0 || self.eng.dspark_enabled())
        {
            if let Some(ev) = self.step_decode_spec_multi(&dec_idx, t0) {
                return ev;
            }
        }

        let items: Vec<(usize, usize)> = dec_idx.iter().map(|&i| (self.active[i].slot, self.active[i].n_past)).collect();
        let samps: Vec<BatchSample> = dec_idx.iter().map(|&i| self.active[i].sample).collect();
        // `--logits-dump` reduces each stream's distribution in the step's own command buffer
        if crate::logit_dump::enabled() {
            self.eng.step_batch_seqs_dumped(&items, &samps).waitUntilCompleted();
            self.eng.logit_dump_batch(&items);
        } else {
            self.eng.step_batch_seqs(&items, true, Some(&samps)).waitUntilCompleted();
        }
        let toks = self.eng.read_compact_tokens(items.len());
        if self.eng.dspark_enabled() {
            for (b, &(slot, prev_pos)) in items.iter().enumerate() {
                if self.eng.dspark_is_synced(slot, prev_pos) {
                    self.eng.dspark_inject_taps_slice(slot, prev_pos, b, 1);
                    self.eng.dspark_note_plain_step(slot);
                }
            }
        }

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
            a.observe_sam(tok, &self.ikv_sam);
            let budget_hit = a.thinking_budget.as_mut().is_some_and(|tb| tb.observe(tok));
            ev.emitted.push((a.id, tok));
            if let Some(reason) = a.check_stop(tok, a.n_past, self.eng.max_ctx) {
                a.state = SeqState::Done;
                a.finish_reason = reason;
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
            self.finish_active_seq(a, false, &mut ev);
        }

        self.stats.gen_tokens += items.len();
        self.stats.decode_steps += 1;
        self.stats.peak_batch = self.stats.peak_batch.max(items.len());
        self.stats.gen_time += t0.elapsed();
        ev
    }

    /// The verify round's emitted tokens, and for `--logits-dump` the row whose logits produced
    /// the first emitted token: the row a stochastic round rejected the draft on (replayed with
    /// that row's own acceptance draw, so the token is exactly the one emitted) or, when no row
    /// sampled it (an accepted draft, a greedy round), the first row's own grader-temperature
    /// sample if that is the emitted token. `None` when no row scored the token.
    fn verify_rows(
        &self,
        drafts: &[u32],
        dists: Option<&[crate::specdec::DraftDist]>,
        s0: usize,
        smp: &mut Sampler,
    ) -> ((Vec<u32>, usize, usize), Option<(usize, u32)>) {
        // row `k` of the round is arena slice `s0 + k`
        let at = |k: usize| self.eng.batch_logits(s0 + k);
        let (dump, temp) = (crate::logit_dump::enabled(), smp.temp);
        // `probe` shares the round's draws without consuming them (seed + temperature), so a row's
        // token is re-derived once the round is over
        let mut probe = smp.fork();
        probe.at_temp(temp);
        let mut seen: Vec<usize> = Vec::new();
        let mut replayed: Option<(usize, u32)> = None;
        let res = match dists {
            Some(dq) => verify_rejection_stochastic_rows(drafts, dq, |k| {
                if dump { seen.push(s0 + k); }
                at(k)
            }, |i, u| {
                if !dump { return; }
                // the residual pick on row `i` is exactly the token a forced draw `u` produces
                let mut r = probe.fork();
                r.force_u(u);
                let lg = at(i as usize);
                replayed = Some((s0 + i as usize, r.sample(&lg)));
            }, smp),
            None => verify_rejection_deterministic_rows(drafts, |k| {
                if dump { seen.push(s0 + k); }
                at(k)
            }, smp),
        };
        let row = if replayed.is_some() {
            None
        } else {
            seen.first().map(|&slice| (slice, probe.sample(&at(slice - s0))))
                .filter(|&(_, t)| t == res.0[0])
        };
        (res, replayed.or(row))
    }

    /// True multi-stream packed speculative decode for `B = 2..=MAX_BATCH` swarms:
    /// drafts for every synced/SAM-ready stream under the shared `sum(1 + k_i) <= SPEC_MAX_VERIFY_WIDE (160)`
    /// budget (clamped to `SPEC_MAX_VERIFY = 8` when `INK_LOOP_KV != per_loop`), verifies ALL `B` streams
    /// simultaneously in ONE `verify_batch_multi_ex` target pass (GEMV for `<= 8` tokens, unified tiled-GEMM
    /// `BArena` for `9..=160` tokens), and commits/rolls back via ONE `commit_verify_multi`.
    pub(super) fn step_decode_spec_multi(&mut self, dec_idx: &[usize], t0: Instant) -> Option<StepEvent> {
        let b = dec_idx.len();
        // Keep narrow batches (`B <= 4`) inside `SPEC_MAX_VERIFY (8)` so they stay on the faster,
        // bit-exact `BatchDec` GEMV path (avoiding the 8->9 `BArena` latency cliff and preserving
        // 100% lossless greedy parity with single-stream decode); lift `B >= 5` swarms up to
        // `SPEC_MAX_VERIFY_WIDE (160)` on the unified tiled-GEMM verify path!
        let max_total = if b > crate::specdec::SPEC_MAX_VERIFY / 2 && self.eng.loop_kv.is_per_loop() {
            crate::specdec::SPEC_MAX_VERIFY_WIDE.min(self.eng.chunk)
        } else {
            crate::specdec::SPEC_MAX_VERIFY
        };
        let extra_budget = max_total.saturating_sub(b);
        if b < 2 || extra_budget == 0 {
            return None;
        }
        // Ensure exact worst-case COW + page-boundary headroom for all active streams before launching verify.
        loop {
            let (fs, ff, need_s, need_f) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                let mut ns = 0usize;
                let mut nf = 0usize;
                for &ai in dec_idx {
                    let a = &self.active[ai];
                    let p0 = a.n_past;
                    let pg0 = p0 / KV_BLK;
                    let pg1 = (p0 + crate::specdec::SPEC_MAX_VERIFY - 1) / KV_BLK;
                    let sq = &p.seqs[a.slot];
                    let cow_s = usize::from(sq.swa.entry(pg0) != INVALID && p.swa.pages.refs(sq.swa.entry(pg0)) > 1);
                    let cow_f = usize::from(sq.full.entry(pg0) != INVALID && p.full.pages.refs(sq.full.entry(pg0)) > 1);
                    ns += usize::from(sq.last_page[0] < pg1 as i64) + cow_s;
                    nf += usize::from(sq.last_page[1] < pg1 as i64) + cow_f;
                }
                (p.free_pages(0), p.free_pages(1), ns.max(1), nf.max(1))
            };
            if fs >= need_s && ff >= need_f { break; }
            let skip_ids: Vec<CacheId> = self.chunk_cache.entries.values()
                .filter(|e| e.is_gpu() && e.has_seam() && dec_idx.iter().any(|&ai| e.keys.as_slice() == self.active[ai].cache_keys()))
                .map(|e| e.id)
                .collect();
            if !self.chunk_cache.evict_one_lru(self.eng, &skip_ids) {
                return None;
            }
            self.stats.prefix_evictions += 1;
        }

        // Identify which streams can draft this round so unused draft budget rolls over to synced peers.
        let mut eligible = vec![false; b];
        let mut max_ds = vec![0usize; b];
        let mut elig_cnt = 0usize;
        for (i, &ai) in dec_idx.iter().enumerate() {
            let a = &self.active[ai];
            let rem_gen = a.max_new.saturating_sub(a.output.len());
            let rem_ctx = self.eng.max_ctx.saturating_sub(a.n_past + 2);
            let md = rem_gen.saturating_sub(1).min(rem_ctx);
            if md >= 1 && !a.output.is_empty() {
                let can_sam = self.propose_sam(ai, 8, 1).is_some()
                    || (self.spec.max_draft > 0 && self.propose_sam(ai, self.spec.min_ngram, 1).is_some());
                let can_ds = self.eng.dspark_is_synced(a.slot, a.n_past);
                if can_sam || can_ds {
                    eligible[i] = true;
                    max_ds[i] = md;
                    elig_cnt += 1;
                }
            }
        }
        if elig_cnt == 0 {
            return None;
        }

        struct StreamDraft {
            ai: usize,
            slot: usize,
            pos: usize,
            slice0: usize,
            seed: u64,
            drafts: Vec<u32>,
            draft_dists: Option<Vec<crate::specdec::DraftDist>>,
            vtoks: Vec<u32>,
        }

        let mut raw_drafts: Vec<(Vec<u32>, Option<Vec<crate::specdec::DraftDist>>)> = (0..b).map(|_| (Vec::new(), None)).collect();
        let mut ds_indices: Vec<usize> = Vec::with_capacity(b);
        let mut ds_reqs: Vec<(usize, usize, u32, usize, f32, u64)> = Vec::with_capacity(b);
        let mut rem_budget = extra_budget;
        let mut sam_total = 0usize;

        // Pass 1 (CPU, ~2 us): prioritize zero-cost DualSAM hits across all streams first!
        // Verbatim SAM hits (n >= 8) have 0 ms draft overhead and ~90% acceptance, so they
        // always win ROI across both narrow (B=2..=8) and wide (B=16..=40) batches.
        let per_stream_cap = crate::specdec::SPEC_MAX_VERIFY - 1;
        for (i, &ai) in dec_idx.iter().enumerate() {
            if !eligible[i] || rem_budget == 0 { continue; }
            let cap = rem_budget.min(max_ds[i]).min(per_stream_cap);
            if let Some((_, toks)) = self.propose_sam(ai, 8, cap) {
                rem_budget = rem_budget.saturating_sub(toks.len());
                sam_total += toks.len();
                raw_drafts[i] = (toks, None);
            } else if self.spec.max_draft > 0 && !self.eng.dspark_is_synced(self.active[ai].slot, self.active[ai].n_past) {
                let k = self.spec.max_draft.min(cap);
                if let Some((_, toks)) = self.propose_sam(ai, self.spec.min_ngram, k) {
                    rem_budget = rem_budget.saturating_sub(toks.len());
                    sam_total += toks.len();
                    raw_drafts[i] = (toks, None);
                }
            }
        }

        // Pass 2: ROI-gated asymmetric convex water-filling for DSpark streams!
        // Allocate remaining draft slots greedily to whichever stream yields the highest marginal
        // expected token `p_i^(k_i + 1)`, and gate entry against plain B-stream decode throughput
        // `B / plain_ms(B)` so wide batches never enter a speculative round slower than plain gigadecode.
        let cd_mul = if self.eng.loop_cd.get() != 0.0 { 1.18f32 } else { 1.0f32 };
        // Measured RX 6800 latency curves (ms) for plain B-stream decode (GEMV B<16, tiled GEMM B>=16)
        // and T-token multi-stream verify (BatchDec GEMV T<=8, unified tiled-GEMM BArena T=9..=160).
        let plain_ms = |nb: usize| -> f32 {
            const SMALL: [f32; 9] = [0.0, 15.8, 20.1, 24.0, 27.5, 31.5, 34.4, 37.2, 40.0];
            let base = if nb <= 8 {
                SMALL[nb]
            } else if nb < 16 {
                40.0 + (nb - 8) as f32 * 2.5
            } else if nb <= 40 {
                58.0 + (nb - 16) as f32 * 0.50
            } else {
                70.0 + (nb - 40) as f32 * 0.90
            };
            base * cd_mul
        };
        let verify_ms = |t: usize| -> f32 {
            const SMALL: [f32; 9] = [0.0, 16.1, 22.3, 24.5, 26.5, 30.5, 33.0, 36.0, 38.0];
            let base = if t <= 8 {
                SMALL[t]
            } else if t <= 16 {
                54.0 + (t - 9) as f32 * 1.15
            } else if t <= 64 {
                62.0 + (t - 16) as f32 * 0.55
            } else {
                88.4 + (t - 64) as f32 * 0.58
            };
            base * cd_mul
        };
        let plain_tps = (b as f32) / plain_ms(b);
        let stoch_cnt = dec_idx.iter().filter(|&&ai| self.active[ai].sample.temp > 0.0).count();
        let any_stoch_batch = stoch_cnt > 0;
        let gpu_topk_ok = !crate::logit_dump::enabled()
            && dec_idx.iter().all(|&ai| {
                let s = self.active[ai].sample;
                s.temp <= 0.0 || s.top_k <= 128
            });
        let sam_p = self.sam_acc_ema[usize::from(any_stoch_batch)].clamp(0.15, 0.92);
        let sam_only_tps = if sam_total > 0 {
            let sam_exp = (b as f32) + (sam_total as f32) * sam_p;
            let sam_ov = if any_stoch_batch {
                if gpu_topk_ok { 0.8 + 0.04 * (stoch_cnt as f32) } else { 1.5 + 1.5 * (stoch_cnt as f32) }
            } else {
                0.3
            };
            sam_exp / (verify_ms(b + sam_total) + sam_ov)
        } else {
            0.0
        };
        if rem_budget > 0 && self.eng.dspark_enabled() {
            let ds_max = self.eng.dspark_max_draft().min(per_stream_cap);
            let mut ds_k = vec![0usize; b];
            let mut ds_p = vec![0.0f32; b];
            let mut ds_cap = vec![0usize; b];
            for (i, &ai) in dec_idx.iter().enumerate() {
                if !eligible[i] || !raw_drafts[i].0.is_empty() { continue; }
                let a = &self.active[ai];
                if self.eng.dspark_is_synced(a.slot, a.n_past) {
                    let cap = max_ds[i].min(ds_max);
                    if cap >= 1 {
                        ds_cap[i] = cap;
                        ds_p[i] = self.eng.dspark_acc_ema(a.slot).clamp(0.15, 0.96);
                    }
                }
            }
            // Measured verify-round overhead above pure `T`-token target verify:
            // DSpark batched draft + tap inject + stochastic top-K GPU extraction (or full D2H fallback).
            let wide_ov = if b > 8 { 1.5 + 0.12 * (b as f32) } else { 0.0 };
            let stoch_ov = if any_stoch_batch {
                if gpu_topk_ok {
                    if b > 8 { 1.2 + 0.05 * (stoch_cnt as f32) } else { 0.7 }
                } else if b > 8 {
                    2.0 + 1.5 * (stoch_cnt as f32)
                } else if sam_total > 0 {
                    2.5
                } else {
                    3.8
                }
            } else if sam_total > 0 {
                0.5
            } else {
                0.8
            };
            let draft_overhead = (if sam_total > 0 { 3.5 } else { 4.0 }) + wide_ov + stoch_ov;
            // Start from baseline tokens (`B + expected SAM accepted`), NEVER dropping below `plain_tps`!
            let mut exp_tok = (b as f32) + (sam_total as f32) * sam_p;
            let mut total_t = b + sam_total;
            let mut best_k = vec![0usize; b];
            let mut best_tps = plain_tps.max(sam_only_tps);
            let mut cur_k = vec![0usize; b];
            let mut cur_pow: Vec<f32> = ds_p.clone();
            for _ in 0..rem_budget {
                // Pick stream with largest marginal expected token gain `p_i^(k_i + 1)`.
                let mut pick = None;
                let mut pick_gain = 0.0f32;
                for i in 0..b {
                    if cur_k[i] < ds_cap[i] && cur_pow[i] > pick_gain {
                        pick_gain = cur_pow[i];
                        pick = Some(i);
                    }
                }
                let Some(i) = pick else { break };
                cur_k[i] += 1;
                exp_tok += pick_gain;
                cur_pow[i] *= ds_p[i];
                total_t += 1;
                let cand_tps = exp_tok / (verify_ms(total_t) + draft_overhead);
                if cand_tps > best_tps {
                    best_tps = cand_tps;
                    best_k.copy_from_slice(&cur_k);
                }
            }
            for (i, &ai) in dec_idx.iter().enumerate() {
                if best_k[i] >= 1 {
                    let a = &self.active[ai];
                    let last_tok = *a.output.last().expect("decoding stream must have pending token");
                    let seed = a.seed.wrapping_add((a.output.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    ds_indices.push(i);
                    ds_reqs.push((a.slot, a.n_past, last_tok, best_k[i], a.sample.temp, seed));
                    ds_k[i] = best_k[i];
                }
            }
            let _ = ds_k;
        }
        // On wide batches (`B >= 5`), if DSpark declined and pure SAM hits alone don't beat plain
        // gigadecode throughput, skip verify and let unified gigadecode run at full speed!
        if ds_reqs.is_empty() && sam_total > 0 && b > crate::specdec::SPEC_MAX_VERIFY / 2 && sam_only_tps <= plain_tps {
            return None;
        }

        // Pass 3 (GPU, 1x weight read across all DSpark streams!): batched multi-stream DSpark drafting!
        if !ds_reqs.is_empty() {
            let ds_out = self.eng.dspark_draft_block_multi(&ds_reqs);
            for (idx, res) in ds_indices.into_iter().zip(ds_out) {
                raw_drafts[idx] = res;
            }
        }

        let mut plans: Vec<StreamDraft> = Vec::with_capacity(b);
        let mut slice0 = 0usize;
        let mut total_prop = 0usize;
        for (i, &ai) in dec_idx.iter().enumerate() {
            let a = &self.active[ai];
            let slot = a.slot;
            let pos = a.n_past;
            let last_tok = *a.output.last().expect("decoding stream must have pending token");
            let seed = a.seed.wrapping_add((a.output.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (drafts, draft_dists) = std::mem::take(&mut raw_drafts[i]);
            let mut vtoks = Vec::with_capacity(1 + drafts.len());
            vtoks.push(last_tok);
            vtoks.extend_from_slice(&drafts);
            total_prop += drafts.len();
            let len = vtoks.len();
            plans.push(StreamDraft { ai, slot, pos, slice0, seed, drafts, draft_dists, vtoks });
            slice0 += len;
        }

        if total_prop == 0 {
            return None;
        }

        let blocks: Vec<(usize, usize, &[u32])> = plans.iter()
            .map(|p| (p.slot, p.pos, p.vtoks.as_slice()))
            .collect();
        let any_stoch = plans.iter().any(|p| self.active[p.ai].sample.temp > 0.0);
        let ldump = crate::logit_dump::enabled();
        let use_gpu_topk = any_stoch && !ldump && plans.iter().all(|p| {
            let s = self.active[p.ai].sample;
            s.temp <= 0.0 || s.top_k <= 128
        });
        let row_topk_vec: Option<Vec<u32>> = use_gpu_topk.then(|| {
            let mut ks = Vec::with_capacity(slice0);
            for p in &plans {
                let s = self.active[p.ai].sample;
                let k = if s.temp <= 0.0 { 1 } else { s.top_k.clamp(1, 128) as u32 };
                for _ in 0..p.vtoks.len() { ks.push(k); }
            }
            ks
        });
        let (ams, topk_rows) = self.eng.verify_batch_multi_topk(
            &blocks,
            row_topk_vec.as_deref(),
            (any_stoch && !use_gpu_topk) || ldump,
        );

        let mut ev = StepEvent {
            did_prefill: false, did_decode: true, prefill_tokens: 0, decode_batch: b,
            emitted: Vec::with_capacity(slice0), finished: Vec::new(),
        };
        let mut commits: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(b);
        let mut to_finish: Vec<usize> = Vec::new();
        let mut to_close_think: Vec<usize> = Vec::new();
        let mut total_emitted = 0usize;
        let mut total_acc = 0usize;

        // the round's rows are batch arena slices `0..total`; only they can be read back
        let dump_rows = ldump && self.eng.batch_info().0 == slice0;
        for (p, am) in plans.iter().zip(ams.iter()) {
            let s = self.active[p.ai].sample;
            // The round row that produced this stream's token: `(arena slice, token)`, the row's
            // logits score the prefill position `p.pos + slice - p.slice0`.
            let mut first_row: Option<(usize, u32)> = None;
            let (emitted, n_acc, n_commit) = if p.drafts.is_empty() {
                let tok = if s.temp <= 0.0 {
                    am[0]
                } else if let Some(ref tk_all) = topk_rows {
                    let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, p.seed);
                    smp.sample_from_topk(&tk_all[p.slice0])
                } else {
                    let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, p.seed);
                    smp.sample(&self.eng.batch_logits(p.slice0))
                };
                first_row = Some((p.slice0, tok));
                (vec![tok], 0usize, 1usize)
            } else if s.temp <= 0.0 {
                verify_greedy(&p.drafts, am)
            } else if let Some(ref tk_all) = topk_rows {
                let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, p.seed);
                let slice_tk = &tk_all[p.slice0..p.slice0 + p.vtoks.len()];
                match p.draft_dists.as_deref() {
                    Some(dq) => verify_rejection_stochastic_topk(&p.drafts, dq, slice_tk, &mut smp),
                    None => verify_rejection_deterministic_topk(&p.drafts, slice_tk, &mut smp),
                }
            } else {
                let mut smp = Sampler::new(s.temp, s.top_k, s.top_p, self.eng.softcap, p.seed);
                let (rr, fr) = self.verify_rows(p.drafts.as_slice(), p.draft_dists.as_deref(), p.slice0, &mut smp);
                first_row = fr;
                rr
            };
            if let (Some((slice, tok)), true) = (first_row, dump_rows) {
                // the rows are this round's batch arena slices, still untouched
                self.eng.logit_dump_row(slice - slice0, p.pos + slice - p.slice0, p.slot, tok);
            }
            let mut pushed = 0usize;
            let mut finished = false;
            let mut budget_hit = false;
            {
                let a = &mut self.active[p.ai];
                for &tok in &emitted {
                    a.output.push(tok);
                    a.observe_sam(tok, &self.ikv_sam);
                    if let Some(tb) = a.thinking_budget.as_mut() {
                        if tb.observe(tok) { budget_hit = true; }
                    }
                    ev.emitted.push((a.id, tok));
                    pushed += 1;
                    if let Some(reason) = a.check_stop(tok, p.pos + pushed, self.eng.max_ctx) {
                        a.state = SeqState::Done;
                        a.finish_reason = reason;
                        finished = true;
                        break;
                    }
                    if budget_hit {
                        break;
                    }
                }
                let actual_commit = pushed.min(n_commit).max(1);
                a.n_past = p.pos + actual_commit;
                a.needs_cow_tail = false;
                commits.push((p.slot, p.pos, p.slice0, actual_commit, p.vtoks.len()));
                total_emitted += pushed;
                total_acc += n_acc.min(actual_commit.saturating_sub(1));
            }
            if finished {
                to_finish.push(p.ai);
            } else if budget_hit {
                to_close_think.push(p.ai);
            }
        }

        self.eng.commit_verify_multi(&commits);

        for p in &plans {
            let a = &self.active[p.ai];
            if a.state != SeqState::Done {
                let pending = *a.output.last().unwrap();
                self.eng.set_tokens_on(a.slot, a.n_past, &[pending]);
            }
        }
        for ai in to_close_think {
            if self.maybe_force_close_thinking(ai, &mut ev) {
                to_finish.push(ai);
            }
        }

        to_finish.sort_unstable_by(|a, b| b.cmp(a));
        for ai in to_finish {
            let a = self.active.remove(ai);
            self.finish_active_seq(a, false, &mut ev);
        }

        if ds_reqs.is_empty() && total_prop > 0 {
            let obs = (total_acc as f32) / (total_prop as f32);
            let idx = usize::from(any_stoch);
            self.sam_acc_ema[idx] = 0.75 * self.sam_acc_ema[idx] + 0.25 * obs;
        }
        self.stats.spec.verify_rounds += 1;
        self.stats.spec.draft_proposed += total_prop;
        self.stats.spec.draft_accepted += total_acc;
        self.stats.spec.verify_emitted += total_emitted;
        self.stats.gen_tokens += total_emitted;
        self.stats.decode_steps += 1;
        self.stats.peak_batch = self.stats.peak_batch.max(b);
        self.stats.gen_time += t0.elapsed();
        Some(ev)
    }
    /// Submit a KV-native `Placement` directly onto the unified `ActiveSeq` / chunked-prefill
    /// scheduler with explicit stop policy and optional output span publication.
    pub fn kv_serve_ex(
        &mut self,
        placement: &crate::kv_native::Placement,
        opts: KvServeOpts,
    ) -> Result<u64, crate::kv_native::ApiError> {
        use crate::kv_native::ApiError;
        let pad_tok = self.eng.pad_token();
        let resolved = placement.resolve_with_pad(self, pad_tok)?;
        let len = resolved.len;
        if len >= self.eng.max_ctx {
            return Err(ApiError::Message(format!(
                "placement length {len} >= max_ctx {}", self.eng.max_ctx
            )));
        }
        let flat = placement.tokens_with_pad(self, pad_tok).ok_or_else(|| ApiError::Message(
            "a control span has no tokens to sample from".into()))?;
        let max_new = self.tracker.clamp_max_new(len, opts.max_new.max(1));
        if len + max_new > self.eng.max_ctx {
            return Err(ApiError::Message(format!(
                "placement length {} exceeds max_ctx {}", len + max_new, self.eng.max_ctx
            )));
        }
        // A plan may end on a mount only when the mount reaches its span's tail AND carries
        // `first_logits` (validated up front so invalid plans fail with zero leaked slots/mounts).
        let ends_on_mount = resolved.mounts.last().is_some_and(|m| m.at + m.pages * KV_BLK == len);
        if ends_on_mount {
            let m = resolved.mounts.last().unwrap();
            let whole = crate::kv_native::SpanLookup::span_pages(self, m.id).unwrap_or(0);
            if m.from_page + m.pages != whole {
                return Err(ApiError::Message(format!(
                    "the placement ends on a range of span {} that stops short of its tail: no first logits to sample", m.id)));
            }
            if !self.chunk_cache.get(m.id).is_some_and(|e| e.has_first_logits()) {
                return Err(ApiError::Message(
                    "the placement ends on a mount with no first logits".into()));
            }
        }

        // Drain any in-flight B=1 decode step before touching the paged pool or stream slots.
        if self.inflight_b1.is_some() {
            let mut ev = StepEvent::default();
            self.drain_inflight_b1(&mut ev);
            self.pending_ev.emitted.extend(ev.emitted);
            self.pending_ev.finished.extend(ev.finished);
        }

        // Page budget: the written pages plus the generation's share of the final footprint, plus
        // VRAM pages required to promote any Host/Disk-tier spans referenced by `resolved.mounts`.
        let d = resolved.demand_for(self, self.eng.chunk, self.eng.swa_window());
        let prompt_pages = len.div_ceil(KV_BLK);
        let (final_swa, final_full) = crate::paged::seq_page_demand_for(len + max_new, self.eng.swa_keep_pages());
        let prompt_swa = crate::paged::seq_page_demand_for(len, self.eng.swa_keep_pages()).0;
        let mut promote_full = 0usize;
        let mut promote_swa = 0usize;
        let mut protect_ids: Vec<CacheId> = Vec::new();
        for m in &resolved.mounts {
            if !protect_ids.contains(&m.id) {
                protect_ids.push(m.id);
                if let Some(e) = self.chunk_cache.get(m.id) {
                    if !e.is_gpu() {
                        let (pf, ps) = e.promote_page_need();
                        promote_full += pf;
                        promote_swa += ps;
                    }
                }
            }
        }
        let need_full = d.full + final_full.saturating_sub(prompt_pages) + promote_full;
        let need_swa = d.swa + final_swa.saturating_sub(prompt_swa) + promote_swa;
        let (res_swa, res_full) = self.tracker.reserved_remaining(&self.active_demands());
        loop {
            let (fs, ff) = {
                let pg = self.eng.paged.borrow();
                let p = pg.as_ref().ok_or_else(|| ApiError::Message("placement needs paged K/V".into()))?;
                (p.free_pages(0), p.free_pages(1))
            };
            if fs >= res_swa + need_swa && ff >= res_full + need_full {
                break;
            }
            if !self.chunk_cache.evict_one_lru(self.eng, &protect_ids) {
                return Err(ApiError::Message(format!(
                    "insufficient KV capacity for the placement: needs {need_full} full + {need_swa} SWA pages, free {ff} + {fs}"
                )));
            }
        }

        let slot = self
            .free_slots
            .pop_front()
            .ok_or_else(|| ApiError::Message("no free stream slot for the placement".into()))?;
        self.eng.reset_stream(slot);
        self.eng.set_stream_rng(slot, opts.seed);
        let id = self.next_id;
        self.next_id += 1;

        let mounted_pages = resolved.mounted_pages();
        let prefilled_tokens = resolved.prefilled_tokens();
        let padded_tokens = resolved.padded_tokens;
        let contexts: Vec<CtxAttach> = resolved.mounts.iter()
            .map(|m| CtxAttach::range(m.id, 1, m.at, m.from_page, m.pages))
            .collect();
        let q = QueuedReq {
            id,
            req: ServeReq {
                prompt: flat,
                max_new,
                sample: opts.sample,
                seed: opts.seed,
                eos: opts.eos,
                contexts,
            },
            skips: 0,
            thinking_budget: None,
            embd_overrides: Vec::new(),
            cache_keys: None,
            demand: Demand { full: d.full, swa: d.swa },
            stop_tokens: opts.stop_tokens,
            publish_output: opts.publish_output.then_some((
                opts.publish_sender,
                opts.publish_summary,
                opts.publish_ttl,
                opts.publish_seam,
            )),
            mounted_pages,
            prefilled_tokens,
            padded_tokens,
        };
        let mut ev = StepEvent::default();
        self.admit_peer_bus(q, slot, None, &mut ev);
        if let Some(err) = self.fail_reason.remove(&id) {
            self.done.remove(&id);
            return Err(ApiError::Message(err));
        }
        self.pending_ev.emitted.extend(ev.emitted);
        self.pending_ev.finished.extend(ev.finished);
        self.stats.admitted += 1;
        self.stats.mounted_pages += mounted_pages;
        self.stats.prefilled_tokens += prefilled_tokens;
        self.stats.padded_tokens += padded_tokens;
        self.stats.peak_batch = self.stats.peak_batch.max(self.active.len());
        Ok(id)
    }
    /// Demote a span to an explicit target tier (`Tier::Host` or `Tier::Disk`).
    pub fn kv_demote_to(
        &mut self,
        id: crate::kv_native::SpanId,
        target: crate::kv_native::Tier,
    ) -> Result<(), crate::kv_native::ApiError> {
        self.chunk_cache.demote_to(self.eng, id, target)
            .map_err(|e| crate::kv_native::ApiError::Message(e.to_string()))
    }
}


// ---------------------------------------------------------------------------------------
// KV-native surface: the placement algebra (`kv_native`) over the engine's span stores.

impl crate::kv_native::SpanLookup for PagedBatchEngine<'_> {
    fn span_len(&self, id: crate::kv_native::SpanId) -> Option<usize> {
        self.chunk_cache.get(id).map(|e| e.len())
    }
    fn span_tokens(&self, id: crate::kv_native::SpanId) -> Option<&[u32]> {
        self.chunk_cache.get(id).map(|e| e.tokens.as_slice())
    }
    fn span_lane(&self, id: crate::kv_native::SpanId) -> Option<crate::kv_native::Lane> {
        use crate::kv_native::Lane;
        self.chunk_cache.get(id).map(|e| match e.kind {
            shared_kv::Publish::Share | shared_kv::Publish::Copy => Lane::Real,
            shared_kv::Publish::Zero => Lane::Zero,
            shared_kv::Publish::Header => Lane::Header,
        })
    }
    fn span_pages(&self, id: crate::kv_native::SpanId) -> Option<usize> {
        self.chunk_cache.get(id).map(|e| e.page_count())
    }
    fn span_near(&self, id: crate::kv_native::SpanId) -> Option<usize> {
        crate::kv_native::SpanLookup::span_near(&self.chunk_cache, id)
    }
}

impl crate::kv_native::KvNative for PagedBatchEngine<'_> {
    fn kv_publish(
        &mut self,
        stream: usize,
        start: usize,
        tokens: &[u32],
        lane: crate::kv_native::Lane,
        seam: bool,
        first_logits: Option<(Vec<f32>, u32, usize)>,
    ) -> Result<crate::kv_native::SpanId, crate::kv_native::ApiError> {
        use crate::kv_native::{ApiError, Lane};
        if tokens.is_empty() || start % KV_BLK != 0 || tokens.len() % KV_BLK != 0 {
            return Err(ApiError::Message(format!(
                "publish: {start}+{} is not a non-empty page-aligned range",
                tokens.len(),
            )));
        }
        let kind = match lane {
            Lane::Real => shared_kv::Publish::Share,
            Lane::Zero => shared_kv::Publish::Zero,
            Lane::Header => shared_kv::Publish::Header,
        };
        let id = self.chunk_cache
            .publish(self.eng, stream, tokens, start, start + tokens.len(), "", "", 0, kind, seam)
            .map_err(|e| ApiError::Message(e.to_string()))?;
        if let Some(fl) = first_logits {
            self.chunk_cache.set_first_logits(id, fl).map_err(|e| ApiError::Message(e.to_string()))?;
        }
        Ok(id)
    }

    fn kv_lookup_prefix(&self, tokens: &[u32]) -> Option<(crate::kv_native::SpanId, usize)> {
        let cd_bits = self.eng.loop_cd.get().to_bits();
        let cd_pass = self.eng.loop_cd_pass.get();
        let seam = self.chunk_cache.find_prefix(tokens, cd_bits, cd_pass)
            .and_then(|(id, _)| self.chunk_cache.get(id).map(|e| (id, e.tokens.len())));
        let content = self.chunk_cache.find_content_prefix(tokens);
        match (seam, content) {
            (Some(a), Some(b)) => Some(if b.1 > a.1 { b } else { a }),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    fn kv_resolve(
        &self,
        placement: &crate::kv_native::Placement,
    ) -> Result<crate::kv_native::Resolved, crate::kv_native::ApiError> {
        placement.resolve_with_pad(self, self.eng.pad_token())
    }

    fn kv_demand(
        &self,
        placement: &crate::kv_native::Placement,
    ) -> Result<crate::kv_native::Demand, crate::kv_native::ApiError> {
        let resolved = placement.resolve_with_pad(self, self.eng.pad_token())?;
        Ok(resolved.demand_for(self, self.eng.chunk, self.eng.swa_window()))
    }

    fn kv_serve(
        &mut self,
        placement: &crate::kv_native::Placement,
        max_new: usize,
        seed: u64,
        sample: BatchSample,
    ) -> Result<u64, crate::kv_native::ApiError> {
        self.kv_serve_ex(placement, KvServeOpts { max_new, seed, sample, ..Default::default() })
    }

    fn kv_tier(&self, id: crate::kv_native::SpanId) -> Option<crate::kv_native::Tier> {
        self.chunk_cache.get(id).map(|e| e.tier())
    }

    fn kv_demote(&mut self, id: crate::kv_native::SpanId) -> Result<(), crate::kv_native::ApiError> {
        self.chunk_cache.demote(self.eng, id).map_err(|e| crate::kv_native::ApiError::Message(e.to_string()))
    }
}




impl crate::kv_native::SpanLookup for ChunkCache {
    fn span_len(&self, id: crate::kv_native::SpanId) -> Option<usize> {
        self.get(id).map(|e| e.tokens.len())
    }
    fn span_tokens(&self, id: crate::kv_native::SpanId) -> Option<&[u32]> {
        self.get(id).map(|e| e.tokens.as_slice())
    }
    fn span_lane(&self, id: crate::kv_native::SpanId) -> Option<crate::kv_native::Lane> {
        use crate::kv_native::Lane;
        self.get(id).map(|e| match e.kind {
            shared_kv::Publish::Share | shared_kv::Publish::Copy => Lane::Real,
            shared_kv::Publish::Zero => Lane::Zero,
            shared_kv::Publish::Header => Lane::Header,
        })
    }
    fn span_pages(&self, id: crate::kv_native::SpanId) -> Option<usize> {
        self.get(id).map(|e| e.page_count())
    }
    fn span_near(&self, id: crate::kv_native::SpanId) -> Option<usize> {
        let e = self.get(id)?;
        // A seam ends on the token tail; a page-granular mount of an unaligned entry stops at the
        // floor page and cannot paste it, so it carries no near window.
        if e.tokens.len() % KV_BLK != 0 { return Some(0); }
        Some(e.swa_page_count())
    }
}
