# Multi-stream serving -- Phase 3 design

Status: Phases 3a–3d + Gigainference wide serving merged (`src/serve/`, `src/wstream.rs`, `src/ikv.rs`, `src/hip_serve.hip`,
`MAX_BATCH=64` supporting `B=1..=15` compact `BatchDec` GEMV decode, `B=16..=64` unified tiled-GEMM gigadecode via
`encode_prefill_packed_ex` with `k_gemm_qx`/`k_gemm_f16_sm16`/`k_moe_gemm_q9/q10`/`k_moe_down_q`/`cd_batched`,
Sarathi unified mixed prefill+decode `step_unified`, async SDMA outer-layer MoE weight streaming `WeightStream`,
`T=1..=8` Zero-Shadow Dual-Row Loop-CD Tail for `B <= 4` and wide tiled-GEMM multi-stream DualSAM/DSpark speculation
`SPEC_MAX_VERIFY_WIDE=160` for `B=5..=64`, `ChunkCache` with three-tier GPU↔Host-RAM↔Disk spilling/promotion,
multi-turn decode-end caching, cross-user arbitrary-offset NoPE chunk & `.ikv` v2 cartridge stitching with optional
trailing SWA + 3-tap conv seam, packed KIVI64/KIVI72 prefill and `--kv-host` VRAM hot-page cache,
opt-in `--prefill-fast` / `--swa-replay`, GPU argmax/top-k/top-p sampling, OpenAI `/v1/models` +
`/v1/chat/completions` with Inkling-2-Mini GGUF `tools`/`tool_calls`/`reasoning_content` SSE + `/v1/ikv/{mount,pack}`
+ `/v1/kv/{publish,serve,forget}` + `/v1/tokenize`/`/v1/detokenize`, `tools/swarmevolve_bench.py`, and `--cpu-offload`
dynamic CPU↔GPU demotion/promotion). Builds on [paged-kv.md](paged-kv.md).

## Goal

Serve B independent sequences on one GPU with paged KV, per-sequence conv state and a scheduler.
The single-stream `run`/`bench` paths stay unchanged; a separate `serve-paged`/`batch-paged` path
owns the scheduler.

## What the design found

- Batching pays through **weight sharing**, not linear scaling: the dense weights are read once per
  step and the expert union across sequences is sublinear in B. Measure aggregate throughput; do
  not promise B×.
- The sliding-window prefill is page-direct: an extended table (`SWA_PAGES + chunk/32` entries)
  holds the window plus the chunk, the existing paged attention kernel handles the window, and no
  dense ring is needed. (3a', merged.)
- A batched decode must be built from the **decode** kernels (`k_mv`, `k_moe_gu`, `k_moe_down`),
  not the int8 prefill consumers: the prefill path quantises activations and is not bit-identical
  to decode. Keeping per-token FMA order in batched twins preserves the bit-exact safety net.
- The gate+up twin can union the streams' experts because each assignment's sum is independent. The
  down twin cannot: its top-k-weighted sum accumulates in routing-slot order, which an expert order
  would reassociate, so down stays per token (its weights are re-read per stream).
- `k_mix` and `k_ctrl_apply_f16` already carry a token axis (`tstride`); only the `k_ctrl_apply`
  copy needs a batched twin because the same-token `ss`/`ctrlg` slots move into the token's slice.
- The upstream `BatchEngine` is not reused on ROCm (Metal memory model, WMMA kernels); the port's
  paged path is `BatchDec` / `PagedBatchEngine` (`src/engine/batch.rs`, `src/serve/scheduler.rs`).

## Data model

```rust
pub struct PagedKv {
    pub swa: PageClass, pub full: PageClass,
    pub seqs: Vec<SeqSlot>,          // one per stream; B=1 reads as seqs[0]
    pub max_ctx: usize,
}
pub struct SeqSlot {
    pub swa: PageTable, pub full: PageTable,
    pub n_pos: usize,
    pub cs: usize,                   // index into the CS pool
}
```

- `PagedKv::new(gpu, max_ctx, n_swa_slots, n_full_slots, n_seqs, kvb)` allocates one page set and
  one page-table pair per sequence. 3a sizes the pools from the context (a scheduler later replaces
  this with a page budget); `seqs[s]` is the per-stream state and B=1 reads `seqs[0]`.
- **Conv state stays AoS**: `[seq][slot][NCH][3]`; `cs_off = seq*CS_SEQ_ELEMS + slot*NCH*3`.
  All existing kernels take `cs_off`; B=1 is offset 0. Do not port the Metal SoA/CS-ring kernels;
  zeroing a new sequence is one `hipMemset` of 3.66 MiB.
- Per-stream positions, RNG (`u64[B]`), tokens and logits (`[B][n_vocab]`) live in a metadata
  buffer (two step parities). Read tokens back once per step, not per sequence.
- Slots that gain a sequence dimension: CS offset, args (`b`, `seq_pos_off`, `seq_cs_off`,
  `pt_off`, `pt_stride`, `pt_wrap`), tokens (per-stream input/output), counters (`g + NKV*b`).
  The page table is replaced by the metadata table in the batch path.

## Allocator, admission, memory

- Allocate pools once at load. 3a charges `streams *` the context's pages in `weight_budget`;
  3c replaces that with a page budget: `budget = free_after_weights - act - reserve`, split
  between SWA (5 MiB/page across 40 slots) and full (1 MiB/page across 8 slots).
  Knobs: `INK_PAGE_MIB`, `INK_PAGE_SPLIT`; 512 MiB reserve on the dev card.
- Demand per sequence: `full = ceil(L/32)`, `swa = min(SWA_LEN, ceil(L/32)+1)`.
- **No overcommit**: admit only if `free_pages >= pages_needed(prompt+max_new)`; reject otherwise.
  Full-attention pages cannot be reconstructed from a bounded window, so eviction of a running
  sequence means a re-prefill.
- Release pages when a sequence finishes/cancels. A warm-session cache is a later phase (needs a
  full page set + CS snapshot). Preemption = re-prefill; do not promise vLLM-style swapping.
- Reference-count/COW machinery is already in `src/paged.rs`; 3a-3c use refcount 1, 3d exercises
  sharing.

## Kernels

Batched decode twins (bit-exact per token), in `src/hip_dec.hip` and `src/hip_paged.hip`:
- `k_mv_b` -- body of `k_mv` with the token loop inside the block loop (one weight fetch feeds every
  stream); per-token accumulators, the same epilogue (`mv_epilogue` on a shifted arena/cs pointer)
  and the per-token router top-k.
- `k_moe_gu_b` -- gate+up per expert of the step's routing tile list (`k_moe_tiles_dec_b` sorts the
  `T x TOPK` assignments by expert on the device): one row fetch, one dot per assignment. Output per
  assignment into `act[tok][slot]`, exactly as `k_moe_gu`.
- `k_moe_down_b` -- `k_moe_down`'s body per token (`A`/`CS` shifted into the slice): the top-k sum
  and conv epilogue are unchanged, so no expert union (see above).
- `k_ctrl_apply_f16_b` -- `k_ctrl_apply_f16` with the per-token `ss`/`ctrlg` slots reached by
  `tstride` instead of the single-token `slot` stride; same arithmetic.
- `--loop-cd`: `contrast_logits_batch` runs the tail once for all streams, with one conv-state backup
  set per stream (`k_loopcd_cs` at the stream's slice) and `k_loopcd` folded per stream over
  `logits`/`logits2`; the tail's K/V writes at each stream's position are overwritten by the real
  tail, so no row backup is needed (see `docs/loop-cd.md`).
- `k_attn_paged_b` -- builds one `k_attn_paged_d` argument block per stream (pos, nkeys, splits, tau,
  table stripe, cs, counters) and calls the same impl, so split-K/softmax/combine cannot drift;
  grid `(widest split count, NKV, streams)` with a per-token early return.
- `k_mix` (decode) and `k_embed` are reused: the mix gets `tstride` and grid `(jobs, streams, 1)`
  (the decode reduction order, not the one-wave prefill `k_mix_b_*`), embed runs once per stream.
- Argmax stays `k_argmax1`/`k_argmax2` per stream (`part`/`logits`/`amax` per slice).
- `k_attn_combine_b`, `k_sample_topk`, `k_topk_merge` were the upstream `batch.metal` kernels; the
  port's equivalents are `k_attn_shared_combine_b` and `k_sample_topk_b` in `src/hip_serve.hip`.

Packed prefill (3c): `k_packed_kvprep_b`, `k_packed_postconv_b`, `k_packed_state_upd`,
`k_attn_b_packed` -- scalar ports from `batch.metal`, with per-seq positions/CS/paged rows.
Do not port the WMMA `_sg`/`_h`/matrix-unit kernels.

## Scheduler

One GPU stream, host-side loop. States `Queued -> Prefilling -> Decoding -> Done`.
- Admit FCFS while pages and `max_batch` allow.
- Encode at most one prefill chunk between decode steps (bounds inter-token latency).
- Decode all active sequences in one batched step, FIFO-slotted, two steps in flight; parity
  `p&1` is rewritten only after step `p-2` completed.
- Greedy sampling on GPU; sampled decoding uses the GPU top-k/top-p path. No host logits read.
- Fairness: lockstep round-robin within the active set; admission is FCFS. Explicitly not
  promised: latency SLO, priorities, mid-step cancellation, preemption, >`max_batch` streams.

## API / CLI

3b's entry point is `Engine::step_batch(&[pos], logits, argmax)` (plus `batch_logits(seq)` for tests
and dev tools). It decodes streams `0..n-1` of a paged engine sized for `n` streams; prefill stays
per stream (`Session::prefill`). The arena is one single-token `Arena` slice per stream plus the
step's routing tile list (`Engine::batch_arena`), so every single-token `Arena` offset is reused.

New `src/serve/scheduler.rs` (`PagedBatchEngine`): `new`, `admit`, `step`, `run`, `stats` (3c).
- `inkling batch-paged -b N --prompts file -n ...` for synthetic multi-stream benchmarking.
- `inkling serve-paged --port ...` for HTTP; reuse the server, no persona adapter.
- `Engine::load_with_opts(path, LoadOpts{max_ctx, kv8, streams})`; existing `load`/`load_with`
  delegate with `streams = 1`, so `run`/`bench`/`chat` are unchanged. A page-budget knob joins
  `LoadOpts` with the scheduler (3c).
- Do not reuse `BatchEngine`; do not route single-stream commands through the scheduler.

## Tests

- B=4 independent greedy decode vs four single-stream runs (64 steps): identical token and
  per-step logits; fallback KLD/argmax; all 48 slots' K/V at a sampled position.
- Paged batched prefill vs singles: every chunk's logits and cached rows bit-equal.
- Allocator stress: random lengths, admission/rejection, truncation, refcount and free/live
  invariants, no double allocation.
- Scheduler determinism and starvation check; memory accounting.
- Kernel-level: `k_attn_paged_b` vs `k_attn_paged_d` (two tokens, different split counts, written
  rows) in `hip/gemmtest/pagedtest.hip`; `k_mv_b`/`k_moe_*_b` are covered end to end by
  `tests/paged_core/streams_snap_batch.rs` (every logit of every layer's consumers).
- Existing gates and paged bit-exact tests stay green.

## Phases

1. **3a** -- merged. Per-sequence state, B=1, no behavior change: `PagedKv.seqs`,
  `SeqSlot.n_pos/cs`, seq-indexed `prepare*`, `Engine::load_with_opts(streams)`,
  `cs_off(seq,slot)`, `Session::with_stream`. No new kernels. Existing bit-exact tests and the
  B=1 byte accounting are unchanged; `tests/paged_core/streams_snap_batch.rs` runs two streams on one engine.
  The activation arena and the logits buffer are still shared, so without 3b a caller serializes
  one stream's prefill or decode step at a time.
2. **3a'** -- merged. Dropped the dense SWA prefill ring; the SWA table covers the window plus the
  chunk and prefill runs page-direct with the existing paged attention kernel. Prefill bit-exact at
  1K/4K/8K, chunks 256/1024; decode bit-exact; no dense ring is allocated.
3. **3b** -- merged. B<=4 independent sequences: batched decode twins, per-seq prefill
   (sequential), the per-stream metadata in the dispatch argument blocks (streams are at different
   positions and step parities). Bit-exact per token against single-stream steps;
   `tests/paged_core/streams_snap_batch.rs` runs four streams and compares every logit of every step. Aggregate
   throughput comes from the shared weight reads and the expert union, not from B x.
4. **3c** -- scheduler/admission, packed prefill, GPU sampling. Acceptance: mixed prefill/decode
  test, packed prefill bit-exact, deterministic scheduler, memory invariants.
5. **3d** -- shared-prefix pages/COW, warm cache; then SCR/swarms.

## Blockers / risks

- ~~`BatchEngine` hgemm assert and Metal memory model~~ resolved: the paged path is `BatchDec` /
  `PagedBatchEngine`.
- Per-sequence CS plumbing touches every conv kernel; a missed `cs_off` corrupts another stream.
- Two page-table mechanisms (single-stream device `k_pt_set` vs batch host metadata) must not
  overlap; assert in-flight depth.
- Using int8 prefill consumers for batched decode breaks bit equality; use decode twins.
- Memory at B>=3: fp16 allows B=4 at ~4K only without the ring; 4x8K pages need `--kv8` (now built
  and quality-gated). Admission must reject, not evict.
- Dev paths still gated in paged mode: `prune`/`qcap` (also fp16-attention-only), `--kv-disk` with more
  than one stream, `Session::resume`, persona, tier. `--loop-cd`, `kv_dump`,
  `kv_screen` and snapshot/restore work on pages and read kv8 records (`--loop-cd` also works with both disk tiers).
- Hidden single-token assumptions: `sel_log` stride, arena row offsets, single logits buffer.
  Build the batch layer on `BArena`/`mix_t`, which already handle `t` tokens.
- SWA page-direct prefill is the one unproven assumption; verify with
  `tests/paged_core/prefill_bitexact.rs` before depending on it.

## Sources

Internal: [paged.rs](../src/paged.rs), [engine.rs](../src/engine/mod.rs), [session.rs](../src/session.rs),
[hip.rs](../src/hip.rs), [hip_paged.hip](../src/hip_paged.hip),
[hip_attn.hip](../src/hip_attn.hip), [hip_dec.hip](../src/hip_dec.hip),
[hip_gemm.hip](../src/hip_gemm.hip), [engine/batch.rs](../src/engine/batch.rs),
[shared_kv.rs](../src/shared_kv.rs), [kivi.rs](../src/kivi.rs), [serve/cache.rs](../src/serve/cache.rs),
[paged-kv.md](paged-kv.md), [parallelism.md](parallelism.md),
`ref/routes/{a,b,c}.txt`, `tests/paged_core/bitexact.rs`, `tests/paged_core/prefill_bitexact.rs`,
[hip/gemmtest/pagedtest.hip](../hip/gemmtest/pagedtest.hip).

External: PagedAttention/vLLM <https://arxiv.org/abs/2309.06180>; Orca (continuous batching)
<https://www.usenix.org/conference/osdi22/presentation/yu>; Sarathi-Serve (chunked prefill)
<https://arxiv.org/abs/2403.02310>; DistServe (prefill/decode interference)
<https://arxiv.org/abs/2401.09670>; DeepSeekMoE (expert union)
<https://arxiv.org/abs/2412.19437>; SCR <https://arxiv.org/abs/2609.37725>; SwarmEvolve
<https://arxiv.org/abs/2611.08483>.
