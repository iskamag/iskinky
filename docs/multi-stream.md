# Multi-stream serving -- Phase 3 design

Status: Phase 3a (per-sequence state) merged; Phase 3a' (drop the dense SWA prefill ring) is next.
Builds on the merged paged-KV foundation (`docs/paged-kv.md`).

## Goal

Serve B independent sequences on one GPU with paged KV, per-sequence conv state and a scheduler.
The single-stream `run`/`bench` paths stay unchanged; a separate `serve-paged`/`batch-paged` path
owns the scheduler.

## What the design found

- Batching pays through **weight sharing**, not linear scaling: the dense weights are read once per
  step and the expert union across sequences is sublinear in B. Measure aggregate throughput; do
  not promise B×.
- fp16 pages allow B=4 at ~4K **only if the dense SWA prefill ring is dropped**. Without the ring,
  the sliding-window prefill can use the paged attention kernel with an extended table (41-65
  entries) and needs no new kernel. That is the highest-leverage single-stream change (3a').
- A batched decode must be built from the **decode** kernels (`k_mv`, `k_moe_gu`, `k_moe_down`),
  not the int8 prefill consumers: the prefill path quantises activations and is not bit-identical
  to decode. Keeping per-token FMA order in batched twins preserves the bit-exact safety net.
- `BatchEngine` cannot be reused on ROCm (asserts `hgemm`, Metal memory model, WMMA kernels). A new
  paged path is required.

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

Batched decode twins (bit-exact per token):
- `k_mv_b` -- body of `k_mv` with a token loop; per-token accumulators; same epilogue and per-seq
  `cs_off`.
- `k_moe_gu_b` / `k_moe_down_b` -- extend the decode expert kernels to consume the routing tile
  list (one expert x <=T assignments; weight rows fetched once), output per assignment; down keeps
  the TOPK-weighted sum + conv epilogue.
- `k_attn_paged_b` -- `k_attn_paged_d` with a batch axis, per-seq pos/CS/table and output offset.
- `k_attn_combine_b`, `k_argmax_b`, `k_sample_topk` -- scalar ports from `batch.metal`; per-stream
  RNG and the same sampler contract.
- `k_embed` and `k_mix_t` already handle multiple tokens; `k_topk_b`/`k_moe_route` are per-token.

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

New `src/serve.rs` (`PagedBatchEngine`): `new`, `admit`, `step`, `run`, `stats`.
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
- Kernel-level: `k_attn_paged_b` vs `k_attn_paged_d`, `k_mv_b` vs `k_mv`, `k_moe_*_b` vs singles,
  packed prefill vs single-stream prefill, sampler vs the current one.
- Existing gates and paged bit-exact tests stay green.

## Phases

1. **3a** -- merged. Per-sequence state, B=1, no behavior change: `PagedKv.seqs`,
  `SeqSlot.n_pos/cs`, seq-indexed `prepare*`, `Engine::load_with_opts(streams)`,
  `cs_off(seq,slot)`, `Session::with_stream`. No new kernels. Existing bit-exact tests and the
  B=1 byte accounting are unchanged; `tests/paged_streams.rs` runs two streams on one engine.
  The activation arena and the logits buffer are still shared: a caller serializes one stream's
  prefill or decode step at a time (3b's batch path is what makes steps concurrent).
2. **3a'** -- drop the dense SWA prefill ring; extend the SWA table and run SWA prefill page-direct
  with the existing paged attention kernel. Acceptance: prefill bit-exact at 1K/4K/8K, chunks
  256/1024; decode bit-exact; pool bytes drop by the ring.
3. **3b** -- B=2/4 independent sequences: batched decode twins, per-seq prefill (sequential),
  metadata buffers. Acceptance: 4x64 greedy bit-exact vs singles; measure scaling.
4. **3c** -- scheduler/admission, packed prefill, GPU sampling. Acceptance: mixed prefill/decode
  test, packed prefill bit-exact, deterministic scheduler, memory invariants.
5. **3d** -- shared-prefix pages/COW, warm cache; then SCR/swarms.

## Blockers / risks

- `BatchEngine` hgemm assert and Metal memory model; write the paged path.
- Per-sequence CS plumbing touches every conv kernel; a missed `cs_off` corrupts another stream.
- Two page-table mechanisms (single-stream device `k_pt_set` vs batch host metadata) must not
  overlap; assert in-flight depth.
- Using int8 prefill consumers for batched decode breaks bit equality; use decode twins.
- Memory at B>=3: fp16 allows B=4 at ~4K only without the ring; 4x8K pages need `--kv8` (now built
  and quality-gated). Admission must reject, not evict.
- Dev paths (`prune`, `qcap`, `kv_dump`, `kv_screen`, snapshot/restore, `--kv-disk`, `--loop-cd`,
  `Session::resume`, persona, tier) stay gated in paged mode.
- Hidden single-token assumptions: `sel_log` stride, arena row offsets, single logits buffer.
  Build the batch layer on `BArena`/`mix_t`, which already handle `t` tokens.
- SWA page-direct prefill is the one unproven assumption; verify with
  `tests/paged_prefill_bitexact.rs` before depending on it.

## Sources

Internal: [paged.rs](../src/paged.rs), [engine.rs](../src/engine.rs), [session.rs](../src/session.rs),
[hip.rs](../src/hip.rs), [hip_paged.hip](../src/hip_paged.hip),
[hip_attn.hip](../src/hip_attn.hip), [hip_dec.hip](../src/hip_dec.hip),
[hip_gemm.hip](../src/hip_gemm.hip), [batch.rs](../src/batch.rs),
[batch.metal](../src/batch.metal), [kv_share.rs](../src/kv_share.rs),
[kv256k.rs](../src/kv256k.rs), [paged-kv.md](paged-kv.md), [parallelism.md](parallelism.md),
`ref/routes/{a,b,c}.txt`, `tests/paged_bitexact.rs`, `tests/paged_prefill_bitexact.rs`,
[hip/gemmtest/pagedtest.hip](../hip/gemmtest/pagedtest.hip).

External: PagedAttention/vLLM <https://arxiv.org/abs/2309.06180>; Orca (continuous batching)
<https://www.usenix.org/conference/osdi22/presentation/yu>; Sarathi-Serve (chunked prefill)
<https://arxiv.org/abs/2403.02310>; DistServe (prefill/decode interference)
<https://arxiv.org/abs/2401.09670>; DeepSeekMoE (expert union)
<https://arxiv.org/abs/2412.19437>; SCR <https://arxiv.org/abs/2609.37725>; SwarmEvolve
<https://arxiv.org/abs/2611.08483>.
