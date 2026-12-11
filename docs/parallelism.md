# Parallelism, shared KV, and caching plan

Status: Multi-stream serving (`src/serve/`, `ChunkCache`), NoPE SCR (`src/scr.rs`), and persistent
on-disk KV caching with bounded SWA replay (`src/kvcache_disk.rs`) are merged on top of
[paged-kv.md](paged-kv.md); shared-KV agent swarms (SwarmEvolve) remain planned.

Two targets share the same primitives:

1. **Multi-stream serving**: independent sequences on one model/GPU.
2. **Shared-KV agent swarms** (SwarmEvolve): parallel latent agents whose K/V caches are combined
   and attended over.

SCR (suffix reuse after edits) and on-disk session caching are the same page-table machinery with
different policies.

## Per-sequence state

| state | size / shape | share / merge |
|---|---|---|
| K/V pages | 48 slots; 40 SWA (window 1024) + 8 full; 32-token pages | share by page id; concatenate by page-table order |
| conv seam | `NCH` channels x 3 taps x 48 slots = 3.66 MiB | splice only the tail; or replay 3 tokens |
| page-table metadata | full `u32[ceil(ctx/32)]`, SWA `u32[33]`, position/ring | per sequence; logical positions only |
| loop controllers | token-local, no cross-token state | nothing to pass |
| sampler/RNG | small | per sequence |

NoPE is what makes sharing cheap: K/V rows carry no position, so a raw page copy is
position-correct; relative bias and tau are recomputed at attention time from logical positions.
A full-attention page can therefore be reused at any logical position and in any order, and one
table can be assembled from pages of different sources: only the 40 SWA slots (the window) and the
3-tap conv seam depend on order. Prefix sharing never needs a common prefix in the full slots, and
SCR only has to relocate the SWA window and repair the seam. Assert `rope.dimension_count == 0`
before enabling sharing.

## Multi-stream serving

Design: [multi-stream.md](multi-stream.md).

- Per-sequence `SeqSlot` with its own page table, conv seam and position; one global page pool.
- Scheduler: admission, chunked prefill, decode round-robin, eviction at page granularity. Start
  FCFS; preemption is expensive because full-slot pages cannot be reconstructed from a bounded
  window.
- Attention: paged decode for B sequences; paged prefill for chunks. Do not port the Metal WMMA
  `_sg`/`_h` kernels; use the int8/FMA consumers.
- Sampler: per-sequence logits; batch argmax/top-k later.
- Memory: with a 512 MiB reserve, 16K fp16 single-stream fits; several short sequences fit at 1-4K;
  32K single-stream and 4x8K paged need kv8 or KIVI72/64. Full-slot pages
  dominate long contexts.

Sources: page pool/page tables and continuous batching in [paged.rs](../src/paged.rs) and
[engine/batch.rs](../src/engine/batch.rs); paged attention/state kernels in
[hip_paged.hip](../src/hip_paged.hip); two-steps-in-flight pipeline in [session.rs](../src/session.rs).

The upstream `BatchEngine` is not used: ROCm runs its own paged batch path (`BatchDec` /
`PagedBatchEngine`) in [engine/batch.rs](../src/engine/batch.rs) and
[serve/scheduler.rs](../src/serve/scheduler.rs).

## Shared-KV agent swarms

SwarmEvolve (arXiv:2611.08483) requires:

- many parallel sequences per batch, each appending one latent position per reasoning step;
- no text decode: map the last hidden state back to an input embedding with a precomputed `W_a`;
- KV-cache passing/combination: the summarizer attends over a per-layer concatenation of problem,
  kept-agent, parent-program and instruction K/V;
- novelty filtering over hidden states (mean over steps, center/normalize, farthest-point in
  cosine distance);
- a summarizer agent that decodes text while attending to the combined cache.

The method needs plain softmax attention; our model qualifies (no GDN/recurrent state). Only K/V is
large and shareable; the conv seam is a tail splice or a 3-token replay; controllers are
token-local.

MVP:

1. latent embedding injection + hidden-state export + `W_a` for a single agent;
2. fixed-B lockstep agents on paged KV, sharing problem/parent pages;
3. GPU mean-hidden accumulation + CPU novelty filter;
4. summarizer via copied prefix pages + conv-state splice (reuse `PrefixCache` shape first; later
   zero-copy master/diff sharing from `kv_share.rs`);
5. only then segmented attention over arbitrary agent cache sets.

Sources: shared contexts and mounts in [shared_kv.rs](../src/shared_kv.rs) and
[kv_native.rs](../src/kv_native.rs); quantized/sparse pages in [kivi.rs](../src/kivi.rs) and
[sparse.rs](../src/sparse.rs); current step/sampler in [engine.rs](../src/engine/mod.rs) and
[session.rs](../src/session.rs). (`KvCollector`, `MasterBlockStore`, `kv_share.rs`, `kv256k.rs`
are upstream names, not in this tree.)

Memory: a full 16K fp16 sequence is ~677 MiB of K/V; a swarm agent's unique K/V is only tens of
tokens, so tens of agents fit. Compression and/or host KV are needed for larger swarms.

## SCR (suffix cache reuse)

SCR (Context Language Models, arXiv:2609.37725, §4.3/Appendix B) keeps the suffix that survives a
context edit and prefills only the inserted/replaced span.

Because the 8 full-attention slots' pages are position-free, SCR's work there is a page-table edit:
the suffix's full-slot pages can be kept in place or mapped to any new logical position, in any
order, and a "prefix" does not have to be a prefix. Only the 40 SWA slots' window and the conv
seam are order-sensitive.

- NoPE removes the paper's key re-rotation step; relocation is a page-table update.
- Same-length replacement needs no relocation: keep the pages, recompute the replaced span, keep
  the suffix.
- Length-changing edits: remap suffix pages to new logical positions; relative bias/tau follow the
  new positions automatically. The full-slot pages need no copy; only the SWA window is rebuilt.
- Bound the number of relocated spans (start K=6), as in the paper.
- Conv seam: restore the per-page seam; a repair window W=3 makes the conv exact. W=16/32/64 is a
  quality heuristic for attention drift after a different prefix, gated by KLD/argmax.
- Prefix sharing is bit-exact in the full slots for any shared page set; the SWA slots are exact
  only for a common token window. Suffix reuse after a different prefix is approximate in the SWA
  slots, gated by KLD/argmax.

Sources: paged KV (plan 2); conv kernels `k_kvprep_b`/`k_state_upd` in
[kernels.hip](../src/kernels.hip); CS snapshot in [hip_dec.hip](../src/hip_dec.hip); page
tables/prefetch in [paged.rs](../src/paged.rs) and [kivi.rs](../src/kivi.rs).

## Bounded replay and on-disk cache

- **Exact paste (preferred)**: NoPE lets a page be stored/restored byte-for-byte. Store the 8 full
  slots (compressed), the 1024-token SWA ring, the conv seam and live residuals; restore by page
  table + seam restore. No replay.
- **Bounded replay** is for the conv seam and SCR repair, not for K/V: the 8 full-attention slots
  are dense over the whole context and cannot be reconstructed from a window; the 40 SWA slots only
  need the last 1024 rows.
- On-disk MVP: 32-token page records, LRU, `O_DIRECT` + `posix_fadvise`. Copy kv8/KIVI records raw;
  never re-quantize on copy.
- Related work: SuffixReplay <https://arxiv.org/abs/2609.33477>, AnchorKV
  <https://arxiv.org/abs/2611.00117>, RISK-KV <https://arxiv.org/abs/2610.29544>.

## Phases

1. Paged KV foundation (single-stream decode, then prefill) -- [paged-kv.md](paged-kv.md).
2. Multi-stream B=4 with independent sequences; per-sequence CS and sampler.
3. Prefix sharing (same prefix) and a paged scheduler.
4. Shared-KV swarm MVP (8-16 agents; latent path; novelty filter; summarizer).
5. SCR same-length reuse, then page-table relocation + W=3 repair.
6. On-disk exact paste, then optional bounded replay/compaction.
7. Compression as a KLD-gated step: `--kv8` and `--kivi72` (CLI default) / `--kivi64` are implemented.

## Blockers / gotchas

- `--kv8` is opt-in and lossy: build.rs compiles the `-DKV8` kernel `.so` next to the fp16 one and the
  engine loads it only when the flag is set. Both disk tiers and the K/V dev tools carry kv8 records as
  whole rows (`src/kvrec.rs`); `qcap`/`prune` still need the fp16 attention path (`hatt`).
- `BatchEngine` cannot be reused on ROCm (`hgemm` assert, wrong memory limit).
- Phase 1/2 double allocation during ingest; cap early context until paged prefill removes it.
- `prune`/`qcap` assume dense rings and the fp16 attention path; `kv_dump`, `kv_screen` and
  snapshot/restore cover dense and paged, fp16 and kv8. `--loop-cd` works with both disk tiers.
- Full-slot K/V cannot be replayed from a bounded window; store or compress it.
- kv8 scales live inside the row; all page copies must be raw.
