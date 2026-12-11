# Roadmap and plans

Living index. Performance numbers live in commit messages, not here. Each plan has a design doc
with the concrete code paths; this file is the dependency/status map.

| # | plan | status | depends on | doc |
|---:|---|---|---|---|
| 1 | fp16 router/controller PB + `wo`/geometry | merged (neutral) | - | `ROCM.md` |
| 2 | paged KV foundation | phase 0+1+2+3a+3a'+3b merged (opt-in) | - | [paged-kv.md](paged-kv.md) |
| 3 | multi-stream serving | phase 3a–3d + `MAX_BATCH=64` unified tiled-GEMM gigadecode + Sarathi mixed prefill/decode (`step_unified`) + async SDMA outer-layer `WeightStream` + `.ikv` v2 trailing SWA+CS seam + `--prefill-fast`/`--swa-replay` + OpenAI agent/tool-calling SSE + `/v1/tokenize`/`/v1/detokenize` + packed `--kivi72`/`--kivi64` + auto `--spec-lookup` merged (`src/serve/`, `src/wstream.rs`, `src/ikv.rs`, `src/hip_serve.hip`, `ChunkCache`) | 2 | [multi-stream.md](multi-stream.md) |
| 4 | shared-KV agent swarms | merged (token-space KV-native: `POST /v1/kv/{publish,serve,forget}`, arbitrary-offset NoPE `Step::Map` elite KV crossover, `publish_output`, `/context/release`, `tools/swarmevolve_bench.py`) | 2, 3 | [shared-kv.md](shared-kv.md), [parallelism.md](parallelism.md) |
| 5 | SCR + bounded replay + on-disk cache | merged (`src/scr.rs`, `src/kvcache_disk.rs`, `O_DIRECT`/`fadvise`, SWA bounded replay) | 2 | [parallelism.md](parallelism.md) |
| 6 | loop-based speculative decoding + prompt lookup + DSpark | phase 1–2+4+5 + `T=1..=8` Dual-Row Loop-CD Tail (`verify_splits=16`) + wide multi-stream DualSAM/DSpark (`SPEC_MAX_VERIFY_WIDE=160`, `k_verify_hist_save_slab`, `k_dspark_markov_logits_b`, Host-RAM DSpark Layer-1 Full KV) merged (`src/specdec.rs`, `src/dspark.rs`, `src/hip_spec.hip`, `src/hip_dspark.hip`, `--spec-lookup`, `--dspark`, `specprobe`) | 2 (verify path) | [specdec.md](specdec.md) |
| 7 | KIVI64/72 (CLI default `--kivi72`) + paged sparse (Platonic E8 + Modular GPU `e-means` `ProtoMem`, `--kv-host` hot-cache & disk-tier aware) | in progress (`src/kivi.rs`, `src/sparse.rs`, `src/proto_mem.rs`, `src/hip_kivi.hip`, `src/hip_e8.hip`, `--kivi64`, `--kivi72`, `--kv-host`, `--sparse-topk`) | 2, 5 | [sparse-attention.md](sparse-attention.md), [sublinear-memory.md](sublinear-memory.md), [research.md](research.md) |
| 8 | CPU↔GPU decode offload & scheduling | merged (`src/cpu_decode.rs`, `src/cpu_moe.rs`, zero-copy mmap, batched expert-grouped `HostMoeWorker`, `--cpu-offload` demote/promote) | 2, 3 | [research.md](research.md) |
| 9 | loop-core/pass-exclusive offload tiering & async SDMA weight streaming | merged (`src/tier.rs` loop-core pinning `6..18` + stem-first spaced `OUTER_SPILL_ORDER`, `src/wstream.rs` async SDMA `w_stream` staging ring) | - | [research.md](research.md) |
| 10 | Betelgeuse-style routing oracle | optional | host tier / larger model | [research.md](research.md) |

## 1. fp16 router/controller + geometry

Goal: store the engine-created bf16 router/controller matrices as fp16 and use an fp16 dot where it
is a real win; clean up the remaining `wo`/small-GEMM shapes.

- First milestone: fp16 PB path bit-gated by KLD + IQ4 gates; decode not worse than the current
  default.
- Sources: `Pb::bf16` and the router/controller load sites in
  [engine.rs](../src/engine/mod.rs); `dot_bf16_w` in [hip_dec.hip](../src/hip_dec.hip); prefill
  `deq16` type 30 in [kernels.hip](../src/kernels.hip); `wo` in `k_mv`.
- Notes: 0.33% of values are fp16 subnormals; gate with KLD, do not silently flush. `wo` is the
  remaining decode outlier; split-K over a pre-quantised activation is the untried path.

## 2. Paged KV foundation (phase 0+1+2+3a merged, opt-in)

Goal: replace the dense position rings with a page table + refcounted 32-token pages, without
changing single-stream output.

- First PR: opt-in `INK_PAGED_KV=1`, single-stream paged decode, bit-identical. Phase 2 adds paged
  prefill (full-attention slots page-direct; the sliding window keeps its ring + scratch path and
  commits the final window to pages), so no ingest and no dense full-attention ring remain.
- Sources: dense KV in [engine.rs](../src/engine/mod.rs); paged pool/page tables/paged attention in
  [paged.rs](../src/paged.rs) and [hip_paged.hip](../src/hip_paged.hip); shared contexts in
  [shared_kv.rs](../src/shared_kv.rs); quantized pages in [kivi.rs](../src/kivi.rs); decode attention
  in [hip_attn.hip](../src/hip_attn.hip); KV prep/state in [kernels.hip](../src/kernels.hip).
  (Upstream Metal reference: `batch.rs`, `batch.metal`, `kv_share.rs`, `kv256k.rs`.)
- Design and acceptance: [paged-kv.md](paged-kv.md).

## 3. Multi-stream serving

Goal: several independent sequences on one model/GPU with paged KV, per-sequence conv state and a
scheduler.

- First milestone (3b, merged): B=4 independent sequences with batched decode (one dispatch per
  kernel over the streams), per-stream page tables/CS, no shared prefix yet.
- Sources: page pool/page tables and continuous batching in [paged.rs](../src/paged.rs) and
  [engine/batch.rs](../src/engine/batch.rs); batched decode in [hip_dec.hip](../src/hip_dec.hip)
  (`k_mv_b`, `k_moe_gu_b`, `k_moe_down_b`); scheduler in
  [serve/scheduler.rs](../src/serve/scheduler.rs); two-steps-in-flight pipeline in
  [session.rs](../src/session.rs); per-sequence CS in [engine.rs](../src/engine/mod.rs).
- The upstream `BatchEngine` is not ported (it assumes Metal matrix units); the WMMA `_sg`/`_h`
  kernels stay out.
- Design: [multi-stream.md](multi-stream.md). Background: [parallelism.md](parallelism.md).

## 4. Shared-KV agent swarms (SwarmEvolve)

Goal: many latent agents per batch, sharing/merging K/V caches, novelty filtering over hidden
states, summarizer attending over the concatenation.

- First milestone: 8-16 agents, one swarm, latent embedding injection + hidden export + `W_a`,
  fixed-B lockstep, novelty filter, summarizer via copied prefix pages.
- Sources: shared contexts and mounts in [shared_kv.rs](../src/shared_kv.rs), [kv_native.rs](../src/kv_native.rs);
  prefix/page cache in [serve/cache.rs](../src/serve/cache.rs); sampler/step API in
  [session.rs](../src/session.rs) and [engine.rs](../src/engine/mod.rs).
- Paper: SwarmEvolve, <https://arxiv.org/abs/2611.08483>. Pure K/V attention is the applicability
  condition (no GDN/recurrent state). Details: [parallelism.md](parallelism.md).

## 5. SCR + bounded replay + on-disk cache

Goal: reuse a surviving suffix after a context edit (SCR), persist/restore sessions without
re-prefill, and replay only the bounded conv seam.

- First milestone: same-length suffix reuse (no relocation) + CS seam restore; then page-table
  relocation; then disk exact paste. (The streaming half is the paged disk tier in
  [paged-kv.md](paged-kv.md): full-attention pages spill to a file and stream back per step, bit-exactly.)
- Status: the paged disk tier is merged behind `--kv-disk`; persisting a session across processes (the
  file is a temporary today) is the remaining piece.
- Sources: paged KV (plan 2); `k_state_upd`/`k_kvprep_b` in [kernels.hip](../src/kernels.hip) for
  the 3-tap conv; `k_loopcd_cs` in [hip_dec.hip](../src/hip_dec.hip) for CS snapshot; disk tier in
  [engine.rs](../src/engine/mod.rs).
- Paper: SCR = Suffix Cache Reuse, Context Language Models, <https://arxiv.org/abs/2609.37725>.
  Bounded replay: SuffixReplay <https://arxiv.org/abs/2609.33477>, AnchorKV
  <https://arxiv.org/abs/2611.00117>, RISK-KV <https://arxiv.org/abs/2610.29544>.
- Details: [parallelism.md](parallelism.md).

## 6. Loop-based speculative decoding

Goal: draft from early loop passes (or a prompt/ngram lookup), verify with the full 3-pass model,
rollback exactly on rejection.

- First milestone: measure verify cost (`inkling vcost`) and early-pass/final argmax agreement;
  then greedy exact verify for D=4-8; sampling after.
- Sources: loop order and snapshots in [engine.rs](../src/engine/mod.rs); `--loop-cd`/`cs_bak` in
  [engine.rs](../src/engine/mod.rs) and [hip_dec.hip](../src/hip_dec.hip); gates in
  [iq4test.hip](../hip/gemmtest/iq4test.hip).
- Papers: LoopSpec <https://arxiv.org/abs/2609.17184>, LoopSkim
  <https://arxiv.org/abs/2611.19896>, PackLoop <https://arxiv.org/abs/2611.30205>; prompt lookup
  <https://arxiv.org/abs/2304.04487>, REST <https://arxiv.org/abs/2311.08252>.
- Details: [specdec.md](specdec.md).

## 9. Loop-core/pass-exclusive offload tiering

Goal: for a tiered/larger model, pin the three-times-read loop layers first and the pass-2-exclusive
expert union, instead of layer-order tiering.

- Status: merged (`src/tier.rs` prioritizes 3x loop-core layers `6..18` ahead of 1x stem/tail); no
  effect on the fully resident IQ4_XS.
- Sources: [tier.rs](../src/tier.rs), [cpu_moe.rs](../src/cpu_moe.rs), [cpu_decode.rs](../src/cpu_decode.rs), [wstream.rs](../src/wstream.rs);
  route analysis in [research.md](research.md); dumps in `ref/routes/`.
- Do not build a pass-aware predictor: pass-2 routing is nearly uncorrelated with pass 0/1 and has
  poor temporal locality.

## 10. Routing oracle (optional)

Goal: prefetch nonresident outer-layer experts for a model that does not fit (Q4_K_M, larger
checkpoints, or a small VRAM budget).

- First milestone: only after a real host tier exists; predictor on the host, prefetch on a
  separate stream, no routing/logit changes.
- Sources: Betelgeuse `docs/oracle.md`, `tools/inkling2/ink2_oracle.*`,
  <https://github.com/Betelgeuse-AI/Betelgeuse>.
- Not useful for the fully resident IQ4_XS target; the loop-core experts are never predicted.

## Source map

Local:

- [engine.rs](../src/engine/mod.rs) -- engine, layers, KV layout, token steps, prefill, sessions,
  route dumps.
- [session.rs](../src/session.rs) -- generate loop and two-steps-in-flight pipeline.
- [hip_dec.hip](../src/hip_dec.hip) -- decode dots, `k_mv`, `k_moe_gu`, `k_moe_down`, loop-CD.
- [hip_gemm.hip](../src/hip_gemm.hip) -- hand-written prefill GEMMs.
- [hip_attn.hip](../src/hip_attn.hip) -- `k_attn_b`/`k_attn_d`.
- [hip_paged.hip](../src/hip_paged.hip), [paged.rs](../src/paged.rs) -- paged KV pool/tables and paged attention.
- [serve.rs](../src/serve/), [hip_serve.hip](../src/hip_serve.hip) -- multi-stream scheduler, `ChunkCache`, packed prefill, GPU sampling, OpenAI agent/tool-calling HTTP/SSE server.
- [kivi.rs](../src/kivi.rs), [sparse.rs](../src/sparse.rs), [proto_mem.rs](../src/proto_mem.rs), [hip_kivi.hip](../src/hip_kivi.hip), [hip_e8.hip](../src/hip_e8.hip) -- LS-KIVI-72 / PF-KIVI-64 paged KV, Platonic E8 + Modular GPU `e-means` `ProtoMem` paged sparse attention, portable `.ipm` cartridges, and disk cold-page skipping.
- [specdec.rs](../src/specdec.rs), [hip_spec.hip](../src/hip_spec.hip) -- lossless `--spec-lookup` speculative verify and 48-slot CS rollback.
- [scr.rs](../src/scr.rs), [kvcache_disk.rs](../src/kvcache_disk.rs) -- NoPE suffix reuse and persistent on-disk KV cache with bounded SWA replay.
- [hip_iq4.hip](../src/hip_iq4.hip) -- IQ4 codebook.
- [paged.rs](../src/paged.rs), [engine/batch.rs](../src/engine/batch.rs), [hip_paged.hip](../src/hip_paged.hip),
  [hip_serve.hip](../src/hip_serve.hip) -- paged KV/batch and serving. (Upstream `batch.rs`/`batch.metal`
  are the Metal reference and are not in this tree.)
- [shared_kv.rs](../src/shared_kv.rs), [kivi.rs](../src/kivi.rs) -- shared contexts and quantized pages.
  (Upstream `kv_share.rs`/`kv256k.rs`.)
- [tier.rs](../src/tier.rs), [wstream.rs](../src/wstream.rs), [cpu_moe.rs](../src/cpu_moe.rs), [cpu_decode.rs](../src/cpu_decode.rs) --
  loop-core weight tiering, async SDMA outer-layer weight streaming (`Gpu::w_stream`), AVX2 IQ4/Q8 CPU MoE (single + batched), standalone zero-copy AVX2 CPU decoder & GPU↔CPU decode offload.
- [tools/inkdev.sh](../tools/inkdev.sh) -- unified container build/gate/test/benchmark helper.
- [tools/swarmevolve_bench.py](../tools/swarmevolve_bench.py) -- end-to-end strictly token-space KV-native SwarmEvolve coding benchmark (`B=32..40`, zero-prefill elite KV crossover via `Step::Map`).
- [iq4test.hip](../hip/gemmtest/iq4test.hip) -- kernel harness.
- [ROCM.md](../ROCM.md) -- port doc and measurement method.
- `ref/routes/{a,b,c}.txt` -- execution-order route dumps; `ref/iq4xs-gate.md` -- port gate.

External:

- Betelgeuse: <https://github.com/Betelgeuse-AI/Betelgeuse>, `docs/oracle.md`,
  `docs/ngram-mod.md`, `docs/mla.md`, `tools/inkling2/`.
- SCR/CLM: <https://arxiv.org/abs/2609.37725>.
- SwarmEvolve: <https://arxiv.org/abs/2611.08483>.
- Loop spec: <https://arxiv.org/abs/2609.17184>, <https://arxiv.org/abs/2611.19896>,
  <https://arxiv.org/abs/2611.30205>.
- Bounded replay: <https://arxiv.org/abs/2609.33477>, <https://arxiv.org/abs/2611.00117>,
  <https://arxiv.org/abs/2610.29544>.
- Prompt lookup/REST: <https://arxiv.org/abs/2304.04487>, <https://arxiv.org/abs/2311.08252>.
- Loop-CD: <https://arxiv.org/abs/2609.24196>.
