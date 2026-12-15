# Speculative decoding plan

Status: phase 1 (`inkling specprobe`), phase 2 (lossless prompt/n-gram lookup `--spec-lookup` + DualSAM), phase 3
(shared-prefix loop-skipping self-speculation `--spec-loop` `L2t`/`L02`/`L0` + native GPU DSpark block-8 drafter
`--dspark`), phase 4 (lossless deterministic rejection sampling), phase 5 (paged verification + exact 48-slot CS
rollback via `k_spec_cs_restore` with deferred SWA page retirement), and multi-stream `PagedBatchEngine` integration
across both narrow (`B=1..=4`, `SPEC_MAX_VERIFY=8` on exact `BatchDec` GEMV with Zero-Shadow Dual-Row Loop-CD Tail)
and wide (`B=5..=64`, `SPEC_MAX_VERIFY_WIDE=160` on unified tiled-GEMM `BArena` with `k_verify_hist_save_slab`,
dynamic `hist_stride`, `cd_batched`, `wide_logits_view`, tiled `k_gemm_qx` DSpark projections, batched 16-stream
`k_dspark_markov_logits_b`, and Host-RAM DSpark Layer-1 Full KV under `--kv-host`) merged.

## Constraints

- The IQ4_XS GGUF has **no MTP/nextn/draft tensors**; trained Medusa/EAGLE heads are not available.
- A second draft model does not fit: 14.04 GiB of weights already fill the card.
- The model is pure attention, 48 layer executions: 0-5 once, 6-17 three times, 18-23 once.
- Target exactness: greedy must match the full model token-for-token; sampling uses standard
  rejection sampling.

## Why loop-based self-speculation

The three loop passes are sequential and each pass refines the same block from a different hidden
state. `--loop-cd` already demonstrates that earlier-pass logits are informative enough to contrast.
LoopSpec/LoopSkim/PackLoop show the pattern: draft at a shallower depth, verify at full depth,
training-free.

The cap is model-specific: layer 17 pass 2 has experts that never appear in passes 0/1, and its
routing is nearly uncorrelated with pass 0 (see `docs/research.md`). Layers 16/17 are immediately
before the tail, so early-pass drafts can look good on prose while missing tokens whose answer
depends on the last-pass routing. Measure acceptance by domain before promising a speedup.

## Proposed design

Two proposers, one verifier:

1. **Prompt/ngram lookup** (zero model cost): propose D tokens when a context match exists. Best on
   code and repeated agent boilerplate.
2. **Early-pass loop draft**: run layers 0-5, one pass of 6-17, then the tail and `lm_head` to get
   a draft distribution. Start from pass 1 if pass 0 acceptance disappoints; pass 1 is one
   refinement closer but pays a more faithful tail.
3. **Verify** D+1 positions with the full 3-pass prefill path. Greedy: accept the longest prefix
   where the target argmax matches, emit the target argmax, stop. Sampling: rejection sampling
   with the draft/target distributions.

Measure the verify cost first with `inkling vcost` (it times `encode_prefill` for T=1..16 against a
decode step). Then extend `inkling routes` to record early-pass vs final argmax agreement.

## Draft choice and cost

- Pass 0 is cheapest but furthest; pass 1 is closer; pass 2 is the target.
- `lm_head` is a large matrix; every extra draft head pass costs real time. The proposer must save
  more decode time than it adds in draft + verify.
- Prompt lookup costs ~0 and is always worth trying first.
- Do not promise a multiplier before measuring acceptance; the measured int8 path is
  launch/latency-bound, so verification batching is the main lever.

## Exact rollback

A speculative write advances state for rejected positions. Before verification, snapshot:

1. **Conv state for all 48 slots**: `N_SLOT * NCH * 3` floats = 3.66 MiB. The existing `cs_bak`
   covers only the six tail slots; generalize it to a contiguous 48-slot range.
2. **SWA rows that the speculative writes evict**: the ring is `pos % 1024`, so D speculative rows
   evict the oldest D rows; save them or write drafts to scratch KV and commit on accept.
3. **Full-slot KV**: append-only, so truncation is a cursor move.
4. **KV guard/history** (`KGUARD`), consistent with `k_kvcopy`.
5. **Page tables** when paged KV lands: do not upload a table an in-flight kernel can read; use the
   double-buffered PT and allocate one step ahead.
6. **Session pipeline**: the two-steps-in-flight decode loop must be suspended/re-synchronized
   around a verify block.

Positions need no re-rotation (NoPE); accepted tokens keep the verified positions, and tau is
recomputed normally.

## Phases

1. **Measurement (no model changes)**: `vcost` at T=1..16; extend route dumps to record pass-0 and
   pass-1 argmax; measure agreement/acceptance on code vs prose. Decide D and pass.
2. **Greedy exact lookup proposer**: prompt/ngram lookup + full verify; generalize the CS snapshot;
   rollback SWA rows; gates, `inkling check`, and the loop-CD self-checks must stay exact.
3. **Loop draft**: one-pass or pass-1 draft; measure acceptance and net speed.
4. **Sampling**: rejection sampling with fixed draws; verify lossless vs the base sampler.
5. **Paged verify**: use the paged KV/batch path once available; one paged page-table snapshot
   covers the verify block.

## Tests / acceptance

- Greedy verify on the IQ4 gate: same tokens as the non-speculative build.
- `inkling check` over 48 positions, logit hashes identical at acceptance; rejected drafts leave no
  trace.
- `--loop-cd 1e-30` and `--loop-cd 1 --loop-cd-pass 2` remain byte-exact with speculation enabled
  (they exercise the same snapshot/restore machinery).
- `hip/gemmtest`: snapshot/restore round trip for all 48 slots, SWA eviction restore.
- Interleaved A/B for speed; report acceptance by domain.

## Sources

- Engine loop order and snapshots: [engine.rs](../src/engine/mod.rs) (`N_PASS`, `LOOP_START`,
  `LOOP_END`, `slot_of`, `encode_step`, `encode_prefill`, `--loop-cd`).
- Decode Soft-APC loop-CD and CS copy: [hip_dec.hip](../src/hip_dec.hip) (`k_mv_vhead_b`, `k_loopcd_cs`).
- Session pipeline: [session.rs](../src/session.rs).
- Harnesses: `inkling vcost`, `inkling routes`, `inkling check`, `inkling kld` in
  [main.rs](../src/main.rs).
- Loop-CD traps: [loop-cd.md](loop-cd.md).
- Papers: LoopSpec <https://arxiv.org/abs/2609.17184>, LoopSkim
  <https://arxiv.org/abs/2611.19896>, PackLoop <https://arxiv.org/abs/2611.30205>; prompt lookup
  <https://arxiv.org/abs/2304.04487>, REST <https://arxiv.org/abs/2311.08252>; LoopCD
  <https://arxiv.org/abs/2609.24196>.
