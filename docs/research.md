# Research notes -- routing, caches, parallelism, speculation

Living notes for the ROCm port. No benchmark tables: numbers live in commit messages and
`ROCM.md`'s measurement method section. This file records model semantics, external references,
design decisions and traps that do not change with the next kernel.

Implementation plans: [roadmap.md](roadmap.md) (index), [paged-kv.md](paged-kv.md),
[sparse-attention.md](sparse-attention.md), [parallelism.md](parallelism.md), [specdec.md](specdec.md).
Mechanistic interpretability (weight-space levers, champion `.qualia` cartridges, measured
dead ends): [mi-ledger.md](mi-ledger.md) and `tools/mi/README.md`.

## Model facts

- `inkling2_loop`: 24 physical layers, 48 layer applications. Layers 0-5 run once, 6-17 run three
  times (the loop), 18-23 run once.
- One router and one expert set per physical layer. The loop passes recompute routing from a
  different hidden state; there are no per-pass routers or per-pass expert weights
  (`loop.varying = false`).
- Pure softmax attention, `rope.dimension_count = 0` (NoPE). Stored K/V are position-independent;
  the 16-dim relative bias is added at attention time from `d = query_pos - key_pos`.
- Per sequence state: 48 K/V slots (40 sliding-window slots capped at 1024 tokens, 8 full-attention
  slots) plus a 3-row short-conv seam (`NCH` channels). The loop controllers are token-local and
  carry no persistent state.
- **Loop K/V sharing (`INK_LOOP_KV`, docs/loop-kv.md):** per-layer loop K/V sharing across the 12
  loop layers (`L06..L17`) supporting uniform modes (`l02`, `p12`, `l12`, `l01`, `mid`, `last`,
  `first`), named presets (`l02f`: 38 rows, `l02r`: 36 rows, `no_swa`: 29 rows), and explicit
  per-layer specs. K/V probes (`inkling probe`) and 1-load causal sweeps (`inkling loopkv-sweep`)
  show Pass 1 is much closer to Pass 2 across `L06..L15` (`cosK(1,2) = 0.82-0.90`), while `L16..L17`
  is the sharp Pass-2 divergence boundary (matching the pass-2-exclusive experts below). Composes
  with fp16, `--kv8`, `--sparse-topk`, speculative verify, and `--cpu-offload`; only dense
  `--kv-disk` remains refused (use paged `--kv-disk`).
- K/V is 4 KiB per token per slot in fp16, i.e. 192 KiB per token across the 48 slots. The conv
  seam is 3.66 MiB per stream.
- IQ4_XS expert bytes: 4.11 MiB per expert per loop layer (gate+up 2.69 MiB IQ4_XS, down 1.42 MiB
  IQ4_NL). All expert weights are 12.33 GiB of the 13.93 GiB file.

### Route dumps are in execution order

`inkling routes` records the 48 layer executions in the order they run, not the slot ids:

```
groups 0-5    layers 0-5 (once)
groups 6-17   pass 0, layers 6-17
groups 18-29  pass 1, layers 6-17
groups 30-41  pass 2, layers 6-17
groups 42-47  tail layers 18-23
```

The slot id of pass `p > 0` layer `ip` is `N_PHYS + (p-1)*(LOOP_END-LOOP_START) + (ip-LOOP_START)`
(`slot_of`), but the dump groups are execution order. Layer 17 pass 0 is group 17, pass 1 is group
29, pass 2 is group 41. All route analysis must use this mapping.

## Routing findings (`ref/routes/{a,b,c}.txt`)

- Layer 17 pass 0 is nearly stereotyped: experts `124/111/104` are selected on essentially every
  step, followed by `7/43/41`; only 63-72 distinct experts ever appear. A small fixed hot set.
- Layer 17 pass 2 has experts that never appear in passes 0 or 1 (union across the dumps is about
  32 experts, roughly 132-185 MiB; across all 12 loop layers the pass-2-exclusive union is about
  49 experts / 197 MiB).
- Layer 17 pass 2 is almost uncorrelated with pass 0, and step-to-step locality is poor. Pass 1/2
  do not predict each other well at layers 14 and 17.
- Consequences:
  * **No pass-aware predictor before pass 3.** The data does not support it. Do not build one
    without a new measurement.
  * **Loop-core-aware tiering** is real for offloaded/larger models: pin layers 6-17 first because
    they are read three times per token. The fully resident IQ4_XS file gains nothing from this.
  * **Batch unioning** is the honest reuse lever: union experts across sequences and across the
    three passes per layer, then issue one grouped GEMM per expert.
  * **Speculation:** layers 16/17 pass-2 divergence is the acceptance cap for early-pass drafts.

## KV sensitivity atlas (`inkling kv-atlas`)

1-load per-slot decode probes (`--loop-cd 0.35`, `pos > 1024` so all SWA windows are full) map two
axes across all 48 executions alongside `inkling loopkv-sweep`:

- **Monotonic depth gradient (both SWA window length and KV quantization):**
  - *Prelude (`L00-L05`) & early Pass 0 (`L06-L08`)* are the only slots sensitive to either window
    truncation (`1024 -> 128`) or low-bit quantization, because early perturbations cascade across
    40+ downstream MoE routing steps.
  - *Pass 1 (`L06-L16`)* drops ~3x in sensitivity; *Pass 2 SWA (`L06-L16`)* drops ~10x; *Tail SWA
    (`L18-L22`)* drops ~25x (`L19-L22` are nearly invariant at `W = 128` and 3-bit WHT Lloyd-Max).
  - Shrinking all 40 SWA slots 8x (`1024 -> 128`) stays around `KLD ~ 0.027`; a depth-tapered SWA
    window (`Pre+P0` long, `P1` medium, `P2+Tail` `128-256`) saves most SWA VRAM at `< 0.01` KLD.
- **Full-48 WHT-128 Gaussian Lloyd-Max 4-bit KV:**
  - Applying WHT-128 Lloyd-Max 4-bit to *all 48 slots* (including all 40 SWA slots) matches hybrid
    `full-4bit + swa-8bit` in KLD (`~0.014` vs `~0.0125`) with lower worst-token KLD, cutting SWA
    storage nearly in half without losing accuracy. Even 3-bit WHT Lloyd-Max across all 48 slots
    stays at `KLD ~ 0.024`.
- **Opposite K vs V asymmetry on full attention vs SWA -> Polarity-Flipped LS-KIVI-64 (`--kivi64`) & LS-KIVI-72 (`--kivi72`):**
  - *Full attention (8 slots):* **K** is more sensitive than **V** (`k4_v2` stays at `KLD ~ 0.018`,
    while `k2_v4` doubles to `~0.037`), because K dot products govern global retrieval.
  - *SWA (40 slots):* **V** is more sensitive than **K** (`k2_v4` stays at `KLD ~ 0.020`, while
    `k4_v2` doubles to `~0.041`), because the 16-dim fp32 relative bias anchors local attention
    weights while V carries local token semantics.
  - **PF-KIVI-64 (`--kivi64`, `--swa-kivi64`):** exploits this asymmetry with channel-wise per-32-token-page
    FP8 `(z_E3M4, rng_UFP8)` headers + asymmetric 3-bit/4-bit packing (**SWA K3/V4**, **Full K4/V3**),
    landing at an exact **32 KiB/page** (`4096 B` = 64 cache lines/head, **64 B/row avg** — smaller than
    WHT-KV4's `68 B/row`, exact `O_DIRECT` page alignment, zero WHT-128 rotation, zero LUT gathers, zero
    per-token scales, and zero-token-scan Quest min/max summaries directly from K's FP8 header).
  - **LS-KIVI-72 (`--kivi72`, `--swa-kivi72`):** symmetric **K4/V4** (`36 KiB/page`, **72 B/row**,
    72 cache lines/head) using the same page-wise FP8 header and pure-integer decode path for ultra-low
    KLD workloads.
  - Both formats compose with every engine feature (`--loop-cd`, `INK_LOOP_KV`, `--swa-window`,
    `--sparse-topk`, `--kv-disk`, `.inkd` exact/replay disk cache, `.ikv` cartridges, SCR, `--cpu-offload`,
    `--qualia`, `--spec-lookup`, `--spec-loop`, `--dspark`, and `B=1..8` `serve-paged`/`batch-paged`).
- **Pass-1 chord geometry (`L06-L17`):**
  - Under `l02`/`p12` (which keep Pass 0 and Pass 2 K/V), Pass 1 lies on the chord `(1-a)*KV_0 + a*KV_2`
    (`a ~ 0.60-0.65` on `L06-L15`, `~0.50` on `L16`, `a_V ~ 0.35` on `L17`), beating both endpoints
    in offline cosine, though causal decode evaluation rejected chord blending due to norm shrinkage
    and off-manifold key distortion (see `ROCM.md`).
- **Joint Loop-KV x SWA-Atlas x Quantization (`INK_ATLAS_MODE=joint inkling kv-atlas`, `--loop-cd 0.35`,
  64 real decode tokens vs fp16 `per_loop W=1024`):**
  - **Strong sub-additivity:** combining Loop-KV sharing, SWA window truncation (`W >= 128`), and
    WHT quantization yields a median **0.64x** of the additive sum of marginals across 57 measured
    triples (`0.45x-1.20x`).
  - **Uniform SWA-256 / SWA-128 beats multi-tier tapering on the Pareto frontier:**
    - `per_loop | W=1024 | full4+swa3`: `KLD = 0.0142`, worst `0.082` (`61/64`, `33.5 MiB/stream` SWA).
    - `per_loop | W=256 | all48:kv4`: `KLD = 0.0175`, worst `0.330` (`61/64`, `12.0 MiB/stream` SWA) —
      dominates multi-tier SWA tapers (`taper_mild/med/grad`, `0.025-0.031`).
    - `l02f | W=128 | all48:kv4`: `KLD = 0.0252`, worst `0.323` (`62/64`, **`5.0 MiB/stream` SWA**,
      16.5x smaller than `per_loop kv8` with a single uniform SWA pool).
    - `no_swa | W=128 | all48:kv4`: `KLD = 0.0486`, worst `0.383` (`61/64`, **`3.5 MiB/stream` SWA**).
  - **Per-layer loop quantization inside Loop-KV plans:** under `l02f`, `L06(SWA)` (`+0.0167`) is the
    dominant 3-bit bottleneck while `L15`/`L16` are insensitive (`<= +0.0011`); under `no_swa`,
    3-bit quantization on any individual shared loop SWA layer adds near-zero delta (`-0.0043` to
    `+0.0003`, only `L17(FULL)` moves at `+0.0023`).
  - `tools/mi/kv_pareto.py` loads `kv_atlas_joint.json` directly when present and uses the
    calibrated joint table for target-KLD Pareto autoconfiguration.

## External: Betelgeuse

- Repo: <https://github.com/Betelgeuse-AI/Betelgeuse>; oracle docs: `docs/oracle.md`.
- The **oracle** is a learned expert-residency predictor. From early hidden-state taps it predicts
  which *nonresident outer-layer* experts (prelude 0-5, coda 18-23) will be demanded, and prefetches
  their weight bytes from pinned host memory into VRAM pool slots ahead of demand. It does not
  change routing, weights, logits or tokens. The 12 loop layers' experts are permanently resident
  and are never predicted.
- On our fully resident IQ4_XS target there is nothing to prefetch. The idea matters only for a
  tiered/larger model or a much smaller VRAM budget; the optimized predictor uses AVX-VNNI, while
  our Zen 2 host would need the AVX2/scalar path.
- Transferable: exact ngram-style speculative verification, loop-core-protected residency for
  offload, per-expert host/GPU promotion. Not transferable: WMMA attention, CUDA graphs, native
  NVFP4/MXFP8 formats, MLA/CISA.

## Caching: SCR, bounded replay, on-disk state

- **SCR = Suffix Cache Reuse**, from *Context Language Models* (arXiv:2609.37725, §4.3 and
  Appendix B). An edit in the middle of a context breaks prefix reuse; SCR keeps the surviving
  suffix, relocates its cached K/V to the new positions, and prefills only the edited/inserted span.
- NoPE makes the key-rotation step a no-op: stored K/V rows are position-independent, and the
  relative bias is computed from logical positions. Relocation is a page-table operation, not a
  re-rotation pass.
- SCR needs **paged KV**. The current ROCm cache is a dense position ring; relocating a suffix there
  would be a large copy. The upstream Metal `batch.rs` (`PagedKvPool`, `PrefixCache`) and
  `kv_share.rs` (master blocks, zero-RoPE paste) are the reference implementations; the port's paged
  equivalent is `src/paged.rs` + `src/hip_paged.hip`.
- The only non-K/V state that must travel is the 3-row conv seam per slot. A repair window of 3
  tokens makes the conv exact; longer windows (measure 16/32/64) repair attention drift. Bound the
  number of relocated spans as in the paper (start K=6).
- **Bounded replay** is not the right tool for K/V itself: the 8 full-attention slots are dense
  over the whole context and must be stored or compressed; the 40 SWA slots only need the last 1024
  rows. Bounded replay belongs to the conv seam / SCR repair and to page-boundary reconstruction.
  Exact paste (NoPE) is preferred for the on-disk cache.
- On-disk MVP: page size 32 tokens; store full-slot K/V compressed (`kv8`, later WHT-KV4), the SWA
  ring, the conv seam and the live residual vectors; LRU at page granularity. Quality of KV
  compression is a separate, KLD-gated decision.

## Parallelism

Two targets, sharing the paged-KV foundation:

1. **Multi-stream serving**: independent sequences, per-sequence page tables and conv state, a
   scheduler, paged decode/prefill attention. Port the relevant `batch.rs` logic to HIP; do not
   port the WMMA kernels, replace them with the existing int8/FMA consumers.
2. **Shared-KV agent swarms** (SwarmEvolve, arXiv:2611.08483): many latent agents per batch,
   reasoning without text decode, novelty filtering over hidden states, and a summarizer that
   attends over a concatenation of agent K/V. The model qualifies because it has plain K/V
   attention, not GDN/recurrent state.
   - Swarm state: K/V pages are shareable/concatenable by page table; the conv seam is a small tail
     splice (or a 3-token replay); controllers are token-local; positions are logical and NoPE.
   - Memory is the limit. With ~14 GiB of weights and a 512 MiB reserve, full-context sequences are
     few at fp16; a swarm's unique per-agent K/V is small (tens of tokens), so tens of agents fit.
     Compression (kv8/WHT-KV4) and/or host KV are needed for larger swarms.
   - MVP: latent embedding injection + hidden-state export + `W_a`; fixed-B lockstep agents on
     paged KV; GPU mean-hidden accumulation + CPU novelty filter; summarizer via copied prefix
     pages and conv-state splice; only later zero-copy master/diff sharing.

## Speculative decoding & loop depth

- The current IQ4_XS GGUF has **no MTP/nextn/draft tensors** (a conversion omission of this GGUF;
  other Inkling GGUFs/checkpoints include MTP heads, and smarter MTP/self-speculation designs remain
  an open research area).
- **Looping works best in multiples of 3** (3 passes = 1 full cycle; 6 passes = 2 cycles). Running
  fewer passes (1 or 2) is still worth probing empirically for early-pass drafting / early exit, but
  should not be assumed to preserve full-cycle quality on its own.
- Best training-free fit on the current GGUF: **loop-based self-speculation** + **prompt/n-gram
  lookup**. Draft with fewer loop passes or early-pass logits, verify with the full 3-pass model.
  The engine already has `--loop-cd` (now default) and `cs_bak`/`kv_bak` snapshots, so the machinery
  is close.
- Verify with the prefill path in a batch; accept the longest exact prefix for greedy, or use
  rejection sampling. Rollback needs a full 48-slot conv snapshot (3.66 MiB) and the SWA rows the
  speculative writes evict; the existing `cs_bak` only covers the 6 tail slots.
- Layer 17 pass-2 divergence caps acceptance; measure acceptance by domain before promising a
  speedup. `inkling vcost` measures verify cost; extend `inkling routes` to record early-pass vs
  final argmax agreement.
- A prompt/ngram lookup is a zero-cost proposer and can be combined with the loop-pass draft. A
  separate draft model does not fit the VRAM budget.

## Hybrid KV precision (KV4 full + KV8 SWA), paged sparse & CPU/GPU asymmetry

- **Hybrid KV precision:** the 40 SWA slots are bounded at 1024 tokens (33 pages/stream) and carry
  local detail, so they stay 8-bit (`--kv8`), while the 8 full-attention slots grow linearly with
  context and are the right target for **WHT-KV4** (4-bit Walsh-Hadamard + Rademacher orthogonal
  quantisation, reference in the upstream `kv256k.rs` and `batch_opt.metal`; the port's quantized
  pages are `src/kivi.rs`).
- **Paged sparse full-attention + disk tier (`ikv`):** per-page summaries (Quest min/max bounds or
  WHT-2bit sketches) let decode score and select top-k full-attention pages before attending. When
  combined with the paged disk tier (`src/pgdisk.rs`, `src/kvcache_disk.rs`), unselected cold full
  pages never need to be streamed off disk, cutting both disk IO and attention work on long contexts.
- **CPU + GPU prefill/decode asymmetry:** at ~3.4B active MoE parameters, the host CPU is a viable
  decoder alongside the GPU (`src/cpu_moe.rs` already implements CPU expert FFN). Heterogeneous
  scheduling can split compute-heavy GPU prefill / batched decode / speculative verification from
  CPU-side decode or drafting to keep both devices busy.

## Roadmap

1. **Paged KV foundation** (chosen): single-stream paged decode, bit-identical to today, then
   prefill; allocator/page table, conv seams, paged attention. Design: `docs/paged-kv.md`.
2. **Speculative decoding**: loop-based draft + full verify, exact rollback, acceptance probe.
3. **SCR + shared-KV swarms**: suffix relocation, master/diff sharing, novelty filter, summarizer.
4. **On-disk cache + bounded replay**: exact paste first, replay for conv seam/SCR repair.
5. **Multi-stream serving**: scheduler, batched attention, fairness/preemption.
6. **Offload path**: loop-core-aware tiering, pass-exclusive pinning, keep `tier.rs`/`cpu_moe.rs`.
7. **fp16 router/controller PB**: small decode win, useful base for the parallel paths.

Measured-and-rejected work stays in `ROCM.md`; do not re-litigate it without a new measurement.

## Source map

- Model/engine/loop/KV/session: [engine.rs](../src/engine/mod.rs), [session.rs](../src/session.rs).
- Decode/prefill kernels: [hip_dec.hip](../src/hip_dec.hip), [hip_attn.hip](../src/hip_attn.hip),
  [hip_gemm.hip](../src/hip_gemm.hip), [kernels.hip](../src/kernels.hip).
- Paged/shared/compressed: [paged.rs](../src/paged.rs), [hip_paged.hip](../src/hip_paged.hip),
  [shared_kv.rs](../src/shared_kv.rs), [kivi.rs](../src/kivi.rs), [sparse.rs](../src/sparse.rs).
  (Upstream Metal reference: `batch.rs`, `batch.metal`, `kv_share.rs`, `kv256k.rs`.)
- Offload: [tier.rs](../src/tier.rs), [cpu_moe.rs](../src/cpu_moe.rs),
  [cpu_decode.rs](../src/cpu_decode.rs), [wstream.rs](../src/wstream.rs).
- Harness/gate: [iq4test.hip](../hip/gemmtest/iq4test.hip), `ref/iq4xs-gate.md`,
  `ref/routes/{a,b,c}.txt`.
- Full source map and external links: [roadmap.md](roadmap.md#source-map).

## References

- Betelgeuse: <https://github.com/Betelgeuse-AI/Betelgeuse>, `docs/oracle.md`, `tools/inkling2/`.
- Context Language Models / SCR: <https://arxiv.org/abs/2609.37725>.
- SwarmEvolve: <https://arxiv.org/abs/2611.08483>.
- Loop speculation: LoopSpec <https://arxiv.org/abs/2609.17184>, LoopSkim
  <https://arxiv.org/abs/2611.19896>, PackLoop <https://arxiv.org/abs/2611.30205>.
- Bounded replay / KV reconstruction: SuffixReplay <https://arxiv.org/abs/2609.33477>, AnchorKV
  <https://arxiv.org/abs/2611.00117>, RISK-KV <https://arxiv.org/abs/2610.29544>.
- Prompt lookup / REST: <https://arxiv.org/abs/2304.04487>, <https://arxiv.org/abs/2311.08252>.
- Local route dumps: `ref/routes/{a,b,c}.txt`.
