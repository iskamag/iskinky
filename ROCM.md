# inkling on ROCm -- a HIP port of erisinky

`erisinky` is a from-scratch Rust + Metal 4 inference engine for Thinking Machines' **Inkling 2 Mini**
(`inkling2_loop`: 26.4B total / ~3.4B active MoE). This is a port of its dense single-stream engine (prefill,
decode, sampling) to **ROCm/HIP**. Target: an RX 6800-class gfx1030 card (HIP reports 30 multiprocessors = 60
SIMD32, 16368 MiB), Ryzen host, Linux, ROCm 10.0.

**Numbers are not kept here.** They change with every commit; `inkling bench`, `inkling kmoepfq` and the
interleaved A/B described under "How to measure" are the source of truth. What follows is what does not change.
Research notes, plans and the model-specific roadmap are in `docs/research.md` and `docs/roadmap.md`;
agent rules are in the workspace-level `AGENTS.md` (one directory up).

## What was ported

| upstream (Metal) | this port (HIP) |
|---|---|
| `src/metal.rs` | `src/hip.rs`: buffers, slot-based kernel binding, stream-ordered launches |
| `src/kernels.metal`, `src/prefill.metal` | `src/kernels.hip`, translated mechanically by `hip/gen.py` |
| `k_gemm`, `k_moe_gemm`, `k_attn_b` (matrix units) | hand-written: `src/hip_gemm.hip`, `src/hip_attn.hip` |
| `k_attn` (decode attention, generated) | hand-written `k_attn_d` in `src/hip_attn.hip` for the default decode path |
| one `mmap`'d weight buffer | loop-core-prioritized weight tiering (`src/tier.rs`), AVX2 CPU expert FFN (`src/cpu_moe.rs`), and standalone zero-copy AVX2 CPU decoder (`src/cpu_decode.rs`) |
| Metal `simdgroup` (32 lanes) | gfx1030 wave32 -- `simd_sum`/`simd_max`/`simd_shuffle` keep their meaning |
| Metal `BatchEngine` (WMMA) | paged multi-stream serving (`src/serve.rs`, `src/hip_serve.hip`): `batch-paged` & OpenAI `serve-paged` (`--kv4`, `--spec-lookup`, `--cpu-offload`) |

### Not ported (Metal-only kernels)

The matrix-unit GEMMs (`k_gemm_t`, `k_gemm_sg*`, `k_moe_sg*`, `k_attn_h/bt`, `k_ctrl_gf*`) and the features
built on them: `batch`, `bench-256k`/`needle-10m` (`Kv256kPool`), `kv-share-probe`, `serve`/`persona-*`,
`multistream`, and `bench-offload`. Those commands panic with "kernel not part of the ROCm
build" rather than doing something wrong. (Use `batch-paged` / `serve-paged` and `--kv-disk` / `--kv4` / `--sparse-topk` on ROCm.)

## Model files

Both are `inkling2_loop`, 24 layers, 704 tensors with identical names, and both are read by this engine:

* `~/AI/LMStudio-Inkling-2-Mini-Q4_K_M.gguf` -- 16.3 GiB, so it does not fit and `src/tier.rs` tiers the
  overflow into pinned host memory, where `src/cpu_moe.rs` computes those layers' expert FFN on the CPU.
* `~/AI/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf` -- 14.04 GiB, fits: zero host tier, all 24 layers' experts on
  the GPU. Tensor types and the kernel map: `docs/iq4-xs-kernels.md`. `python3 hip/ggufinfo.py <file>` prints
  any GGUF's census and `--verify` checks its tensor table against the file size.

Both are mounted as `/models` in the commands below.

## Build & run

```sh
python3 hip/gen.py src/kernels.hip src/kernels_meta.txt src/kernels.metal src/prefill.metal   # regenerate
cargo build --release            # build.rs runs hipcc on src/hip_prefill.hip (+ hip_gemm/hip_attn/hip_iq4)
./target/release/inkling run -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    -p "The capital of France is" -n 16 -c 1024 --greedy --effort none
./target/release/inkling bench -m ... -p "..." -n 32 -c 2048 --effort none
./target/release/inkling info -m ...        # type census + weight placement, no step
./target/release/inkling serve-paged -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --kv4 --loop-cd 0.35 --qualia ref/champions/inkling-full-sauce.qualia \
    --spec-lookup --cpu-offload -c 16384 -b 8 --port 8090 --effort low
```

`serve-paged` exposes `GET /health`, `GET /stats`, `GET /v1/models` (with context/output limits, reasoning-effort
capabilities, and `modalities.input: ["text", "image"]` when `--mmproj` is loaded), `OPTIONS` CORS preflight, `POST /generate`, `POST /v1/completions`, OpenAI `POST /v1/chat/completions`
(Inkling-2-Mini's GGUF chat/tool/vision template, `image_url`/`input_image` multimodal inputs, `tools`/`tool_calls`, `reasoning_content`, `reasoning_effort` / `reasoning` /
`thinking` / `enable_thinking` controls with hard thinking-token budget enforcement, `stop`, `n`, `chat.completion.chunk`
SSE), pure-CPU tokenizer helpers (`POST /v1/tokenize`, `POST /v1/detokenize`), and `.ikv` cartridge endpoints (`POST /v1/ikv/mount`, `POST /v1/ikv/pack`). `PagedBatchEngine` supports `B=1..=64`
(`MAX_BATCH=64`): narrow batched decode (`B < 16`) on compact `BatchDec` GEMVs (`MVB_MAX_NT=8` chunks), unified tiled-GEMM gigadecode (`B >= 16`, `INK_GEMM_DECODE_MIN` / `INK_NO_GEMM_DECODE`) via `encode_prefill_packed_ex` (`k_gemm_qx`, `k_gemm_f16_sm8/16`, `k_moe_gemm_q9/q10`, `k_moe_down_q`, batched `cd_batched`), Sarathi unified mixed prefill + decode (`step_unified`, `INK_NO_UNIFIED_STEP`), async SDMA outer-layer MoE weight streaming (`src/wstream.rs`, `Gpu::w_stream`, `--weight-stream-layers`, stem-first spaced `tier::OUTER_SPILL_ORDER`), `T=1..=8` Zero-Shadow Dual-Row Loop-CD Tail verification (`verify_splits=16`, `INK_VSPLITS` override) for `B <= 4`, and wide tiled-GEMM multi-stream DualSAM + DSpark speculation (`SPEC_MAX_VERIFY_WIDE=160`, `k_verify_hist_save_slab`, `k_dspark_markov_logits_b`, Host-RAM DSpark Layer-1 Full KV under `--kv-host`) for `B=5..=64`.
The KV-native endpoint `POST /v1/kv/serve` takes `write`/`pad`/`map` plan steps (with optional `eos`,
`stop_tokens`, `publish_output`, and `publish_seam`) and returns token IDs, `finish_reason`, action metrics, and
optional `span_id`; `POST /v1/kv/publish` and `/context/publish` publish spans (optional `"seam": true|false`), and `POST /v1/kv/forget` unmaps pages from an active request. `/context/demote`
moves an unmounted span to `"host"` (default) or `"disk"` (`.ikv` v2 spill) under the same id;
`GET /kv/{id}` reports its tier, bytes, seam/logits availability, leases, and refcount.
`tools/swarmevolve_bench.py` drives strictly token-space KV-native multi-generation coding swarms over these endpoints (zero latent reasoning, zero privileged prefixes; arbitrary-offset NoPE `Step::Map` elite KV crossover + `/context/release` cleanup).
See [docs/shared-kv.md](docs/shared-kv.md).
`ChunkCache` combines GPU
refcounted prefixes, three-tier GPU↔Host-RAM↔Disk spilling & in-place auto-promotion (`--host-cache-mib` / `INK_HOST_CACHE_MIB`, `INK_KV_SPILL_DIR`),
multi-turn decode-end context caching, and cross-user arbitrary-offset NoPE chunk / `.ikv` v2 cartridge stitching
(`--chunk-reuse`, `--swa-replay`, `--ikv`, `pack-ikv`, `inspect-ikv`). By default (`--no-swa-seam` opts out), `.ikv` v2
stores the trailing SWA window (up to 32 pages / 1024 tokens, KV8 under `--kv4`/`--kv8` or fp16) and 48-slot 3-tap conv
seam (`CS_SEQ * 4`): `--bos-sink 0` cartridges hit exact pos-0 prefix reuse with zero replay for any length ≥ 32 tokens,
and arbitrary-offset BOS-stripped cartridges paste both full pages and the trailing SWA+CS seam (sub-1024 and >1024
tokens alike) without 1024-token SWA replay.

`tools/inkdev.sh` wraps the common build/test/debug workflows inside `ink` with unified GPU locking (`/w/.inkling-gpu.lock`), worktree-local `CARGO_TARGET_DIR`, and `INK_VRAM_RESERVE=536870912` (`gen`, `build`, `unit`, `harness`, `gate`, `test <suite>`, `bench`, `ab`, `kmoepfq`, `prof`, `vram`, `clean-gpu`, `check-all`). `tools/mi/` hosts the unified mechanistic-interpretability toolkit (`qualia_io`, `vocab`, `probe_io`, `weightspace`, `heads`, `eval_harness`; see `tools/mi/README.md` and `docs/mi-ledger.md`).

`build.rs` must keep `src/hip_dec.hip`, `src/hip_gemm.hip`, `src/hip_attn.hip`, `src/hip_paged.hip`,
`src/hip_serve.hip`, `src/hip_kv4.hip`, `src/hip_kivi.hip`, `src/hip_spec.hip`, `src/hip_dspark.hip`, `src/hip_iq4.hip`, `src/hip_prefill.hip` and `hip/msl_compat.h` in its `rerun-if-changed` list; a missing entry
silently keeps a stale `.so` and your edit does nothing. It compiles the same translation unit twice: the fp16
cache into `libinkling_kernels.so` and, with `-DKV8`, the 8-bit cache into `libinkling_kernels_kv8.so`; the
engine loads the second only for `--kv8` / `--kv4` / `--kivi64` / `--kivi72` (`INK_KERNELS` overrides both).

Key opt-in CLI flags: `--kv8` (8-bit K/V), `--kv4` (hybrid WHT-128 + 16-level Gaussian Lloyd-Max + least-squares-scale 4-bit full-attention + KV8 SWA, 68 B/row NoPE-compatible, implies paged),
`--kv4-all` (all-48 WHT-KV4), `--kivi64` (Polarity-Flipped LS-KIVI-64 all-48: exact 32 KiB/page = 64 B/row avg, SWA K3/V4 + Full K4/V3, zero WHT/LUT, implies paged), `--kivi72` (LS-KIVI-72 all-48: 36 KiB/page = 72 B/row, symmetric K4/V4, implies paged), `--swa-kivi64` / `--swa-kivi72` (KIVI on SWA slots only, composing with any Full KV format), `--swa-window <128..=1024>` (uniform active SWA window, multiple of 32),
`--sparse-topk <K>` (Quest paged sparse full-attention: zero-VRAM in-place FP8-header scoring `k_score_pages_kivi` for VRAM-resident KIVI, or VRAM `PageQuestSum` scoring with `--kv-host` / `--kv-disk` cold-page skipping),
`--kv-host` / `--kv-host-mib <N>` / `--kv-host-cache-pages <N>` (zero-copy pinned Host-RAM full-attention KV pool with 0 B full-KV VRAM; SWA stays in VRAM; when paired with `--sparse-topk`, activates a zero-sync GPU VRAM hot-page cache with optional `--sparse-prefetch-k` async `pf_stream` dual-topK prefetch; composes with all KV formats, `batch-paged`/`serve-paged`, `DSpark`, `.qualia`, `.ikv`, `--cpu-offload`),
`--sparse-prefetch-k <K>` (wide read-ahead cutoff: the top-K set is attended, the extra ranked pages
are prefetched — via async `pf_stream` Host→VRAM promotion under `--kv-host`, or `fadvise(WILLNEED)` under `--kv-disk` — and never read by current-step attention), `--prefill-fast`
(opt-in MoE top-6 + 256-token SWA outside the trailing 512-token exact window across single-stream and packed
multi-stream prefill; trailing 512 tokens, logit chunks, and decode stay exact), `--swa-replay <W>` (bounded SWA
replay window after seam-less NoPE chunk stitches in `batch-paged`/`serve-paged`, default `EXT=1024`),
`--no-swa-seam` (omit trailing SWA+CS seam in `pack-ikv` for compact NoPE-only cartridges), `--dspark <path>` /
`--dspark-n <1..7>` (native GPU Inkling-2-Mini DSpark 3-layer block-8 drafter with lossless greedy/stochastic
verification, sharing the target model's embedding and LM head), `--mmproj <path>` / `--image <path>` (CPU /
Host-RAM `inkling2v` ViT vision encoder using multi-threaded AVX2+F16C, zero VRAM overhead, zero GPU decode
stalls, supporting PNG/JPEG/BMP/GIF via data URLs, files, or HTTP URLs), `--spec-lookup`
(lossless n-gram lookup speculative decode in single-stream and `B=1` serving), `--cpu-offload` (dynamic
CPU↔GPU decode demotion during long prefills + auto-promotion back to GPU in `batch-paged`/`serve-paged`),
`--host-cache-mib` (Host-RAM KV spill cache, default `6144` MiB), `--weight-stream-layers <N>` (minimum outer MoE layers pinned to Host RAM for async SDMA `w_stream` staging), and `--kv-disk` (paged/dense NVMe spill).

Configuration is environment variables. The ones that matter: `INK_CHUNK` (prefill chunk, default
256), `INK_VRAM_RESERVE` (bytes kept free, default 1 GiB; 512 MiB is plenty on the dev card), `INK_STRICT_PARITY` (bit-exact reference arithmetic
in the decode dots), `INK_PAGED_KV` (paged prefill and decode, fp16 or `--kv8` pages, with `--kv-disk` for the paged disk
tier, see [docs/paged-kv.md](docs/paged-kv.md)), `INK_LOOP_KV` (per-layer loop-pass K/V sharing:
`per_loop`, `l02f`, `l02r`, `no_swa`, `l02`/`p12`/`l12`/`mid`/`last`, or per-layer specs; composes
with fp16, `--kv8`, `--kv4`, and `--cpu-offload`, see [docs/loop-kv.md](docs/loop-kv.md)), `INK_PF_F16` / `INK_PF_LEGACY` (the fp16 and original-FMA prefill GEMMs, for differentials),
`INK_VSPLITS` (single-span verify attention split count, default `16`), `INK_SPECPROBE_T` (CSV verify widths for `specprobe`),
`INK_CHECK` (synchronise after every launch and name a failing kernel), `INK_SKIP` (kernel-class mask; see the
warning under "How to measure"), `INK_KERNELS` (override the `.so` path), `INK_GU_KERNEL` / `INK_DN_KERNEL`
(the consumers `inkling kmoepfq` measures), and `INK_FUSE_MIX` (the neutral FFN-mix fusion, kept for reference).
The rest are in `src/`; nothing else is meant for users.

### The 8-bit K/V cache (`--kv8`)

A K/V row is `HD` int8s with a per-(group, position) scale packed into the low bit of the row's first
eight bytes (`kv_code`/`kv_scale`/`kv_quant` in the generated kernels), so it is half the fp16 cache and
still one self-contained record: copy, relocate and page-share are whole-row byte copies. The flag is
opt-in and lossy; the fp16 path is untouched, `--kv8` is not the default and 4-bit activations are not
involved. Both disk tiers and the K/V dev tools (`kvdump`, `kvscreen`, snapshot/restore) move and read
kv8 records as whole rows; `src/kvrec.rs` is the host codec, pinned to the kernels by
`tests/kvrec_kernel.rs`. `Session::resume` is width-agnostic because it trusts the in-process cache.
Quality (KLD, max-abs, argmax) against fp16 is measured by `tests/kv8_quality.rs` and the gate text is
checked in both modes.

## Hand-written kernels and the generator

`src/kernels.hip` is generated from the Metal sources; `hip/gen.py` has hooks that inject hand-written kernels
and assert their anchors by name, so a regeneration cannot silently drop them:

* `src/hip_dec.hip` -- the decode dots (`k_mv`, `k_moe_gu`, `k_moe_down`, `k_loopcd`), `deq16_any` (adds the
  fp16 parameter-buffer type to the prefill dequantizer) and `k_ctrl_apply_f16`, included by the generated file.
  The batched decode twins live here too (`k_mv_b`, `k_mv_quant_b`, `k_mv_q8_b`, `k_mv_f16_b`,
  `k_mv_loopcd_q8_b`, `k_moe_gu_b`, `k_moe_down_b`,
  `k_ctrl_apply_f16_b`, `k_moe_tiles_dec_b`): one dispatch per kernel over the streams of a batched
  step, bit-identical per token; see [docs/multi-stream.md](docs/multi-stream.md). The zero-LDS
  `k_mv_q8_b`/`k_mv_f16_b`/`k_mv_loopcd_q8_b` fast paths are skipped under `INK_STRICT_PARITY=1`.
  The parameter buffer's router and loop-controller matrices are stored as fp16 (type 1) rather than bf16: half
  the weight bytes, and `dot_f16_w` can use `v_dot2c_f32_f16` where gfx1030 has no bf16 dot.
* `src/hip_gemm.hip` -- `k_gemm`/`k_moe_gemm` (FMA), `k_gemm_p`/`k_moe_gemm_p`/`k_moe_down_p` (fp16 fdot2),
  `k_gemm_qx` (int8 dense prefill, 64x64 tiles, activations quantised once per input slab), the int8
  gate+up consumers `k_moe_gemm_q8` (reference), `k_moe_gemm_q9` (32-assignment tiles) and `k_moe_gemm_q10`
  (64-assignment tiles, selected from 384 tokens per batch up), and `k_moe_down_q` (the int8 expert down at
  down_p's 256-row x 32-assignment geometry); int8 weights and activations, quantised inside the GEMM's own
  staging.
* `src/hip_attn.hip` -- `k_attn_b`, the tiled online-softmax prefill attention kernel, and `k_attn_d`, the
  decode split-K attention with the value pass's eight per-key loads issued before the loop uses them (the
  generated `k_attn` keeps its `break` in that loop, which stops the compiler batching the reads). The tier
  and prune decode paths still use `k_attn`.
* `src/hip_paged.hip` -- the paged K/V cache (opt-in `INK_PAGED_KV=1`): `k_attn_paged_d`
  (bit-identical to `k_attn_d`, split page bases staged in LDS), `k_kvprep_paged_b` /
  `k_attn_b_paged` for full-attention prefill (bit-identical to the dense kernels), the batched
  decode attention `k_attn_paged_b` (the single-token impl with per-stream pos/CS/table stripes), the
  window-ring commit, page copy, page-table entry write, and the format-agnostic `--kv-host` VRAM hot-page cache (`k_hot_cache_plan`, `k_hot_cache_fill`, `k_hot_cache_inval`, `hot_resolve`). Compiles for fp16 and, with `-DKV8`, for int8
  rows (the page copy and ingest stay byte copies). Included at the end of `src/hip_gemm.hip`;
  geometry and tests in [docs/paged-kv.md](docs/paged-kv.md).
* `src/hip_serve.hip` -- packed multi-sequence prefill (`k_packed_*`, `k_attn_b_packed`) and batched GPU argmax / radix top-k/top-p sampling (`k_argmax_b*`, `k_topk_logits_b`, `k_sample_topk_b`), included by `src/hip_paged.hip`.
* `src/hip_kv4.hip` -- hybrid WHT-128 Gaussian Lloyd-Max KV4 full-attention prefill/packed-prefill/decode (`k_kvprep_kv4_b`, `k_packed_kvprep_kv4_b`, `k_attn_b_kv4[_packed]`, `k_attn_paged_kv4[_sparse]_d`), Quest page summarization/scoring, and page copy/reloc/loop-KV/loop-CD kernels, included by `src/hip_paged.hip`.
* `src/hip_kivi.hip` -- Polarity-Flipped LS-KIVI-64 (32 KiB/page, SWA K3/V4 + Full K4/V3) and LS-KIVI-72 (36 KiB/page, K4/V4) page-aligned decode (`k_attn_paged_kivi[_sparse]_d`, `k_attn_paged_kivi[_listed]_b`, `k_loopkv_attn_kivi[_listed]_b`), prefill (`k_kvprep_kivi_b`, `k_packed_kvprep_kivi_b`, `k_attn_b_kivi[_16|_packed|_packed16]`), tail sealing (`k_kivi_seal_tail`, `k_kivi_seal_prefill`, `k_kivi_seal_packed`, `k_kivi_tmp_to_tail`), zero-VRAM in-place FP8-header Quest scoring (`k_score_pages_kivi`), zero-copy fused batched Quest score+select (`k_quest_score_select_b`, spanning VRAM `PageQuestSum`, WHT-128 `--kv4`, and in-place KIVI FP8 headers with zero global score buffer), zero-token-scan Quest summarization (`k_summarize_full_kivi`), and page/tail copy/reloc utilities; host codec in `src/kivi.rs`, harness in `hip/gemmtest/kivitest.hip`. Included by `src/hip_paged.hip`.
* `src/hip_spec.hip` -- lossless speculative verification kernels (`k_verify_kvprep[_multi]`, `k_verify_postconv[_multi]`, `k_spec_cs_restore`, `k_attn_verify[_kv4|_kivi]_gqa[_multi]`, `k_attn_paged[_kv4|_kivi]_shared_b`), included by `src/hip_paged.hip`.
* `src/hip_iq4.hip` -- the IQ4 codebook, `deq16_iq4nl/_iq4xs`, the Q8_0 embedding row.

After `python3 hip/gen.py ...`, `git diff src/kernels.hip` must be empty (as root: `git -c safe.directory=/w`).

## Correctness

There is one 1-load gate (`./tools/inkdev.sh gate`), defined by text in `ref/iq4xs-gate.md`: two prompts, greedy,
chat template, reasoning effort none, `--loop-cd 0` (since `--loop-cd` is enabled by default), 24 and 16 tokens,
checked in both `default` and `strict` parity modes in a single model load (`inkling gate`). A change that moves
those characters is a bug report, not a re-baseline. Scope pre-commit validation to what actually changed (see
`AGENTS.md`): `tools/inkdev.sh harness` caches compiled harness binaries by mtime so unchanged `.hip` suites cost ~1s.

Two things learned the hard way and worth keeping:
* **Check both output paths.** Greedy goes through `token_at`, sampling through `logits`. A bug in one leaves
  the other looking healthy.
* **Greedy text is not a numerics argument.** A 1e-6 reassociation can flip an MoE expert boundary and move a
  token while the distributions are indistinguishable. `inkling kld` measures KLD between two builds on real
  text (`~/AI/wikitext-2-raw`); that is the number to quote when arithmetic changes. `--loop-cd 1e-30` is the
  same idea for a code path: it makes the contrast a bit-exact no-op, so the machinery must reproduce alpha=0
  exactly.

## How to measure (this section exists because we got it wrong repeatedly)

* **Interleaved A/B** for any performance claim: alternate the two builds, 3 alternations, same prompt, same
  `INK_CHUNK`. This box drifts several percent run to run -- the same binary can read very different numbers
  an hour apart -- so a single before/after pair is not evidence. Quote the paired difference, not the
  absolute.
* **`inkling kmoepfq`** for expert-GEMM rates: it runs on the buffers a real prefill leaves behind (real
  weights, real tile list, no isolation). A standalone harness on made-up buffers is optimistic; its rankings
  hold, its absolutes do not.
* **`INK_SKIP` is not valid for attribution.** Skipping a kernel class changes the residual, hence the routing,
  hence every later layer: a skipped kernel can appear slower than its true cost. Use `rocprofv3` for relative
  per-kernel shares (absolute times there are clock-pinned and optimistic) and `bench` for the number that
  counts.
* **Warm container.** `flock /tmp/inkling-gpu.lock docker exec -e INK_CHUNK=1024 -w /w/erisinky ink ...`; the
  container holds the devices and the mounts. A fresh `docker run --rm` pays the model load again. Rebuild
  after a merge or the binary and `.so` mismatch.

## Measured and rejected -- do not re-litigate without a new measurement

* **rocBLAS** for the fp16 GEMM: no tuned gfx1030 kernel in ROCm 10.0, and the Tensile fallback faults. Only
  f16-out/f16-accumulate "runs", and it does not do the work.
* **Wider prefill tiles**: a 64-token (4x8) tile lost to 128 rows x 4 columns; the 40 KB stage cost a resident
  block. `KC=256` lost to `KC=64`. `192 rows` was rejected by arithmetic (same occupancy price as the tile that
  lost).
* **int8 for the expert down GEMM at the 128-row block**: lost because that block stages 128 rows x 1152
  int8 for half a gate+up block's MACs; the geometry, not int8, was the problem. `k_moe_down_q` keeps down_p's
  256-row x 32-assignment shape and is shipped; it is bit-identical to `k_moe_gemm_q8`'s down path and removes
  the fp16 input slab. Numbers are in the commit that introduced it.
* **`PKC8=32`** for the int8 gate+up staging: lost to the default staging depth.
* **Smaller `k_attn_b` LDS (`AT_NK=16`)**: lost; the extra resident block did not pay for the extra key
  passes.
* **Folding `k_mix` into the matvec that consumes it** (router, and `ctrl_dec`'s controller for the 36 loop
  executions): implemented as `k_mv_mix` (`INK_FUSE_MIX=1`), bit-identical, and **neutral** -- the mix work
  remains and is dependency-chained to the matvec. It needs a separate entry point: inlining it grows the
  matvec's LDS and slows the occupancy-limited large dispatches. What did work was the dot's inner shape:
  `dot_q8_0_w` blocks-outer (one activation block, `NR` independent row fetches in flight) and `#pragma
  unroll 2` on the Q8_0/bf16 block loops, both bit-identical.
* **`k_mv`'s post-conv epilogue spread one lane per row** (wo, and the same change in `k_moe_down`): each row's
  arithmetic unchanged, and neutral -- the epilogue's dependent global accesses are hidden behind the other
  waves.
* **All three of a lane's Q8_0 blocks in flight for `K = 3072`** (`attn_output` is exactly 3 x 32 blocks, so the
  b-loop unroller only reaches two): bit-identical and worse; the extra pending row fetches per wave cost more
  than the latency they hide.
* **2 rows/wave for the short bf16 segments** (the 128-row router, the 192-row loop controller): worse; the
  wave count is not what those dispatches lack.
* **A single `k_mv` dispatch isolated on a small repeating window is not a bandwidth probe**: the window stays
  in the Infinity Cache. Against a cold window the same dispatch matches the engine's timing; a short `k_mv`
  pays a per-dispatch ramp plus the per-wave serial chain, so its apparent bandwidth depends on the workgroup
  count.
* **A router collector**, 1/4/16 rows per wave for `k_mv`, a lower `kps` floor for attention, HIP graphs
  (dispatch overhead is the count, not the path), and the "cheap" LoopCD variant (contrasts against a state the
  model never emits, and moves a gate at alpha 0.5). `k_mv` 2 rows/wave for the Q8_0 segments is still worse
  with the blocks-outer dot, and so are 8 rows/wave and `unroll 3/4`.
* **Pre-quantised `wo` activation** (`k_attn_d`'s last-threadgroup combine also stages the attention output as
  int8, `k_mv` copies that into its shared staging instead of re-quantising the f32 row per workgroup): bit-identical
  and **neutral**. The extra quantisation in the attention epilogue is a small loss, while `wo` does not move. The
  per-workgroup quantisation is hidden behind the weight fetches, so `wo`'s below-peak bandwidth is the
  per-dispatch ramp and per-wave serial chain, not activation traffic -- which is also why split-K has no headroom
  to exploit here. Rejected.
* **`inkling prof`** was deleted: it submits 15 command buffers before waiting for any, so each buffer's span is
  not its own work, and it charges classes with work they do not do.
* **LDS staging inside `k_mv_loopcd_q8_b`** (staging `(last, early)` int8 vectors per workgroup at 2 rows/wave instead
  of zero-LDS 1 row/wave): slower than zero-LDS `k_mv_loopcd_q8_b` because reduced occupancy outweighed L1/L2 reuse.
  Rejected.
* **Top-k expert pruning on single-token `--spec-loop` draft layers** (running top-4/3/2 experts on discarded Pass 2 +
  Tail draft layers): minimal latency savings (single-token decode is dominated by dense projections and LM head) while
  lowering prose acceptance. Rejected; full `TOPK=8` is kept.
* **Widening speculative verification from `T=8` to `T=16`** (`SPEC_MAX_VERIFY=16`, zero-spill `*_b16` verify kernels
  giving `B=4` streams `k=3` DSpark drafts/stream instead of `k=1`): lost across `B=4` shared, `B=4` distinct, and
  `B=2` shared in 3-pair interleaved A/B. Pushing verify width from 8 to 16 tokens fans out unique active MoE experts
  and multiplies sequential DSpark draft steps faster than geometric acceptance grows accepted tokens per round, while
  also consuming extra verify-arena VRAM. Rejected; `SPEC_MAX_VERIFY=8` stays optimal for this 128-expert top-8 MoE.
* **Naive small-corpus Adam fine-tuning or rank-256 linear ridge distillation on DSpark for `--loop-cd 0.35`**:
  both failed to improve target acceptance on held-out prompts (overfitting / linear under-capacity for the non-linear
  loop-CD logit delta). Rejected; keep the stock DSpark checkpoint (`dspark-Inkling-2-Mini-Q8_0.gguf`).
* **Linear / ridge / diagonal surrogate for `--loop-cd 0.35`** (predicting `fout_last - fout_early` from `[h_p0, h_p2, fout_last]`
  to skip the 6 contrast-tail layers `L18..L23`): at `L17` exit, Pass 0 and Pass 1 are nearly parallel (`cos = +0.933`)
  while Pass 2 rotates orthogonal (`cos(h_p0, h_p2) = -0.020`), so the MoE contrast tail is strongly non-linear. Best
  held-out `diag + ridge` recovered only ~15% of the `--loop-cd 0.35` KLD shift (`0.0277 -> 0.0237`); pure logit
  rescaling made it worse (`0.0472`). Rejected.
* **Cheated 2-pass bulk prefill (`skip_p1`) under `l02r`/`l02`**: skipping Pass 1 on the bulk prefix (running full 3-pass
  only on a trailing conv-flush window) gave a ~1.30x prefill speedup, but even with zero Pass-1 KV slots under `l02r`,
  Pass 2 reads Pass 1's `bank = (L07, L17)` state; feeding Pass 0's `bank` into Pass 2 corrupted the prefix's permanent
  full-attention KV (`L11`, `L17`, `L23`), causing decode `KLD = 0.118` vs full `l02r` (`0.419` without trailing conv
  flush). Rejected for quality-gated serving.
* **Chord-blended Pass-1 KV (`(1-a)*KV_0 + a*KV_2`) on `L17` / `L16..17` / `L06..17`**: despite higher offline cosine to
  `KV_1`, linear interpolation shrinks vector norms and puts keys off-manifold, degrading causal decode KLD vs clean
  on-manifold `l02` (`only:chord_opt@17` `0.0130` vs `only:l02@17` `0.0080`; `p12@6-15 + chord@16,17` `0.0494` vs `l02r`
  `0.0332`). Rejected; `l02f` and `l02r` already sit on the Pareto frontier.

## Metal assumptions that HIP does not share (all were real bugs)

1. `setBytes` copies argument bytes into the command buffer; a HIP kernel receives the host pointer by value.
   Every inline argument is staged in pinned memory (`hip.rs::Stage`).
2. Metal buffers are zero-filled; `hipMalloc` memory is not. All allocations are zeroed.
3. `simd_sum`/`simd_max`/`simd_min` return the reduction in every lane; a `__shfl_down` tree only fills lane 0.
   They are butterfly (`__shfl_xor`) reductions in `msl_compat.h`.
4. `threadgroup` is per-declaration, not per-line.
5. A sentinel that is also a struct default is a bug waiting: `pad = 0` meant "staged at offset 0" for a while,
   so every staged GEMM multiplied the wrong slab and printed plausible nonsense with `INK_CHECK` clean.
6. `flock docker run` locks the client, not the container: a killed job leaves a container holding the VRAM and
   the next run fails with a `hipMalloc` OOM that looks like a driver problem.
