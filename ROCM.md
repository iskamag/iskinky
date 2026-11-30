# inkling on ROCm -- a HIP port of erisinky

`erisinky` is a from-scratch Rust + Metal 4 inference engine for Thinking Machines' **Inkling 2 Mini**
(`inkling2_loop`: 26.4B total / ~3.4B active MoE). This is a port of its dense single-stream engine (prefill,
decode, sampling) to **ROCm/HIP**. Target: an RX 6800-class gfx1030 card (HIP reports 30 multiprocessors = 60
SIMD32, 16368 MiB), Ryzen host, Linux, ROCm 10.0.

**Numbers are not kept here.** They change with every commit; `inkling bench`, `inkling kmoepfq` and the
interleaved A/B described under "How to measure" are the source of truth. What follows is what does not change.

## What was ported

| upstream (Metal) | this port (HIP) |
|---|---|
| `src/metal.rs` | `src/hip.rs`: buffers, slot-based kernel binding, stream-ordered launches |
| `src/kernels.metal`, `src/prefill.metal` | `src/kernels.hip`, translated mechanically by `hip/gen.py` |
| `k_gemm`, `k_moe_gemm`, `k_attn_b` (matrix units) | hand-written: `src/hip_gemm.hip`, `src/hip_attn.hip` |
| `k_attn` (decode attention, generated) | hand-written `k_attn_d` in `src/hip_attn.hip` for the default decode path |
| one `mmap`'d weight buffer | weight tiering (`src/tier.rs`), plus a CPU expert FFN (`src/cpu_moe.rs`) |
| Metal `simdgroup` (32 lanes) | gfx1030 wave32 -- `simd_sum`/`simd_max`/`simd_shuffle` keep their meaning |

### Not ported (Metal-only kernels)

The matrix-unit GEMMs (`k_gemm_t`, `k_gemm_sg*`, `k_moe_sg*`, `k_attn_h/bt`, `k_ctrl_gf*`) and the features
built on them: `batch`, `bench-256k`/`needle-10m` (`Kv256kPool`), `kv-share-probe`, `serve`/`persona-*`,
`multistream`, `bench-offload`, and the disk K/V tier. Those commands panic with "kernel not part of the ROCm
build" rather than doing something wrong.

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
./target/release/inkling run -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
    -p "The capital of France is" -n 16 -c 1024 --greedy --effort none
./target/release/inkling bench -m ... -p "..." -n 32 -c 2048 --effort none
./target/release/inkling info -m ...        # type census + weight placement, no step
```

`build.rs` must keep `src/hip_dec.hip`, `src/hip_gemm.hip`, `src/hip_attn.hip`, `src/hip_iq4.hip`,
`src/hip_prefill.hip` and `hip/msl_compat.h` in its `rerun-if-changed` list; a missing entry silently keeps a
stale `.so` and your edit does nothing.

Configuration is environment variables, 21 of them. The ones that matter: `INK_CHUNK` (prefill chunk, default
256), `INK_VRAM_RESERVE` (bytes kept free, default 1 GiB), `INK_STRICT_PARITY` (bit-exact reference arithmetic
in the decode dots), `INK_PF_F16` / `INK_PF_LEGACY` (the fp16 and original-FMA prefill GEMMs, for differentials),
`INK_CHECK` (synchronise after every launch and name a failing kernel), `INK_SKIP` (kernel-class mask; see the
warning under "How to measure"), `INK_KERNELS` (override the `.so` path), `INK_GU_KERNEL` / `INK_DN_KERNEL`
(the consumers `inkling kmoepfq` measures), and `INK_FUSE_MIX` (the neutral FFN-mix fusion, kept for reference).
The rest are in `src/`; nothing else is meant for users.

## Hand-written kernels and the generator

`src/kernels.hip` is generated from the Metal sources; `hip/gen.py` has hooks that inject hand-written kernels
and assert their anchors by name, so a regeneration cannot silently drop them:

* `src/hip_dec.hip` -- the decode dots (`k_mv`, `k_moe_gu`, `k_moe_down`, `k_loopcd`), `deq16_any` (adds the
  fp16 parameter-buffer type to the prefill dequantizer) and `k_ctrl_apply_f16`, included by the generated file.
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
  generated `k_attn` keeps its `break` in that loop, which stops the compiler batching the reads: 56.5 ->
  43.8 us per call at 2.5k context, bit-identical). The tier and prune decode paths still use `k_attn`.
* `src/hip_iq4.hip` -- the IQ4 codebook, `deq16_iq4nl/_iq4xs`, the Q8_0 embedding row.

After `python3 hip/gen.py ...`, `git diff src/kernels.hip` must be empty (as root: `git -c safe.directory=/w`).

## Correctness

There is one gate, defined by text, in `ref/iq4xs-gate.md`: two prompts, greedy, chat template, reasoning effort
none, 24 and 16 tokens, checked in both `INK_STRICT_PARITY=1` and default mode, and character-identical to
llama.cpp's output for the same file. A change that moves those characters is a bug report, not a re-baseline.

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
  `INK_CHUNK`. This box drifts several percent run to run -- the same binary has read 55.4 and 58.0 tok/s
  decode an hour apart, and one 3-pair set at `INK_CHUNK=1024` read 54.6, 61.8 and 61.8 for the same binary --
  so a single before/after pair is not evidence.
* **`inkling kmoepfq`** for expert-GEMM rates: it runs on the buffers a real prefill leaves behind (real
  weights, real tile list, no isolation). A standalone harness on made-up buffers is ~1.5x optimistic; its
  rankings hold, its absolutes do not.
* **`INK_SKIP` is not valid for attribution.** Skipping a kernel class changes the residual, hence the routing,
  hence every later layer: it has read a 263 ms kernel at 309-358 ms. Use `rocprofv3` for relative per-kernel
  shares (absolute times there are clock-pinned and optimistic) and `bench` for the number that counts.
* **Warm container.** `flock /tmp/inkling-gpu.lock docker exec -e INK_CHUNK=1024 -w /w/erisinky ink ...`; the
  container holds the devices and the mounts, `docker run --rm` costs 0.26 s per invocation and the model load
  dominates anyway. Rebuild after a merge or the binary and `.so` mismatch.

## Measured and rejected -- do not re-litigate without a new measurement

* **rocBLAS** for the fp16 GEMM: no tuned gfx1030 kernel in ROCm 10.0, and the Tensile fallback faults. Only
  f16-out/f16-accumulate "runs", and it does not do the work.
* **Wider prefill tiles**: a 64-token (4x8) tile lost to 128 rows x 4 columns; the 40 KB stage cost a resident
  block. `KC=256` lost to `KC=64`. `192 rows` was rejected by arithmetic (same occupancy price as the tile that
  lost).
* **int8 for the expert down GEMM at the 128-row block**: `k_moe_gemm_q8` with `situ = 0` measures 3.1 TMAC/s
  at 1024 tokens against `k_moe_down_p`'s 6.2 and the fp16 32-column tile's 3.5 -- at that geometry the staging
  (128 rows x 1152 int8 per block for half a gate+up block's MACs) is the whole cost. That is a statement about
  the geometry, not about int8: `k_moe_down_q` at down_p's 256 rows x 32 assignments, 64 k per staged tile,
  measures 19.6 ms against 32.7 at 256 tokens (6.64 vs 3.98 TMAC/s) and 54.4 against 82.1 at 1024 (9.60 vs
  6.35), bit-identical to `k_moe_gemm_q8`'s down path, and it removes the fp16 input slab so prefill no longer
  pays a `k_f32_to_f16` for down. Against the model: interleaved prefill 873-886 -> 973-981 tok/s at
  `INK_CHUNK=256` and 1230-1300 -> 1398-1427 at 1024.
* **`PKC8=32`** for the int8 gate+up staging (175 vs 160 ms).
* **Smaller `k_attn_b` LDS (`AT_NK=16`)** lost 1030 vs 1297 tok/s prefill: the extra resident block did not pay
  for the extra key passes.
* **Folding `k_mix` into the matvec that consumes it** (router, and `ctrl_dec`'s controller for the 36 loop
  executions): implemented as `k_mv_mix` (`INK_FUSE_MIX=1`), bit-identical, and **neutral**. The mix is 13.9 us
  and the matvec 11-13 us and they are dependency-chained, so the fused kernel is mix+matvec (24.9-29.8 us) against
  13.9 + launch gap + 12.6 = ~31 us: 48 launches fewer, ~0.05 ms/token. Rejected as a default. What did work was
  the dot's inner shape: `dot_q8_0_w` blocks-outer (one activation block, `NR` independent row fetches in flight;
  +105 us on `qkv`, ~35 on `wo`) and `#pragma unroll 2` on the Q8_0 and bf16 block loops (router -43 us, the two
  controller shapes -111 us), +1.1 tok/s decode, bit-identical.
* **`k_mv`'s post-conv epilogue spread one lane per row** (wo, and the same change in `k_moe_down`): each row's
  arithmetic unchanged, and neutral -- 23.8/23.9 us per wo dispatch before and after, 34.5/34.5 for down. The
  epilogue's dependent global accesses are hidden behind the other waves.
* **All three of a lane's Q8_0 blocks in flight for `K = 3072`** (`attn_output` is exactly 3 x 32 blocks, so the
  b-loop unroller only reaches two): bit-identical, and worse -- 36.5 us against 23.8 per dispatch, the 12
  pending 256-byte row fetches per wave cost more than the latency they hide at 128 VGPRs.
* **2 rows/wave for the short bf16 segments** (the 128-row router, the 192-row loop controller): 12.4/12.1 us
  against 11.9/11.1, i.e. worse; the wave count is not what those dispatches lack.
* **A single `k_mv` dispatch isolated on a repeating 7.5 MB window** is not a bandwidth probe: it reads at
  597 GB/s (above the 512 GB/s DRAM spec) because the window stays in the Infinity Cache. Against a cold 4 GB
  window the attn_output shape takes 22-23 us (matching the engine's 23.8) and a 128-row dispatch takes 6.8 us:
  a short `k_mv` pays a per-dispatch ramp plus the per-wave serial chain (3 block iterations, one key/row fetch
  each), which is why the same kernel reads 420 GB/s with 538 workgroups and 316 with 144.
* **A router collector**, 1/4/16 rows per wave for `k_mv`, a lower `kps` floor for attention, HIP graphs
  (dispatch overhead is the count, not the path), and the "cheap" LoopCD variant (contrasts against a state the
  model never emits, and moves a gate at alpha 0.5). `k_mv` 2 rows/wave for the Q8_0 segments was re-tested with
  the blocks-outer dot: still worse (61.2/60.1 vs 62.5/61.4), and so was 8 (60.2/57.2) and `unroll 3/4` (57.6/56.1).
* **Pre-quantised `wo` activation** (`k_attn_d`'s last-threadgroup combine also stages the attention output as
  int8, `k_mv` copies that into its shared staging instead of re-quantising the f32 row per workgroup): bit-identical
  and **neutral**. `wo` did not move; the extra quantisation in the attention epilogue is a small loss. The
  per-workgroup quantisation is hidden behind the weight fetches, so `wo`'s below-peak bandwidth is the
  per-dispatch ramp and per-wave serial chain, not activation traffic -- which is also why split-K has no headroom
  to exploit here. Rejected.
* **`inkling prof`** was deleted: it submits 15 command buffers before waiting for any, so each buffer's span is
  not its own work (168 ms for a 15.7 ms step), and it charges classes with work they do not do.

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
