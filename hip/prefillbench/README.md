# hip/prefillbench — can gfx1030 sustain 2.21 TMAC/s of quantized GEMM?

Prefill of this model costs **2.211 G MAC/token**, so 1000 tok/s needs **2.21 TMAC/s**. Today's engine runs at ~0.44 TMAC/s (200 tok/s) and 78 % of prefill time is dequantisation to fp16. This directory answers,
by measurement, **how much quantized-GEMM arithmetic this card can actually sustain** at the MoE expert shapes,
and with which weight format. Nothing here touches `src/`, `src/engine.rs` or `src/hip_gemm.hip`.

Verdict: **`VERDICT.md`** (one page). Raw run output: `results-*.txt`.

## Build and run (exact commands)

The toolchain is the `inkling-rocm` image; the build needs no GPU, the runs take the GPU lock. From the repo
root:

    # build (no GPU needed)
    docker run --rm --network=host -v $PWD:/w -w /w/hip/prefillbench inkling-rocm \
        hipcc --offload-arch=gfx1030 -O3 -o pb_gemm pb_gemm.hip
    docker run --rm --network=host -v $PWD:/w -w /w/hip/prefillbench inkling-rocm \
        hipcc --offload-arch=gfx1030 -O3 -o pb_peak pb_peak.hip

    # run (serialised with the other users of the card)
    GRUN="flock /tmp/inkling-gpu.lock docker run --rm --network=host \
          --device=/dev/kfd --device=/dev/dri --group-add video \
          -e LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib \
          -v $PWD:/w -w /w/hip/prefillbench inkling-rocm"

    $GRUN ./pb_gemm check                      # numeric check, all variants, small shape
    $GRUN ./pb_gemm checkwide                  # ... N=512 K=2304 (multi-chunk, multi-block)
    $GRUN ./pb_gemm selfcheck                  # packer <-> decoder round trip (host only, no GPU)
    $GRUN ./pb_gemm bench 32 256 2304 2304     # M=32..256, K/N = 2304/2304 (gate_up)
    $GRUN ./pb_gemm bench 32 256 2304 1152     # K/N = 1152/2304 (down)
    $GRUN ./pb_peak                            # co-measured instruction/MAC ceilings

`pb_gemm bench <Mlo> <Mhi> <N> <K>` needs `N % (4*4*NP) == 0` and `M % (8*MP) == 0`; it prints one `RES`
line per (variant, tile, M) and skips geometries that do not divide.

## What is measured, and how the two bounds are separated

Shape: the MoE expert GEMMs, K = 2304 or 1152, N = 2304, M = 32/64/128/256 token columns per expert
(M = 32 is what a 512-token chunk produces with 8-of-128 routing; M = 256 is a 4096-token chunk).

Workgroup = 4 waves × 32 lanes = 128 threads. Lane (nq = lane%4, mq = lane/4) owns NP output rows
`n = bx*NT + wave*4*NP + nq + 4*i` and MP token columns `m = by*MW + mq + 8*j` (NT = 16*NP, MW = 8*MP), so
every lane keeps NP×MP accumulators in registers and the k-reduction is entirely inside the lane — no
shuffles, no cross-lane reduction. Weights and activations are staged into LDS as `int4` (one 16-byte
`ds_read_b128` per operand per k-chunk step) and laid out so that each wave's read covers contiguous
16-byte blocks (broadcast within nq/mq groups): no bank conflicts by construction.

* **compute bound** (`tmac_s_slope`): the kernel re-runs the K loop `reps` times over the *resident* LDS
  tile, so the DRAM/L2 traffic is divided by `reps` while the MACs are not. A least-squares fit of launch
  time against `reps ∈ {1,2,4,8}` separates the streaming cost (intercept) from the steady-state MAC rate
  (slope). Timings auto-repeat each launch to ≥1.2 GMAC and take the min of two rounds; a wall-clock
  cross-check of the same batch is printed with the raw `t[]` so the fit can be audited.
* **real GEMM** (`tmac_s_MxNxK`): the same kernel with `reps = 1`, i.e. weights streamed from DRAM once per
  m-block, which is what a real GEMM pays. `gbs_stream` is the weight+activation bytes requested per second
  in exactly that run, so the compute bound and the memory bound are separately visible.
* **instr/w, MAC/instr**: the analytic budget in the `RES` line is cross-checked against the real ISA
  (`hipcc -S`, count the inner-loop body; see `results-isa.txt`). For the winning variant the compiler
  emits **293 instructions per 32-k block per lane, 128 of them `v_dot8_i32_i4`** → 2.29 instr/weight and
  3.49 MAC/instr (the analytic column says 1.97 / 4.06, i.e. 14 % low).

## Variants (all numerically verified)

`check` compares the kernel against a double-precision matmul of the **decoded packed bytes** (not of the
fp32 source), on shapes that exercise multi-chunk and multi-block paths; `selfcheck` compares the decoder
against the quantizer. All 21 variant×tile combinations pass (`results-check.txt`, `results-checkwide.txt`).

| # | variant | weights | activations | dot instruction | why it is on the list |
|---|---|---|---|---|---|
| a | `f16 + fdot2` | fp16, materialised | fp16 | `v_dot2_f32_f16` | upper bound of today's dequant-then-FMA approach |
| a2 | `f16 + v_pk_fma_f16` | fp16, materialised | fp16 | `v_pk_fma_f16` | same MAC count, fp16 accumulator |
| b | `int4->f16 v_pk_fma` | int4 nibbles in LDS | fp16 | `v_pk_fma_f16` | (b) expansion fused in the K loop, no fp16 materialisation |
| b2 | `int4->f16 fdot2` | int4 nibbles in LDS | fp16 | `v_dot2_f32_f16` | same, but fp32 accumulate (shippable numerics) |
| d1 | **`q4_0 raw dot8`** | int4 (Q4_0, value = d·(n−8)) | int4 | `v_dot8_i32_i4` | cheapest instruction count per weight: zero unpack |
| c | `iq4nl->int8 sdot4` | IQ4_NL codebook → int8 via 2×`v_perm_b32` | int8 | `v_dot4_i32_i8` | keeps the IQ4_XS/IQ4_NL file, 8-bit activations |
| d2 | `q4_0->int8 sdot4` | int4 (Q4_0) → int8 by masking + 8·Σa correction | int8 | `v_dot4_i32_i8` | Q4_0 file with 8-bit activations |
| e | `q8_0 + sdot4` | int8 | int8 | `v_dot4_i32_i8` | instruction-count floor for the byte-oriented formats |

Formats are packed exactly as the real ones are quantised (per-32 block scale; Q4_0 `d·(n−8)`; IQ4_NL
16-entry codebook `{-127…113}` with `d = amax/127`; Q8_0 `d = amax/127`), and the two nibble permutations in
the file are the ones each instruction wants: pairs `(k,k+1)` at bit slots 0/4 for the fp16 expansion, and
low-nibble bytes = 4 consecutive k for `sdot4`.

## Results — K/N = 2304/2304 (gate_up), TMAC/s

`slope` = compute bound (weights LDS-resident), `real` = `reps=1` including streaming. Target = **2.21**.

| variant | M=32 | M=64 | M=128 | M=256 | real @256 | GB/s @256 | best tile @256 |
|---|---:|---:|---:|---:|---:|---:|---|
| f16 + fdot2 (a) | 5.5 | 7.5 | 9.4 | 11.7 | 6.2 | 57 | 4x8 |
| f16 + v_pk_fma_f16 | 5.5 | 7.3 | 8.1 | 8.8 | 5.2 | 48 | 4x8 |
| int4->f16 v_pk_fma (b) | 4.6 | 6.0 | 6.8 | 7.0 | 5.8 | 20 | 4x4 |
| int4->f16 fdot2 (b2) | 4.0 | 6.0 | 7.8 | 9.3 | 7.2 | 24 | 4x8 |
| **q4_0 raw dot8 (d1)** | **15.9** | **20.7** | **26.5** | **30.7** | **17.1** | 50 | 4x8 |
| iq4nl->int8 sdot4 (c) | 5.7 | 7.3 | 8.5 | 10.9 | 7.8 | 23 | 4x8 |
| q4_0->int8 sdot4 (d2) | 6.3 | 9.0 | 11.5 | 12.2 | 9.3 | 27 | 4x4 |
| q8_0 + sdot4 (e) | 7.9 | 12.4 | 14.6 | 17.0 | 8.1 | 40 | 4x8 |

Per-M winners and the tile that produced them (a `4x4` win at M ≤ 128 is the same schedule with MP = 4, i.e.
a 32-column register block; `4x8` uses 64): d1 wins at every M — 15.9 (2x4, M=32), 20.7 (4x4, M=64),
26.5 (4x4, M=128), 30.7 (4x8, M=256). Full per-tile data in `results-bench-k2304.txt`.

**K/N = 1152/2304 (down)** is within 1 % of the above for every variant (`results-bench-k1152.txt`) — the
shorter K costs nothing; 1152/1152/2304 has the same slope and 3 % lower `real`.

## Co-measured instruction ceilings (`pb_peak`, 8 independent chains, ILP-bound)

| instruction | MAC/instr | measured ceiling | note |
|---|---:|---:|---|
| `v_fma_f32` | 1 | 6.0 TMAC/s | 3840 lanes at the observed clock |
| `v_pk_fma_f16` / `v_dot2_f32_f16` | 2 | 14.2 TMAC/s | |
| `v_dot4_i32_i8` (sdot4) | 4 | 29.1 TMAC/s | |
| `v_dot8_i32_i4` (dot8) | 8 | **48.0 TMAC/s** | pure-dot8 loop throttles; a mixed stream issues higher |

## What limited each variant

The binding constraint is **instruction issue**, and the loop's instruction mix explains every ranking:

* **d1 (dot8)**: 30.7 TMAC/s = 64 % of the 48.0 TMAC/s dot8 ceiling, and 13.9× the target. Per 32-k block
  per lane the ISA shows 128 dot8 + 96 block-scale promotions (32 `v_cvt_f32_i32` + 32 `v_mul_f32` +
  32 `v_fmac_f32`) + 18 LDS + 16 `v_xor` + address math = 293. The **scale promotion is 33 % of the loop** and
  is the only real headroom left (packed-fp32 promotion or accumulating int32 across two blocks when the
  scales allow would recover ~15–20 %). LDS is 18/293 (6 %) — nowhere near the LDS limit — and DRAM is
  49 GB/s of 525 GB/s, so this number is genuinely arithmetic-bound.
* **e (Q8_0 sdot4)**: 17.0 = 58 % of the sdot4 ceiling. Twice the bytes (1.06 B/weight) but one instruction
  per 4 MAC and no unpack, so it beats every 4-bit format that has to unpack.
* **c (IQ4_NL sdot4)**: 10.9 = 37 % of the sdot4 ceiling. The 16-entry codebook costs 2 `v_perm_b32` plus a
  3-op byte blend per 4 nibbles (14 instructions per 8 weights), i.e. ~1.5× the instructions of Q8_0 for
  half the bytes. It is instruction-bound, not memory-bound (23 GB/s achieved).
* **d2 (Q4_0 sdot4)**: 12.2. Masking nibbles to int8 is nearly free, but the Q4_0 bias needs 8·Σa, which is
  8 extra `sdot4` per m per block; it lands between (c) and (e).
* **(a) f16 fdot2**: 11.7 = 83 % of the 14.2 TMAC/s fp16 ceiling — the best-tuned of the fp16 kernels, and
  still 2.6× *slower* than (d1) because it retires only 2 MAC per instruction.
* **(b) expansion fused in the K loop**: 7.0–9.3, and the ISA says exactly why — the 4x8 loop body retires
  **1097 instructions for 512 `v_pk_fma_f16`** (0.93 MAC/instr, 8.6 instr/weight): the magic-add expansion
  (`(w & 0x000F000F) + 0x64006400` + one `v_pk_add_f16`, 3 instructions per half2) plus the per-8-k promote
  costs 2.1 instructions for every FMA it feeds. Variant (b) cannot beat a plain fp16 file (a), and neither
  comes close to (d1): **there is no reason to expand 4-bit weights to fp16 on this GPU.**

## Notes and caveats

* The weight tile is stored `[k4][n]` in global memory so it stages into LDS as a plain copy. A real kernel
  loading GGUF `[n][k]` must transpose on the way in; that cost is in the `reps=1` column (the intercept of
  the fit), not in the compute-bound numbers.
* Each m-block workgroup re-reads the weight tile, so `reps=1` requests `M/MW`× the weight bytes; that is why
  `GB/s` falls as M grows. In a real kernel those re-reads hit L2.
* A general Q4_K/IQ4_XS-style super-block *scale* unpack (6-bit scales per 32 weights) is **not** modelled
  here; the IQ4_NL variant models the codebook only, so (c) is an upper bound for a true IQ4_XS file. The
  direction and the size of that effect is known from `hip/fmtbench` (Q4_K vs Q4_0: +0.19 instr/weight,
  2.7× slower), and it is an extra ~5–10 % of instructions here, not a factor.
* dot8 needs **int4 activations**; sdot4/`c`/`e` need int8. That is a quality decision, not a performance one,
  and the numbers say the arithmetic budget is not what should decide it: every variant is ≥2.6× the target.
* Old note, confirmed here: `v_perm_b32`'s 8-byte window is `{2nd arg bytes 0..3, 1st arg bytes 4..7}`, and
  **the nibble sign-flip mask for int4 operands is `0x88888888`, not `0x08080808`** — `0x08080808` only flips
  the low nibble of each byte and leaves the odd-nibble activations/weights mis-signed. That is the packing
  bug that made `hip/fmtbench`'s dot8 rows fail their numeric check; with `0x88888888` the same path checks
  out exactly (`q4_0 raw dot8` above, max rel. error 1.4e-7 against the decoded-byte reference).
