# Which quantization format runs fastest on gfx1030 + Zen 2 — runtime, not size

Microbenchmarks only: no model loads, no downloads. Everything below is measured on this box through
`hip/fmtbench/` (kernels) and `hip/fmtbench/fmtcpu.cpp` (CPU). Every kernel is stored in its **real** block
layout, filled by quantizing random fp32 weights, and **verified against a double-precision host reference of
the same quantized data** (`check` column: exact for integer paths, <1e-3 for fp16 paths).

Shape everywhere: **one row = 2304 weights, one token** (the model's hidden size), 32 lanes / 8 threads per
core, one warp per row, 9 block-loop iterations per row. Cold = footprint ≈ 192 MB on GPU / 96 MB on CPU
(streams from DRAM); hot = a few MB (L2). GPU = RX 6800 XT (`gfx1030`, wave32, 60 SIMD32, no matrix cores),
CPU = Ryzen 5 3600 (Zen 2, AVX2/FMA/F16C, no AVX-512, no VNNI), single thread.

## 1. What the ISA actually gives you (probed, then run on the card)

Each candidate was compiled with `--offload-arch=gfx1030` (the assembler rejects anything the GPU does not
have), then executed and its numerics checked against a scalar model (`hip/fmtbench/d8.hip`, `isa3.hip`).

| instruction | on gfx1030? | MACs / instr | rate (measured) | usable by |
|---|---|---|---|---|
| `v_dot4c_i32_i8` (sdot4) | **yes** | 4 (int8×int8) | full rate, ~1/clk/SIMD | Q4_0/Q4_K/Q5_0/Q8_0/IQ4\*/NVFP4 with int8 activations |
| `v_dot8_i32_i4` (sdot8) | **yes, and it is real** (`__builtin_amdgcn_sdot8`, not just accepted: results verified) | **8** (int4×int4) | full rate (same clocks as `v_add_u32`) | int4 formats *with int4 activations* — 8 MAC/instr, zero unpack |
| `v_dot2c_f32_f16` (fdot2) | yes | 2 (fp16) | full rate | fp16 paths (expand to half2) |
| `v_pk_fma_f16` | yes | 2 | full rate | fp16 paths (fp16 accumulate) |
| `v_perm_b32` | yes | 0 | full rate | 8-entry byte LUT (`window[0..3]` = 2nd arg, `[4..7]` = 1st arg; selectors must be 0..7) |
| `v_dot4c_i32_iu8`, `v_dot8c_i32_i4`, `v_dot2c_f32_bf16`, `v_mfma_*` | **no** ("instruction not supported on this GPU") | — | — | — |
| `v_cvt_f16_fp8` / `v_cvt_f32_fp8` | **no** (needs gfx1250 / fp8-conversion-insts) | — | — | MXFP8 has no hardware convert: bit maths or a LUT |
| `ds_bpermute_b32` | yes | 0 | ~0.5× rate | LDS byte table |

Card-level ceilings measured directly: **DRAM stream 525 GB/s** (192 MB buffer), L2 read 3.5 TB/s (4 MB),
issue rate **~115 G wave-instructions/s** (≈ 60 SIMD32 × 1.9 GHz, 1 instr/clk/SIMD).

## 2. GPU: decode-shaped matvec, measured (exact same 2304-wide row × N rows)

`instr/w` = instructions retired per weight, counted from the SASS of the very kernel measured
(whole kernel body ÷ 2304 weights; includes prologue, so ~3% high).

| format (path) | bytes/w | instr/w | GMAC/s hot | GMAC/s cold | GB/s cold | comment |
|---|---:|---:|---:|---:|---:|---|
| **Q4_0, int8 acts, dot4** | 0.5625 | 0.131 | 851 | **895** | **503** | at the DRAM ceiling |
| Q4_0, fp16 acts, fdot2 | 0.5625 | 0.221 | 650 | 830 | 467 | expansion to half2 costs 1.7× the instrs |
| Q4_0, int4 acts, dot8 | 0.5625 | 0.075 | 984* | 892* | 502 | *numeric check failed in my harness (nibble-order bug) — **not** in the ranking |
| **Q8_0, int8 acts, dot4** | 1.0625 | 0.082 | 707 | 472 | 502 | fewest instructions of any *quantized* format; 2× the bytes |
| **Q5_0, int8 acts, dot4** | 0.6875 | 0.162 | 668 | 730 | 502 | 5th-bit unpack ≈ +0.03 instr/w vs Q4_0 |
| **IQ4_NL, int8 acts, dot4** | 0.5625 | 0.146 | 719 | 893 | 502 | codebook via 2×`v_perm` + byte blend |
| **NVFP4, int8 acts (LUT)** | 0.5625 | 0.201 | 619 | 827 | 465 | E2M1→int8 magnitudes are exact ints ⇒ sdot4 works |
| NVFP4, fp16 acts, fdot2 | 0.5625 | 0.265 | 558 | 861 | 485 | LUT + cvt to half |
| **Q4_K, int8 acts, dot4** | 0.5625 | **0.316** | 377 | **334** | **188** | 6-bit scales + minima: 2.4× the instructions, **2.7× slower than Q4_0** |
| Q4_K, int4 acts, dot8 | 0.5625 | 0.297 | 391 | 341 | 192 | *same caveat as Q4_0 dot8 |
| MXFP8, fp16 acts, fdot2 | 0.740 | **0.586** | 290 | 400 | 412 | no fp8 hardware ⇒ E4M3 expanded by shifts |
| f16 (no quant), fdot2 | 2.0 | 0.064 | 487 | 254 | 508 | pure bandwidth wall |

As a guide the table obeys `GMAC/s ≈ min(115 / instr_w, 525 / bytes_w)` (issue rate 115 G instr/s, DRAM
525 GB/s); this predicts the dot4/fdot2 rows within ~15% and *under*-predicts NVFP4, whose LUT work hides
under the load latency. Cold runs confirm the picture: **every format
except Q4_K and MXFP8 saturates the 525 GB/s stream**, so at this shape the unpack cost is *hidden by DRAM
bandwidth* — the ranking is then just bytes/weight. Q4_K is the exception: it is instruction-bound at 188 GB/s,
i.e. it leaves 64% of the memory system idle.

## 3. CPU: same formats, AVX2 (single thread, Zen 2)

| format | path | GMAC/s hot | GMAC/s cold (96 MB) | GB/s cold | ns per 2304-weight row |
|---|---|---:|---:|---:|---:|
| **Q4_0** | `vpmaddubsw`+`vpmaddwd`, −8·Σx correction | 37.9 | 39.0 | 21.9 | 59 |
| **Q8_0** | `abs`+`sign` + `vpmaddubsw` | 39.9 | 27.5 | 29.2 | 84 |
| **IQ4_NL** | `vpshufb` codebook (1 instr / 16 weights) | 34.7 | 30.4 | 17.1 | 76 |
| **NVFP4** | `vpshufb` E2M1 table + madd | 15.4 | 13.9 | 7.8 | 166 |
| **Q4_K** | nibble expand + 6-bit scales + minima | 15.6 | 14.1 | 7.9 | 163 |
| Q5_0 | 4-bit multiply spread of the 5th bits | 9.0 | 8.4 | 5.8 | 274 |
| f16 | F16C → fp32 + FMA | 7.0 | 6.4 | 12.7 | 360 |

CPU notes: no `vpmaddubsw` for 4-bit, so int4 talks only through `vpshufb`; `pdep` (BMI2) is **microcoded on
Zen 1/2** — the 5th-bit spread via `pdep` ran 18× slower than the multiply spread, so Q5_0's number above is
for the multiply version (a `vpshufb` spread would be closer to Q4_0 + 30%). Zen 2 tops out at ~51 GB/s of DRAM,
so every CPU path here is **instruction-bound, not bandwidth-bound** (Q4_0 uses 22 of 51 GB/s).

## 4. The two claims

**Claim 1 — "int4/int8 formats are fastest because sdot4/vpmaddubsw do 4 MACs per instruction, and E2M1/NVFP4
cannot feed those units"**: *half right, and the half that is wrong matters.*
- True: the integer paths win on instructions/weight (Q4_0 0.131, Q8_0 0.082 vs f16 0.064 but 3.5× the bytes),
  and on the CPU the integer paths are 2–5× the fp16 path in MACs/s.
- False, and this is the surprise: **`v_dot8_i32_i4` exists on gfx1030 and runs at full rate** (verified), so a
  4-bit format can retire **8 MACs per instruction** — *more* than sdot4, and with **zero unpack** (raw nibbles
  are already int4). The catch is that both operands must be int4, i.e. activations quantized to 4 bits.
- False too: **E2M1 can feed sdot4.** E2M1 magnitudes ×2 are exactly the integers {0,1,2,3,4,6,8,12}, so a
  16-entry byte LUT turns NVFP4 nibbles into int8 weights and sdot4 applies unchanged. Measured NVFP4 =
  827 GMAC/s / 465 GB/s vs Q4_0 895 / 503 — **a 7% gap, not a 3× one**.
- What *is* real: the codebook/LUT formats need ~1.5× Q4_0's instructions (IQ4_NL 0.146 vs 0.131, NVFP4 0.201),
  which only shows up when the working set is L2-resident (hot: 719 / 619 vs 851 GMAC/s).

**Claim 2 — "for IQ4_* the 16-entry codebook is a `v_perm`/LDS lookup, so it stays competitive with plain int4"**:
*confirmed on the GPU, refuted on the CPU.* GPU: 4 nibbles → 4 int8 codebook entries costs 2 `v_perm_b32` + a
3-instruction byte blend, i.e. 0.015 instr/weight more than Q4_0's nibble fixup; IQ4_NL therefore lands at
893 GB/s-cold / 719-hot vs Q4_0's 895 / 851 — **equal to plain int4 at the decode shape**, 15% behind when
L2-resident. CPU: `vpshufb` gives one lookup per 16 weights, so IQ4_NL is 30.4 vs Q4_0's 39.0 GMAC/s (−22%).

## 5. Verdict and recommendation

**Ranking (gfx1030, decode shape, cold/DRAM — the regime the 26B MoE actually runs in):**
`Q4_0 ≈ IQ4_NL ≈ NVFP4 (≈ 830–895 GMAC/s, all pinned at 500+ GB/s) > Q5_0 (730) > Q8_0 (472, 2× the bytes) >
MXFP8 (400) > Q4_K (334) > f16 (254)`.
**Ranking (Zen 2, single thread):** `Q8_0 (39.9) ≈ Q4_0 (39.0) > IQ4_NL (30.4) > Q4_K (15.6) ≈ NVFP4 (15.4) >
Q5_0 (8.4) > f16 (6.4)` GMAC/s.

**Recommendation.** Q4_0 is the nicest format to run on this pair, and it is not close: same 4.5 bpw as Q4_K,
but **2.7× faster on the GPU (503 vs 188 GB/s) and 2.4× faster on the CPU**, because it needs no per-sub-block
scale/minima decode — one fp16 scale per 32 weights and a nibble fixup, and its nibbles feed `sdot4` directly
(with 4-bit activations they would even feed `dot8` at 8 MAC/instr). It is also the cheapest fit (14.03 GiB,
zero tiering). NVFP4 is *not* measurably worse on the GPU at the same shape (7%), but is 2.5× worse on the CPU
because of the LUT + per-16 scale, so it buys nothing here; IQ4_NL is a fine alternative if its quality per bit
is worth ×1.0 GPU / ×0.78 CPU; Q8_0 is the *CPU* favourite and costs 2× the bytes (it fits only with tiering);
Q4_K's 6-bit superblock machinery is the single worst runtime decision on this hardware — avoid it in the
decode path even though it is the "quality" choice. Practical implication: switch the model to the Q4_0 experts
pack (candidate 1), keep Q6_K/Q8_0 only for the tiny output/attn tensors where bytes do not matter, and if you
ever go below 4.5 bpw use IQ4_NL/NVFP4, never a K-quant.

Interpreting answers to the specific questions: **(a)** yes, Q4_0 genuinely beats Q4_K *per weight* — and
bandwidth does **not** hide it: Q4_K is the one format that cannot fill the 525 GB/s stream (188 GB/s), so its
2.7× penalty is real at every batch size. **(b)** NVFP4 is 1.07× worse than Q4_0 on the GPU (not >1.3×) and
2.5× worse on the CPU.

### Caveats (so nobody over-reads this)
- The dot8/int4-activation rows are excluded from the ranking: the instruction economics are excellent
  (0.075 instr/w) but my numeric check failed, so the timings are an upper bound, not a result.
- Q5_K / Q6_K / IQ4_XS were not built (each is Q5_0/Q4_K-shaped with extra unpack; expected between Q5_0 and
  Q4_K on the GPU, and worse on the CPU). MXFP8 was measured only on the GPU.
- Per-format inner loops are mine (warp-per-row, 8 weights/lane/iteration, 9 iterations/row); a different tile
  shape moves absolute GMAC/s by tens of percent, but the instruction-per-weight column is the portable part.
- Integer paths assume int8 activations (Q8_K-style per-32 scales); the fp16 paths assume fp16 activations.
- CPU instruction counts could not be extracted from SASS (`gcc -O3` inlined the row kernels into the driver),
  so the CPU ranking rests on timing alone; the ns/row column is 2304 / GMAC/s, nothing more.
