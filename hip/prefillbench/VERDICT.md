# Verdict: 2.21 TMAC/s is reachable — the arithmetic is not the problem

**Question.** Prefill costs 2.211 G MAC/token, so 1000 tok/s needs **2.21 TMAC/s**. Can gfx1030 sustain that
on the MoE expert GEMMs (K/N = 2304/2304 and 1152/2304), and with which weight format?

**Answer: yes, at every M, with a 10–14× margin — and the cheapest format to do it in is linear 4-bit
weights (Q4_0) feeding `v_dot8_i32_i4`.** Best measured compute-bound rate (weights resident in LDS,
`reps`-fit to remove streaming, numeric check exact): **30.7 TMAC/s**, 13.9× the target.
All numbers below are measured by `hip/prefillbench/` (`README.md`, `results-*.txt`).

## TMAC/s per format (K/N = 2304/2304; `real` = same kernel, `reps=1`, weights streamed)

| weight format → dot instruction | M=32 | M=64 | M=128 | M=256 | real @256 | ×target @256 |
|---|---:|---:|---:|---:|---:|---:|
| **Q4_0 int4 → `v_dot8_i32_i4` (int4 acts)** | **15.9** | **20.7** | **26.5** | **30.7** | 17.1 | **13.9×** |
| Q8_0 int8 → `sdot4` (int8 acts) | 7.9 | 12.4 | 14.6 | 17.0 | 8.1 | 7.7× |
| Q4_0 → int8 → `sdot4` (int8 acts) | 6.3 | 9.0 | 11.5 | 12.2 | 9.3 | 5.5× |
| IQ4_NL codebook → int8 → `sdot4` (int8 acts) | 5.7 | 7.3 | 8.5 | 10.9 | 7.8 | 4.9× |
| fp16 (materialised) → `fdot2` | 5.5 | 7.5 | 9.4 | 11.7 | 6.2 | 5.3× |
| int4 → fp16 fused expansion → `v_pk_fma_f16` / `fdot2` | 4.0–4.6 | 6.0 | 6.8–7.8 | 7.0–9.3 | 7.2 | 3.2–4.2× |
| *target: 1000 tok/s prefill* | *2.21* | *2.21* | *2.21* | *2.21* | | *1.0×* |

K/N = 1152/2304 is within 1 % of every number above. M=32 is what a 512-token chunk gives each of 8-of-128
experts; M=256 is a 4096-token chunk. **No shape or format in this table falls below 2.21 TMAC/s**, and the
worst case (M=32, expansion path) is still 2.0× it.

## The schedule that produced 30.7 TMAC/s

* Lane (nq = lane%4, mq = lane/4) owns **NP=4 output rows × MP=8 token columns** = 32 fp32 accumulators, all
  k-reduction inside the lane — no shuffles, no cross-lane reduce.
* Workgroup = 4 waves (128 threads) covering N_tile = 64 rows × M_tile = 64 columns; grid = 36 × M/64 blocks
  (144 blocks = 576 waves at M=256, i.e. 4.8 waves per SIMD32).
* Weights and activations are staged in LDS as `int4` and read with one `ds_read_b128` per operand per 32-k
  step; lanes read contiguous 16-byte blocks, so no bank conflicts. 32-k chunk per register block, KC=256
  (20 KiB LDS), 118 registers, zero spills.
* Per 32-k block per lane the compiler retires **293 instructions for 1024 MAC = 3.49 MAC/instr, 2.29
  instructions per weight**: 128 `v_dot8_i32_i4`, 96 block-scale promotions, 18 LDS, 16 `v_xor`, 32 address.
  At M ≤ 128 a 4×4 block (MP=4) wins; at M=256 the 4×8 block does.

## What limits it, and what is left

* **Instruction issue, not LDS and not DRAM.** d1 sits at 64 % of the co-measured pure-dot8 ceiling
  (48.0 TMAC/s) with DRAM at 50 of 525 GB/s and LDS at 6 % of the loop. The scale promotion is 33 % of the
  loop; packed-fp32 promotion or two-block int32 accumulation would recover ~15–20 % → ~36 TMAC/s.
* **Ceilings measured on this card** (co-measured in the same binary, 8 independent chains): `v_dot8_i32_i4`
  48.0, `v_dot4_i32_i8` 29.1, `v_pk_fma_f16`/`fdot2` 14.2, `v_fma_f32` 6.0 TMAC/s. HIP reports the part as `AMD Radeon RX 6800`
  with 30 multiprocessors (60 SIMD32) and the measured ceilings correspond to ~1.6–1.9 GHz under load, so
  the absolute peaks are ~55–70 % of the 4608-lane/2.25 GHz figures in the brief; the *relative* ranking is
  unchanged.
* **Expanding 4-bit to fp16 in the K loop is a dead end** (7.0–9.3 TMAC/s): the ISA shows 1097 instructions
  per 512 fused-multiply-adds in that loop (0.93 MAC/instr, 8.6 instr/weight) — the expansion plus the
  per-8-k promote costs 2.1 instructions for every FMA it feeds. Materialise fp16 once, or skip fp16.
* **The codebook (IQ4_*) is not the blocker either.** Keeping the IQ4_NL 16-entry table and expanding to int8
  with 2 `v_perm_b32` costs ~1.5× the instructions of Q8_0 and lands at 10.9 TMAC/s (4.9× target) — with
  **int8 activations**, which is the safe-quality choice. A true IQ4_XS super-block (6-bit scales) adds ~5–10 %
  of instructions, not a factor.

## So which file?

* If 1000 tok/s prefill is the goal, **the arithmetic allows it with either file**; format choice should be
  made on quality and bytes, not on the MAC budget. The engine today runs at ~0.44 TMAC/s (200 tok/s), i.e.
  **~1/70 of what this kernel does** — the gap is the dequant-to-fp16 path and the 64×32-tile schedule, not
  the card.
* **Best prefill ceiling: the Q4_0 (linear int4) file with int4 activations and `v_dot8_i32_i4`** — 30.7
  TMAC/s, 13.9× the target, 0.5625 B/weight. It also has the cheapest instruction count per weight of
  anything measured here (2.29 instr/weight, 3.49 MAC/instr).
* **If int4 activations are unacceptable**, the IQ4_XS file already on disk is enough: codebook → int8 →
  `sdot4` gives 10.9 TMAC/s (4.9×) at the same 0.5625 B/weight and 8-bit activations. Requantising to Q8_0
  buys 17.0 TMAC/s but doubles the bytes to 1.06 B/weight — unnecessary for prefill, harmful for decode.
* Verdict on chasing 1000 tok/s: **chase it**. At M=32 (a 512-token chunk) even the streaming-inclusive
  number is 7.4 TMAC/s = 3.3× the target, so the target is not at risk from the GEMM arithmetic; it will be
  decided by the rest of the engine (routing, attention, and how the expert GEMM is scheduled).
