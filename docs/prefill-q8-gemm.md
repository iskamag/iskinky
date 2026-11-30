# Fused int8 prefill GEMM port (k_gemm_q / k_moe_gemm_q) — landed, opt-in, not yet a win

Companion to `docs/iq4-xs-kernels.md`. Sources: `src/hip_gemm.hip` (kernels), `src/engine.rs`
(plumbing), `hip/gemmtest/iq4test.hip` (tiny-buffer validation), `hip/prefillbench/` (the ceilings).

## What is there

| piece | what it does |
|---|---|
| `k_quant8` | f32 rows -> int8 + one f32 scale per 32 values (d = max/127, round-to-nearest), same q8_1-style quantisation the decode dots use |
| `k_gemm_q` | dense GEMM, 4-bit (IQ4_XS/IQ4_NL) and Q8_0 weights expanded to int8 through the 16-entry codebook, `sdot4` inner loop |
| `k_moe_gemm_q` | expert GEMM (gate+up with the SiTU epilogue, and down), same tile geometry and ABI as `k_moe_gemm` |
| engine | `gemm()` splits a segment list into int8-able (`T_Q8_0/T_IQ4_NL/T_IQ4_XS`, full-K row, no split input) and the rest, so bf16/Q4_K/split-input segments keep the fp16 kernel in the same batch; `moe()` quantises the FFN input, runs gate+up, quantises the SiTU tile, runs down |

Tile/schedule (deliberately the same as the fp16 kernels so the outputs and the tile lists are
interchangeable): 64 rows x 32 tokens per block, 128 threads, 8 rows x 2 tokens per thread, LDS holds int8
weights and int8 activations with 64-byte rows swizzled in 8-byte groups (a wave reads 8 distinct groups =
no bank conflict) plus the per-32-block scales; the inner loop is one `sdot4` per 4 k (4 MAC/instr) with the
int32 block sum scaled once per 32 k.

## Flags

* `INK_PF_Q8=1` — turn the fused path on. **It is opt-in, not the default**: int8 activations shift the
  top-1 logit from 41.86 to 41.52 on `The capital of France is` and one default-mode run produced a
  different continuation, i.e. it is not gate-safe. Same call as the decode side's `INK_DN_I8`.
* `INK_PF_DEQ=1` — explicit no-op (the exact deq16 path is the default). Kept so a script can pin it.

## Validation (this build)

`hip/gemmtest/iq4test.hip` (tiny buffers, double references of the same packed bytes):

    k_gemm_q type 8 / 20 / 23                      9.5e-08 / 1.2e-07 / 1.1e-07   ok
    k_moe_gemm_q down type 20 cnt 5                2.1e-07                        ok
    k_moe_gemm_q down type 8  cnt 32               2.5e-07                        ok
    k_moe_gemm_q gate+up+SiTU type 23 cnt 5/32     1.5e-05 / 2.0e-05              ok

Engine: `INK_CHECK=1` clean with `INK_PF_Q8=1`; all four greedy gates (both prompts x default /
`INK_STRICT_PARITY=1`) match `ref/iq4xs-gate.md` on the default path. Build/run commands are the ones in
`docs/iq4-xs-kernels.md`.

## Numbers (1333-token prompt, chunk sweep, same build, `flock`, 32 decode tokens)

| chunk | deq16 (default) | int8 (`INK_PF_Q8=1`) | int8/deq16 |
|---:|---:|---:|---:|
| 256 | **305.9 tok/s** | 125.2 | 0.41 |
| 512 | **370.0** | 154.1 | 0.42 |
| 1024 | **356.8** | 168.5 | 0.47 |

Decode is unchanged (59.2-60.1 tok/s both paths). Raw log: `docs/prefill-q8-bench.log`.

## Why it is slower, and what to fix before it can be a win

The kernels themselves are fine (validated, and `hip/prefillbench` puts this exact schedule at 10.9 TMAC/s
compute-bound), so the loss is all *outside* the inner loop:

1. **`k_quant8` is uncoalesced.** One thread owns a whole 32-value block, so each of its 32 load
   instructions touches 32 different 128-byte lines (32x amplification; only the L1 saves it). Give the wave
   consecutive elements and reduce `amax` with shuffles, or quantise inside the GEMM's staging.
2. **The MoE branch re-quantises the whole intermediate slab every layer**: `n*TOPK x FF` values (49 MB at
   chunk 1333) for the down GEMM, plus `t*E` for gate+up. That is pure extra traffic the fp16 path does not
   pay, and at 48 layer executions per token it dominates.
3. Only then does the per-tile staging cost matter (128 codebook expansions per 64-k step, amortised over
   `cnt` live assignments — small tiles pay it for few tokens).

Next levers, in order: coalesced/vectorised quantiser or fold the quantisation into the staging of the
*consuming* GEMM (removes item 2 entirely for gate+up by quantising once per chunk in the prefill loop
rather than per layer); then per-16 activation scales, which both halves the error (closer to llama.cpp's
Q8_K, which is what the reference gate text was produced with) and may make the path gate-safe; then rocprof
per kernel (`moe_gu`/`moe_down`/`qkv`/`attn`/`wo`) once the quantiser stops dominating.

## Corrected chunk sweep (877-token prompt, this build, `flock`, 32 decode tokens, ctx 2048)

| chunk | deq16 (default) | int8 (`INK_PF_Q8=1`) |
|---:|---:|---:|
| 256 | 335.5 tok/s | 128.0 |
| 512 | 398.7 | 158.3 |
| 1024 | **445.2** | 180.3 |
| 2048 | 444.6 | 180.1 |

The plateau starts at **chunk 1024** (1024 and 2048 agree to 0.1%, and both match the audited clean
baseline of 444.1/444.7), so there is no attention crossover yet at 878 tokens: the T^2 attention cost is
still offset by GEMM efficiency up to 1024 and flat after it. At 1333 tokens the same build gives 356.8
tok/s at chunk 1024, i.e. attention *is* visible once the prompt grows — that is where the next work is.
`docs/prefill-q8-bench-878.log`.

**Lesson for anyone revisiting the int8 path (kept, do not re-litigate):** activation quantisation only pays
if it happens once per matmul and coalesced -- K=2304 activations feed N=2304 outputs, so it should cost
~0.04% of the MACs. A separate pass over a 49 MB intermediate slab per layer, with 32x line amplification,
spends more bandwidth than the GEMM saves. It is also not gate-safe: top-1 logit 41.86 -> 41.52.
