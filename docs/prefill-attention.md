# Prefill attention: `k_attn_b` rewritten (branch `attn-flash`)

`src/hip_attn.hip` (hand-written, `hip/gen.py` hook `hook_attn`), commits `26cb62e` + `89d631e`. The kernel this
replaces was the mechanical translation of `prefill.metal`'s `k_attn_b`: scalar fp32 end to end, one
thread per (query, key) score, one output dim per thread in the value pass, five barriers per 32-key
block.

Measured on the RX 6800 XT / gfx1030 box, `flock /tmp/inkling-gpu.lock`, `-e INK_VRAM_RESERVE=1073741824`,
best of three, model `Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf`. "old" is the same tree built from the
branch point (`9cd1aaf`), so the only difference between the two binaries is this kernel.

## Schedule

The arithmetic is unchanged (sliding window, causal bound, `kstart`, the relative-bias clip at
`dist < EXT`, the sink subtraction, the zero-logit softmax seed, the 3-heads-per-block grouping, the
`sigmoid(gate)` epilogue). What moved is the order of the fp32 sums: fp16 operand pairs in the score
dot and a shuffle tree for the row max/sum.

| | old | new |
|---|---|---|
| lane owns | one (query, key) score; one output dim | 3 rows (one query position x 3 heads) x 2 keys for the score, 3 rows x 8 output dims for the value pass |
| score dot | `dot(float4, float4)` per 4 dims: 2 LDS 16 B + ~8 converts + 4 FMA | `fdot2` on the fp16 in LDS: per 8 dims 5 `ds_read_b128` + 24 `fdot2` = 1.66 MAC/instr |
| value pass | `p * float(vs[j][tid])`, 1 MAC per 2 LDS + convert | 24 fp32 FMA per key from one `ds_read_b128` of v plus 3 broadcasts of p |
| row max / sum | every thread loops all 24 rows x 32 keys out of LDS, twice per block | 4-step shuffles inside the 16 lanes of a row group, in registers |
| online rescale | 24 accumulators per thread, LDS row stats | in registers, no barrier |
| barriers per 32 keys | 5 | 2 |
| LDS / VGPRs / scratch | 27 KB / 128 / 1176 B | 27 KB / 96 / 0 |

K is staged transposed, `[dim unit][key ^ (unit & 7)]`, so both the staging writes and the score reads
are bank-conflict free; V stays `[key][dim unit]`, which is what the value pass wants.

## Attention time and throughput

TMAC/s counts `2 * NH * HD * (valid (query, key) pairs)` summed over the 48 layer executions (24
physical layers, `N_PASS=3`); with 40 of the 48 slots sliding-window (`window = EXT = 1024`) and 8
full.

`prof_pf` isolates each kernel class against an all-kernels-skipped baseline, one prefill chunk at
`p0 = 0`:

| chunk | prefill chunk | `k_attn_b` | share | TMAC/s |
|---|---:|---:|---:|---:|
| 864 tok, old | 1935.2 ms | **436.72 ms** | 22.6% | 0.25 |
| 864 tok, new | 1560.3 ms | **99.45 ms** | 6.4% | 1.11 |
| 1312 tok, old | 3063.4 ms | **899.98 ms** | 29.4% | 0.28 |
| 1312 tok, new | 2421.2 ms | **195.65 ms** | 8.1% | 1.27 |

**4.4x at 864 tokens, 4.6x at 1312 tokens**; the other classes are unchanged within run-to-run noise
(qkv 263.5 -> 257.0, wo 93.0 -> 91.2, moe_gu 763.4 -> 752.9, moe_down 359.0 -> 324.8 at 864 tokens).

In situ (`bench`, 878- and 1334-token prompts, 8 decode tokens, `--effort none`), attention time as
`full - INK_SKIP=8`:

| prompt | chunk | prefill old | prefill new | attention old | attention new | speedup |
|---|---:|---:|---:|---:|---:|---:|
| 878 tok | 512 | 399.8 tok/s | 494.4 tok/s | 624 ms | 168 ms | 3.7x |
| 878 tok | 1024 | 446.0 | 554.5 | 476.5 ms | 90.7 ms | 5.3x |
| 878 tok | 2048 | 445.6 | 553.8 | 479.3 ms | 92.6 ms | 5.2x |
| 1334 tok | 512 | 371.2 | 484.9 | 1201 ms | 379 ms | 3.2x |
| 1334 tok | 1024 | 396.3 | 526.6 | 1132 ms | 295 ms | 3.8x |
| 1334 tok | 2048 | 412.3 | 570.5 | 1067 ms | 209 ms | 5.1x |

The no-attention baseline is data-dependent (skipping attention changes MoE routing, so the GEMMs
that follow do slightly different work: 588.5 vs 588.2 tok/s at 878/chunk 1024, but 558.6 vs 546.1 at
chunk 512), which is why the isolated numbers above are the ones to trust for the absolute ms, and why
the chunk-512 speedup reads low. Decode is unchanged (54.4-54.9 tok/s at 878 tokens).

Kernel level, `hip/gemmtest/attntest.hip` at T=512 (64 query tiles x 8 kv groups, full causal):
3.57-4.35 ms -> 0.34-0.70 ms, 0.19-0.23 -> 1.15-2.37 TMAC/s depending on what else is on the card.

## Correctness

`hip/gemmtest/attntest.hip`: tiny buffers, the replaced kernel kept verbatim as `k_attn_b_ref`, plus a
double-precision reference of the same bytes (fp16-rounded q, K/V as stored, fp32 rel-bias, sink,
zero-logit seed, `sigmoid(gate)`). Five cases: full causal, a window narrower than the tile, `p0 > 0`
with a non-zero `kpos0` (the sliding-window scratch), a partial last tile (`nq < AQT`), and a window
wider than a tile with an odd token count.

| case | new vs old | old vs fp64 | new vs fp64 | argmax rows differing |
|---|---:|---:|---:|---:|
| full causal, T=64 | 5.9e-6 | 3.6e-6 | 4.1e-6 | 0 / 1536 |
| window 16, T=64 | 4.1e-6 | 2.4e-6 | 3.4e-6 | 0 / 1536 |
| p0=100, window 24, kpos0=68 | 3.7e-6 | 3.0e-6 | 3.3e-6 | 0 / 960 |
| partial tile, T=13 | 2.6e-6 | 1.8e-6 | 2.5e-6 | 0 / 312 |
| window 35, T=96 | 4.4e-6 | 3.5e-6 | 5.0e-6 | 0 / 2304 |

Model gates: both prompts of `ref/iq4xs-gate.md` byte-identical, default and `INK_STRICT_PARITY=1`,
`INK_CHECK=1` clean, and the 1334-token prompt gives the same 16 greedy tokens on both binaries.

**One long-context gate moves.** Not part of the reference gate set, reported because the rule is to
name it: 878-token prompt, 16 greedy tokens,

    old: The user pasted a long repeated sentence: "The quick brown
    new: The user has pasted a long repetition of the pangram "The

first divergence at token 3 ("pasted" vs "has"); the 1334-token prompt is identical, and the top-1
logit of the first step is the same token in both (200001). Cause, measured: the kernel-level
differential above bounds what this change does to the attention output at 5.9e-6 relative, of the same
order as either kernel's own distance to the fp64 reference (2.5e-6..5.0e-6). First-step top-8 logits
on the 878-token prompt move in the tail (200006: 4.25 -> 5.36, 121811: -0.65 -> -0.23) while the top-1
moves by 0.02 - the discrete MoE routing of 8-of-128 experts amplifying a 1e-6 reassociation, which is
the same effect the prefill-GEMM commit reported. No reference text was re-baselined.

## Regeneration

`python3 hip/gen.py src/kernels.hip src/kernels_meta.txt src/kernels.metal src/prefill.metal` before
and after the commit leaves `git diff src/kernels.hip src/kernels_meta.txt` empty. The hook stops
generation by name if the Metal kernel's mask, `kstart`, rel-bias clip, sink, softmax seed or epilogue
change, or if `k_attn_b_impl`'s signature moves.

## Not done

* 64-key stages: `ks` + `vs` would be 32 KB by themselves and `qs` + `ss` + `rs` another 11 KB, past the
  32 KB static-LDS limit for a workgroup, so it needs dynamic shared memory. With attention down to 6-8%
  of the chunk it was not worth the risk.
* fp16 `p` in the value pass (which would let `fdot2` do the `p * v` too, 2 MAC/instr instead of 1):
  it would round the softmax weights to fp16. Not needed once the pass was register blocked.
* A full unroll of the 16-unit score loop spills 1176 B/lane to scratch and costs 2.7x; the file keeps
  `#pragma unroll 4` with a comment.
