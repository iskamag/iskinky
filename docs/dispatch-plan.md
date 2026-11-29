# Decode dispatch notes: what is one launch and why

Measured with `rocprofv3 --kernel-trace --summary` on a 32-token greedy run (chunk 1024), 30 decode steps
averaged, default configuration. Per token: **~200 `k_mv` launches (199 in the trace below), 48 `k_moe_gu`,
48 `k_moe_down`, 97 `k_mix`**, 15.15 ms of GPU time against ~19.6 ms wall (50.8 tok/s).

## `k_mv` (5.6 ms/token) by launch shape

| blocks | calls/token | avg | ms/token | what it is | GB/s |
|---|---|---|---|---|---|
| 1075 | 41.6 | 45.9 us | 1.91 | `qkv` (6 segments, 11.75 MB) | 257 |
| 1083 | 8.3 | 46.5 us | 0.39 | `qkv` with the two conv-projection segments | 258 |
| 288 | 50.0 | 21.5 us | 1.08 | `wo` (4 MB) | 187 |
| 6282 | 1.0 | 925 us | 0.96 | `lm_head` (380 MB, Q6_K) | 395 |
| 16 | 50.0 | 12.9 us | 0.65 | router (`ffn_gate_inp`, 128 rows, bf16) | 46 |
| 24 / 8 | 25 / 25 | 14.1 / 10.3 us | 0.61 | `ctrl_dec`'s controller down-projections (64 rows x 1-3 jobs, bf16) | 42-59 |

The two hot segments are cold-weight reads: each layer's `qkv`/`wo` weights are evicted between layers by
the MoE's 46 MB and `lm_head`'s 380 MB, and 11.75 MB / 4 MB is too short a burst to reach peak. `lm_head`
streams 380 MB consecutively and does reach 395 GB/s. Rows per wave are per segment (`Seg.pad0`): 2 for
everything below 16384 rows, 8 for `lm_head`; 1 row/wave was measured *slower* (a wave then has a single
weight load in flight per superblock) and so was 4 and 16.

## Why `k_mix` is still one launch per job (do not re-open)

`k_mix` is 97 launches x 14.2 us = 1.43 ms/token, and it looks like easy fusion material. It is not:

* **It needs a whole 768-thread workgroup.** `k_mix_impl` strides with `tid + k * 768` and reduces through
  `__shared__ float part[24][32]` summed over 24 warps, because a job has three threadgroup-barrier
  reductions (the six depth-mix weights, the per-query attention over them, and the output RMS scale). Those
  barriers cannot span workgroups, so a job cannot be widened or split, and any launch that hosts one must be
  768 threads per block.
* **The consumer is not always the next `k_mv`.** Of the 48 FFN mixes, 36 are followed by `ctrl_dec` (the
  loop layers), whose `CtrlJob.u_off` is the mix's output; only the 12 non-loop executions have the router
  directly after it. Same for the attention mix: 36 feed `ctrl_dec`, 12 feed `qkv`. So at most 24 of the 97
  mixes could be folded into the following matvec.
* **Folding costs more than the launch it saves.** The router runs at 13.0 us for its 128 rows in 16 blocks
  of 128 threads; as one 768-thread block (what a mixed launch forces) the same rows take ~31 us (measured:
  11.6 us for 48 of them). So a folded `mix + router` launch is ~45 us against 14.2 + 13.0 + a ~6 us
  inter-kernel gap = 33 us today: **+12 us per pair**, on 12 pairs.
* A device-scope spin-wait variant (block 0 mixes, the other blocks wait) was rejected on risk: a hung
  kernel takes the desktop session down on this box, and the measured upside is a few tenths of a
  millisecond.

## Why the router is not batched across executions

Its input is the same execution's FFN mix (or `ctrl_dec`'s output), which in turn depends on the previous
execution's expert output: the 48 layer executions of a token are strictly serial. There is no window in
which two routers are ready at once, so "one collector launch for all 48 routers" has nothing to collect.

What is left in that class is dispatch floor: 12.9 us per router launch of which ~10 us is launch and ramp
(its 0.59 MB of weights is ~3 us of DRAM at peak). The fix is fewer dispatches overall, which is an engine
change and is being done by cpu-moe (split-K floor, fusing `k_attn_combine`, wider ctrl grid).
