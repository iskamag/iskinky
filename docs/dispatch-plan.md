# Decode step: the small kernels (investigation, no code changed)

Profiled with `rocprofv3 --kernel-trace` on HEAD `57506ee`, `bench -p "The quick brown fox..."x8 -n 16 -c 2048`,
`INK_CPU_MOE=0` (so all 24 layers' experts are on the GPU). The trace holds 24 decode steps (k_attn = 48 x 24).
Wall time 23.4 ms/token; the kernels below sum to 20.3 ms, so ~3.1 ms is inter-dispatch gap + host work.

| kernel | calls/token | us/call | ms/token | waves per dispatch | bytes touched | achieved |
|---|---:|---:|---:|---|---:|---:|
| k_moe_gu | 48 | 150.8 | 7.24 | 288 blocks x 4 waves (36864 wi) | 23.9 MB (tiered half over PCIe) | 19-160 GB/s |
| k_mv | 193 | 27.8 | 5.37 | 8..215 blocks | 1.5 GB/token total | ~130 GB/s |
| k_moe_down | 48 | 92.8 | 4.45 | 144 blocks x 4 (18432 wi) | 22.6 MB | 24-240 GB/s |
| **k_mix** | **97** | **14.2** | **1.38** | **1-2 blocks of 768 threads = 24-48 waves on 1-2 CUs (1.7-3.3% of the card)** | **63-90 KB per job** | **4-6 GB/s** |
| **k_attn** | **48** | **16.3** | **0.78** | **3-5 splits x 8 kv heads x 128 thr = 24-40 blocks of 4 waves (40-66% of CUs)** | **0.5-0.7 MB (K+V fp16)** | **33-44 GB/s** |
| **k_ctrl_apply** | **48** | **14.2** | **0.68** | **72 blocks (E/32) x 8 waves, 1-3 jobs in grid.y (all CUs, ~2.4 waves/CU)** | **0.62 MB/job (2 x 295 KB bf16 gain/forget + u/m/out)** | **44 GB/s (1 job), 131 GB/s (3)** |
| k_attn_combine | 48 | 4.3 | 0.21 | 24 blocks x 4 waves | 9 KB/head partial | 80 GB/s |
| k_moe_route / k_topk | 4 | 11.6 | 0.05 | 8 blocks | small | - |
| k_state_upd / k_postconv_b | 24 | 2.6-7.0 | 0.10 | 9 blocks | 9-27 KB | - |

For reference a dispatch that does almost nothing (`k_state_upd`, 9 blocks) costs 2.6 us, and one that reads
9 KB costs 4.3 us, so **the floor is ~2.5-4 us, not 11.6**: k_mix's 14.2 us and k_ctrl_apply's 14.2 us are
that kernel's own shape, not launch latency. The launch path is not the problem (k_state_upd proves it);
the *count* still costs, because each dispatch is a serialisation point on one stream.

## k_mix -- 1.38 ms/token, 97 dispatches (2 per layer execution)

Shape: one workgroup of 768 threads (`3 channels per thread`, E = 3 x 768), so the whole vector fits in one
block and its three global reductions (per-source RMS, query dot, softmax over <= 6 block states) are done
with threadgroup barriers. That is why it cannot simply be widened: **24 waves execute serially on a single
CU**, 1.7% of the card, for 63-90 KB. It is latency-bound by construction, not by bandwidth.

1. **Fuse the FFN mix of a layer into that layer's router `k_mv` launch** (48 of the 97 dispatches).
   The router reads exactly the vector the FFN mix produces, the mix's inputs (`mid` and the block states)
   are all written *before* that launch, so block 0 of `k_mv` can compute the mix and publish it behind the
   device-scope flag pattern the engine already uses (`last_tg(CTR + ..., ntg.x, ...)` in `k_mv`/`k_ctrl_apply`),
   and the other blocks spin on it. Gross saving 48 x 14.2 us = **0.68 ms/token**, net ~0.55 after the spin.
   Touches: `src/hip_dec.hip` (`k_mv` prologue + `MvArgs`/`Seg`), `src/engine.rs` `Engine::layer`
   (drop the `self.mix(e, C_MIXF, ...)` at the FFN-input site, set the flag on the router `Seg`).
2. *Not worth doing:* splitting the 6 sources across 2 workgroups, or trimming the `ncopy` RMSNorm writes --
   each is worth < 0.1 ms/token and adds a cross-block reduction to a kernel that is already 96% barrier.

## k_ctrl_apply -- 0.68 ms/token, 48 dispatches (1 per layer execution, grid.y = 1-3 jobs)

Shape is healthy (72 blocks over 60 CUs, 131 GB/s with 3 jobs); what it does not need is the RMSNorm it
performs itself.

1. **Drop the in-kernel RMSNorm and let the consumer normalise.** The tail spins on `last_tg(CTR + J.ctr,
   ntg.x, ...)`, re-reads the partial sums, then reads + rewrites all of `res_out` (18 KB) -- a grid-wide
   handshake for a reduction whose consumer (`k_mv`'s `Seg::norm_off`, and `k_attn`) already knows how to
   apply. Setting `norm_w = -1` and `norm_off = norms[j]` on the consumer `Seg` removes the spin, the second
   pass and the `ssp[]` bookkeeping. Estimated 3-5 us/call -> **0.15-0.25 ms/token**.
   Touches: `src/hip_dec.hip` (`k_ctrl_apply` tail), `src/engine.rs` `Engine::ctrl_dec`.
2. **Widen the blocks** (grid.x E/32 -> E/16 with 128 threads = 288 blocks) so 590 KB of bf16 weights per job
   have more warps to hide DRAM latency in: ~1-2 us/call, **0.05-0.1 ms/token**. Only after (1).

## k_attn -- 0.78 ms/token, 48 dispatches

Shape: (nsplit x NKV) blocks of 128 threads. `split_kps` keeps `kps >= KPS_CHUNK = 32`, so a 130-token
context gives nsplit = 5 -> 40 blocks (66% of CUs) and each block walks ~26 keys; at 33-44 GB/s it is
occupancy/latency-bound, not bandwidth-bound.

1. **Lower the `kps` floor for decode**: with `kps = 16` the same context gives 11 splits (88 blocks),
   with 8 -> 22 splits (176 blocks). `MAX_SPLIT = 256` and the `part` arena (NH x MAX_SPLIT x (HD+2)) already
   allow it, and the combine cost is unchanged (it is nsplit x NKV reads either way). Estimated 8-10 us/call
   -> **0.2-0.4 ms/token**.
   Touches: `src/engine.rs` `Engine::split_kps` / `KPS_CHUNK` (a per-mode floor: decode wants small chunks,
   prefill wants big ones).
2. **Flip `sep_comb` off** (the `INK_FUSE_COMB=1` code path): the last split of each kv group already fuses the
   combine + output gate, so the separate `k_attn_combine` dispatch (48/token, 4.3 us) is pure overhead:
   **0.21 ms/token** for a one-line default change at `src/engine.rs:650`. The fused reduction order differs,
   so the 24-token gate has to be re-run before it becomes the default.

## Measured outcome (2026-11-29)

Both engine-side items were tried against this build; `bench -n 32 -c 2048`, alternating pairs on a quiet box,
`INK_CPU_MOE=0`, strict-parity gate (`INK_STRICT_PARITY=1`) re-run in both modes:

| item | verdict | measurement |
|---|---|---|
| (a) k_attn `kps` floor 32 -> 8-16 | **dropped** | flat: 2 splits 45.39, 4 splits 45.39, 8 splits 44.88, 12 splits 45.12, 16 splits 44.70 tok/s. k_attn is not occupancy-bound at a 130-token context; its 16.3 us is the block's fixed prologue (conv + clip + 3 barriers), not the key loop. The floor also *raises* the split count for long contexts (32 keys -> 256), which is untested and could regress a long prompt, so leaving it alone is the confident answer. |
| (b) `sep_comb` off (fused combine) | **landed** | separate 45.53/45.62/45.31/45.29/45.10, fused 45.68/45.68/45.41/45.52/45.60 -> +0.22 tok/s (5 pairs out of 5), i.e. ~0.05 ms/token rather than the 0.21 ms the kernel duration suggested: a removed 4.3 us dispatch shifts the launch gap, it does not delete it. Strict gate matches in all four mode combinations. |
| (c) k_ctrl_apply grid.x E/32 -> E/16 | **not engine-only** | the kernel derives the channel as `tg.x * 32 + sg * 4 + lane / 8` (8 lanes per channel, 32 channels per 256-thread block), so halving the block computes half the channels. It needs `src/hip_dec.hip`, so it is decode-kernels'. |
| k_mix -> router fusion | decode-kernels' | unchanged. |
| k_ctrl_apply in-kernel RMSNorm removal | dropped per the owner | unchanged. |

Net: +0.22 tok/s from this list, which is inside the run-to-run spread of the box; the honest summary is that
these three kernels are at the shape their shape allows. The dispatch *gap* (2.9-3.1 ms/token, 14 us per
dispatch on one stream) is where the remaining money is, and that is a HIP-graph problem.

## Summary / what I would do

| change | saving | risk | owner |
|---|---:|---|---|
| k_mix: fuse the FFN mix into the router k_mv launch | 0.55 ms | medium (device-scope flag inside k_mv) | decode-kernels |
| k_attn: kps floor 32 -> 8-16 for decode | 0.2-0.4 ms | low (a knob, no kernel change) | whoever owns engine.rs launch params |
| k_ctrl_apply: drop the in-kernel RMSNorm | 0.15-0.25 ms | low-medium (loop-controller semantics) | decode-kernels + engine.rs |
| k_attn_combine: default to the fused combine | 0.21 ms | low (gate must be re-run) | engine.rs (one line) |
| k_ctrl_apply: widen grid.x | 0.05-0.1 ms | low | decode-kernels |

Together ~1.2-1.4 ms/token, i.e. 42.7 -> ~45 tok/s, before touching the big three (k_moe_gu / k_mv /
k_moe_down, 17 ms of the 20.3). A confident *leave it* for: k_mix's kernel body (it is 24 serialised waves on
purpose -- the barrier-heavy shape is what makes the reductions free), k_ctrl_apply's bandwidth (131 GB/s is
what 72 blocks can do), and k_attn's inner loop (no redundant work; the fix is more blocks, not a better loop).

Not attributable from the kernel trace: the ~3.1 ms/token of wall time that is not kernel duration. With
~200 dispatches/token that is 14 us of gap each, so the candidates are the host submission path
(`Enc::launch` allocates two `Vec`s per dispatch and re-walks the bound buffers -- `src/hip.rs`, yours) and
the host-side sampling between steps (logits D2H + sampler). That is worth a separate measurement (roctx or
a wall clock around the sampler) before anyone optimises it.
