# Next session: implement the new quantization + kernels

State at end of this session (branch `rocm`, HEAD `485ad0e`, tree clean):

  decode  50.7 tok/s default (45.4 with `INK_STRICT_PARITY=1`, token-identical gate)
  prefill 104 tok/s (112-token prompt, chunk 256); ~200 on a ~1k prompt at chunk 512
  model   ~/AI/LMStudio-Inkling-2-Mini-Q4_K_M.gguf (16.28 GiB, mounted as /models in the container)

## Decided / measured, do not re-litigate

* Kernel work is done and at hardware limits: k_moe_gu 420 GB/s and k_moe_down 497 GB/s are DRAM peak;
  k_mv is 5.6 ms of which ~1.3 ms is the dispatch floor of the 128-768-row segments; the MoE kernels,
  the LDS swizzle for prefill (50 -> 104 tok/s) and the fast-lane rows/wave are all in.
* Rejected on measurement (recorded in docs/dispatch-plan.md): k_mix folded into the router (+12 us/pair),
  a router "collector" (the 48 executions are serial), 1/4/16 rows/wave for k_mv, kps floor for k_attn,
  HIP graphs for the launch gaps (3.55 -> 2.99 us/kernel only), and rocBLAS (no tuned gfx1030 fp16 kernel;
  the Tensile fallback faults).
* Format runtime on this box (hip/fmtbench, `./fmt cold`, 192 MB, GMAC/s @ GB/s): IQ4_NL 892@502,
  Q4_0 829-893@502, NVFP4 826-863@465-486, Q5_0 729, Q8_0 472, MXFP8 400, f16 254, **Q4_K 334@188**.
  CPU (Zen 2, 1 thread): Q4_0 41.4, IQ4_NL 30.7, Q8_0 28.1, Q4_K 14.1, NVFP4 14.0, Q5_0 8.4.
  So our format is the slowest 4-bit one; but in-situ our Q4_K kernels are already bandwidth-bound at
  ~420 GB/s, so the GPU-side gain from switching is modest (~20%); the CPU (2.5x) and dropping the tier
  (~2.9 ms/token, 51 -> ~63 tok/s) are the real wins.
* `v_dot8_i32_i4` exists on gfx1030 at full rate (8 MAC/instr) and a prototype reached 984 GMAC/s but failed
  its numeric check - the biggest remaining kernel lever if anyone wants it.
* EXL3 is out: not GGUF, tensor-core oriented, no ROCm kernels.

## The open decision: which file

1. `AtomicChat/Inkling-2-Mini-AD-IQ4_XS.gguf` - 13.97 GiB, zero tier, KLD 0.0101 vs their BF16 (87x4096 tok),
   IQ4 class = fastest measured on both engines. Needs dots for Q8_0 + IQ4_NL + IQ4_XS (~1.5 d).
2. `drofn/Inkling-2-Mini-16GB-64K` - 14.09 GiB, zero tier, KLD 0.0097 vs a LOSSILESS NVFP4 GGUF, keeps the
   native NVFP4 codes; needs NVFP4 + IQ4_NL + IQ4_XS (~2.75 d).
3. `Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_0.gguf` - 14.03 GiB, zero tier, Q4_0 experts (fastest CPU-side),
   no published KLD. Needs Q4_0 + Q8_0 dots (cheapest of the three).
4. `AD-Q4_K.gguf` - 15.39 GiB, 0.86 GiB tier, only a Q8_0 dot needed (experts are Q4_K + Q5_0, already read).

Owner's last word: implement the new quant with new kernels next session. Pick one of the above first.
A 0.01 KLD is at the measurement floor (a lossless file measured against itself gives 0.0085), so the choice
should be made on task behaviour or on NVFP4-bit-exactness, not on the scalar.

## Ready to revive

Branch `quant-q8q0-dot` (commit 57fca38, NOT merged): int8 activation staging (q8_1-style, per-workgroup) +
`sdot4` Q8_0 and Q4_0 dots for k_mv + per-role type asserts in engine.rs + T_Q4_0/T_Q5_K in gguf.rs.
It needs: the i8 harness test run, the strict gate re-run, and the expert/embed dots for whichever file.

## Gotchas that cost time this session

* Spawn subagents with model `Closedrouter/deepseek-v4.1-flash` - the codex/gpt-* names silently never boot.
* Never `git commit -a` on this shared tree: it sweeps in other agents' in-flight edits (it broke HEAD twice).
  Stage explicit paths, or use a private `GIT_INDEX_FILE`.
* Serialise GPU runs with `flock /tmp/inkling-gpu.lock`, pass `-e INK_VRAM_RESERVE=1073741824`, and remember
  docker needs `--network=host` (the bridge is broken here).
* Two host-side bugs of mine broke both output paths for an hour: `logits()` cleared the dirty flag before
  the range copy (stale logits) and `token_at()` read the shadow base instead of index i (greedy returned
  toks[0]). Always check BOTH paths: greedy goes through token_at, sampling through logits().
* Any new kernel: test on tiny buffers first (`INK_CHECK=1` names the failing kernel), and remember a faulting
  kernel takes the human's desktop session down on this box.
