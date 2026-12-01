# IQ4_XS model file

`~/AI/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf` (14.04 GiB, `inkling2_loop`, 24 layers, 704 tensors, same
tensor names as the Q4_K_M file) is read alongside it.

| tensors | type | kernel path |
|---|---|---|
| `ffn_gate_up_exps` | IQ4_XS (23) | `k_moe_gu` `dot_iq4xs_w`; prefill `k_moe_gemm_q9` below 384 tokens per batch, `k_moe_gemm_q10` above |
| `ffn_down_exps` | IQ4_NL (20) | `k_moe_down` type 20 in decode, `k_moe_down_q` (int8) in prefill |
| dense linears, `token_embd`, `output` | Q8_0 (8) | `k_mv` `dot_q8_0_w`, `k_embed`; prefill `k_gemm_qx` (int8, 64x64 tiles) and `k_gemm_p` for the fp16/router segments |
| `ffn_gate_inp`, `loop_*_ctrl_down/gain/forget` | F32 in the file, bf16-origin | copied to the parameter buffer as fp16 (type 1): `k_mv` `dot_f16_w`, `k_ctrl_apply_f16` in decode, `deq16_any` + `k_gemm_p` in prefill |
| everything else | F32 | unchanged |

`python3 hip/ggufinfo.py <file>` prints that census for any GGUF; `--verify` checks the tensor table against the
file size. `inkling info -m <file>` does the same through the engine and adds the weight placement plan.

It fits: 14.03 GiB on device, zero pinned host memory, 0 of 704 tensors over PCIe, 0 of 24 layers' experts on
the CPU -- so `src/cpu_moe.rs` is not on the path for this file (it is for the Q4_K_M file).

## Gates

Reference text: `ref/iq4xs-gate.md`. Both prompts, greedy, chat template, effort none, `--loop-cd 0`
(since `--loop-cd` is enabled by default), in default and `INK_STRICT_PARITY=1` mode, must match character
for character:

    ./target/release/inkling run -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
        -p "Say hello in French." -n 24 -c 1024 --greedy --effort none --loop-cd 0

## Kernel harness

    cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../../hip -o iq4 iq4test.hip && ./iq4

Double-precision references of the same bytes, tiny buffers, one kernel per case. New kernels go through this
before the model: a faulting kernel takes this machine's desktop session down.

## Regeneration

The IQ4 code lives in `src/hip_iq4.hip` (hand-written, like `hip_dec.hip`); `hip/gen.py` injects its call sites
and asserts its anchors by name. After `python3 hip/gen.py src/kernels.hip src/kernels_meta.txt
src/kernels.metal src/prefill.metal`, `git diff src/kernels.hip` must be empty (as root add
`git -c safe.directory=/w`). `k_gemm*`/`k_moe_gemm*` are hand-written in `src/hip_gemm.hip`, which the generator
never touches.

## Flags

`INK_PF_F16=1` forces the fp16 fdot2 prefill consumers (`k_gemm_p`, `k_moe_gemm_p`, `k_moe_down_p`) and
`INK_PF_LEGACY=1` the original FMA one, both for differentials against the default (int8 gate+up and down). `INK_STRICT_PARITY=1` keeps the exact decode dots.
`INK_GU_KERNEL` / `INK_DN_KERNEL` choose the expert-GEMM consumers `inkling kmoepfq` measures. The full list is
in `ROCM.md`.
