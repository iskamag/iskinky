# IQ4_XS model file

`~/AI/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf` (14.04 GiB, `inkling2_loop`, 24 layers, 704 tensors, same
tensor names as the Q4_K_M file) is supported alongside the Q4_K_M file.

| tensors | type | kernel path |
|---|---|---|
| `ffn_gate_up_exps` | IQ4_XS (23) | `k_moe_gu` `dot_iq4xs_w`; prefill `deq16_iq4xs` |
| `ffn_down_exps` | IQ4_NL (20) | `k_moe_down` type 20; prefill `deq16_iq4nl` |
| dense linears, `token_embd`, `output` | Q8_0 (8) | `k_mv` `dot_q8_0_w` (int8 x int8 sdot4), `k_embed` |
| everything else | F32 | unchanged |

Check any GGUF with `python3 hip/ggufinfo.py <file> [--quiet|--verify]`.

**Tier: zero host bytes.** 14.033 GiB device (Q8_0 178 tensors 1.556 + IQ4_NL 24 4.271 + IQ4_XS 24 8.068 + F32
478 0.137), 0.000 GiB pinned, 0 of 704 tensors over PCIe, 0 of 24 layers on the CPU. `inkling info` prints
this without stepping the model.

## Numbers (RX 6800, gfx1030, flock, `-e INK_VRAM_RESERVE=1073741824`)

    bench -p "<repeat of a sentence>" -n 32 -c 2048 --effort none

| | this file | Q4_K_M file |
|---|---:|---:|
| prefill, 890 tok, chunk 1024 / 2048 | **445.0 / 444.5 tok/s** | 211.7 (878 tok) |
| prefill, 110 tok, chunk 256 | 272 | 104.5 |
| decode (24-token gate) | 67.3 default / 60.9 `INK_STRICT_PARITY=1` | 50.0 |

Prefill split at 878 tok / chunk 1024: expert GEMM 55% (2.37 TMAC/s executed), attention `k_attn_b` 24%
(T^2, fp32), dense GEMM 20% (2.81). Dequant 23% / FMA 41% / staging+barriers 36%. The engine executes
**4.81 G MAC per token** (48 layer executions, `N_PASS=3`), so 1000 tok/s = 4.81 TMAC/s executed. The
prefill GEMM is still `deq16 -> fp16 LDS tile -> FMA`; that is the open item, not a format problem (see
`hip/prefillbench/VERDICT.md` on branch `prefill-gemm`: the same arithmetic reaches 11.7 TMAC/s with a
register-blocked schedule).

## Gates

Reference text: `ref/iq4xs-gate.md` (llama.cpp, fully offloaded). Both prompts x default/strict must match
character for character:

    ./target/release/inkling run -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
        -p "Say hello in French." -n 24 -c 1024 --greedy --effort none
    # default and INK_STRICT_PARITY=1: The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" (
    -p "The capital of France is" -n 16 ...
    # both modes: The user asks a simple factual question: "The capital of France

Check both output paths: greedy goes through `token_at`, sampling through `logits`.

## Kernel harness

    cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../../hip -o iq4 iq4test.hip && ./iq4

Double-precision references of the same bytes, tiny buffers, one kernel per case. New kernels go through this
before the model: a faulting kernel takes this machine's desktop session down.

## Regeneration

The IQ4 code lives in `src/hip_iq4.hip` (hand-written, like `hip_dec.hip`); `hip/gen.py` has hooks that inject
its four call sites into the generated code and assert by name if a Metal source changes. After
`python3 hip/gen.py src/kernels.hip src/kernels_meta.txt src/kernels.metal src/prefill.metal`,
`git diff src/kernels.hip` must be empty (as root add `git -c safe.directory=/w`). `k_gemm`/`k_moe_gemm` are
hand-written in `src/hip_gemm.hip`, which the generator never touches.

## Flags

`src/` reads 18 `INK_*` names. Configuration: `INK_CHECK`, `INK_CHUNK`, `INK_VRAM_RESERVE`,
`INK_STRICT_PARITY` (exact fp32 down activations, committed decode geometry, exact prefill attention),
`INK_SKIP`, `INK_KERNELS`, `INK_KERNELS_SO`, `INK_CPU_MOE`, `INK_CPU_MOE_THREADS`, and the two prefill
reference levels `INK_PF_F16` / `INK_PF_LEGACY`. Probes: `INK_DUMP_LOGITS`, `INK_DUMP_TOKENS`. The five
`src/kv256k.rs` switches (`INK_DUO_HEADS`, `INK_E2E_N`, `INK_KV256K_NO_CHUNK_TOPK`, `INK_KV256K_NO_MV`,
`INK_PAGE_TOKS`) gate the 256K-context commands, which do not run in the ROCm build.
