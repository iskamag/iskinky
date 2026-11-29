# IQ4_XS kernels: handover state

`Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf` (14.04 GiB, `inkling2_loop`, 24 layers, 704 tensors, same tensor
names as the Q4_K_M file) is read by this branch: experts IQ4_XS (gate/up) + IQ4_NL (down), every dense
linear and `token_embd`/`output` Q8_0, F32 elsewhere. All five llama.cpp reference gates pass, the decode
and prefill numbers are below, and the prefill path is **still the deq16 -> fp16 -> FMA GEMM** (see
"Handoff" at the end: that is the next thing to replace, and it is not mine to touch).

Branch **`iq4-kernels`** (named, clean), based on `rocm` HEAD `80dab0d`, tip **`3aa6b2a`**:

    f470825  gguf/engine: read the IQ4_XS file's types, and add `inkling info` (load-only census)
    54538c3  decode: Q8_0 dense matvec on int8 activations (sdot4), and Q8_0 rows in k_embed
    55aa2ba  decode/prefill: IQ4_XS gate+up, IQ4_NL down, and deq16 for both
    49e04b5  decode: Q8_0/bf16 k_mv segments at 4 rows/wave (2 was leaving parallelism on the floor)
    9bdb861  k_moe_down: int8-activation IQ4_NL dot (opt-in), and both activation paths in the harness
    3aa6b2a  build: the EmbedArgs call sites I missed, and watch hip_prefill.hip

`3aa6b2a` builds from a fresh clone (`git clone -b iq4-kernels <worktree> /tmp/tipcheck; cargo build
--release` inside `inkling-rocm`). `54538c3..9bdb861` did **not** build on their own: the `EmbedArgs.ty`
field landed in `src/engine.rs` while its other call sites in `src/batch.rs`/`kv256k.rs`/`offload.rs` were
left unstaged; `3aa6b2a` fixes that.

## Which kernel handles which tensor type

| tensor role | type | block | decode | prefill |
|---|---|---|---|---|
| `blk.*.ffn_gate_up_exps` | IQ4_XS (23) | 136 B / 256 | `k_moe_gu` -> `dot_iq4xs_w` (`src/hip_dec.hip`) | `deq16_iq4xs` -> `stage_weights` (`src/kernels.hip`, `src/hip_gemm.hip`) |
| `blk.*.ffn_down_exps` | IQ4_NL (20) | 18 B / 32 | `k_moe_down` -> `dn_row` type 20 / `dn_row_iq4nl_i8` | `deq16_iq4nl` |
| dense q/k/v/gate/output/rel/sink, k/v conv proj | Q8_0 (8) | 34 B / 32 | `k_mv` -> `dot_q8_0_w` (int8 x int8 `sdot4`) | Q8_0 arm of `deq16` (pre-existing) |
| `token_embd`, `output` | Q8_0 (8) | 34 B / 32 | `k_embed` row / `k_mv` lm_head | as above |
| everything else | F32 | - | unchanged | unchanged |

Nothing was removed: Q4_K / Q6_K / Q5_0 / bf16 dot + deq16 paths all still exist, selected by
`Seg.wtype` / `MoeArgs.gu_type` / `MoeArgs.dn_type`, and the Q4_K_M file runs the code it ran before.
`Engine::load_with` asserts the per-role type set by name, so an unimplemented type fails at load with
the role and the type in the message. `src/cpu_moe.rs` was not touched (zero host tier -> not on the path).

### Environment flags added

| flag | effect |
|---|---|
| `INK_MV_NR=<1..8>` | forces `k_mv` rows/wave for every segment (dev sweep knob). Default policy: 4 for Q8_0/bf16 segments, 2 for short Q4_K/Q6_K, 8 for long ones and for `INK_STRICT_PARITY=1`. |
| `INK_DN_I8=1` | IQ4_NL down dot on **int8-staged** SiTU activations (sdot4): 449 vs 224 GB/s in the harness, +1.8 tok/s decode in situ, but its ~3.2e-3 activation error flips token 15 of the `The capital of France is` gate, so it is opt-in and never used in strict mode. |
| `INK_CHUNK=<n>` | prefill chunk (32..4096, default 256). The prefill numbers below are per chunk. |

`inkling info -m <gguf>` is new: loads the model, prints the type census, the tier plan and every layer's
per-role types, and exits without running a step.

## Tier plan

    $ inkling info -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf -c 1024
    VRAM: 15.81 GiB free, 0.19 GiB K/V (1024 ctx), 14.61 GiB weights budget
    ROCm weights: 14.03 GiB on device, 0.00 GiB in pinned host memory (0 tensors over PCIe)
    census: Q8_0 178 tensors 1.556 GiB | IQ4_NL 24 4.271 GiB | IQ4_XS 24 8.068 GiB | F32 478 0.137 GiB
    every layer: q/gate/k/v/o/rel/sink Q8_0, gu IQ4_XS, dn IQ4_NL; k/v conv proj Q8_0 on blk 5/11/17/23

**Zero host tier** (the Q4_K_M file needed 1.74 GiB of experts in pinned host memory, 2 of 24 layers on
the CPU). This is worth ~2.9 ms/token by itself.

## Gates (llama.cpp reference: `ref/iq4xs-gate.md`)

Built from the fresh clone of `3aa6b2a`. Both prompts match the reference character for character in
**both** modes (and `INK_CHECK=1`, which synchronises after every launch and names a faulting kernel, is
clean on the same runs):

    docker run ... -v <tree>:/w -v /home/iskam/AI:/models -w /w inkling-rocm \
      ./target/release/inkling run -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
        -p "Say hello in French." -n 24 -c 1024 --greedy --effort none

      default : The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" (
      strict  : The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" (
                (60.9 tok/s decode; 67.1 default)

    -p "The capital of France is" -n 16 -c 1024 --greedy --effort none

      default : The user asks a simple factual question: "The capital of France
      strict  : The user asks a simple factual question: "The capital of France

Other output-path checks (greedy uses `token_at`, sampling uses `logits`): raw continuation
`The capital of France is` -> ` Paris`, `INK_DUMP_LOGITS=1` top-1 `152717` logit 46.8682; sampling
`--temp 1.0 --top-p 0.95 --top-k 64` gives coherent French-greeting text.

## Throughput

Same command everywhere, same box, fresh-clone build, GPU serialised with `flock /tmp/inkling-gpu.lock`
and `-e INK_VRAM_RESERVE=1073741824`:

    ./target/release/inkling bench -m /models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
        -p "<repeat of 'The quick brown fox jumps over the lazy dog. '>" -n 32 -c 2048 --effort none

### Prefill (the number that matters)

| prompt | chunk | prefill tok/s | ms | TMAC/s executed | TMAC/s online |
|---|---:|---:|---:|---:|---:|
| 110 tok | 256 | **271.9** | 404.5 | 1.31 | 0.60 |
| 878 tok | 256 | 328.0 | 2676.6 | 1.58 | 0.73 |
| 878 tok | 512 | 398.7 | 2202.2 | 1.92 | 0.88 |
| 878 tok | 1024 | **430.0** | 2042.1 | 2.07 | 0.95 |
| 878 tok | 2048 | 387.8 | 2264.0 | 1.87 | 0.86 |

For continuity with `docs/NEXT-SESSION.md`'s "prefill 104 tok/s (112-token prompt, chunk 256)": the same
command on the Q4_K_M file on this box today gives 104.5 tok/s (3 runs), so the new file is **2.6x
prefill** at 110 tokens and 4.1x at 878 tokens / chunk 1024.

"TMAC/s executed" counts what the engine actually runs: **48 layer executions per token** (layers 6..17
run three times, `N_PASS=3`), i.e. 4.81 G MAC/token (dense 1.29 + experts 3.06 + lm_head 0.46) against
the 2.211 G MAC/token "online" figure the target is stated in, which counts each physical weight once.
1000 tok/s therefore needs 4.8 TMAC/s *executed* (2.21 in the online bookkeeping) -- worth knowing when
comparing against `hip/prefillbench`'s 10.9 TMAC/s IQ4->int8->sdot4 ceiling.

### Decode (keep it correct, do not tune)

64.0-64.2 tok/s on the 110-token prompt (5 runs, spread 0.1%; 64.03 in the table above), 56.4 with the
878-token prompt prefill cache, 60.6-60.9 under `INK_STRICT_PARITY=1`, 66.0 with `INK_DN_I8=1`. The old
file on this box today: 50.0 tok/s (median of 3, one run 42.8).

### Where the prefill time goes (878 tokens, chunk 1024, 2042 ms)

Measured in situ by skipping kernel classes with `INK_SKIP` (timing-only; the shapes downstream do not
change), which avoids rocprofv3's clock behaviour (under `rocprofv3` the same prefill ran 35% *faster*):

| part | ms | share | TMAC/s | note |
|---|---:|---:|---:|---|
| expert GEMM (`k_moe_gemm`, gu + dn) | 1132 | 55% | 2.37 | deq16 + fp16 LDS tile + FMA |
| attention (`k_attn_b`) | 493 | 24% | 0.41 | T^2: 878 tokens, fp32 |
| dense projections (`k_gemm`) | 403 | 20% | 2.81 | deq16 + fp16 LDS tile + FMA |
| everything else (mix, router, kvprep, postconv, lm_head, gaps) | ~528 | | | overlaps the above |

Dequant vs multiply, measured by two timing-only probe builds on the same prompt (deq16 replaced by a
constant fill / the FMA loop short-circuited): **deq 23%, FMA 41%, staging + barriers + non-GEMM 36%** of
the prefill. So the Q8_0/IQ4 deq16 arm is not the whole story here -- the fp16-materialised FMA GEMM is
only ~2.4-2.8 TMAC/s on this shape, which is why `hip/prefillbench`'s fused IQ4->int8->sdot4 kernel
(10.9 TMAC/s, compute-bound) is the right next step and not a deq16 tweak.

## Per-format kernel microbench

`hip/gemmtest/iq4test.hip` (new): double-precision host references of the *same bytes* (with the int8
activation quantisation where the kernel uses it), tiny buffers, one kernel per test, no model file.
Every kernel was checked here before it went near the model.

    cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I <repo>/src -I <repo>/hip -o iq4 iq4test.hip && ./iq4

| kernel | GB/s | GMAC/s | max abs diff / max ref |
|---|---:|---:|---:|
| k_mv Q8_0 2304x2304, 8 rows/wave | 484 | 455 | 9.4e-8 |
| k_mv Q8_0 2304x2304, 2 rows/wave | 508 | 479 | 1.3e-7 |
| k_mv Q8_0 2304x3072, 2 rows/wave | 628 | 591 | 8.6e-8 (cache-resident: not a DRAM number) |
| k_embed Q8_0 row | - | - | 8.1e-8 |
| k_moe_gu IQ4_XS (8 experts x 2304 rows) | 445 | 838 | 1.4e-5 |
| k_moe_gu Q4_K, same shape (regression) | 410 | 728 | 4.0e-6 |
| k_moe_down IQ4_NL 4 rows/wave, fp32 x (default) | 224 | 398 | 1.5e-7 |
| k_moe_down IQ4_NL 4 rows/wave, int8 x (opt-in) | 449 | 799 | 1.1e-7 |
| k_moe_down IQ4_NL 8 rows/wave, int8 x | 346 | 616 | 1.1e-7 |
| deq16 Q8_0 / IQ4_NL / IQ4_XS | - | - | 3.7e-4 / 2.8e-4 / 4.0e-4 of row scale |

The deq16 diffs are fp16 output rounding (the reference is the same bytes in double).

### Decode profile (rocprofv3, 24 decode steps, this build)

| kernel | calls/token | ms/token | GB/token | GB/s |
|---|---:|---:|---:|---:|
| k_mv (dense Q8_0 + lm_head) | 193 | 5.97 | 1.864 | 312 |
| k_moe_gu (IQ4_XS) | 48 | 2.63 | 1.083 | 412 |
| k_moe_down (IQ4_NL) | 48 | 2.09 | 0.573 | 274 |
| k_mix | 97 | 1.39 | - | - |
| k_attn | 48 | 1.02 | - | - |
| k_ctrl_apply | 48 | 0.69 | - | - |

13.99 ms of kernels in a 15.6 ms step (64.2 tok/s). The dense 1.86 GB/token is 48 layer executions' worth
of projections; k_mv is 394 GB/s on the QKV dispatch, 582 on `wo`, 502 on lm_head, and ~0.6 ms of
latency-bound 24/8-workgroup bf16 dispatches.

## Handoff: what the fused prefill GEMM has to replace

Everything the prefill GEMM touches is in the **`deq16` path**, which is exactly the state the next agent
is porting away from:

* `stage_weights()` / `stage_inputs()` / `gemm_accum()` in `src/hip_gemm.hip`, used by `k_gemm` (dense,
  64 rows x 32 tokens) and `k_moe_gemm` (experts, same tile, tile list from `k_moe_route`).
* `deq16()` in `src/kernels.hip` (IQ4_XS/IQ4_NL arms added by commit `55aa2ba`) is the dequantizer; the
  Q4_K/Q6_K/Q5_0/bf16 arms are untouched and must stay working for the Q4_K_M file.
* The engine side is `Engine::gemm` / `Engine::gemm_h` and the `MoeGemmArgs` dispatch in
  `Engine::layer_b` (`src/engine.rs`), with `let tile = 32usize;` sizing the routing tile.
* `src/hip_dec.hip` must not change geometry for this: the decode dots are tuned and separately gated.

When the fused kernel lands, keep deq16 as the fallback behind an env flag (the natural name is
`INK_PF_DEQ=1`, i.e. the fused path is the default and deq16 is opt-in) so the Q4_K_M file and any type
the fused kernel does not implement still run. **All four gates must be re-run** after the swap: default
and `INK_STRICT_PARITY=1`, both prompts -- the fused kernel's summation order and int8 activations are a
different numerics contract, and the 16-token gate has already been shown to flip on ~3e-3 of activation
noise (that is why `INK_DN_I8` is not the default).

## What contradicts the old notes

1. **"prefill is ~78% deq16"** (`docs/NEXT-SESSION.md`): on this file it is 23% deq, 41% FMA, 36% staging +
   everything else. The old figure was for Q4_K weights, whose dequantizer is the expensive one; Q8_0's
   is a multiply by d, and IQ4's is two `v_perm_b32`.
2. **"k_moe_down is at DRAM peak, 497 GB/s"**: the per-token IQ4_NL down kernel is 274 GB/s in situ
   (0.573 GB/token, so it is latency/instruction bound, not bandwidth bound). The 497 came from `kbench`'s
   shape, not the per-token dispatch.
3. **fmtbench's IQ4_NL 892 GMAC/s is not a ceiling**: IQ4_XS gate/up streams at 838 GMAC/s (445 GB/s) and
   IQ4_NL down at 799 GMAC/s with int8 activations (449 GB/s).
4. **A tuning sweep without a gate is worthless**: forcing 4 rows/wave in `k_mv` used the 2-row dot
   instantiation and left half of every group at zero, which read as +17% decode until the greedy gate
   printed dots. With the `<4>` instantiation the same knob is +3%. Gates after every kernel change.
5. **IQ4_NL's exact dot is what matches the reference, not int8 activations**: the staging variant is 2x
   the GB/s but its ~3.2e-3 activation error flips token 15 of the 16-token gate; llama.cpp's GPU IQ4
   path dequantises to fp16, which is closer to the exact path.
6. **Prefill at chunk 2048 is not better than 1024** on an 878-token prompt (387.8 vs 430.0 tok/s): above
   the prompt length only the arena/scratch sizes change.
