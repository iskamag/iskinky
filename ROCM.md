# inkling on ROCm -- a HIP port of erisinky

> This file is the ROCm port's document. The generator (`hip/gen.py`), the MSL compatibility header
> (`hip/msl_compat.h`) and the kernel tests (`hip/gemmtest/*.hip`) live next to the upstream checkout in
> `../hip/`, because they are tools rather than engine source.

`erisinky` is a from-scratch Rust + Metal 4 inference engine for Thinking Machines'
**Inkling 2 Mini** (`inkling2_loop`: 26.4B total / ~3.4B active MoE). This is a port of its dense
single-stream engine (prefill + decode + sampling) to **ROCm/HIP**, so it runs on an AMD GPU.

Measured on: an **RX 6800-class gfx1030** card (HIP reports 30 multiprocessors = 60 SIMD32, 16368 MiB;
spec-sheet peaks are 55-70% of the 4608-lane/2.25 GHz figures, so quote the co-measured ceilings in
`hip/prefillbench/VERDICT.md`, not datasheet numbers), Ryzen host, Linux 7.2, ROCm 10.0.

| | this port (RX 6800 XT) | upstream (M5 Pro, 48 GB) | llama.cpp on the same card |
|---|---:|---:|---:|
| decode | **51.2 tok/s** (3 consecutive runs: 51.07 / 51.24 / 51.25, 176 tok ctx; 45 with `INK_STRICT_PARITY=1`, 45.6 with `INK_CPU_MOE=0`) | 63 tok/s | 7.2 tok/s (`-ngl 20`, 4 layers on CPU) |
| prefill | **104 tok/s** (112-token prompt, chunk 256); **133 / 168 / 202 tok/s** for an 856-token prompt at chunk 128 / 256 / 512 (~160-218 at chunk 1024, it depends on what else is on the card) | 2200 tok/s | 14.3 tok/s (same partial offload) |
| weights resident | 14.53 GiB VRAM + 1.74 GiB pinned host | 16.3 GiB unified | 16.4 GiB (does not fit: OOM at `-ngl 99`) |
| greedy parity | identical tokens to llama.cpp with `INK_STRICT_PARITY=1` (default: same first-step logits, sane sampling) | -- | reference |

The card has 16 GiB and the Q4_K_M model is 16.3 GiB, so **the weights do not fit**: the port tiers
whatever overflows (`src/tier.rs`) into pinned host memory, and the two layers whose experts end up there
run their expert FFN on the CPU instead (`src/cpu_moe.rs`, AVX2) so that traffic never crosses the bus. Only the 8 routed experts of a token are
read per step, so a tiered expert tensor costs 1/16 of its size per token -- 1.74 GiB of tiered
experts is ~110 MiB/token of PCIe traffic. Non-expert tensors (attention, embeddings, lm_head,
~1 GiB) always stay in VRAM.

## What was ported

| upstream (Metal) | this port (HIP) |
|---|---|
| `src/metal.rs` | `src/hip.rs`: buffers, slot-based kernel binding, stream-ordered launches |
| `src/kernels.metal` (13 decode kernels) | `src/kernels.hip`, translated mechanically (math unchanged) |
| `src/prefill.metal` (25 of 36 kernels) | `src/kernels.hip`, same translation |
| `k_gemm`, `k_moe_gemm` (simdgroup_matrix / MPP tensor units) | hand-written plain-FMA HIP GEMMs, `src/hip_gemm.hip` |
| one `mmap`'d weight buffer | weight tiering, `src/tier.rs` |
| Metal `simdgroup` (32 lanes) | gfx1030 wave32 (32 lanes) -- `simd_sum`/`simd_max`/`simd_shuffle` keep their meaning |

`hip/gen.py` does the translation: MSL is clang C++ with vector extensions, so the kernel bodies are
reused verbatim; the script renames types, maps address spaces, provides the MSL vector/`simd_*`
shim (`hip/msl_compat.h`) and emits an `extern "C" __global__` wrapper per kernel that reproduces
Metal's buffer-slot bindings. Kernels that need Metal matrix hardware are skipped and replaced.

### Not ported (Metal-only)

The matrix-unit GEMMs (`k_gemm_t`, `k_gemm_sg*`, `k_moe_sg*`, `k_attn_h/bt`, `k_ctrl_gf*`), plus the
features built on them: `batch`, `bench-256k`/`needle-10m` (`Kv256kPool`), `kv-share-probe`,
`serve`/`persona-*`, `multistream`, `bench-offload` (compiles Metal source at run time), and the disk
K/V tier (`--kv-disk`, `F_NOCACHE`). Those commands panic with a "kernel not part of the ROCm build"
message instead of running.

## Model file

The weights live at `~/AI/LMStudio-Inkling-2-Mini-Q4_K_M.gguf` (16.3 GiB). The commands below mount that
directory as `/models`, e.g.

    docker run ... -v ~/AI:/models ... inkling /models/LMStudio-Inkling-2-Mini-Q4_K_M.gguf ...

## Build & run

```sh
# inside a ROCm image with hipcc + cargo (see Dockerfile.rocm)
python3 hip/gen.py erisinky/src/kernels.hip erisinky/src/kernels_meta.txt \
        erisinky/src/kernels.metal erisinky/src/prefill.metal      # regenerate the kernels
cd erisinky && cargo build --release                                # build.rs runs hipcc

./target/release/inkling run -m Inkling-2-Mini-Q4_K_M.gguf -p "The capital of France is" -n 16 --greedy
./target/release/inkling bench -m ... -p "..." -n 64 -c 2048
```

Useful environment variables: `INK_CHUNK` (prefill chunk, default 256), `INK_VRAM_RESERVE` (bytes
kept free of VRAM, default 1 GiB -- raise it if a desktop session shares the card), `INK_CHECK=1`
(synchronise after every kernel launch and name the failing kernel), `INK_DUMP_LOGITS=1` /
`INK_DUMP_TOKENS=1` (parity debugging), `INK_GPU_ARCH` (build-time HIP target, default gfx1030).


## Performance notes (RX 6800 XT, gfx1030, ROCm 10.0)

Measured while tuning, kept here so the numbers are not folklore:

| what | number | how |
|---|---:|---|
| decode | 41 tok/s (24.2 ms/token) | `inkling bench`, standard sampling |
| prefill, 112-token prompt, chunk 256 | **104 tok/s** (was 50) | same |
| prefill, 952-token prompt, chunk 512 | **197-201 tok/s** (was 87 at chunk 1024) | same (`INK_CHUNK=512`); chunk 1024 gives 158-218 and moves with what else is on the card |
| k_moe_gu (production matvec) | 89 GB/s | `inkling kmoe` |
| k_moe_down (production matvec) | 71 GB/s | `inkling kmoe` |
| VRAM peak bandwidth | 512 GB/s | spec |
| PCIe 4.0 x16 GPU<-host reads, measured through the tier | ~14 GB/s | doubling the tier 1.74 -> 3.46 GiB dropped decode 41 -> 30 tok/s |
| cost of the 1.74 GiB expert tier | ~5.5 ms/token | from that measurement |
| rocblas_gemm_ex f16 x f16 -> f32 (2304x1024x2304) | 9.8 TFLOP/s | `hip/gemmtest/rocblas.hip` |
| hand-written FMA GEMM (k_gemm) | ~0.6 TFLOP/s before the LDS swizzle, ~1.2 after | `inkling bench` |

Prefill was dominated by shared-memory bank conflicts, not arithmetic: the staging tiles were `[row][64]`
halves = 128 B rows = exactly the 32-bank width, so the 8 rows a warp reads at one K position all hit the
same bank group (8-way conflict per weight load). `src/hip_gemm.hip` now swizzles 4-half (v4h, 8 B) groups
inside each row, and `k_moe_gemm` skips padded token columns: prefill 50 -> 104 tok/s on a 112-token prompt
and 87 -> ~200 tok/s on a ~1k prompt, with decode unchanged.

A timing-only build (dequantization replaced by a constant fill) shows the remaining split on a 256-token
chunk: 1751 ms -> 415 ms, i.e. ~78% of prefill is reading Q4_K and expanding it to fp16, ~22% is the
multiply. The next lever is therefore a fused Q4_K GEMM (stage raw blocks in LDS, `__builtin_amdgcn_sdot4`,
never materialize fp16) and/or double-buffered weight staging -- not a wider tile, and not rocBLAS.

So decode is bounded by quantized-matvec throughput (~1.5 GB of weights per token at ~60 GB/s effective,
i.e. an order of magnitude below what the card can stream) plus the PCIe tier, and prefill is bounded by
the GEMM. gfx1030 specifics that matter (also documented by Strata, which ships HIP kernels for this
card): wave32, 64 KiB LDS, no `v_dot4_i32_iu8` (use `__builtin_amdgcn_sdot4`), no WMMA, and rocBLAS is
only tuned for fp16 GEMMs -- hence the dequantize-to-fp16 + rocBLAS route for prefill.

## CPU expert FFN for the host-tiered experts (`src/cpu_moe.rs`)

The tiered experts are the cheapest thing to move: 1.74 GiB of expert weights in pinned host memory is
~110 MiB per token over PCIe, and those bytes have to come out of DRAM either way. Since the CPU can read
them where they already are, the FFN of a host-tiered layer is computed on the host and only the result
crosses the bus.

| | |
|---|---|
| what runs on the CPU | `gate/up` rows (Q4_K x Q8_K), SiTU, `down` rows (Q8_0 or Q5_0 x Q8_0), weighted sum over the 8 routed experts |
| what stays on the GPU | the short-conv post-epilogue, the residual and the conv-state update (`k_postconv_b` + `k_state_upd`, the pair the batched path already uses) |
| traffic per tiered layer | 9 KiB down (the FFN input + 16 selection words), 9 KiB up (the expert output) |
| kernels | `_mm256_maddubs_epi16` + `_mm256_madd_epi16` with ggml's integer contracts, `#[target_feature(enable = "avx2,fma,f16c")]` |
| threads | one worker per physical core (SMT siblings only add contention: 12 threads 3.5 ms/call, 6 physical 1.8, 4 fastest at 1.6) |

`INK_CPU_MOE` selects the mode: unset or `1` = host-tiered layers only (`0` = all on the GPU, the old
path), `all` = every layer from host copies made at load (12.6 GiB of host RAM; this slows decode down a
lot -- see below -- it exists to measure, not to use). `INK_CPU_MOE_THREADS` overrides the worker count,
`INK_CPU_MOE_TIME=1` prints the per-call split, `INK_CPU_MOE_CHECK=1` runs the GPU kernels on the same
layer as well and prints `max |cpu - gpu|` (measured 8e-4 .. 4e-3 relative: the int8 activation
quantization, which is what llama.cpp does for these formats too).

**Measured** (RX 6800 XT + Ryzen 5 3600, box shared with other work, so the absolute numbers are below the
41 tok/s of a quiet machine; the ratio is what matters):

| | decode | ms/token |
|---|---:|---:|
| `INK_CPU_MOE=0` (GPU reads the tier over PCIe) | 31.0 tok/s | 32.3 |
| `INK_CPU_MOE=1` (2 of 24 layers on the CPU) | **34.4 tok/s** | 29.1 |
| `INK_CPU_MOE=all`, 8 layers (12 calls/token) | 25.7 tok/s | 38.8 |

Per call the CPU part costs 2.25 ms (1.68 compute + 0.57 sync/copy), and the GPU gives up 7.7 ms per token
by not running those two layers' expert kernels. Token output is unchanged (the 24-token greedy gate).

Why it is not more: both routes are DRAM-bound. The CPU sustains ~29 GB/s across 4 threads
(94 ns per Q4_K row = 24.6 GMAC/s single core, 20 GB/s of raw read) and the tier costs ~19-20 GB/s
through PCIe, so the CPU is only ~1.4x faster per tiered layer. Putting *every* layer on the CPU frees
12.6 GiB of VRAM (a K/V cache for ~64K tokens instead of ~1K) but costs 48 layer calls per token, i.e.
~9 tok/s: the experts belong on the CPU exactly for the layers VRAM cannot hold.

## Correctness

* All 24 physical layers / 48 executions run. The decode kernels (`src/hip_dec.hip`) come in two
  configurations, selected at run time; they differ **only in how rows are spread over lanes**:

  | | `k_mv` rows/wave | `k_moe_down` rows/wave | decode |
  |---|---|---|---|
  | default | 2 for the short per-layer segments, 8 for `lm_head` | 4 | **53 tok/s** |
  | `INK_STRICT_PARITY=1` | 8 everywhere | 8 | 47 tok/s |

  Both compute identical sums, but a different lane decomposition reassociates the fp32 accumulation
  of a 2304-term dot product, which moves a logit by ~1e-7 (the kernels themselves agree with the
  translated Metal versions to 3.8e-5 on `|ref|max`~100 in `hip/gemmtest/dec.hip`). Over a 24-token
  greedy chain that is enough to move one token, so:

  * **parity gate** (token-identical to llama.cpp, run this way):
    `INK_STRICT_PARITY=1 ./target/release/inkling run -m ... -p "Say hello in French." -n 24 -c 1024 --greedy --effort none`
    -> `The user asks to say hello in French. Need answer likely "Bonjour". Need final concise. Ensure`
  * **default mode** is checked by (a) the first-step logits of a raw continuation being identical:
    `INK_DUMP_LOGITS=1 ./target/release/inkling run -m ... -p "The capital of France is" -n 1 --raw --greedy --effort none`
    -> `[logits] ... top8 152717:46.4224 ...` (152717 = `ĠParis`, raw logit 46.42) in *both* modes,
    and (b) a coherent standard-sampling run, e.g.
    `... -p "Say hello in French." -n 24 --temp 1.0 --top-p 0.95 --top-k 64` -> a French greeting.
    Standard sampling is stochastic anyway: the parity gate exists to catch real breakage, not to
    pin bit-exact arithmetic in the fast path.
* `hip/gemmtest/test.hip` validates `k_gemm` against a naive per-output reference for Q4_K, Q6_K,
  Q8_0, Q5_0 and BF16 (max rel. error < 6e-3, i.e. fp16 staging), including partial row/token tiles.
* `hip/gemmtest/argmax.hip`, `probe2.hip`: the greedy argmax and the wave intrinsics.
* Decode launch inventory (formerly `docs/dispatch-plan.md`, folded in here because that is all of it worth
  keeping): 200 dispatches/token, kernels summing to 20.3 ms of a 23.4 ms step at `57506ee`. The per-launch
  floor is ~2.5-4 us (`k_state_upd` at 2.6 us), **not** 11.6, so the cost is the dispatch *count*, not the
  launch path. `k_mix` (1.38 ms, 97 dispatches) is a single 768-thread block = 24 waves on one CU, 1.7% of
  the card: latency-bound by construction, which is why folding it into the router's `k_mv` is the only fix
  worth doing there. `k_attn` is prologue-bound at short context -- sweeping splits 2/4/8/12/16 gives
  45.39/45.39/44.88/45.12/44.70 tok/s, so do not "add blocks" to it.

## Bugs found while porting (all are Metal assumptions that HIP does not share)

1. `setBytes` copies argument bytes into the command buffer; a HIP kernel instead receives the host
   pointer by value. Every inline argument is now staged in pinned memory (`hip.rs::Stage`).
2. Metal buffers are zero-filled; `hipMalloc` memory is not. All allocations are zeroed.
3. `simd_sum`/`simd_max`/`simd_min` return the reduction **in every lane**; a `__shfl_down` tree only
   fills lane 0. They are butterfly (`__shfl_xor`) reductions in `msl_compat.h`.
4. `threadgroup` is per-declaration, not per-line: two declarations on one line (`threadgroup float
   a[32]; threadgroup int b[32];`) left the second as a thread-local array.
5. `[[threadgroups_per_grid]]`, `dispatchThreadgroupsWithIndirectBuffer` and `simdgroup_matrix` have
   no direct HIP equivalent (grid from device memory is round-tripped through pinned host memory).

## Prefill performance (prefill-blas work, 2026-11-29)

The prompt path is `k_gemm` / `k_moe_gemm` (`src/hip_gemm.hip`). Two changes took the standard bench
(`bench -p "The quick brown fox..."x8 -n 64 -c 2048`, standard sampling) from **50.4 to 104 tok/s**, and an
856-token prompt from **112 to 168 tok/s** at chunk 256 / **202** at chunk 512:

1. **LDS bank conflicts.** The shared-memory tiles were `[row][64]` halves, i.e. exactly 128 B per row =
   the full 32-bank width, so the 8 rows a warp reads for one K position (8 apart in the weight tile,
   2 apart in the input tile) all landed on the same bank group: an 8-way conflict on every weight load.
   `wat()` / `xat()` now rotate the 8-byte (4-half, one `v4h`) group inside each row by a per-row key,
   which spreads those reads over the banks and keeps the 8-byte alignment a `v4h` access needs. The
   staging helpers write through the same swizzle (`put16`).
2. **Empty token columns in the MoE tiles.** `k_moe_route` cuts tiles at 32 assignments, but an expert
   usually owns far fewer (7 at a 112-token prompt, 16 at 256), so 55-80% of a tile's token columns are
   padding. `gemm_accum` now returns early for the thread groups that own only padding, which removes
   their share of the LDS traffic.

`hip/gemmtest/test.hip` validates both kernels against naive references for Q4_K, Q6_K, Q8_0, Q5_0 and
BF16 (max rel. error < 6e-3) and the greedy gate below is token-identical to llama.cpp.

Per-class prefill profile of a 256-token chunk (`prof_pf`, 48 slot executions):

| class | ms | share |
|---|---:|---:|
| moe_gu | 875 | 50% |
| moe_down | 251 | 14% |
| qkv | 86 | 5% |
| attn | 53 | 3% |
| wo | 32 | 2% |
| everything else | <50 | ~3% |

**Where the remaining time goes** (measured, not guessed): the numbers in this paragraph come from a
*timing-only* build that must never be used for throughput claims (a forgotten rebuild after restoring the
kernel produced "555 tok/s" once). Rebuilding the same profile with
`deq16` in `stage_weights` replaced by a constant fill (timing-only build) gives 415 ms instead of
1751 ms, i.e. **~78% of prefill is reading the quantized weights and expanding them to fp16**, and only
~22% is the FMA/LDS multiply. So the next 2-4x has to attack the dequantization side, not the MACs:
double-buffer the weight staging (stage K-step i+1 into a second tile while computing i, so the ~600-cycle
global latency per K step is hidden), widen the stage so each thread issues more independent `deq16`
loads, and/or write a fused Q4_K GEMM (LDS-staged raw blocks + `__builtin_amdgcn_sdot4`) that never
materializes fp16 at all. The dilated arithmetic-intensive path is not the problem any more: the same
profile shows the multiply loop at ~1.2-2.1 TFLOP/s once weights are free.

### rocBLAS on gfx1030 is not usable for this (measured)

`hip/gemmtest/rb3.hip` and `rb4.hip` drive `rocblas_gemm_ex` directly. On ROCm 10.0 + gfx1030 the
installed Tensile set has tuned libraries only for `HH` (f16 in/out, **f16 accumulate**), `SS`, `I8I_HPA`
and `HH_HPA`; every f16-in/f32-out or f16-in/f16-out-with-f32-accumulate problem is dispatched to
`..._ISA000_...` *fallback* kernels, which fault with
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (any shape: N=1, 16, 64, 256, 1024; with transposed or
untransposed operands; with separate or aliased C/D). The one combination that runs (f16 out, f16
accumulate) returns in ~6 µs for a 2304x2304x16 problem, i.e. it does no work, and fp16 accumulation over
K=2304 would not match the reference anyway.

Therefore `Engine::gemm` only takes the fp16 rocBLAS path with `INK_BLAS=1`; the default is the FMA
kernels. The staging that path uses is fixed and validated: `k_tohalf` reads *and* writes the activation
arena (slot 2), so binding the scratch there made the source pointer land outside the arena (that was the
`k_tohalf` device fault); `k_f32_to_f16` (`src/hip_prefill.hip`) takes the destination as its own buffer
slot and is checked on a tiny strided buffer by `hip/gemmtest/rocblas.hip` (exact, nothing written outside
the tile).

## Correctness notes for other agents

* `Engine::logits()` as committed in 0568b36 cleared the buffer's dirty flag *before* the range copy
  (`contents_ro_range` only copies when the flag is set), so the sampler decoded the same stale logits
  every step; `token_at()` returned the base of the host shadow instead of slot `i`. Both are host-side
  and fixed in 12d5b14. Any timing or parity run made between 0568b36 and 12d5b14 is invalid.
* When a kernel faults, validate new kernels on tiny buffers first (`hip/gemmtest`) and run with
  `INK_CHECK=1`; a faulting kernel poisons the queue and the desktop session shares this card.


## Where the remaining decode time goes (19.6 ms/token at 51 tok/s)

rocprofv3, 30 decode steps, ctx 1024, with the CPU branch on:

| | ms/token | note |
|---|---:|---|
| `k_mv` | 5.59 | attention projections + lm_head; qkv 257 GB/s, wo 187, lm_head 395, router 46 |
| `k_moe_gu` | 4.32 | 46 of 48 executions device-resident at **420 GB/s = DRAM peak** |
| `k_moe_down` | 2.19 | 48 x 45.6 us for 22.6 MB = **497 GB/s = DRAM peak** |
| `k_mix` + `k_ctrl_apply` + `k_attn` + combine | 3.02 | small kernels, ~200 dispatches, latency-bound |
| GPU total | 15.15 | |
| host gap | 4.5 | mostly the two CPU-served layers (2 x ~1.45 ms) plus staging and the logits readback |

Two consequences. The MoE kernels are finished: they stream at DRAM peak, so no amount of tuning helps there.
`k_mv` is structural - ~1.3 ms of it is the dispatch floor of the tiny 128-768-row segments (4-24 workgroups
on a 60-CU card) and the rest is cold-weight bandwidth, because 11.75 MB of qkv weights are evicted between
layers by the MoE's 46 MB and lm_head's 380 MB.

Getting to 60 tok/s therefore does not come from a smaller format: it comes from one that fits VRAM outright
(zero tier -> the CPU branch disappears, -2.9 ms, and the cold reads shrink with the format). Done: the
IQ4_XS file (`docs/iq4-xs-kernels.md`) is 14.03 GiB, zero tier, and measures 67 tok/s decode / 445 tok/s prefill.

## Hand-written kernels

Two kernels are hand-written and included by the generator (`hip/gen.py` injects the call sites and asserts
its Metal anchors by name, so a regeneration cannot silently drop them):

* `src/hip_iq4.hip` -- the IQ4 codebook, `deq16_iq4nl/_iq4xs`, and the Q8_0 embedding row (see
  `docs/iq4-xs-kernels.md`).
* `src/hip_attn.hip` -- `k_attn_b`: fdot2 on the fp16 q/k already in LDS, 6 score registers + 24 value
  accumulators per lane, K staged transposed and XOR-swizzled, two barriers per 32-key block, 27 KiB LDS / 96
  VGPRs. Same slots, geometry and semantics (window, causal bound, rel-bias clip, sink, gate); only the fp32
  summation order moved. 436.7 -> 99.5 ms on an 864-token chunk (22.6% -> 6.4%), 1.11 TMAC/s; at 1312 tokens
  899.98 -> 195.65 ms.

