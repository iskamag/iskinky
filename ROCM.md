# inkling — ROCm/HIP Reference

`inkling` (`Iskinky`) is a Rust + ROCm/HIP inference engine for Thinking Machines' **Inkling 2 Mini**
(`inkling2_loop`: 26.4B total / ~3.4B active MoE), targeting gfx10-class AMD GPUs on Linux.

Active checkpoint: `Inkling-2-Mini-AD-IQ4_XS.gguf` (13.97 GiB).

## Build & run

```sh
python3 hip/gen.py src/kernels.hip src/kernels_meta.txt src/kernels.metal src/prefill.metal
cargo build --release

./target/release/inkling run -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    -p "The capital of France is" -n 16 -c 1024 --greedy --effort none
./target/release/inkling bench -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf -p "..." -n 32 -c 2048 --effort none
./target/release/inkling info  -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf
./target/release/inkling serve-paged -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --kivi72 --loop-cd 0.35 --qualia ref/champions/inkling-full-sauce.qualia \
    --spec-lookup --cpu-offload -c 16384 -b 8 --port 8090 --effort low
```

- **`tools/inkdev.sh`** wraps common workflows inside the `ink` container with GPU locking
  (`/w/.inkling-gpu.lock`), worktree-local `CARGO_TARGET_DIR`, and `INK_VRAM_RESERVE=536870912`
  (`gen`, `build`, `unit`, `harness`, `gate`, `test <suite>`, `bench`, `ab`, `kmoepfq`, `vram`,
  `clean-gpu`, `check-all`).
- **`build.rs`** compiles the HIP kernel translation unit twice: fp16 K/V into
  `libinkling_kernels.so` and `-DKV8` into `libinkling_kernels_kv8.so` (loaded for
  `--kv8` / `--kivi64` / `--kivi72`; `INK_KERNELS` overrides both). Keep every `.hip` file and
  `hip/msl_compat.h` in `build.rs`'s `rerun-if-changed` list so edits never reuse a stale `.so`.
- **`tools/mi/`** is the mechanistic-interpretability toolkit (`qualia_io`, `vocab`, `probe_io`,
  `weightspace`, `heads`, `eval_harness`; see `tools/mi/README.md` and `docs/mi-ledger.md`).

## Serving (`serve-paged`)

- **HTTP / OpenAI API**: `GET /health`, `GET /stats`, `GET /v1/models` (context/output limits,
  reasoning-effort capabilities, `modalities.input: ["text", "image"]` with `--mmproj`),
  `OPTIONS` CORS preflight, `POST /generate`, `POST /v1/completions`, `POST /v1/chat/completions`
  (GGUF chat/tool/vision template, `image_url`/`input_image`, `tools`/`tool_calls`,
  `reasoning_content`, `reasoning_effort`/`thinking`/`enable_thinking` with hard thinking-token
  budgets, `stop`, `n`, SSE streaming), `POST /v1/tokenize`, `POST /v1/detokenize`, and
  `POST /v1/ikv/{mount,pack}`.
- **Batching & scheduling (`PagedBatchEngine`, `B=1..=64`)**:
  - Narrow decode (`B < 16`) on compact `BatchDec` GEMVs; wide decode (`B >= 16`) on unified
    tiled-GEMM (`encode_prefill_packed_ex`).
  - Unified mixed prefill + decode (`step_unified`).
  - Async SDMA outer-layer MoE weight streaming (`src/wstream.rs`, `--weight-stream-layers`).
  - Speculative verification: `T=1..=8` Dual-Row Loop-CD Tail verify (`B <= 4`) and wide
    tiled-GEMM DualSAM + DSpark verify (`B=5..=64`, `SPEC_MAX_VERIFY_WIDE=160`).
- **KV-native API** (see [docs/shared-kv.md](docs/shared-kv.md)): `POST /v1/kv/serve`
  (`write`/`pad`/`map` plan steps, `eos`, `stop_tokens`, `publish_output`, `publish_seam`),
  `POST /v1/kv/publish` & `/context/publish`, `POST /v1/kv/forget`, `/context/demote` (to
  `"host"` or `"disk"`), `/context/release`, and `GET /kv/{id}`. `tools/swarmevolve_bench.py`
  drives token-space multi-generation swarms over these endpoints.
- **`ChunkCache` & `.ikv` cartridges**: GPU refcounted prefixes, three-tier
  GPU ↔ Host-RAM ↔ Disk spilling with in-place auto-promotion (`--host-cache-mib`,
  `INK_KV_SPILL_DIR`), multi-turn context caching, and cross-user position-free chunk / `.ikv` v2
  stitching (`--chunk-reuse`, `--swa-replay`, `--ikv`, `pack-ikv`, `inspect-ikv`). By default
  (`.ikv` v2, opt out via `--no-swa-seam`), cartridges store the trailing SWA window (up to 1024
  tokens) and 48-slot 3-tap conv seam so both pos-0 (`--bos-sink 0`) and arbitrary-offset
  stitches paste without SWA replay.

## Key CLI flags

| Area | Flags |
|---|---|
| KV format | `--kivi72` (default: 36 KiB/page, K4/V4), `--kivi64` (32 KiB/page, SWA K3/V4 + Full K4/V3), `--swa-kivi64`/`--swa-kivi72` (SWA-only), `--kv8` (8-bit rows), `--fp16-kv`, `--swa-window <128..=1024>` |
| Tiered memory | `--kv-host` / `--kv-host-mib <N>` / `--kv-host-cache-pages <N>` (pinned Host-RAM full KV, 0 B full-KV VRAM + optional VRAM hot-page cache), `--host-cache-mib <N>` (eviction spill cache, default `6144`), `--kv-disk` (NVMe spill), `--cpu-offload` (dynamic CPU↔GPU decode demotion/promotion), `--weight-stream-layers <N>` (async SDMA outer MoE streaming) |
| Sparse attention | `--sparse-topk <K>` (top-K paged sparse full attention), `--sparse-prefetch-k <K>` (async Host→VRAM or `fadvise` read-ahead beyond top-K), `--sparse-recent <R>` (always-kept trailing pages, default `32`) |
| Speculative decode | `--dspark <path>` / `--dspark-n <1..7>` (native 3-layer block-8 GPU drafter), `--spec-loop` / `--spec-loop-n <1..7>` (zero-VRAM loop self-speculation), `--spec-lookup` / `--spec-draft <1..7>` (prompt/n-gram lookup) |
| Prefill & cartridges | `--prefill-fast` (MoE top-6 + 256-tok SWA outside trailing 512-tok exact tail), `--swa-replay <W>` (bounded SWA replay after seam-less stitches), `--ikv <path>`, `--no-swa-seam` |
| Vision & adapters | `--mmproj <path>` / `--image <path>` (CPU AVX2+F16C ViT encoder, zero VRAM), `--qualia <path>` (non-destructive `.qualia` adapters), `--loop-cd <A>` (loop-wise contrastive decoding, default `0.35`) |

## Environment variables

| Variable | Effect |
|---|---|
| `INK_CHUNK` | Prefill chunk size (default `256`) |
| `INK_VRAM_RESERVE` | VRAM kept free in bytes (default `1 GiB`; `512 MiB` on dev card) |
| `INK_STRICT_PARITY` | Bit-exact reference arithmetic in decode dots |
| `INK_PAGED_KV` | Force paged prefill/decode |
| `INK_LOOP_KV` | Per-layer loop-pass K/V sharing (`per_loop`, `l02f`, `l02r`, `no_swa`, `l02`, `p12`, `l12`, `mid`, `last`, or per-layer specs; see [docs/loop-kv.md](docs/loop-kv.md)) |
| `INK_PF_F16` / `INK_PF_LEGACY` | Select fp16 or legacy FMA prefill GEMMs (for differentials) |
| `INK_VSPLITS` | Single-span verify attention split count (default `16`) |
| `INK_SPECPROBE_T` | CSV verify widths for `specprobe` |
| `INK_CHECK` | Synchronize after every kernel launch and report failures |
| `INK_KERNELS` | Override kernel `.so` path |
| `INK_GU_KERNEL` / `INK_DN_KERNEL` | Consumers measured by `inkling kmoepfq` |
| `INK_SKIP` | Kernel-class mask (debugging only; not valid for perf attribution) |
| `INK_FUSE_MIX` | Toggle fused FFN-mix kernel |

## HIP kernels

`src/kernels.hip` is generated by `hip/gen.py`. Never edit it by hand; after regenerating,
`git diff src/kernels.hip` must be empty. Hand-written kernels live in `src/hip_*.hip`:

- `src/hip_dec.hip` — single-stream and batched decode matvecs (`k_mv*`, `k_moe_gu*`,
  `k_moe_down*`, `k_loopcd`, `k_ctrl_apply_f16*`, `k_moe_tiles_dec_b`), fp16 parameter-buffer
  `deq16_any` and `v_dot2c_f32_f16` dots.
- `src/hip_gemm.hip` — prefill GEMMs: FMA (`k_gemm`, `k_moe_gemm`), fp16 fdot2 (`*_p`), and int8
  (`k_gemm_qx`, `k_moe_gemm_q8/q9/q10`, `k_moe_down_q`).
- `src/hip_attn.hip` — tiled online-softmax prefill attention (`k_attn_b`) and split-K decode
  attention (`k_attn_d`).
- `src/hip_paged.hip` — paged KV decode/prefill/batched attention (`k_attn_paged_d`,
  `k_kvprep_paged_b`, `k_attn_b_paged`, `k_attn_paged_b`), page copy/commit, and the `--kv-host`
  VRAM hot-page cache (`k_hot_cache_*`, `hot_resolve`). Compiles for both fp16 and `-DKV8`.
- `src/hip_serve.hip` — packed multi-sequence prefill (`k_packed_*`, `k_attn_b_packed`) and
  batched GPU argmax / radix top-k/top-p sampling (`k_argmax_b*`, `k_topk_logits_b`,
  `k_sample_topk_b`).
- `src/hip_kivi.hip` — LS-KIVI-72 and PF-KIVI-64 paged decode, prefill, tail sealing, in-place
  FP8-header Quest scoring (`k_score_pages_kivi`), fused batched Quest score+select
  (`k_quest_score_select_b`), and summarization (`k_summarize_full_kivi`).
- `src/hip_e8.hip` — Platonic E8 + modular GPU `e-means` `ProtoMem` sparse attention kernels.
- `src/hip_spec.hip` — lossless speculative verification (`k_verify_*`, `k_spec_cs_restore`,
  `k_attn_verify*`).
- `src/hip_dspark.hip` — native DSpark drafter kernels.
- `src/hip_iq4.hip` — IQ4 codebook, `deq16_iq4nl`/`_iq4xs`, and Q8_0 embedding row.
- `src/hip_stats.hip` — diagnostic/stats kernels.

## Correctness

Run `./tools/inkdev.sh gate` for the 1-load quality gate (baselines in `ref/iq4xs-gate.md`): two
greedy prompts, chat template, reasoning effort `none`, `--loop-cd 0`, 24 and 16 tokens, checked
in both `default` and `strict` parity modes. Any drift in gate output is a bug. Scope validation
to what changed (see `AGENTS.md`); `tools/inkdev.sh harness` caches compiled harnesses by mtime.
