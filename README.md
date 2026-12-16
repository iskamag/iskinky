# iskinky

A Rust + ROCm/HIP inference engine for Thinking Machines' **Inkling 2 Mini**
(`inkling2_loop`: 26.4B total / ~3.4B active looped MoE), reading GGUF weights directly
(`IQ4_XS`, `IQ4_NL`, `Q4_K`, `Q5_0`, `Q6_K`, `Q8_0`) on AMD GPUs (gfx10-class / ROCm).

## Features

- **Paged continuous-batching server** — OpenAI-compatible HTTP/SSE API (`serve-paged`)
  supporting up to 64 concurrent streams, unified mixed prefill + decode, tool calling,
  `reasoning_content` with thinking-budget enforcement, multimodal image inputs, and
  `/v1/tokenize` + `/v1/detokenize`.
- **Sub-byte KV compression & tiered memory** — Paged 32-token KV cache with **LS-KIVI-72**
  (default, 4-bit K/V) and **PF-KIVI-64** (3/4-bit asymmetric), alongside 8-bit (`--kv8`) and
  fp16 (`--fp16-kv`). Spans GPU VRAM, zero-copy pinned Host RAM (`--kv-host`), and NVMe disk
  spill (`--kv-disk`), plus dynamic CPU↔GPU offload (`--cpu-offload`) and async SDMA outer-layer
  weight streaming (`--weight-stream-layers`).
- **Paged sparse full attention** — Top-K sparse full-attention decoding and prefill
  (`--sparse-topk`) with GPU scoring and async host/disk prefetching (`--sparse-prefetch-k`).
- **Lossless speculative decoding** — Native GPU **DSpark** block-8 drafter (`--dspark`),
  zero-VRAM **loop self-speculation** (`--spec-loop`), and **prompt/n-gram lookup**
  (`--spec-lookup`), across both single-stream and multi-stream serving.
- **Position-free at the core** — Cross-user arbitrary-offset NoPE chunk reuse, persistent KV
  sessions with Suffix Cache Reuse (SCR), portable `.ikv` KV cartridges (`pack-ikv`,
  `/v1/ikv/mount`), and a KV-native API (`/v1/kv/*`) for multi-agent shared-KV swarms.
- **Loop-CD, vision & interpretability** — Loop-wise contrastive decoding (`--loop-cd`),
  zero-VRAM CPU/Host-RAM ViT vision encoding (`--mmproj`, `--image`), non-destructive `.qualia`
  adapters (`--qualia`), activation probing (`probe`), direction steering (`steer`), and the
  `tools/mi/` interpretability toolkit.

## Quick start

Requires Rust and ROCm (`hipcc` under `/opt/rocm`), or the provided container
([Dockerfile.rocm](Dockerfile.rocm)) via [`tools/inkdev.sh`](tools/inkdev.sh).

```sh
# Build (or `tools/inkdev.sh build` inside the dev container)
cargo build --release

# Interactive chat / one-shot generation
./target/release/inkling chat -m /path/to/Inkling-2-Mini-AD-IQ4_XS.gguf
./target/release/inkling run  -m /path/to/Inkling-2-Mini-AD-IQ4_XS.gguf -p "Explain NoPE"

# OpenAI-compatible multi-stream server
./target/release/inkling serve-paged -m /path/to/Inkling-2-Mini-AD-IQ4_XS.gguf \
    --port 8090 -b 8 --effort low
```

`-m/--model` defaults to `/models/Inkling-2-Mini-AD-IQ4_XS.gguf` (override with `INK_MODEL`).
Run `./target/release/inkling` with no arguments for the full list of commands and flags.

## Documentation

Deep-dive docs, build/kernel internals, and design notes live outside this README:

- [ROCM.md](ROCM.md) — build internals, hand-written HIP kernels, environment variables, and
  correctness gates.
- [docs/roadmap.md](docs/roadmap.md) — feature status and source map.
- [docs/paged-kv.md](docs/paged-kv.md) & [docs/multi-stream.md](docs/multi-stream.md) — paged
  KV layout, continuous batching, and serving architecture.
- [docs/sparse-attention.md](docs/sparse-attention.md) & [docs/sublinear-memory.md](docs/sublinear-memory.md) —
  KIVI quantization, sparse full attention, and memory hierarchy.
- [docs/specdec.md](docs/specdec.md) — speculative decoding (DSpark, loop self-spec, lookup).
- [docs/shared-kv.md](docs/shared-kv.md) & [docs/parallelism.md](docs/parallelism.md) — NoPE
  KV reuse, `.ikv` cartridges, SCR, and shared-KV swarms.
- [docs/research.md](docs/research.md), [docs/loop-cd.md](docs/loop-cd.md),
  [docs/loop-kv.md](docs/loop-kv.md), [docs/mi-ledger.md](docs/mi-ledger.md) — model
  internals, loop-pass behavior, and mechanistic interpretability.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see
[LICENSE](LICENSE). Covers engine source code only; model weights remain under their own terms.
