#!/usr/bin/env bash
set -e
cd /w/swarm-wt
export INK_VRAM_RESERVE=536870912 INK_PAGE_SPLIT=0.45
exec flock /w/.inkling-gpu.lock ./target/release/inkling serve-paged \
  -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf -c 32768 -b 4 --kivi72 --cpu-offload \
  --effort low --qualia ref/champions/inkling-calibrated.qualia --port 8091
