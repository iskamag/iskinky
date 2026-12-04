#!/usr/bin/env bash
# host-side wrapper: run the latentstep driver inside the ink container under the GPU lock
set -euo pipefail
cmd=("$@")
exec docker exec -w /w/latent-wt/tools/latentstep ink flock /w/.inkling-gpu.lock \
  env INK_PAGED_KV=1 INK_VRAM_RESERVE=536870912 LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-10.0/lib \
  /w/latent-wt/target/release/latentstep "${cmd[@]}"
