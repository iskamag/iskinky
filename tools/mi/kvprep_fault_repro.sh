#!/usr/bin/env bash
# Fresh-process regression check for the `k_packed_kvprep_b` scheduling hazard fixed in
# `src/hip_serve.hip`. Each iteration is one process with a hard timeout, container-side cleanup,
# and a wait for VRAM to return, so a faulted or hung run cannot poison the rest of the loop.
#
#   tools/mi/kvprep_fault_repro.sh [runs] [test-name] [suite]
#
# defaults: 3 runs, shared_kv_serve's contexts_insert_at_their_offsets (a seam mount, then a
# written tail: the shape that used to fault).
set -u
cd "$(dirname "$0")/../.."
runs="${1:-3}"; filter="${2:-contexts_insert_at_their_offsets}"; tbin="${3:-shared_kv_serve}"
lock=/w/.inkling-gpu.lock
work=/w/$(basename "$PWD")
mkdir -p /tmp/kvprep_repro && rm -f /tmp/kvprep_repro/*.log
exec_in() { timeout -s KILL 150 docker exec -w "$work" -e CARGO_TARGET_DIR="$work/target" \
  -e INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf -e INK_PAGED_KV=1 -e KV8Q_PAGED=1 \
  -e INK_VRAM_RESERVE=536870912 -e LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-10.0/lib "$@"; }
exec_in ink cargo test --release --test "$tbin" --no-run 2>&1 | grep -E "^error" | head -3
bin=$(docker exec ink bash -c "ls -t $work/target/release/build/inkling/*/out/$tbin-* 2>/dev/null | grep -v '\.d$' | head -1")
name=$(basename "$bin")
echo "binary: $bin"
pass=0; fault=0; hang=0
for i in $(seq 1 "$runs"); do
  log=/tmp/kvprep_repro/run_$i.log
  exec_in ink flock "$lock" "$bin" --ignored --nocapture --test-threads=1 "$filter" > "$log" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]]; then pass=$((pass+1)); echo "run $i: pass"
  elif [[ $rc -eq 137 || $rc -eq 124 ]]; then hang=$((hang+1)); echo "run $i: HANG (timeout)"
  else fault=$((fault+1)); echo "run $i: FAULT rc=$rc: $(grep -E 'Memory Fault|kernel: ' "$log" | head -1 | cut -c1-140)"; fi
  docker exec ink pkill -9 -f "$name" 2>/dev/null
  for _ in $(seq 1 12); do   # the VRAM comes back a few seconds after the kill
    used=$(timeout 15 docker exec ink rocm-smi --showmeminfo vram 2>/dev/null | grep Used | grep -oE '[0-9]+' | tail -1)
    [[ -n "${used:-}" && "$used" -lt 1500000000 ]] && break
    sleep 5
  done
done
echo "summary: pass=$pass fault=$fault hang=$hang (logs in /tmp/kvprep_repro)"
