#!/usr/bin/env bash
# Deterministic code-agent benchmark: naked AgenticMissionCodec
# Must be invoked under the GPU lock:  flock /home/iskam/src/vibe/newinky/.inkling-gpu.lock agent_bench.sh naked 3
set -euo pipefail
ARM=${1:-naked}; SEEDS=${2:-3}
HERE="$(cd "$(dirname "$0")" && pwd)"
TASK="${TASK_DIR:-$HERE/task/repo}"
OUT="$HERE/art/agent/$ARM"
PORT=8090
MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf
mkdir -p "$OUT"
cleanup(){ docker exec ink pkill -f "serve-paged.*--port $PORT" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
docker exec -d ink bash -lc "cd /w/latent-wt && INK_VRAM_RESERVE=536870912 INK_PAGE_SPLIT=0.45 \
  /w/latent-wt/target/release/inkling serve-paged -m $MODEL --kivi72 --cpu-offload -c 16384 -b 4 \
  --port $PORT --effort low >/tmp/latent-agent-server.log 2>&1"
for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "[agent] server failed"; docker exec ink tail -5 /tmp/latent-agent-server.log; exit 1; }
PROMPT="This workspace is a small Python library. calc.py has several bugs and test_calc.py is the test suite. Run 'python3 -m unittest -q', read the failures, fix calc.py so every test passes, and re-run the tests until they pass. Do not edit test_calc.py."
pass=0
for s in $(seq 1 "$SEEDS"); do
  ws="$OUT/ws_$s"; rm -rf "$ws"; cp -r "$TASK" "$ws"
  ( cd "$ws" && nobs --run -u --model local:Inkling-2-Mini-AD-IQ4_XS.gguf --bench --max-steps 80 --max-seconds 420 \
      --transcript "$OUT/run_$s.json" -p "$PROMPT" -- . ) >"$OUT/run_$s.out" 2>"$OUT/run_$s.err" || true
  if ( cd "$ws" && python3 -m unittest -q >/dev/null 2>&1 ); then echo "[agent] seed $s PASS"; pass=$((pass+1)); else echo "[agent] seed $s FAIL"; fi
  ( cd "$ws" && python3 -m unittest -q ) >"$OUT/tests_$s.txt" 2>&1 || true
done
echo "[agent] $ARM: $pass/$SEEDS pass@1"
