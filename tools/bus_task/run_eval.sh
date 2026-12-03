#!/usr/bin/env bash
# Reproducible peer-bus agent eval. Holds the GPU lock for the whole batch and always stops the
# server on exit, so a queued agent is never starved by a forgotten server.
#
#   PAGES=4 SEEDS="1 2 3" TURNS=6 MAXTOK=8192 tools/bus_task/run_eval.sh <out-dir>
#
# Prereq: a peer context file at $PEER (default tools/bus_task/peer_context.txt). It must contain
# the publisher's own trace/partial work, never the reference solution or hidden tests.
set -euo pipefail
OUT=${1:?usage: run_eval.sh <out-dir>}
SEEDS=${SEEDS:-"1 2 3"}
TURNS=${TURNS:-6}
MAXTOK=${MAXTOK:-8192}
CTX=${CTX:-32768}
B=${B:-2}
PEER=${PEER:-tools/bus_task/peer_context.txt}
MODEL=${MODEL:-/models/Inkling-2-Mini-AD-IQ4_XS.gguf}
PORT=${PORT:-8091}
mkdir -p "$OUT"
cd /w/swarm-wt

exec 9>/w/.inkling-gpu.lock
flock 9
trap 'kill -9 $SRV 2>/dev/null || true' EXIT

INK_VRAM_RESERVE=536870912 INK_PAGE_SPLIT=0.45 ./target/release/inkling serve-paged \
  -m "$MODEL" -c "$CTX" -b "$B" --kv4 --cpu-offload --host-cache-mib 6144 \
  --effort low --qualia ref/champions/inkling-calibrated.qualia --port "$PORT" \
  > "$OUT/server.log" 2>&1 &
SRV=$!
for _ in $(seq 60); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { tail -20 "$OUT/server.log"; exit 1; }

python3 - "$PEER" "$PORT" "$OUT" <<'PY'
import json, sys, urllib.request
peer, port, out = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(peer).read()
def pub(t, mode, name):
    body = json.dumps({"text": t, "sender": name, "summary": name, "ttl": 0, "mode": mode}).encode()
    d = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{port}/context/publish", data=body,
        headers={"Content-Type": "application/json"}), timeout=300).read())
    open(f"{out}/notice_{name}.txt", "w").write(d["notice"])
    return d["needle"]
ids = {"peer": pub(text, "real", "peer"), "zero": pub(text, "zero", "zero"),
       "header": pub(text, "header", "header")}
ids["shuffled"] = pub("\n".join(__import__("random").Random(3).sample(text.splitlines(), len(text.splitlines()))), "real", "shuffled")
json.dump(ids, open(f"{out}/needles.json", "w"))
print(ids)
PY

for seed in $SEEDS; do
  for arm in nobus notice peer zero header shuffled; do
    needle=0; extra=()
    case $arm in
      notice) extra=(--notice-file "$OUT/notice_peer.txt");;
      peer|zero|header|shuffled) needle=$(python3 -c "import json;print(json.load(open('$OUT/needles.json'))['$arm'])"); extra=(--notice-file "$OUT/notice_$([ $arm = peer ] && echo peer || echo $arm).txt");;
    esac
    python3 tools/bus_task/agent_bench.py --task tools/bus_task/rust_task \
      --turns "$TURNS" --max-tokens "$MAXTOK" --seed "$seed" --temp 1.0 \
      --needle "$needle" "${extra[@]}" \
      --compare-ref tools/bus_task/rust_task/reference.rs tools/bus_task/peer_code.rs \
      --out "$OUT/${arm}_s${seed}.json" >/dev/null
    python3 -c "import json;d=json.load(open('$OUT/${arm}_s${seed}.json'));print('$arm seed=$seed',d['passed'],'/',d['passed']+d['failed'],'turns',len(d['turns']),'tok',d['total_tokens'],'wall',d['wall_s'],'sim',d['similarity'].get('peer_code.rs'))"
  done
done
