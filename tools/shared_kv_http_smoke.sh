#!/usr/bin/env bash
# Shared-K/V HTTP smoke: publish -> list -> mount on a chat turn -> release -> list.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=8093
export INK_VRAM_RESERVE=536870912 INK_PAGE_SPLIT=0.45
if [ "${MI_LOCK_HELD:-0}" != "1" ]; then
  exec 9>/w/.inkling-gpu.lock
  flock 9
fi
./target/release/inkling serve-paged -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf -c 4096 -b 2 --kivi72 \
  --port "$PORT" > /tmp/skv-server.log 2>&1 &
SRV=$!
trap 'kill -9 "$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { tail -20 /tmp/skv-server.log; exit 1; }

python3 - "$PORT" <<'PY'
import json, sys, urllib.error, urllib.request
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"
def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())
def get(path):
    return json.loads(urllib.request.urlopen(base + path, timeout=60).read())

peer = ("The night train leaves platform nine at 23:40 and reaches the coast at 06:15, stopping "
        "only at the salt marsh and the old ferry pier, where the guard hands the mail to the "
        "ferryman and the ferryman signs for it in a book that lives in a tin box under the bench.")
pub = post("/context/publish", {"text": peer, "sender": "rail", "summary": "night timetable", "ttl": 0, "mode": "real"})
print("publish:", {k: pub[k] for k in ("status", "id", "tokens", "pages")})
notice = pub["notice"]
assert "rail" in notice and "id" in notice, notice

lst = get("/context")
assert any(c["id"] == pub["id"] for c in lst), lst
print("list:", lst)

turn = post("/v1/chat/completions", {
    "messages": [{"role": "system", "content": notice},
                 {"role": "user", "content": "What time does the train reach the coast?"}],
    "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none",
    "contexts": [{"id": pub["id"], "gain": 1, "at": 0}],
})
msg = turn["choices"][0]["message"]
text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
print("turn:", repr(text[:120]), "| usage", turn.get("usage"))
assert text.strip(), f"empty completion: {msg}"

# the same context on a second turn: still mounted, still works
turn2 = post("/v1/chat/completions", {
    "messages": [{"role": "system", "content": notice},
                 {"role": "user", "content": "And when does it stop at the ferry pier?"}],
    "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none",
    "contexts": [{"id": pub["id"], "gain": 2, "at": 0}],
})
m2 = turn2["choices"][0]["message"]
print("turn2 (gain 2):", repr(((m2.get("content") or "") + (m2.get("reasoning_content") or ""))[:120]))

# unknown context is a clean 4xx, not a hang
try:
    post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                  "max_tokens": 4, "contexts": [{"id": 9999, "gain": 1, "at": 0}]})
    raise SystemExit("unknown context was accepted")
except urllib.error.HTTPError as e:
    print("unknown context ->", e.code)

rel = post("/context/release", {"id": pub["id"]})
print("release:", rel)
lst = get("/context")
assert all(c["id"] != pub["id"] for c in lst), lst
st = get("/context/stats")
print("stats:", {k: st[k] for k in ("published", "attached", "detached", "released", "live", "live_pages", "attached_contexts")})
assert st["published"] >= 1 and st["attached"] >= 2 and st["detached"] >= 2 and st["released"] >= 1, st
assert st["attached_contexts"] == 0, st
print("[shared_kv_http] PASS")
PY
