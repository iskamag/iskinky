#!/usr/bin/env bash
# KV-native HTTP smoke: publish tokens -> serve a Write/Map/Write plan -> release.
# Run inside the ink container from the repo root; it takes the GPU lock itself.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${KV_HTTP_PORT:-8094}"
MODEL="${INK_MODEL:-/models/Inkling-2-Mini-AD-IQ4_XS.gguf}"
export INK_VRAM_RESERVE="${INK_VRAM_RESERVE:-536870912}"
if [ "${MI_LOCK_HELD:-0}" != "1" ]; then
  exec 9>/w/.inkling-gpu.lock
  flock 9
fi
./target/release/inkling serve-paged -m "$MODEL" -c 4096 -b 2 --kivi72 \
  --port "$PORT" >/tmp/kv-native-http.log 2>&1 &
SRV=$!
trap 'kill -9 "$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { tail -30 /tmp/kv-native-http.log; exit 1; }

python3 - "$PORT" <<'PY'
import json, sys, urllib.error, urllib.request
port = sys.argv[1]
base = f"http://127.0.0.1:{port}"

def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())

# Token-level publish: no text, no chat template, no tokenizer round trip.
tokens = [1] * 64
pub = post("/v1/kv/publish", {"tokens": tokens, "sender": "plan", "summary": "64 tokens", "mode": "real"})
assert pub["tokens"] == len(tokens), pub
sid = pub["id"]

# A canonical plan: write one page, map one page of the span, then write a frontier token.
res = post("/v1/kv/serve", {
    "steps": [
        {"write": [1] * 32},
        {"map": {"id": sid, "from_page": 0, "pages": 1}},
        {"write": [1]},
    ],
    "max_new": 4,
    "seed": 7,
})
assert len(res["tokens"]) == 4 and res["prompt_tokens"] == 65, res
assert res["cached_tokens"] >= 32, res
print("serve:", res)

# Explicit embeddings publish as content, never text by default.
emb = post("/v1/kv/publish", {"tokens": tokens, "embd": [{"pos": 0, "vectors": [0.0] * 2304}],
                             "encoder_fp": "smoke-encoder", "sender": "vision"})
eid = emb["id"]
assert post("/context/release", {"id": eid})["status"] == "released"

# The span can leave VRAM -> Host -> Disk without losing its handle or lease; GET /kv/{id} exposes residency.
dem = post("/context/demote", {"id": sid})
assert dem["status"] == "demoted" and dem["tier"] == "host", dem
info = json.loads(urllib.request.urlopen(f"{base}/kv/{sid}", timeout=60).read())
assert info["tier"] == "host" and info["leases"] == 1 and info["bytes"] > 0 and info["has_seam"], info
dem_disk = post("/context/demote", {"id": sid, "tier": "disk"})
assert dem_disk["status"] == "demoted" and dem_disk["tier"] == "disk", dem_disk
info_disk = json.loads(urllib.request.urlopen(f"{base}/kv/{sid}", timeout=60).read())
assert info_disk["tier"] == "disk" and info_disk["leases"] == 1 and info_disk["bytes"] > 0, info_disk
# Serving from a Disk-tier span auto-promotes it back to VRAM; Step::Pad aligns a short write before map.
res_disk = post("/v1/kv/serve", {
    "steps": [
        {"write": [1, 2, 3]},
        {"pad": 29},
        {"map": {"id": sid, "from_page": 0, "pages": 1}},
        {"write": [1]},
    ],
    "max_new": 2,
    "seed": 7,
    "publish_output": True,
})
assert len(res_disk["tokens"]) == 2 and res_disk["padded_tokens"] == 29 and res_disk["mounted_pages"] == 1, res_disk
assert res_disk["finish_reason"] == "length" and "span_id" in res_disk, res_disk
info_back = json.loads(urllib.request.urlopen(f"{base}/kv/{sid}", timeout=60).read())
assert info_back["tier"] == "vram", info_back
assert post("/context/release", {"id": res_disk["span_id"]})["status"] == "released"
print("demote/promote:", dem, dem_disk, "serve_disk:", res_disk)

# Explicit seam policy: `seam: false` publishes full-attention pages only (0 SWA pinned), and Near mount replays.
noseam = post("/v1/kv/publish", {"tokens": tokens, "sender": "plan", "summary": "no-seam", "mode": "real", "seam": False})
nsid = noseam["id"]
ns_info = json.loads(urllib.request.urlopen(f"{base}/kv/{nsid}", timeout=60).read())
assert ns_info["has_seam"] is False and ns_info["has_first_logits"] is False, ns_info
res_ns = post("/v1/kv/serve", {"steps": [{"map": {"id": nsid}}, {"write": [1]}], "max_new": 2, "seed": 7})
assert len(res_ns["tokens"]) == 2 and res_ns["mounted_pages"] == 2, res_ns
assert post("/context/release", {"id": nsid})["status"] == "released"

# POST /v1/kv/forget: 404 on unknown/inactive request, 400 on invalid params.
try:
    post("/v1/kv/forget", {"id": 99999, "at": 0, "remove": 32})
    raise SystemExit("unknown forget id was accepted")
except urllib.error.HTTPError as e:
    assert e.code == 404, f"expected 404 for unknown forget id, got {e.code}"
try:
    post("/v1/kv/forget", {"id": 1, "at": -1, "remove": 32})
    raise SystemExit("negative forget offset was accepted")
except urllib.error.HTTPError as e:
    assert e.code == 400, f"expected 400 for negative forget offset, got {e.code}"

# A bad plan is a clean 4xx with a reason, never a hang or a GPU fault.
try:
    post("/v1/kv/serve", {"steps": [{"write": [1, 2]}, {"map": {"id": sid}}], "max_new": 2})
    raise SystemExit("unaligned map was accepted")
except urllib.error.HTTPError as e:
    assert e.code == 400, f"expected 400 for unaligned map, got {e.code}"
    print("unaligned map ->", e.code, json.loads(e.read())["error"])

post("/context/release", {"id": sid})
print("[kv_native_http] PASS")
PY
