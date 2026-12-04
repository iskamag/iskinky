#!/usr/bin/env python3
"""One cartridge through the agent harness: build a Cargo crate from `spec.md`, scored on hidden tests.

The harness (`tools/bus_task/agent_bench.py`) hides `memo.md` on purpose -- its spec says operator
precedence is "pinned by the publisher memo and is not inferable from this file" -- so as a
*coding* measure it needs the memo supplied (`--notice`), otherwise even base cannot pass.

    python3 -m tools.mi.coding_eval --turns 6 --seeds 1 --out /tmp/base.json
    python3 -m tools.mi.coding_eval --qualia X.q2 --effort high --out /tmp/arm.json

Give it the GPU lock from outside (`tools.mi.gpuq run -- <this>`); it starts its own server.
"""
#!/usr/bin/env python3
"""Agent-harness run for one cartridge: builds the Cargo crate from spec.md, scored on hidden tests."""
import argparse, json, sys
sys.path.insert(0, ".")
from tools.mi import eval_harness as EH

ap = argparse.ArgumentParser()
ap.add_argument("--qualia", default="")
ap.add_argument("--turns", type=int, default=6)
ap.add_argument("--effort", default="low")
ap.add_argument("--seeds", default="1")
ap.add_argument("--notice", default="tools/bus_task/rust_task/memo.md")
ap.add_argument("--out", required=True)
a = ap.parse_args()
seeds = tuple(int(s) for s in a.seeds.split(","))
with EH.LocalServe(qualia=a.qualia or None, ctx=32768, batch=2,
                   extra=["--effort", a.effort]) as srv:
    rows = EH.run_coding(srv, turns=a.turns, seeds=seeds, notice_file=a.notice or None)
print(json.dumps(rows, indent=1))
json.dump({"qualia": a.qualia or None, "turns": a.turns, "rows": rows},
          open(a.out, "w"), indent=1)
