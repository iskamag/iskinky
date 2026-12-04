#!/usr/bin/env python3
"""Minimal tool-agent loop against `inkling serve-paged`, with an optional ContextBus needle.

Protocol: the model replies with one JSON object per turn:
  {"cmd": "<shell command>"}   run it in the crate, feed the output back
  {"done": true}               stop
The hidden tests are never in the workspace; they are copied in only at scoring time.

  python3 tools/bus_task/agent_bench.py --task builds/nyx --turns 8 --seed 1 \
      --base-url http://127.0.0.1:8091 --needle 3 --notice-file /tmp/notice.txt --out out.json
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SYSTEM = """You are a Rust engineer with a shell. Work in the current directory: a Cargo crate `nyx`.
The task spec is below. Use the `run_shell` tool to inspect files, edit them, compile and run
`cargo test --release`, read the failures, and iterate. Do not claim success without running the
tests. Keep the public API in src/lib.rs unchanged.

=== TASK SPEC ===
{spec}
"""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a bash command in the nyx crate. Use heredocs to write files.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}]


def http_json(url, body, timeout=600):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def build_prompt(spec, notice, history):
    sysmsg = SYSTEM.replace("{spec}", spec)
    if notice:
        sysmsg = notice + "\n\n" + sysmsg
    msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "Begin. Reply with one JSON action."}]
    msgs.extend(history)
    return msgs


def last_action(text):
    # try the whole reply, then every balanced {...} span (last valid wins)
    cands = [text.strip()]
    for i, ch in enumerate(text):
        if ch != "{": continue
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{": depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    cands.append(text[i:j+1]); break
    best = None
    for c in cands:
        try:
            obj = json.loads(c.strip().strip("`"))
        except Exception:
            continue
        if isinstance(obj, dict) and ("cmd" in obj or "command" in obj or obj.get("done")
                                      or obj.get("action") == "run_shell" or obj.get("tool") == "run_shell"):
            best = obj
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="local:Inkling-2-Mini-AD-IQ4_XS.gguf")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--needle", type=int, default=0)
    ap.add_argument("--gain", type=int, default=1)
    ap.add_argument("--marker", type=int, default=1)
    ap.add_argument("--notice-file", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmd-timeout", type=int, default=90)
    ap.add_argument("--max-output", type=int, default=4000)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--transcript", default="")
    ap.add_argument("--compare-ref", nargs="*", default=[])
    args = ap.parse_args()

    src = Path(args.task)
    work = Path(f"/tmp/nyx_run_{args.seed}_{os.getpid()}")
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(src, work, ignore=shutil.ignore_patterns("memo.md", "reference.rs", "hidden_tests.rs", "target"))
    spec = (work / "spec.md").read_text()
    notice = Path(args.notice_file).read_text() if args.notice_file else ""

    history = []
    turns = []
    trace = []
    ran_test = False
    t0 = time.time()
    for turn in range(args.turns):
        body = {
            "model": args.model,
            "messages": build_prompt(spec, notice, history),
            "max_tokens": args.max_tokens,
            "temperature": args.temp,
            "seed": args.seed * 1000 + turn,
            "stream": False,
            "tools": TOOLS,
        }
        if args.needle:
            body.update({"peer_needle": args.needle, "peer_gain": args.gain, "peer_marker": args.marker})
        try:
            resp = http_json(f"{args.base_url}/v1/chat/completions", body)
        except Exception as e:
            turns.append({"turn": turn, "error": str(e)})
            break
        msg = resp["choices"][0]["message"]
        text = msg.get("content") or ""
        usage = resp.get("usage", {})
        tcs = msg.get("tool_calls") or []
        rec = {"turn": turn, "usage": usage, "tool_calls": tcs, "reply_tail": text[-600:]}
        if usage.get("prompt_tokens", 0) + args.max_tokens > 32768 and usage.get("prompt_tokens", 0) > 20000:
            rec["result"] = "CONTEXT_WOULD_OVERFLOW"
            turns.append(rec); break
        if not tcs:
            act = last_action(text)
            cmd = act.get("cmd") or act.get("command") if act else None
            if cmd:
                tcs = [{"id": f"local{turn}", "function": {"name": "run_shell", "arguments": json.dumps({"command": cmd})}}]
            else:
                # no tool call: final answer; stop
                turns.append(rec); break
        trace.append("ASSISTANT: " + text[-4000:])
        history.append({"role": "assistant", "content": text, "tool_calls": tcs})
        for tc in tcs:
            fn = tc.get("function") or {}
            if fn.get("name") != "run_shell":
                out = f"unknown tool {fn.get('name')}"
            else:
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    a = {}
                cmd = a.get("command", "")
                if "cargo test" in cmd: ran_test = True
                try:
                    r = subprocess.run(["bash", "-lc", cmd], cwd=work, capture_output=True, text=True,
                                       timeout=args.cmd_timeout)
                    out = (r.stdout + r.stderr)[-args.max_output:]
                    out = f"(exit {r.returncode})\n" + out
                except subprocess.TimeoutExpired:
                    out = "TIMEOUT after %ds" % args.cmd_timeout
            trace.append("TOOL(" + cmd[:200] + "): " + out[-2500:])
            history.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
            rec.setdefault("results", []).append(out[:1200])
        turns.append(rec)
        if not ran_test and turn == args.turns - 2:
            history.append({"role": "user", "content": "Run `cargo test --release` before you finish and fix every failure."})

    # score with hidden tests
    hidden = src / "hidden_tests.rs"
    shutil.copy(hidden, work / "tests" / "hidden.rs")
    (work / "tests" / "smoke.rs").unlink(missing_ok=True)
    # restore the smoke tests in case the agent edited them (scoring uses hidden only)
    r = subprocess.run(["cargo", "test", "--release", "--test", "hidden", "--", "--test-threads=1"],
                       cwd=work, capture_output=True, text=True, timeout=300)
    out = r.stdout + r.stderr
    passed = sum(int(x) for x in re.findall(r"test result: (?:ok|FAILED)\. (\d+) passed", out))
    failed = sum(int(x) for x in re.findall(r"(\d+) failed", out))
    compile_ok = "error[E" not in out and "error: could not compile" not in out
    code = (work / "src" / "lib.rs").read_text() if (work / "src" / "lib.rs").exists() else ""
    def toks(x):
        import re as _re
        return _re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s]", x)
    def lcs(a, b):
        if not a or not b: return 0
        prev = [0]*(len(b)+1)
        for x in a:
            cur = [0]
            for j, y in enumerate(b, 1):
                cur.append(prev[j-1]+1 if x == y else max(prev[j], cur[-1]))
            prev = cur
        return prev[-1]
    ct = toks(code)
    sims = {}
    for ref in args.compare_ref:
        rt = toks(Path(ref).read_text())
        sims[Path(ref).name] = {"lcs_frac_of_reader": round(lcs(ct, rt) / max(1, len(ct)), 3),
                                "reader_tokens": len(ct), "ref_tokens": len(rt)}
    if args.transcript:
        Path(args.transcript).write_text("\n\n".join(trace))
    result = {
        "seed": args.seed, "needle": args.needle, "turns": turns, "similarity": sims,
        "code_tokens": len(ct),
        "passed": passed, "failed": failed, "compile_ok": compile_ok,
        "score": passed / (passed + failed) if passed + failed else 0.0,
        "wall_s": round(time.time() - t0, 1),
        "total_tokens": sum(t.get("usage", {}).get("total_tokens", 0) for t in turns),
        "completion_tokens": sum(t.get("usage", {}).get("completion_tokens", 0) for t in turns),
        "test_tail": out[-1500:],
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("seed", "needle", "passed", "failed", "score", "compile_ok", "wall_s", "total_tokens", "completion_tokens")}))
    if args.keep:
        Path(args.out).with_suffix(".workspace").write_text(str(work))
    else:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
