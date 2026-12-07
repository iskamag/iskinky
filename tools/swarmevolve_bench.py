#!/usr/bin/env python3
"""End-to-end strictly token-space KV-native SwarmEvolve benchmark at wide batch (B=32..64).

Drives a live `inkling serve-paged` server using ONLY public token-space KV-native HTTP APIs:
  - POST /v1/tokenize, POST /v1/detokenize
  - POST /v1/kv/publish (shared problem spec published once, seam=false)
  - POST /v1/kv/serve   (Step::Map + Step::Write + Step::Pad, publish_output=true, publish_seam=false)
  - GET  /kv/{id}       (exact published page count for zero-copy output-only slicing)
  - POST /context/release (release non-elite spans every generation for bounded memory)
  - GET  /health, GET /stats

Zero latent reasoning, zero privileged prefixes: Gen 1+ child agents mount top elite agents'
already-computed KV output pages directly at arbitrary 32-token page offsets via NoPE `Step::Map`
for zero-prefill evolutionary crossover, paired with executable unit-test fitness diagnostics.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

KV_BLK = 32

PROBLEM_SPEC = """<|message_system|><|content_text|>You are an expert Python algorithm engineer. Write concise, complete, bug-free pure Python 3 code (under 40 lines) with no extra prose.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|><|message_user|><|content_text|>Implement `def match_glob(pattern: str, text: str) -> bool:` in pure Python (NO imports).
Return `True` iff the ENTIRE string `text` matches `pattern`.

Syntax:
1. `*` matches 0 or more characters (use O(P*T) DP/memoization so `a*a*a*a*a*a*a*b` vs 27 `a`s+`c` finishes instantly!).
2. `?` matches any single character.
3. `\\c` escapes literal character `c` (`\\*`, `\\?`, `\\[`, `\\\\`).
4. `[...]` matches one character: `[abc]` matches `a/b/c`, `[a-z]` matches range `'a' <= c <= 'z'`, `[!...]` or `[^...]` negates the class.

Keep the implementation concise (<40 lines, no comments) and complete. Output ONLY `def match_glob(pattern: str, text: str) -> bool:`.
"""

TEST_CASES: list[tuple[str, str, bool]] = [
    ("hello", "hello", True),
    ("hello", "hell", False),
    ("", "", True),
    ("*", "", True),
    ("?", "", False),
    ("a?c", "abc", True),
    ("a?c", "ac", False),
    ("a*c", "ac", True),
    ("a*c", "abbbbc", True),
    ("**a**b**", "xxayybzz", True),
    ("a*b*c", "axbyd", False),
    ("a*a*a*a*a*a*a*b", "aaaaaaaaaaaaaaaaaaaaaaaaaaac", False),
    ("f[aeiou]t", "fit", True),
    ("f[aeiou]t", "fxt", False),
    ("[a-z][0-9]", "k7", True),
    ("[a-z][0-9]", "K7", False),
    ("[!0-9]a", "xa", True),
    ("[!0-9]a", "5a", False),
    ("[^a-z]!", "9!", True),
    (r"a\*b", "a*b", True),
    (r"a\*b", "axxb", False),
    (r"a\?b\[c", "a?b[c", True),
    (r"[A-Z]*[0-9]\?[a-f]*", "Foo42?beef", True),
]

GEN0_STRATEGIES: list[str] = [
    "First compile `pattern` into a list of tokens `('STAR',)`, `('ANY',)`, `('LIT', ch)`, `('CLASS', neg, chars, ranges)`, then run bottom-up 2D or 1D DP over `(ti, pi)`.",
    "Parse `pattern` into match-op tokens first (handling `\\` escapes and `[...]` classes with `]` at index 0 and `-` ranges), then match with iterative DP.",
    "Use top-down memoized recursion with an explicit dict `memo[(pi, ti)]` after tokenizing `pattern` into ops so backtracking never blows up.",
    "Pay special attention to `\\` escapes (`\\*`, `\\?`, `\\[`), negated classes `[!...]` and `[^...]`, literal `]` as first class char, and literal `-` at class boundaries.",
    "Compile `pattern` into a sequence of matcher callables or tuples, collapse consecutive `*` tokens, and run O(P*T) boolean DP.",
    "Build a clean helper `parse_class(pattern, i)` that handles leading `!`/`^`, leading `]`, `a-z` ranges, and trailing `-`, then match using DP.",
    "Use 1D rolling-row DP `dp[j]` over text indices `0..len(text)` for each compiled pattern token; for `STAR`, propagate `True` rightward in O(T).",
    "Handle `[]a]` by allowing the first character inside `[` (or after `[!`/`[^`) to be literal `]` before checking for the closing `]`.",
    "Tokenize the pattern once into `('star', None)`, `('any', None)`, `('lit', c)`, or `('set', neg, allowed_set)` (expanding ranges with `chr(ord(a)..ord(b))`), then run DP.",
    "Use iterative DP table `dp = [False] * (len(text) + 1)` with `dp[0] = True`, updating row by row per parsed pattern token.",
    "Check empty pattern, leading `*`, and backslash escapes carefully; expand `[a-z]` via `range(ord(lo), ord(hi) + 1)` into a Python `set`.",
    "Write a concise, bug-free pure-Python matcher with an explicit token parser and `(pi, ti)` memo dict (no `functools` import needed).",
    "Ensure `[^...]` and `[!...]` both negate the character class, and that `a-` or `-a` inside `[...]` treats `-` literally.",
    "Parse `pattern` with a `while i < len(pattern)` loop: `\\` consumes next char literally, `[` parses a class until closing `]`, `*` is wildcard, `?` is single char.",
    "Focus on exact O(N*M) DP performance so `a*a*a*a*a*a*a*b` against 27 `a`s + `c` returns `False` instantly.",
    "Keep code clean and short (~35 lines): parse pattern into `(kind, data)` ops, then run a rolling DP array over `text`.",
]

MUTATION_DIRECTIVES: list[str] = [
    "Merge the cleanest parts of Candidate A and Candidate B, and fix EVERY failing test listed above.",
    "Keep Candidate A's DP engine and borrow Candidate B's pattern-class/escape fixes to pass all 25 tests.",
    "Combine Candidate B's tokenizer with Candidate A's polynomial-time DP, fixing every listed failure.",
    "Audit backslash escapes (`\\*`, `\\?`, `\\[`), negated classes (`[!...]`, `[^...]`), `[]a]`, and `[a-]`, and repair all failures.",
    "Synthesize a shorter, cleaner token-parser + rolling-DP `match_glob` that fixes all reported test failures.",
    "Fix every failed edge case above while keeping O(P*T) DP/memoization and zero imports.",
    "Carefully trace `parse_class` for leading `]`, leading/trailing `-`, `!`/`^` negation, and `a-z` ranges, and fix all failing cases.",
    "Produce one rock-solid pure-Python `match_glob(pattern: str, text: str) -> bool` passing 25/25 tests.",
]

FORBIDDEN_RE = re.compile(r"\b(import|__import__|eval|exec|compile|open|fnmatch|glob|pathlib)\b")
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

EVAL_RUNNER = r"""
import builtins, json, sys

code = sys.stdin.read()
tests = json.loads(sys.argv[1])
blocked = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "globals", "locals", "vars", "dir", "memoryview", "help", "exit", "quit"}
safe_builtins = {k: getattr(builtins, k) for k in dir(builtins) if k not in blocked}
ns = {"__builtins__": safe_builtins, "__name__": "__main__"}
try:
    exec(compile(code, "<agent>", "exec"), ns, ns)
except Exception as e:
    print(json.dumps({"compile_err": f"{type(e).__name__}: {e}", "passed": 0, "mask": 0, "failures": []}))
    sys.exit(0)

fn = ns.get("match_glob")
if not callable(fn):
    print(json.dumps({"compile_err": "missing callable match_glob", "passed": 0, "mask": 0, "failures": []}))
    sys.exit(0)

passed = 0
failures = []
mask = 0
for idx, (pat, txt, expected) in enumerate(tests):
    try:
        got = fn(pat, txt)
        if bool(got) is expected and isinstance(got, bool):
            passed += 1
            mask |= (1 << idx)
        else:
            failures.append(f"match_glob({pat!r}, {txt!r}) expected {expected} got {got!r}")
    except Exception as e:
        failures.append(f"match_glob({pat!r}, {txt!r}) raised {type(e).__name__}: {e}")

print(json.dumps({"compile_err": None, "passed": passed, "mask": mask, "failures": failures}))
"""


@dataclass
class AgentResult:
    gen: int
    idx: int
    req_id: int
    span_id: int | None
    prompt_pages: int
    out_pages: int
    prompt_tokens: int
    gen_tokens: int
    mounted_pages: int
    prefilled_tokens: int
    padded_tokens: int
    finish_reason: str
    text: str
    code: str | None
    passed: int
    total: int
    pass_mask: int
    fitness: float
    failures: list[str] = field(default_factory=list)
    error: str | None = None
    elapsed_s: float = 0.0


class HttpClient:
    def __init__(self, base_url: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str) -> dict[str, Any]:
        with urllib.request.urlopen(self.base_url + path, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def post(self, path: str, body: dict[str, Any], retries_503: int = 0) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(retries_503 + 1):
            req = urllib.request.Request(
                self.base_url + path,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                if e.code == 503 and attempt < retries_503:
                    time.sleep(0.25 * (attempt + 1))
                    continue
                raise RuntimeError(f"POST {path} -> HTTP {e.code}: {err_body}") from e
        raise RuntimeError(f"POST {path} exhausted retries")

    def tokenize(self, text: str, special: bool = True) -> tuple[list[int], int]:
        r = self.post("/v1/tokenize", {"text": text, "special": special})
        return r["tokens"], int(r["eos"])

    def detokenize(self, tokens: list[int]) -> str:
        if not tokens:
            return ""
        return self.post("/v1/detokenize", {"tokens": tokens})["text"]

    def release(self, span_id: int) -> None:
        try:
            self.post("/context/release", {"id": span_id})
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError):
            pass


def extract_code(text: str) -> str | None:
    m = CODE_BLOCK_RE.search(text)
    if m:
        code = m.group(1).strip()
        if "def match_glob" in code:
            return code
    if "def match_glob" in text:
        pos = text.find("def match_glob")
        cand = text[pos:]
        if "```" in cand:
            cand = cand[: cand.find("```")]
        return cand.strip()
    return None


def grade_code(code: str | None) -> tuple[int, int, float, list[str], str | None]:
    total = len(TEST_CASES)
    if not code:
        return 0, 0, 0.0, ["no Python code defining match_glob found"], "missing_code"
    if FORBIDDEN_RE.search(code):
        return 0, 0, 0.0, ["forbidden builtin/import used"], "forbidden"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", EVAL_RUNNER, json.dumps(TEST_CASES)],
            input=code,
            text=True,
            capture_output=True,
            timeout=1.5,
        )
    except subprocess.TimeoutExpired:
        return 0, 0, 0.0, ["execution timed out (exponential backtracking on a*a*...b)"], "timeout"
    if proc.returncode != 0 or not proc.stdout.strip():
        return 0, 0, 0.0, [f"runner error: {proc.stderr.strip()[:120]}"], "runner_err"
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return 0, 0, 0.0, ["malformed evaluator output"], "parse_err"
    if res.get("compile_err"):
        return 0, 0, 0.0, [f"compile error: {res['compile_err']}"], "compile_err"
    passed = int(res["passed"])
    mask = int(res.get("mask", 0))
    failures = list(res.get("failures", []))
    brevity = max(0.0, 1.0 - len(code) / 4000.0) * 0.005
    fitness = (passed / total) + brevity
    return passed, mask, fitness, failures, None


class PlanBuilder:
    """Builds strictly page-aligned KV-native Step::Write / Step::Pad / Step::Map plans."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.length: int = 0

    def write(self, tokens: list[int]) -> None:
        if not tokens:
            return
        if self.steps and "write" in self.steps[-1]:
            self.steps[-1]["write"].extend(tokens)
        else:
            self.steps.append({"write": list(tokens)})
        self.length += len(tokens)

    def pad(self, n: int) -> None:
        if n <= 0:
            return
        if self.steps and "pad" in self.steps[-1]:
            self.steps[-1]["pad"] += n
        else:
            self.steps.append({"pad": int(n)})
        self.length += n

    def pad_to_page(self) -> int:
        rem = (KV_BLK - (self.length % KV_BLK)) % KV_BLK
        if rem > 0:
            self.pad(rem)
        return rem

    def map_span(self, span_id: int, from_page: int, pages: int) -> None:
        assert pages > 0, "map_span requires pages > 0"
        self.pad_to_page()
        assert self.length % KV_BLK == 0
        self.steps.append({"map": {"id": int(span_id), "from_page": int(from_page), "pages": int(pages)}})
        self.length += pages * KV_BLK

    def finish_aligned_frontier(self, frontier_tokens: list[int]) -> int:
        """Align total prompt length to an exact multiple of 32 tokens with `frontier_tokens` last."""
        assert frontier_tokens, "frontier_tokens must be non-empty"
        rem = (KV_BLK - ((self.length + len(frontier_tokens)) % KV_BLK)) % KV_BLK
        if rem > 0:
            self.pad(rem)
        self.write(frontier_tokens)
        assert self.length % KV_BLK == 0, f"expected aligned prompt, got {self.length}"
        return self.length // KV_BLK


def select_elites(candidates: list[AgentResult], k: int = 4) -> list[AgentResult]:
    """Select top-k diverse elite agents with mountable KV output pages (`span_id` & `out_pages >= 1`)."""
    mountable = [c for c in candidates if c.span_id is not None and c.out_pages >= 1 and c.code is not None]
    if not mountable:
        mountable = [c for c in candidates if c.span_id is not None and c.out_pages >= 1]
    mountable.sort(key=lambda r: (r.passed, r.fitness, -len(r.code or "")), reverse=True)
    elites: list[AgentResult] = []
    seen_masks: set[int] = set()
    for c in mountable:
        if len(elites) >= k:
            break
        if c.pass_mask not in seen_masks or c.passed == len(TEST_CASES):
            elites.append(c)
            seen_masks.add(c.pass_mask)
    for c in mountable:
        if len(elites) >= k:
            break
        if c not in elites:
            elites.append(c)
    return elites


def compact_failures(agent: AgentResult, limit: int = 4) -> str:
    if agent.passed == agent.total:
        return f"Passed ALL {agent.total}/{agent.total} tests."
    sample = "; ".join(agent.failures[:limit])
    return f"Passed {agent.passed}/{agent.total}. Failures: {sample}"


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    client = HttpClient(args.url, timeout=args.timeout)
    health = client.get("/health")
    stats0 = client.get("/stats")
    n_tests = len(TEST_CASES)
    print(
        f"[swarmevolve] connected to {args.url} | streams={health['streams']} max_ctx={health['max_ctx']} "
        f"kv_fmt={health['kv_fmt']} kv_host={health['kv_host']} swa_window={health['swa_window']} "
        f"loop_cd={health['loop_cd']}"
    )
    assert health["streams"] >= args.batch, (
        f"server streams={health['streams']} < requested batch={args.batch}"
    )

    spec_toks, eos_tok = client.tokenize(PROBLEM_SPEC, special=True)
    space_toks, _ = client.tokenize(" ", special=False)
    pad_fill_tok = space_toks[0]
    spec_rem = (KV_BLK - (len(spec_toks) % KV_BLK)) % KV_BLK
    spec_toks_aligned = spec_toks + [pad_fill_tok] * spec_rem
    spec_pages = len(spec_toks_aligned) // KV_BLK
    assert len(spec_toks_aligned) % KV_BLK == 0

    end_msg_toks, _ = client.tokenize("<|end_message|>", special=True)
    end_samp_toks, _ = client.tokenize("<|content_model_end_sampling|>", special=True)
    frontier_prefix = "```python\n"
    frontier_toks, _ = client.tokenize(
        f"<|end_message|><|message_model|><|content_text|>{frontier_prefix}", special=True
    )
    stop_tokens = sorted(set(end_msg_toks + end_samp_toks + [eos_tok]))

    pub = client.post(
        "/v1/kv/publish",
        {
            "tokens": spec_toks_aligned,
            "sender": "swarmevolve-spec",
            "summary": "match_glob problem spec",
            "mode": "real",
            "seam": True,
        },
    )
    spec_span_id = int(pub["id"])
    spec_info = client.get(f"/kv/{spec_span_id}")
    assert int(spec_info["pages"]) == spec_pages, (spec_info, spec_pages)
    print(
        f"[swarmevolve] published shared spec span_id={spec_span_id} "
        f"({len(spec_toks_aligned)} toks = {spec_pages} pages, seam=true)"
    )

    gen0_strategy_toks = [
        client.tokenize(f"\nStrategy hint: {s}\n", special=False)[0] for s in GEN0_STRATEGIES
    ]
    bridge_cand_a_toks = client.tokenize("\nPrevious Candidate A (mounted KV):\n", special=False)[0]
    bridge_cand_b_toks = client.tokenize("\nPrevious Candidate B (mounted KV):\n", special=False)[0]

    def publish_aligned_header(toks: list[int], sender: str, summary: str) -> tuple[int, int]:
        rem = (KV_BLK - (len(toks) % KV_BLK)) % KV_BLK
        aligned = toks + [pad_fill_tok] * rem
        p = client.post(
            "/v1/kv/publish",
            {
                "tokens": aligned,
                "sender": sender,
                "summary": summary,
                "mode": "real",
                "seam": False,
            },
        )
        return int(p["id"]), len(aligned) // KV_BLK

    bridge_a_span_id, bridge_a_pages = publish_aligned_header(
        bridge_cand_a_toks, "swarmevolve-bridge-a", "Candidate A bridge header"
    )
    bridge_b_span_id, bridge_b_pages = publish_aligned_header(
        bridge_cand_b_toks, "swarmevolve-bridge-b", "Candidate B bridge header"
    )

    elites: list[AgentResult] = []
    live_elite_ids: set[int] = set()
    gen_summaries: list[dict[str, Any]] = []
    t_total_start = time.perf_counter()

    def build_plan(
        wave: int,
        idx: int,
        cur_elites: list[AgentResult],
        pair_fb_cache: dict[tuple[int, int, int], list[int]],
    ) -> tuple[list[dict[str, Any]], int, list[int]]:
        if wave == 0 or not cur_elites:
            pb = PlanBuilder()
            pb.map_span(spec_span_id, 0, spec_pages)
            pb.write(gen0_strategy_toks[idx % len(gen0_strategy_toks)])
            prompt_pages = pb.finish_aligned_frontier(frontier_toks)
            return pb.steps, prompt_pages, []

        n_el = len(cur_elites)
        ea = cur_elites[idx % n_el]
        eb = cur_elites[(idx // n_el + 1) % n_el] if n_el >= 2 else ea
        mi = idx % len(MUTATION_DIRECTIVES)
        key = (ea.span_id or 0, eb.span_id or 0, mi)
        if key not in pair_fb_cache:
            fb_text = (
                f"\nUnit-test feedback:\n"
                f"- Candidate A: {compact_failures(ea)}\n"
                f"- Candidate B: {compact_failures(eb)}\n"
                f"Instruction: {MUTATION_DIRECTIVES[mi]}\n"
                f"Write the improved pure-Python `match_glob(pattern: str, text: str) -> bool` now.\n"
            )
            pair_fb_cache[key] = client.tokenize(fb_text, special=False)[0]

        pb = PlanBuilder()
        pb.map_span(spec_span_id, 0, spec_pages)
        ea_pages = min(ea.out_pages, args.max_elite_pages)
        mounted_ids: list[int] = []
        if ea.span_id is not None and ea_pages > 0:
            pb.map_span(bridge_a_span_id, 0, bridge_a_pages)
            pb.map_span(ea.span_id, ea.prompt_pages, ea_pages)
            mounted_ids.append(ea.span_id)
        if eb.span_id != ea.span_id and eb.span_id is not None:
            eb_pages = min(eb.out_pages, args.max_elite_pages)
            if eb_pages > 0:
                pb.map_span(bridge_b_span_id, 0, bridge_b_pages)
                pb.map_span(eb.span_id, eb.prompt_pages, eb_pages)
                mounted_ids.append(eb.span_id)
        pb.write(pair_fb_cache[key])
        prompt_pages = pb.finish_aligned_frontier(frontier_toks)
        return pb.steps, prompt_pages, mounted_ids

    def run_single_agent(
        wave: int,
        idx: int,
        steps: list[dict[str, Any]],
        prompt_pages: int,
    ) -> AgentResult:
        a_t0 = time.perf_counter()
        temp = args.temp if wave == 0 else max(0.35, args.temp - 0.15 * wave)
        res = client.post(
            "/v1/kv/serve",
            {
                "steps": steps,
                "max_new": args.max_new,
                "temperature": temp,
                "top_k": 40,
                "top_p": 0.95,
                "seed": args.seed + wave * 1000 + idx,
                "stop_tokens": stop_tokens,
                "publish_output": True,
                "publish_seam": False,
                "publish_sender": f"g{wave}_a{idx}",
                "publish_summary": f"gen{wave} agent{idx}",
            },
            retries_503=12,
        )
        elapsed = time.perf_counter() - a_t0
        out_toks = res["tokens"]
        span_id = int(res["span_id"]) if "span_id" in res and res["span_id"] is not None else None
        out_pages = 0
        if span_id is not None:
            info = client.get(f"/kv/{span_id}")
            out_pages = max(0, int(info["pages"]) - prompt_pages)
        text = frontier_prefix + client.detokenize(out_toks)
        code = extract_code(text)
        passed, mask, fitness, failures, err = grade_code(code)
        return AgentResult(
            gen=wave,
            idx=idx,
            req_id=int(res["id"]),
            span_id=span_id,
            prompt_pages=prompt_pages,
            out_pages=out_pages,
            prompt_tokens=int(res["prompt_tokens"]),
            gen_tokens=len(out_toks),
            mounted_pages=int(res["mounted_pages"]),
            prefilled_tokens=int(res["prefilled_tokens"]),
            padded_tokens=int(res["padded_tokens"]),
            finish_reason=str(res["finish_reason"]),
            text=text,
            code=code,
            passed=passed,
            total=n_tests,
            pass_mask=mask,
            fitness=fitness,
            failures=failures,
            error=err,
            elapsed_s=elapsed,
        )

    steady_tok_s = 0.0
    try:
        if args.sync_gens:
            for gen in range(args.gens):
                g_stats_before = client.get("/stats")
                g_t0 = time.perf_counter()
                pair_fb_cache: dict[tuple[int, int, int], list[int]] = {}
                plans: list[tuple[int, list[dict[str, Any]], int]] = []
                for idx in range(args.batch):
                    steps, prompt_pages, _ = build_plan(gen, idx, elites, pair_fb_cache)
                    plans.append((idx, steps, prompt_pages))

                with concurrent.futures.ThreadPoolExecutor(max_workers=args.batch) as pool:
                    results = list(pool.map(lambda it: run_single_agent(gen, it[0], it[1], it[2]), plans))

                g_wall = time.perf_counter() - g_t0
                g_stats_after = client.get("/stats")

                combined = list(elites) + results
                next_elites = select_elites(combined, k=args.elites)
                next_elite_ids = {e.span_id for e in next_elites if e.span_id is not None}

                to_release: set[int] = set()
                for r in results:
                    if r.span_id is not None and r.span_id not in next_elite_ids:
                        to_release.add(r.span_id)
                for sid in live_elite_ids:
                    if sid not in next_elite_ids:
                        to_release.add(sid)
                for sid in to_release:
                    client.release(sid)
                elites = next_elites
                live_elite_ids = next_elite_ids

                scores = [r.passed for r in results]
                gen_toks = sum(r.gen_tokens for r in results)
                mounted_pgs = sum(r.mounted_pages for r in results)
                prefilled_toks = sum(r.prefilled_tokens for r in results)
                padded_toks = sum(r.padded_tokens for r in results)
                valid_cnt = sum(1 for r in results if r.code is not None and r.error != "compile_err")
                perfect_cnt = sum(1 for r in results if r.passed == n_tests)
                d_spec_rounds = g_stats_after["spec_rounds"] - g_stats_before["spec_rounds"]
                d_spec_prop = g_stats_after["spec_proposed"] - g_stats_before["spec_proposed"]
                d_spec_acc = g_stats_after["spec_accepted"] - g_stats_before["spec_accepted"]
                acc_pct = (100.0 * d_spec_acc / d_spec_prop) if d_spec_prop > 0 else 0.0
                agg_tps = gen_toks / max(g_wall, 1e-9)

                summary = {
                    "gen": gen,
                    "agents": len(results),
                    "wall_s": round(g_wall, 2),
                    "gen_tokens": gen_toks,
                    "agg_tok_s": round(agg_tps, 1),
                    "mounted_pages": mounted_pgs,
                    "kv_reuse_tokens": mounted_pgs * KV_BLK,
                    "prefilled_tokens": prefilled_toks,
                    "padded_tokens": padded_toks,
                    "valid_code": valid_cnt,
                    "mean_passed": round(statistics.mean(scores), 2),
                    "median_passed": round(statistics.median(scores), 2),
                    "best_passed": max(scores),
                    "elite_best_passed": elites[0].passed if elites else 0,
                    "perfect": perfect_cnt,
                    "total_tests": n_tests,
                    "spec_rounds": d_spec_rounds,
                    "spec_proposed": d_spec_prop,
                    "spec_accepted": d_spec_acc,
                    "spec_accept_pct": round(acc_pct, 1),
                    "released_spans": len(to_release),
                    "free_swa_pages": g_stats_after["free_swa_pages"],
                    "free_full_pages": g_stats_after["free_full_pages"],
                }
                gen_summaries.append(summary)
                print(
                    f"[Gen {gen}] B={len(results)} wall={g_wall:.1f}s gen={gen_toks} tok ({agg_tps:.1f} tok/s) | "
                    f"score mean={summary['mean_passed']:.2f}/{n_tests} med={summary['median_passed']:.1f} "
                    f"best={summary['best_passed']}/{n_tests} perfect={perfect_cnt}/{len(results)} valid={valid_cnt} | "
                    f"KV map={mounted_pgs} pg ({mounted_pgs * KV_BLK} tok reused) prefill={prefilled_toks} pad={padded_toks} | "
                    f"spec rounds={d_spec_rounds} acc={d_spec_acc}/{d_spec_prop} ({acc_pct:.1f}%) | "
                    f"free_swa={g_stats_after['free_swa_pages']} free_full={g_stats_after['free_full_pages']}"
                )
                if elites:
                    print(
                        f"  [Gen {gen} top elite] score={elites[0].passed}/{n_tests} finish={elites[0].finish_reason} "
                        f"toks={elites[0].gen_tokens} out_pg={elites[0].out_pages} | {compact_failures(elites[0], 2)}"
                    )
        else:
            # Continuous sliding-window steady-state evolution: keep ALL `B` slots 100% saturated
            # without generation-barrier tail stragglers; immediately refill every finished slot
            # with a next-wave offspring mounting the current top elites' KV pages via Step::Map!
            total_agents = args.batch * args.gens
            lock = threading.Lock()
            span_refs: dict[int, int] = {}
            retired_spans: set[int] = set()
            pair_fb_cache: dict[tuple[int, int, int], list[int]] = {}
            wave_results: list[list[AgentResult]] = [[] for _ in range(args.gens)]
            launched = 0
            completed = 0
            t_steady_start: float | None = None
            toks_steady_start = 0
            t_steady_end: float | None = None
            toks_steady_end = 0

            def release_if_unreferenced(sid: int) -> None:
                if sid not in live_elite_ids and span_refs.get(sid, 0) == 0:
                    retired_spans.discard(sid)
                    span_refs.pop(sid, None)
                    client.release(sid)

            def submit_next(pool: concurrent.futures.ThreadPoolExecutor) -> concurrent.futures.Future | None:
                nonlocal launched
                with lock:
                    if launched >= total_agents:
                        return None
                    agent_seq = launched
                    launched += 1
                    wave = agent_seq // args.batch
                    idx = agent_seq % args.batch
                    cur_elites = list(elites)
                    steps, prompt_pages, mounted_ids = build_plan(wave, idx, cur_elites, pair_fb_cache)
                    for sid in mounted_ids:
                        span_refs[sid] = span_refs.get(sid, 0) + 1
                return pool.submit(lambda: (run_single_agent(wave, idx, steps, prompt_pages), mounted_ids))

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.batch) as pool:
                in_flight: set[concurrent.futures.Future] = set()
                for _ in range(min(args.batch, total_agents)):
                    fut = submit_next(pool)
                    if fut is not None:
                        in_flight.add(fut)

                while in_flight:
                    done, in_flight = concurrent.futures.wait(
                        in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done:
                        r, mounted_ids = fut.result()
                        to_rel: list[int] = []
                        with lock:
                            completed += 1
                            wave_results[r.gen].append(r)
                            # Sample steady-state window while all B slots remain saturated
                            # (between first completion and final launch).
                            if t_steady_start is None and launched < total_agents:
                                st_now = client.get("/stats")
                                t_steady_start = time.perf_counter()
                                toks_steady_start = st_now["gen_tokens"]
                            for sid in mounted_ids:
                                ref = span_refs.get(sid, 1) - 1
                                if ref <= 0:
                                    span_refs.pop(sid, None)
                                else:
                                    span_refs[sid] = ref
                                if sid in retired_spans and span_refs.get(sid, 0) == 0:
                                    to_rel.append(sid)
                            next_elites = select_elites(list(elites) + [r], k=args.elites)
                            next_elite_ids = {e.span_id for e in next_elites if e.span_id is not None}
                            if r.span_id is not None and r.span_id not in next_elite_ids:
                                if span_refs.get(r.span_id, 0) == 0:
                                    to_rel.append(r.span_id)
                                else:
                                    retired_spans.add(r.span_id)
                            for sid in list(live_elite_ids):
                                if sid not in next_elite_ids:
                                    if span_refs.get(sid, 0) == 0:
                                        to_rel.append(sid)
                                    else:
                                        retired_spans.add(sid)
                            elites = next_elites
                            live_elite_ids = next_elite_ids
                            for sid in set(to_rel):
                                retired_spans.discard(sid)
                            if t_steady_end is None and launched >= total_agents:
                                st_now = client.get("/stats")
                                t_steady_end = time.perf_counter()
                                toks_steady_end = st_now["gen_tokens"]
                        for sid in set(to_rel):
                            client.release(sid)
                        nf = submit_next(pool)
                        if nf is not None:
                            in_flight.add(nf)

                for sid in list(retired_spans):
                    release_if_unreferenced(sid)

            if t_steady_start is not None and t_steady_end is not None and t_steady_end > t_steady_start:
                steady_tok_s = (toks_steady_end - toks_steady_start) / (t_steady_end - t_steady_start)

            st_after = client.get("/stats")
            for wave, results in enumerate(wave_results):
                scores = [r.passed for r in results]
                gen_toks = sum(r.gen_tokens for r in results)
                mounted_pgs = sum(r.mounted_pages for r in results)
                prefilled_toks = sum(r.prefilled_tokens for r in results)
                padded_toks = sum(r.padded_tokens for r in results)
                valid_cnt = sum(1 for r in results if r.code is not None and r.error != "compile_err")
                perfect_cnt = sum(1 for r in results if r.passed == n_tests)
                summary = {
                    "gen": wave,
                    "agents": len(results),
                    "gen_tokens": gen_toks,
                    "mounted_pages": mounted_pgs,
                    "kv_reuse_tokens": mounted_pgs * KV_BLK,
                    "prefilled_tokens": prefilled_toks,
                    "padded_tokens": padded_toks,
                    "valid_code": valid_cnt,
                    "mean_passed": round(statistics.mean(scores), 2) if scores else 0.0,
                    "median_passed": round(statistics.median(scores), 2) if scores else 0.0,
                    "best_passed": max(scores) if scores else 0,
                    "perfect": perfect_cnt,
                    "total_tests": n_tests,
                }
                gen_summaries.append(summary)
                print(
                    f"[Wave {wave}] N={len(results)} gen={gen_toks} tok | "
                    f"score mean={summary['mean_passed']:.2f}/{n_tests} med={summary['median_passed']:.1f} "
                    f"best={summary['best_passed']}/{n_tests} perfect={perfect_cnt}/{len(results)} valid={valid_cnt} | "
                    f"KV map={mounted_pgs} pg ({mounted_pgs * KV_BLK} tok reused) prefill={prefilled_toks} pad={padded_toks}"
                )
            if elites:
                print(
                    f"  [Top elite] score={elites[0].passed}/{n_tests} finish={elites[0].finish_reason} "
                    f"toks={elites[0].gen_tokens} out_pg={elites[0].out_pages} | {compact_failures(elites[0], 2)}"
                )
            _ = st_after
    finally:
        for sid in list(live_elite_ids):
            client.release(sid)
        client.release(bridge_a_span_id)
        client.release(bridge_b_span_id)
        client.release(spec_span_id)

    total_wall = time.perf_counter() - t_total_start
    stats_end = client.get("/stats")
    total_gen_toks = stats_end["gen_tokens"] - stats0["gen_tokens"]
    total_mounted = stats_end["mounted_pages"] - stats0["mounted_pages"]
    total_spec_rounds = stats_end["spec_rounds"] - stats0["spec_rounds"]
    total_spec_prop = stats_end["spec_proposed"] - stats0["spec_proposed"]
    total_spec_acc = stats_end["spec_accepted"] - stats0["spec_accepted"]

    report = {
        "batch": args.batch,
        "gens": args.gens,
        "mode": "sync" if args.sync_gens else "continuous",
        "max_new": args.max_new,
        "total_tests": n_tests,
        "total_wall_s": round(total_wall, 2),
        "peak_batch": stats_end["peak_batch"],
        "total_gen_tokens": total_gen_toks,
        "overall_agg_tok_s": round(total_gen_toks / max(total_wall, 1e-9), 1),
        "steady_state_tok_s": round(steady_tok_s, 1),
        "total_mounted_pages": total_mounted,
        "total_kv_reuse_tokens": total_mounted * KV_BLK,
        "total_spec_rounds": total_spec_rounds,
        "total_spec_proposed": total_spec_prop,
        "total_spec_accepted": total_spec_acc,
        "total_spec_accept_pct": round((100.0 * total_spec_acc / total_spec_prop) if total_spec_prop > 0 else 0.0, 1),
        "free_swa_after_release": stats_end["free_swa_pages"],
        "total_swa_pages": stats_end["total_swa_pages"],
        "free_full_after_release": stats_end["free_full_pages"],
        "total_full_pages": stats_end["total_full_pages"],
        "generations": gen_summaries,
        "best_solution_passed": elites[0].passed if elites else 0,
        "best_solution_code": elites[0].code if elites else None,
    }
    steady_note = f" | steady={report['steady_state_tok_s']:.1f} tok/s" if steady_tok_s > 0 else ""
    print(
        f"[swarmevolve SUMMARY] mode={report['mode']} B={args.batch} gens={args.gens} wall={total_wall:.1f}s | "
        f"peak_batch={report['peak_batch']} total_gen={total_gen_toks} ({report['overall_agg_tok_s']:.1f} tok/s{steady_note}) | "
        f"mounted={total_mounted} pg ({total_mounted * KV_BLK} tok reused) | "
        f"spec={total_spec_acc}/{total_spec_prop} ({report['total_spec_accept_pct']:.1f}%) | "
        f"best={report['best_solution_passed']}/{n_tests} | "
        f"free_swa={report['free_swa_after_release']}/{report['total_swa_pages']} "
        f"free_full={report['free_full_after_release']}/{report['total_full_pages']}"
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[swarmevolve] wrote report to {args.out}")

    assert report["peak_batch"] >= args.batch, f"expected peak_batch >= {args.batch}, got {report['peak_batch']}"
    assert total_mounted > 0, "expected KV-native Step::Map mounts > 0"
    if args.gens >= 2:
        assert gen_summaries[1]["mounted_pages"] > gen_summaries[0]["mounted_pages"], (
            f"expected Gen 1 elite crossover mounts ({gen_summaries[1]['mounted_pages']}) > Gen 0 spec-only mounts ({gen_summaries[0]['mounted_pages']})"
        )
    assert report["best_solution_passed"] >= 15, f"expected strong evolved coding score, got {report['best_solution_passed']}/{n_tests}"
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Strictly token-space KV-native SwarmEvolve benchmark")
    p.add_argument("--url", default="http://127.0.0.1:8095", help="Base URL of running `inkling serve-paged`")
    p.add_argument("--batch", type=int, default=64, help="Concurrent agents in flight (default 64)")
    p.add_argument("--gens", type=int, default=3, help="Number of evolutionary waves (total agents = batch * gens)")
    p.add_argument("--sync-gens", action="store_true", help="Wait for each generation barrier instead of continuous sliding-window refill")
    p.add_argument("--max-new", type=int, default=768, help="Max generated tokens per agent")
    p.add_argument("--elites", type=int, default=4, help="Top-K diverse elites retained for crossover")
    p.add_argument("--max-elite-pages", type=int, default=20, help="Cap mounted KV pages per elite parent")
    p.add_argument("--temp", type=float, default=0.7, help="Gen 0 sampling temperature (decays across gens)")
    p.add_argument("--seed", type=int, default=42, help="Base deterministic seed")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout (seconds)")
    p.add_argument("--out", default="", help="Optional path to write JSON benchmark report")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
