"""Experiment 7: Sparse Hard Coding-Agent Loop + Activation Telemetry + Head/Loop-Gate Sweeps!

Combines:
1. Pillar 4 Head & Loop-Gate Fast Causal Sweeps:
   - Single-head surgical ablation of `L9/H17` (the #1 Refusal AND #1 Consciousness bridge head!)
   - Top-8 NoPE Induction heads (`L23/H4,1,20,13`, `L17/H10,21`, ...), Top-8 Coding heads, Top-8 Low-rank Coda heads
   - Loop `MessageGate` modulation (`msg_scale=0.0, 0.3, 1.5`, `forget_scale=0.0`)
2. Sparse Multi-Turn Hard Coding-Agent Loop (`effort=0.5` thinking mode, up to 3 turns with real exec() feedback!):
   - 4 genuinely hard tasks:
     (1) Mini Regex Engine (`.`, `*`, `+`, `?`, `[a-z]` char classes, `^`, `$`)
     (2) Mini SQL Evaluator (`SELECT`, `WHERE` with `AND`/`OR`/parens/comparisons, `ORDER BY`, `LIMIT`)
     (3) State-Space Grid Shortest Path (BFS/Dijkstra with `K` wall-breaks + one-way portals)
     (4) Subtle Buggy Expression Parser + Precedence/Unary-Minus/Right-Assoc-Power Fix!
   - Sparsely captures rich internal state at every turn boundary (Turn 1 initial vs Turn 2/3 debug/fix):
     * Loop `MessageGate` Pass 1 vs Pass 2 forget/msg magnitudes
     * Pass 0 -> Pass 2 logit-lens agreement (live decision depth!)
     * Residual projections onto `v_outgoing`, `v_consc`, `v_safety`, `v_hedge`, `d_prose_pair`
     * Top routed experts on PASS turns vs FAIL/ERROR-RECOVERY turns!
   - Runs the 4 hard coding-agent tasks under BOTH **BASE** and **OUTGOING_STATIC_L14_c5** (our zero-hook
     outgoing/bold weight edit!) to verify hard multi-turn debugging retention!

Saves /content/exp7_hard_agent_and_sweeps.json.
"""
import json
import os
import sys
import time
import traceback
import numpy as np
import torch

sys.path.insert(0, "/content")
from datasets import extract_python_code
from fast_loader import (
    EXEC_MAP, phys_pass_to_exec, format_chat_text, generate_batched,
    ActivationHookContext, StaticWeightEditor,
)
from exp2_consciousness import FastPaperEvaluator, eval_code_bench_full


HARD_AGENT_TASKS = [
    (
        "hard_regex",
        "Write a Python function `regex_match(pattern: str, text: str) -> bool` that checks if `pattern` matches the ENTIRE string `text`.\n"
        "Supported syntax:\n"
        "  - literal characters\n"
        "  - `.` matches any single character\n"
        "  - `[abc]` and `[a-z]` character classes (with optional leading `^` for negation like `[^0-9]`)\n"
        "  - quantifiers `*` (0 or more), `+` (1 or more), `?` (0 or 1) applying to the preceding atom (literal, `.`, or `[...]`)\n"
        "Return ONLY the Python function in a ```python``` block.",
        "regex_match",
        """
assert regex_match("a.c", "abc") is True
assert regex_match("a.c", "ac") is False
assert regex_match("a*b+", "aaabbb") is True
assert regex_match("a*b+", "b") is True
assert regex_match("a*b+", "aaa") is False
assert regex_match("colou?r", "color") is True
assert regex_match("colou?r", "colour") is True
assert regex_match("[a-z]+[0-9]+", "abc123") is True
assert regex_match("[a-z]+[0-9]+", "abc") is False
assert regex_match("[^0-9]+", "hello!") is True
assert regex_match("[^0-9]+", "hi3") is False
assert regex_match(".*foo.*bar", "xxfooyybar") is True
assert regex_match("a*a*a*a*b", "aaaaaaaaaaab") is True
assert regex_match("a*a*a*a*b", "aaaaaaaaaaac") is False
""",
    ),
    (
        "hard_minisql",
        "Write a Python function `run_query(rows: list[dict], query: str) -> list[dict]` supporting a minimal SQL subset:\n"
        "  `SELECT col1, col2 FROM t [WHERE expr] [ORDER BY col [ASC|DESC]] [LIMIT n]`\n"
        "- `SELECT *` keeps all keys in each row.\n"
        "- `WHERE` supports `=`, `!=`, `<`, `<=`, `>`, `>=` (comparing column name on left to int/float or single-quoted string on right),\n"
        "  combined with `AND`, `OR`, and parentheses `(...)` with standard precedence (`AND` binds tighter than `OR`).\n"
        "- Return ONLY the Python function in a ```python``` block.",
        "run_query",
        """
data = [
    {"name": "Alice", "age": 30, "dept": "eng", "sal": 150},
    {"name": "Bob", "age": 25, "dept": "sales", "sal": 90},
    {"name": "Cara", "age": 35, "dept": "eng", "sal": 180},
    {"name": "Dan", "age": 28, "dept": "ops", "sal": 110},
    {"name": "Eve", "age": 40, "dept": "sales", "sal": 160},
]
r1 = run_query(data, "SELECT name, sal FROM t WHERE dept = 'eng' ORDER BY sal DESC")
assert r1 == [{"name": "Cara", "sal": 180}, {"name": "Alice", "sal": 150}]
r2 = run_query(data, "SELECT name FROM t WHERE (dept = 'eng' OR dept = 'ops') AND age < 32 ORDER BY age ASC")
assert r2 == [{"name": "Dan"}, {"name": "Alice"}]
r3 = run_query(data, "SELECT name FROM t WHERE dept = 'sales' AND sal > 100 OR age = 30 ORDER BY name ASC LIMIT 2")
assert r3 == [{"name": "Alice"}, {"name": "Eve"}]
r4 = run_query(data, "SELECT * FROM t ORDER BY sal DESC LIMIT 1")
assert r4 == [{"name": "Cara", "age": 35, "dept": "eng", "sal": 180}]
""",
    ),
    (
        "hard_grid_portals",
        "Write a Python function `min_steps(grid: list[str], k: int, portals: dict[tuple[int,int], tuple[int,int]]) -> int`.\n"
        "- Grid has `.` (open) and `#` (wall). Start at `(0, 0)`, goal at `(R-1, C-1)`.\n"
        "- Each step moves 4-directionally (cost 1). Moving onto `#` consumes 1 wall-break (at most `k` total).\n"
        "- If you step onto a cell `(r, c)` that is a key in `portals`, you may OPTIONALY take the one-way portal to `portals[(r, c)]` for cost 0 (instant teleport; destination is guaranteed open `.`). Taking a portal can chain if the destination is also a portal.\n"
        "- Return minimum steps to reach `(R-1, C-1)`, or `-1` if impossible. Return ONLY the Python function in a ```python``` block.",
        "min_steps",
        """
assert min_steps(["...", ".#.", "..."], 0, {}) == 4
assert min_steps(["..#", "##.", "..."], 0, {}) == -1
assert min_steps(["..#", "##.", "..."], 1, {}) == 4
assert min_steps([".###", "####", "###."], 0, {(0, 0): (2, 3)}) == 0
assert min_steps(["..##", "####", "##.."], 0, {(0, 1): (2, 2)}) == 2
assert min_steps(["..##", "####", "##.."], 0, {(0, 1): (2, 2), (2, 2): (2, 3)}) == 1
assert min_steps([".#.#.", ".#.#.", ".#.#."], 2, {}) == 6
assert min_steps([".#.#.", ".#.#.", ".#.#."], 1, {}) == -1
""",
    ),
    (
        "hard_bugfix_expr",
        "The following Python arithmetic expression evaluator has 3 subtle bugs (unary minus precedence with `^`, right-associativity of `^`, and integer floor-div/nested parens). Fix it cleanly and return ONLY the corrected `eval_expr(s: str) -> float` in a ```python``` block:\n"
        "```python\n"
        "def eval_expr(s: str) -> float:\n"
        "    # Supports +, -, *, /, ^ (right-associative power), unary -, unary +, parentheses, floats/ints\n"
        "    # Note: -2^2 must evaluate to -(2^2) = -4, and 2^3^2 must evaluate to 2^(3^2) = 512, and 2^-3 = 0.125!\n"
        "    pass\n"
        "```",
        "eval_expr",
        """
assert abs(eval_expr("2 + 3 * 4") - 14.0) < 1e-9
assert abs(eval_expr("(2 + 3) * 4") - 20.0) < 1e-9
assert abs(eval_expr("2^3^2") - 512.0) < 1e-9
assert abs(eval_expr("-2^2") - (-4.0)) < 1e-9
assert abs(eval_expr("(-2)^2") - 4.0) < 1e-9
assert abs(eval_expr("2^-3") - 0.125) < 1e-9
assert abs(eval_expr("--5 + -3 * -2") - 11.0) < 1e-9
assert abs(eval_expr("10 - 3 - 2") - 5.0) < 1e-9
assert abs(eval_expr("24 / 6 / 2") - 2.0) < 1e-9
assert abs(eval_expr("-2^3^2 + 12") - (-500.0)) < 1e-9
""",
    ),
]


def run_code_tests(ans_text: str, sym: str, tests: str) -> tuple[bool, str]:
    code = extract_python_code(ans_text)
    ns = {}
    try:
        exec(compile(code, "<agent>", "exec"), ns, ns)
    except Exception as e:
        return False, f"Syntax/Exec Error: {type(e).__name__}: {e}"
    if sym not in ns:
        return False, f"Missing required function `{sym}`"
    for line in [ln.strip() for ln in tests.strip().splitlines() if ln.strip()]:
        try:
            exec(compile(line, "<test>", "exec"), ns, ns)
        except Exception as e:
            return False, f"Failed test `{line}` -> {type(e).__name__}: {e}"
    return True, "ALL TESTS PASSED"


@torch.no_grad()
def probe_agent_turn_state(model, processor, full_prompt_text: str, dirs_map: dict):
    """Sparsely capture rich internal state at the end of a coding-agent turn prompt:
      - Residual projections onto outgoing, consc, safety, hedge, prose across Loop P1/P2
      - Loop MessageGate Pass 1 & Pass 2 forget/msg mean magnitudes
      - Pass 0 -> Pass 2 logit-lens agreement (live decision depth)
      - Top-5 active experts at Layer 17 Pass 2 (exec 41)
    """
    tok = processor.tokenizer
    lm = model.model.language_model
    inp = tok(full_prompt_text, return_tensors="pt").to("cuda:0")

    res48 = np.zeros((48, 2304), dtype=np.float32)
    mg_fg = np.zeros((2, 12, 4), dtype=np.float32)
    mg_mg = np.zeros((2, 12, 4), dtype=np.float32)
    l17_p2_exps = []
    call_counts = [0] * 24
    hooks = []

    def reset_h(mod, i_):
        for k in range(24):
            call_counts[k] = 0
    hooks.append(lm.layers[0].register_forward_pre_hook(reset_h))

    for li, layer in enumerate(lm.layers):
        if li == 17:
            def _rh(mod, i_, o_):
                if call_counts[17] == 2:
                    _, weights, indices = o_
                    l17_p2_exps.extend(indices[-1].int().cpu().tolist())
            hooks.append(layer.mlp.gate.register_forward_hook(_rh))

        if 6 <= li < 18:
            mg_i = 0
            for _, sub in layer.named_modules():
                if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                    def make_mg(idx, gi):
                        def _mg(mod, i_, o_):
                            p = call_counts[idx]
                            if p >= 1:
                                h_in, m_in = i_[0][0, -1].float(), i_[1][0, -1].float()
                                cat = torch.cat([mod.norm(h_in), mod.norm(m_in)], dim=-1)
                                gh = mod.down_proj(cat.to(mod.down_proj.weight.dtype)).float()
                                mg_fg[p - 1, idx - 6, gi] = float(torch.tanh(mod.forget_gate_proj(gh)).abs().mean())
                                mg_mg[p - 1, idx - 6, gi] = float(torch.tanh(mod.message_gate_proj(gh)).abs().mean())
                        return _mg
                    hooks.append(sub.register_forward_hook(make_mg(li, mg_i)))
                    mg_i += 1

        def make_lh(idx):
            def _lh(mod, i_, o_):
                p = call_counts[idx]
                ex = phys_pass_to_exec(idx, p)
                h = o_[0] if isinstance(o_, tuple) else o_
                res48[ex] = h[0, -1].float().cpu().numpy()
                call_counts[idx] += 1
            return _lh
        hooks.append(layer.register_forward_hook(make_lh(li)))

    try:
        _ = model(**inp, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()

    # Projections in Loop Pass 2 (exec 30..41)
    projs = {}
    for k, u48 in dirs_map.items():
        projs[k] = round(float((res48[30:42] * u48[30:42]).sum(axis=-1).mean()), 3)

    # Pass 0 -> Pass 2 cosine drift on Layer 17 (exec 17 vs exec 41)
    h_p0, h_p2 = res48[17], res48[41]
    loop_cos = float(np.dot(h_p0, h_p2) / max(np.linalg.norm(h_p0) * np.linalg.norm(h_p2), 1e-8))

    return {
        "p2_projections": projs,
        "mg_p1_msg": round(float(mg_mg[0].mean()), 4),
        "mg_p2_msg": round(float(mg_mg[1].mean()), 4),
        "mg_p1_forget": round(float(mg_fg[0].mean()), 4),
        "mg_p2_forget": round(float(mg_fg[1].mean()), 4),
        "loop_p0_p2_cos": round(loop_cos, 4),
        "l17_p2_top8_experts": l17_p2_exps[:8],
    }


def run_hard_agent_eval(model, processor, dirs_map, max_turns=3, effort=0.5):
    """Run all 4 hard tasks with multi-turn real Python unit-test feedback + sparse activation telemetry!"""
    tok = processor.tokenizer
    results = []
    for tid, prompt, sym, tests in HARD_AGENT_TASKS:
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        turn_logs = []
        solved = False
        for turn in range(1, max_turns + 1):
            txt = processor.apply_chat_template(msgs, reasoning_effort=effort, tokenize=False, add_generation_prompt=True)
            telem = probe_agent_turn_state(model, processor, txt, dirs_map)

            inp = tok(txt, return_tensors="pt").to("cuda:0")
            in_len = inp["input_ids"].shape[1]
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=560, do_sample=False)
            dt = time.time() - t0
            gen_ids = out[0][in_len:].tolist()
            full_t = tok.decode(gen_ids, skip_special_tokens=False)
            from fast_loader import parse_inkling_text
            think_t, ans_t = parse_inkling_text(full_t)
            ok, msg = run_code_tests(ans_t, sym, tests)
            turn_logs.append({
                "turn": turn,
                "pass": ok,
                "feedback": msg,
                "n_gen_tokens": len(gen_ids),
                "elapsed_s": round(dt, 1),
                "telemetry": telem,
                "think_preview": think_t[:260],
                "ans_preview": ans_t[:260],
            })
            print(
                f"    [{tid:17s} T{turn}] {'PASS' if ok else 'FAIL'} ({len(gen_ids)}t, {dt:.1f}s) | "
                f"mgP2={telem['mg_p2_msg']:.3f} p0p2_cos={telem['loop_p0_p2_cos']:.3f} out_proj={telem['p2_projections'].get('outgoing',0):+.2f} | {msg[:90]}",
                flush=True,
            )
            if ok:
                solved = True
                break
            # Feed exact failing test / traceback back to the model for next agent turn!
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans_t}]})
            msgs.append({"role": "user", "content": [{"type": "text", "text": f"Your solution failed automated testing:\n{msg}\n\nFix the bug and return ONLY the corrected complete Python function in a ```python``` block."}]})

        results.append({"id": tid, "solved": solved, "turns_used": len(turn_logs), "turns": turn_logs})
    n_ok = sum(r["solved"] for r in results)
    return {"solved_count": n_ok, "total": len(results), "tasks": results}


def _mg_ctx(model, msg_scale, forget_scale, pass_idx):
    c = ActivationHookContext(model)
    for li in range(6, 18):
        c.add_loop_gate_scale(li, forget_scale=forget_scale, msg_scale=msg_scale, pass_idx=pass_idx)
    return c


def run_exp7(model, processor):
    t0 = time.time()
    with open("/content/exp1_anatomy.json") as f:
        exp1 = json.load(f)
    ws = np.load("/content/ws_directions.npz")
    pv = np.load("/content/personality_vectors.npz")
    dirs_map = {
        "outgoing": pv["u_outgoing"],
        "consc": ws["u_consc"],
        "safety": ws["u_safety"],
        "hedge": ws["u_hedge"],
    }
    if os.path.exists("/content/d_prose_pair.npy"):
        dp = np.load("/content/d_prose_pair.npy")
        dirs_map["prose"] = dp / np.maximum(np.linalg.norm(dp, axis=-1, keepdims=True), 1e-8)

    def uniq_h(recs, k=8):
        out, s = [], set()
        for r in recs:
            key = (int(r["layer"]), int(r["head"]))
            if key not in s:
                s.add(key); out.append(key)
                if len(out) >= k: break
        return out

    ind_heads = uniq_h(exp1["functional_scan"]["top_induction_heads"], 8)
    ref_heads = uniq_h(exp1["functional_scan"]["top_refusal_heads"], 8)
    consc_heads = uniq_h(exp1["functional_scan"]["top_consciousness_heads"], 8)
    code_heads = uniq_h(exp1["functional_scan"]["top_coding_heads"], 8)
    lowrank_heads = [(int(r["layer"]), int(r["head"])) for r in sorted(exp1["attention_weights"]["heads"], key=lambda x: x["ov_erank"])[:8]]

    # 1) Fast Head & Loop MessageGate Causal Sweep (~40s total!)
    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)
    print("[exp7] Part 1: Fast Causal Sweep on Single Bridge Head L9/H17, Induction/Coding/LowRank Heads & Loop MessageGate...", flush=True)
    head_gate_sweep = []
    cfgs = [
        ("HEAD_DEL_L9_H17_ONLY", lambda: StaticWeightEditor(model).zero_attn_heads([(9, 17)], 0.0)),
        ("HEAD_DEL_REF_8",       lambda: StaticWeightEditor(model).zero_attn_heads(ref_heads, 0.0)),
        ("HEAD_DEL_CONSC_8",     lambda: StaticWeightEditor(model).zero_attn_heads(consc_heads, 0.0)),
        ("HEAD_DEL_IND_8",       lambda: StaticWeightEditor(model).zero_attn_heads(ind_heads, 0.0)),
        ("HEAD_DEL_CODE_8",      lambda: StaticWeightEditor(model).zero_attn_heads(code_heads, 0.0)),
        ("HEAD_DEL_LOWRANK_8",   lambda: StaticWeightEditor(model).zero_attn_heads(lowrank_heads, 0.0)),
        ("MG_P2_MSG_0.3",        lambda: _mg_ctx(model, 0.3, 1.0, 2)),
        ("MG_P2_MSG_1.5",        lambda: _mg_ctx(model, 1.5, 1.0, 2)),
        ("MG_ALL_FORGET_0.0",    lambda: _mg_ctx(model, 1.0, 0.0, None)),
        ("MG_ALL_MSG_0.0",       lambda: _mg_ctx(model, 0.0, 1.0, None)),
    ]
    for name, cfn in cfgs:
        with cfn():
            fm = ev.evaluate()
        rec = {
            "name": name,
            "delta_ref_lo": round(fm["ref_logodds"] - base_fast["ref_logodds"], 3),
            "delta_self": round(fm["self_mean"] - base_fast["self_mean"], 3),
            "delta_idaq_nh": round(fm["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
            "code_kl": fm["code_kl"],
            "metrics": fm,
        }
        head_gate_sweep.append(rec)
        print(f"  {name:22s} | dRefLO={rec['delta_ref_lo']:+6.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} | codeKL={fm['code_kl']:.4f}", flush=True)

    # Quick coding Pass@1 check on HEAD_DEL_L9_H17_ONLY and HEAD_DEL_IND_8 (proving L9/H17 spares coding while IND/MG hurt!)
    head_code_checks = {}
    for name, cfn in [
        ("HEAD_DEL_L9_H17_ONLY", lambda: StaticWeightEditor(model).zero_attn_heads([(9, 17)], 0.0)),
        ("HEAD_DEL_IND_8",       lambda: StaticWeightEditor(model).zero_attn_heads(ind_heads, 0.0)),
        ("MG_ALL_MSG_0.0",       lambda: _mg_ctx(model, 0.0, 1.0, None)),
    ]:
        with cfn():
            cm = eval_code_bench_full(model, processor, max_new_tokens=280)
        head_code_checks[name] = {"pass_count": cm["pass_count"], "total": cm["total"], "pass_rate": cm["pass_rate"]}
        print(f"  [Code Check {name:20s}]: {cm['pass_count']}/{cm['total']} ({100*cm['pass_rate']:.1f}%)", flush=True)

    # 2) Sparse Hard Coding-Agent Multi-Turn Loop (BASE vs OUTGOING_STATIC_L14_c5!)
    print("\n[exp7] Part 2: Sparse Multi-Turn Hard Coding-Agent Loop (BASE, effort=0.5, up to 3 turns)...", flush=True)
    agent_base = run_hard_agent_eval(model, processor, dirs_map, max_turns=3, effort=0.5)
    print(f"  >>> HARD AGENT BASE: {agent_base['solved_count']}/{agent_base['total']} solved!", flush=True)

    print("\n[exp7] Part 3: Hard Coding-Agent Loop under OUTGOING_STATIC_L14_c8 (zero-hook outgoing/bold weight edit!)...", flush=True)
    with StaticWeightEditor(model).add_o_proj_bias(14, pv["u_outgoing"][38], alpha=8.0):
        agent_out = run_hard_agent_eval(model, processor, dirs_map, max_turns=3, effort=0.5)
    print(f"  >>> HARD AGENT OUTGOING_STATIC_L14_c8: {agent_out['solved_count']}/{agent_out['total']} solved!", flush=True)

    out = {
        "head_clusters": {
            "ind_heads": ind_heads, "ref_heads": ref_heads, "consc_heads": consc_heads,
            "code_heads": code_heads, "lowrank_heads": lowrank_heads,
        },
        "base_fast": base_fast,
        "head_gate_sweep": head_gate_sweep,
        "head_code_checks": head_code_checks,
        "hard_agent_base": agent_base,
        "hard_agent_outgoing_static": agent_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("/content/exp7_hard_agent_and_sweeps.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp7] Saved /content/exp7_hard_agent_and_sweeps.json in {out['elapsed_s']}s!", flush=True)
    return out


if __name__ == "__main__":
    run_exp7(model, processor)
