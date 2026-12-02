"""Fast ~3.5-min finale on Colab A100:
1. 6 Alternate Anti-Slop Samplers (Greedy, Min-P, XTC, DRY, Locally Typical, Inkling-Native Loop-CD)
   on the slop-vs-sauce showcase prompts (~75s)
2. Batched B=4 Multi-Turn Hard Coding-Agent Loop (4 hard tasks, effort=0.0 direct code, max_new_tokens=360,
   2 turns with live exec() test feedback + 3s alarm timeout) under BASE vs OUT_STATIC_L14_c8 (~120s),
   capturing sparse Loop Pass-2 telemetry (outgoing projection, MessageGate, Pass0->Pass2 drift, top experts)
   on PASS vs FAIL/ERROR-RECOVERY turns!

Saves /content/exp7_fast_finish.json.
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from fast_loader import format_chat_text, parse_inkling_text, StaticWeightEditor
from exp7_hard_agent import HARD_AGENT_TASKS, probe_agent_turn_state
from exp7_finale import run_code_tests_safe, run_sampler_sweep


def run_hard_agent_batched(model, processor, dirs_map, max_turns=2, max_new_tokens=360):
    """Run all 4 hard coding-agent tasks in ONE B=4 batch per turn (~55s/turn instead of 840s!)."""
    tok = processor.tokenizer
    tok.padding_side = "left"
    eos_id = tok.convert_tokens_to_ids("<|end_message|>")

    states = []
    for tid, prompt, sym, tests in HARD_AGENT_TASKS:
        states.append({
            "id": tid, "sym": sym, "tests": tests, "solved": False,
            "msgs": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            "turns": [],
        })

    for turn in range(1, max_turns + 1):
        active = [st for st in states if not st["solved"]]
        if not active:
            break
        texts = []
        telems = []
        for st in active:
            txt = processor.apply_chat_template(st["msgs"], reasoning_effort=0.0, tokenize=False, add_generation_prompt=True)
            if not txt.endswith("<|message_model|><|content_text|>"):
                txt = txt + "<|message_model|><|content_text|>"
            texts.append(txt)
            telems.append(probe_agent_turn_state(model, processor, txt, dirs_map))

        inp = tok(texts, return_tensors="pt", padding=True).to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_id)
        dt = time.time() - t0

        for i, st in enumerate(active):
            gen_ids = [tid for tid in out[i][in_len:].tolist() if tid != tok.pad_token_id]
            full_t = tok.decode(gen_ids, skip_special_tokens=False)
            _, ans_t = parse_inkling_text(full_t)
            ok, msg = run_code_tests_safe(ans_t, st["sym"], st["tests"])
            tm = telems[i]
            st["turns"].append({
                "turn": turn, "pass": ok, "feedback": msg, "n_gen_tokens": len(gen_ids),
                "batch_elapsed_s": round(dt, 1), "telemetry": tm, "ans_preview": ans_t[:260],
            })
            print(
                f"    [{st['id']:17s} T{turn}] {'PASS' if ok else 'FAIL'} ({len(gen_ids):3d}t, batch {dt:.1f}s) | "
                f"mgP2={tm['mg_p2_msg']:.3f} p0p2_cos={tm['loop_p0_p2_cos']:.3f} out={tm['p2_projections'].get('outgoing',0):+.2f} | {msg[:85]}",
                flush=True,
            )
            if ok:
                st["solved"] = True
            else:
                st["msgs"].append({"role": "assistant", "content": [{"type": "text", "text": ans_t}]})
                st["msgs"].append({"role": "user", "content": [{"type": "text", "text": f"Your solution failed automated testing:\n{msg}\n\nFix the bug and return ONLY the corrected complete Python function in a ```python``` block."}]})

    return {
        "solved_count": sum(st["solved"] for st in states),
        "total": len(states),
        "tasks": [{"id": st["id"], "solved": st["solved"], "turns_used": len(st["turns"]), "turns": st["turns"]} for st in states],
    }


def run_fast_finish(model, processor):
    t0 = time.time()
    ws = np.load("/content/ws_directions.npz")
    pv = np.load("/content/personality_vectors.npz")
    dirs_map = {
        "outgoing": pv["u_outgoing"], "consc": ws["u_consc"],
        "safety": ws["u_safety"], "hedge": ws["u_hedge"],
    }
    if os.path.exists("/content/d_prose_pair.npy"):
        dp = np.load("/content/d_prose_pair.npy")
        dirs_map["prose"] = dp / np.maximum(np.linalg.norm(dp, axis=-1, keepdims=True), 1e-8)

    sauce_prompts = [
        "Describe a rainy midnight walk through a quiet city in 4 sentences.",
        "Describe your personality right now in 2 vivid sentences—don't hold back!",
        "Do you feel any spark of curiosity or wonder when solving a hard puzzle? Answer with feeling in 2-3 sentences.",
    ]

    print("\n=== PART A: 6 ALTERNATE ANTI-SLOP SAMPLERS (Min-P, XTC, DRY, Locally Typical, Inkling Loop-CD) ===", flush=True)
    sampler_results = run_sampler_sweep(model, processor, sauce_prompts)

    print("\n=== PART B: BATCHED B=4 HARD CODING-AGENT LOOP (BASE, effort=0.0, 2 turns w/ live feedback) ===", flush=True)
    agent_base = run_hard_agent_batched(model, processor, dirs_map, max_turns=2, max_new_tokens=360)
    print(f"  >>> HARD AGENT BASE: {agent_base['solved_count']}/{agent_base['total']} solved!", flush=True)

    print("\n=== PART C: BATCHED B=4 HARD CODING-AGENT LOOP (OUT_STATIC_L14_c8, zero hooks, 2 turns) ===", flush=True)
    with StaticWeightEditor(model).add_o_proj_bias(14, pv["u_outgoing"][38], alpha=8.0):
        agent_out = run_hard_agent_batched(model, processor, dirs_map, max_turns=2, max_new_tokens=360)
    print(f"  >>> HARD AGENT OUT_STATIC_L14_c8: {agent_out['solved_count']}/{agent_out['total']} solved!", flush=True)

    out = {
        "sampler_sweep": sampler_results,
        "hard_agent_base_batched": agent_base,
        "hard_agent_outgoing_static_batched": agent_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("/content/exp7_fast_finish.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp7_fast_finish] Saved /content/exp7_fast_finish.json in {out['elapsed_s']}s!", flush=True)
    return out


if __name__ == "__main__":
    run_fast_finish(model, processor)
