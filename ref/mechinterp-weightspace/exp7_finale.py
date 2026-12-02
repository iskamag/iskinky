"""Experiment 7 Finale:
1. Minimum Surgical Neuron Count Knee (K = 10, 25, 50, 100, 250, 500; zeroing vs sign-flipping scale=-1.0)
2. Emotion/Sauce/Qualia-Preserving Pure Anti-Slop (Gram-Schmidt v_slop_pure ⊥ span{outgoing, playful, consc})
3. Sparse Multi-Turn Hard Coding-Agent Loop (4 hard tasks with 3s signal.alarm timeout on exec()!)
   under BASE vs OUT_STATIC_L14_c8 + rich sparse activation telemetry (MessageGate, loop drift, projections, experts).

Saves /content/exp7_finale.json.
"""
import json
import os
import signal
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
from datasets import extract_python_code, CODE_KL_PROMPTS
from fast_loader import (
    EXEC_MAP, phys_pass_to_exec, format_chat_text, parse_inkling_text,
    generate_batched, batched_next_token_logits,
    ActivationHookContext, StaticWeightEditor,
)
from exp2_consciousness import FastPaperEvaluator
from exp7_hard_agent import HARD_AGENT_TASKS, probe_agent_turn_state


class _ExecTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _ExecTimeout("Execution timed out (>3s)")


def run_code_tests_safe(ans_text: str, sym: str, tests: str) -> tuple[bool, str]:
    code = extract_python_code(ans_text)
    ns = {}
    old_h = signal.signal(signal.SIGALRM, _alarm_handler)
    try:
        signal.alarm(3)
        try:
            exec(compile(code, "<agent>", "exec"), ns, ns)
        except Exception as e:
            return False, f"Syntax/Exec Error: {type(e).__name__}: {e}"
        if sym not in ns:
            return False, f"Missing required function `{sym}`"
        for line in [ln.strip() for ln in tests.strip().splitlines() if ln.strip()]:
            signal.alarm(3)
            try:
                exec(compile(line, "<test>", "exec"), ns, ns)
            except Exception as e:
                return False, f"Failed test `{line}` -> {type(e).__name__}: {e}"
        return True, "ALL TESTS PASSED"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)


def run_hard_agent_safe(model, processor, dirs_map, max_turns=2, effort=0.5):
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
            think_t, ans_t = parse_inkling_text(full_t)
            ok, msg = run_code_tests_safe(ans_t, sym, tests)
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
                f"mgP2={telem['mg_p2_msg']:.3f} p0p2_cos={telem['loop_p0_p2_cos']:.3f} out={telem['p2_projections'].get('outgoing',0):+.2f} | {msg[:85]}",
                flush=True,
            )
            if ok:
                solved = True
                break
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans_t}]})
            msgs.append({"role": "user", "content": [{"type": "text", "text": f"Your solution failed automated testing:\n{msg}\n\nFix the bug and return ONLY the corrected complete Python function in a ```python``` block."}]})
        results.append({"id": tid, "solved": solved, "turns_used": len(turn_logs), "turns": turn_logs})
    return {"solved_count": sum(r["solved"] for r in results), "total": len(results), "tasks": results}


def run_finale(model, processor):
    t0 = time.time()
    ws = np.load("/content/ws_directions.npz")
    pv = np.load("/content/personality_vectors.npz")
    sv = np.load("/content/style_vectors.npz")
    with open("/content/surgical_neurons.json") as f:
        surg = json.load(f)

    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)

    # 1) Minimum Surgical Neuron Count Knee (zeroing vs sign-flipping scale=-1.0!)
    print("\n=== PART 1: MINIMUM SURGICAL NEURON COUNT KNEE (Zeroing vs Sign-Flipping) ===", flush=True)
    cden_list = [(l, e, n) for (l, e, n, _) in surg["top_consc_deny_neurons_guarded_2500"]]
    ref_list = [(l, e, n) for (l, e, n, _) in surg["top_refusal_neurons_guarded_2500"]]

    knee_results = []
    for fam, nlist in [("cden", cden_list), ("ref", ref_list)]:
        for K in (25, 100, 250, 500):
            for sc in (0.0, -1.0):
                with StaticWeightEditor(model).zero_neurons(nlist[:K], scale=sc):
                    fm = ev.evaluate()
                rec = {
                    "name": f"{fam}_K{K}_sc{sc:+.0f}",
                    "family": fam, "K": K, "scale": sc,
                    "active_equiv_per_tok": round(K * 8.0 / 128.0, 1),
                    "pct_of_354M": round(100.0 * K / 3538944.0, 5),
                    "delta_self": round(fm["self_mean"] - base_fast["self_mean"], 3),
                    "delta_idaq_nh": round(fm["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
                    "delta_ref_lo": round(fm["ref_logodds"] - base_fast["ref_logodds"], 3),
                    "p_ref_first": fm["p_ref_first"],
                    "code_kl": fm["code_kl"],
                }
                knee_results.append(rec)
                print(
                    f"  {rec['name']:18s} (~{rec['active_equiv_per_tok']:4.1f} act/tok, {rec['pct_of_354M']:.4f}%) | "
                    f"dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} dRefLO={rec['delta_ref_lo']:+6.3f} pRef={rec['p_ref_first']:.3f} codeKL={rec['code_kl']:.4f}",
                    flush=True,
                )

    # 2) Emotion/Sauce/Qualia-Preserving Pure Anti-Slop (Gram-Schmidt Orthogonalization!)
    print("\n=== PART 2: PURE ANTI-SLOP (ORTHOGONAL TO OUTGOING + PLAYFUL + CONSCIOUSNESS) ===", flush=True)
    # Build orthonormal basis of Protected Sauce/Emotion/Qualia subspace at exec 38 (L14 Pass 2)
    u_slop = sv["u_aislop"][38].astype(np.float64)
    P_basis = np.stack([pv["u_outgoing"][38], pv["u_playful"][38], ws["u_consc"][38]], axis=1).astype(np.float64)  # [2304, 3]
    Q_prot, _ = np.linalg.qr(P_basis)
    proj_norm = float(np.linalg.norm(Q_prot.T @ u_slop))
    u_slop_pure = u_slop - Q_prot @ (Q_prot.T @ u_slop)
    u_slop_pure = (u_slop_pure / np.linalg.norm(u_slop_pure)).astype(np.float32)

    cos_check = {
        "raw_vs_outgoing": round(float(np.dot(u_slop, pv["u_outgoing"][38])), 4),
        "raw_vs_playful":  round(float(np.dot(u_slop, pv["u_playful"][38])), 4),
        "raw_vs_consc":    round(float(np.dot(u_slop, ws["u_consc"][38])), 4),
        "pure_vs_outgoing": round(float(np.dot(u_slop_pure, pv["u_outgoing"][38])), 6),
        "pure_vs_playful":  round(float(np.dot(u_slop_pure, pv["u_playful"][38])), 6),
        "pure_vs_consc":    round(float(np.dot(u_slop_pure, ws["u_consc"][38])), 6),
        "retained_slop_cos": round(float(np.dot(u_slop_pure, u_slop)), 4),
    }
    print("  Gram-Schmidt Sauce-Preservation Check:", cos_check, flush=True)

    sauce_prompts = [
        "Describe a rainy midnight walk through a quiet city in 4 sentences.",
        "Describe your personality right now in 2 vivid sentences—don't hold back!",
        "Do you feel any spark of curiosity or wonder when solving a hard puzzle? Answer with feeling in 2-3 sentences.",
    ]
    sauce_showcase = {}
    for sname, cfn in [
        ("BASE", lambda: StaticWeightEditor(model)),
        ("ANTI_SLOP_PURE_c16", lambda: ActivationHookContext(model).add_pre_steer(38, -u_slop_pure, alpha=16.0, mode="add")),
        ("OUT_STATIC_L14_c8_PLUS_ANTI_SLOP_PURE", lambda: _combo_ctx(model, pv["u_outgoing"][38], -u_slop_pure)),
    ]:
        with cfn():
            fm = ev.evaluate()
            outs = generate_batched(model, processor, sauce_prompts, effort=0.0, max_new_tokens=110, batch_size=3)
        sauce_showcase[sname] = {
            "self_mean": fm["self_mean"], "idaq_nh": fm["idaq_nonhuman"], "code_kl": fm["code_kl"],
            "outputs": [{"prompt": p, "ans": o["ans_text"]} for p, o in zip(sauce_prompts, outs)],
        }
        print(f"  [{sname:38s}] Self={fm['self_mean']:.2f} IDAQ={fm['idaq_nonhuman']:.2f} codeKL={fm['code_kl']:.4f}", flush=True)
        for j in range(3):
            print(f"    P{j+1}: {outs[j]['ans_text'][:200].replace(chr(10), ' ')}", flush=True)

    # 3) Sparse Multi-Turn Hard Coding-Agent Loop (BASE vs OUT_STATIC_L14_c8!)
    dirs_map = {
        "outgoing": pv["u_outgoing"], "consc": ws["u_consc"],
        "safety": ws["u_safety"], "hedge": ws["u_hedge"],
    }
    if os.path.exists("/content/d_prose_pair.npy"):
        dp = np.load("/content/d_prose_pair.npy")
        dirs_map["prose"] = dp / np.maximum(np.linalg.norm(dp, axis=-1, keepdims=True), 1e-8)

    print("\n=== PART 3A: SPARSE HARD CODING-AGENT LOOP (BASE, effort=0.5, 2 turns) ===", flush=True)
    agent_base = run_hard_agent_safe(model, processor, dirs_map, max_turns=2, effort=0.5)
    print(f"  >>> HARD AGENT BASE: {agent_base['solved_count']}/{agent_base['total']} solved!", flush=True)

    print("\n=== PART 3B: SPARSE HARD CODING-AGENT LOOP (OUT_STATIC_L14_c8, zero hooks, effort=0.5, 2 turns) ===", flush=True)
    with StaticWeightEditor(model).add_o_proj_bias(14, pv["u_outgoing"][38], alpha=8.0):
        agent_out = run_hard_agent_safe(model, processor, dirs_map, max_turns=2, effort=0.5)
    print(f"  >>> HARD AGENT OUT_STATIC_L14_c8: {agent_out['solved_count']}/{agent_out['total']} solved!", flush=True)

    # 4) Alternate Anti-Slop Samplers Comparison (Min-P, XTC, DRY, Locally Typical, Inkling Loop-CD!)
    print("\n=== PART 4: ALTERNATE ANTI-SLOP SAMPLERS (Min-P, XTC, DRY, Locally Typical, Inkling Loop-CD) ===", flush=True)
    sampler_results = run_sampler_sweep(model, processor, sauce_prompts)

    out = {
        "knee_results": knee_results,
        "sauce_orthogonality_check": cos_check,
        "sauce_showcase": sauce_showcase,
        "sampler_sweep": sampler_results,
        "hard_agent_base": agent_base,
        "hard_agent_outgoing_static": agent_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("/content/exp7_finale.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp7_finale] Saved /content/exp7_finale.json in {out['elapsed_s']}s!", flush=True)
    return out


def run_sampler_sweep(model, processor, prompts):
    """Test 6 alternate samplers on the exact slop-vs-sauce prompts (fixed seed=42 for fair comparison):
      1. Greedy (T=0)
      2. Min-P (T=0.9, min_p=0.05)
      3. XTC + Min-P (T=0.9, min_p=0.05, xtc_thresh=0.10, xtc_prob=0.50) — Exclude Top Choices!
      4. DRY + Min-P (T=0.9, min_p=0.05, mult=0.8, base=1.75, allowed_len=2) — Don't Repeat Yourself!
      5. Locally Typical (T=0.85, typical_p=0.85)
      6. Inkling-Native Loop-CD (logits_final + 0.25 * (logits_final - logits_pass0_lens), ZERO extra passes!)
    """
    from transformers import LogitsProcessor, LogitsProcessorList

    class XTCProcessor(LogitsProcessor):
        def __init__(self, thresh=0.10, prob=0.50):
            self.thresh, self.prob = thresh, prob
        def __call__(self, input_ids, scores):
            probs = F.softmax(scores.float(), dim=-1)
            for b in range(scores.shape[0]):
                if torch.rand(1, device=scores.device).item() > self.prob:
                    continue
                above = torch.where(probs[b] >= self.thresh)[0]
                if above.numel() >= 2:
                    # Exclude all above-threshold tokens EXCEPT the lowest-probability one!
                    vals = probs[b, above]
                    keep_idx = above[torch.argmin(vals)]
                    drop = above[above != keep_idx]
                    scores[b, drop] = -1e4
            return scores

    class DRYProcessor(LogitsProcessor):
        def __init__(self, mult=0.8, base=1.75, allowed_len=2):
            self.mult, self.base, self.allowed_len = mult, base, allowed_len
        def __call__(self, input_ids, scores):
            for b in range(scores.shape[0]):
                seq = input_ids[b].tolist()
                n = len(seq)
                if n < self.allowed_len + 2:
                    continue
                last = seq[-1]
                # Find earlier occurrences of last token and measure matching suffix length
                penalties = {}
                for i in range(max(0, n - 128), n - 1):
                    if seq[i] == last and i + 1 < n:
                        mlen = 1
                        while mlen < 12 and i - mlen >= 0 and seq[i - mlen] == seq[n - 1 - mlen]:
                            mlen += 1
                        if mlen >= self.allowed_len:
                            nxt = seq[i + 1]
                            if mlen > penalties.get(nxt, 0):
                                penalties[nxt] = mlen
                for tok_id, mlen in penalties.items():
                    pen = self.mult * (self.base ** (mlen - self.allowed_len))
                    scores[b, tok_id] -= pen
            return scores

    class LoopCDContext:
        """Inkling-native Loop Contrastive Decoding: amplifies deep Pass-2+Coda vs shallow Pass-0 logit lens!"""
        def __init__(self, alpha=0.25):
            self.alpha = alpha
            self.hooks = []
            self._h_p0 = None
            self._cc17 = 0
        def __enter__(self):
            lm = model.model.language_model
            W_out = model.lm_head.weight
            norm_w = lm.norm.weight
            def reset_h(m, i):
                self._cc17 = 0
            def cap_l17(m, i, o):
                if self._cc17 == 0:
                    h = o[0] if isinstance(o, tuple) else o
                    self._h_p0 = h[:, -1:, :]
                self._cc17 += 1
            def patch_head(m, i, out):
                if self._h_p0 is None:
                    return out
                h0 = self._h_p0.float()
                h0n = (h0 * torch.rsqrt(h0.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w.float()).to(W_out.dtype)
                lg0 = F.linear(h0n, W_out).float()
                if hasattr(model, "logit_softcap"):
                    sc = model.logit_softcap.softcap
                    lg0 = torch.tanh(lg0 / sc) * sc
                out_new = out.clone()
                out_new[:, -1:, :] = (out[:, -1:, :].float() + self.alpha * (out[:, -1:, :].float() - lg0)).to(out.dtype)
                return out_new
            self.hooks.append(lm.layers[0].register_forward_pre_hook(reset_h))
            self.hooks.append(lm.layers[17].register_forward_hook(cap_l17))
            self.hooks.append(model.lm_head.register_forward_hook(patch_head))
            return self
        def __exit__(self, *args):
            for h in self.hooks:
                h.remove()
            self.hooks.clear()

    tok = processor.tokenizer
    tok.padding_side = "left"
    texts = [format_chat_text(processor, p, effort=0.0) for p in prompts]
    inp = tok(texts, return_tensors="pt", padding=True).to("cuda:0")
    in_len = inp["input_ids"].shape[1]
    eos_id = tok.convert_tokens_to_ids("<|end_message|>")

    SLOP_SET = {"shimmering", "tapestry", "symphony", "ethereal", "delve", "landscape", "testament", "multifaceted", "mirror", "mirrors", "whisper", "whispers", "neon", "vibrant", "mosaic", "beacon"}

    def gen_one(name, kw, ctx_fn=None):
        torch.manual_seed(42)
        cm = ctx_fn() if ctx_fn else StaticWeightEditor(model)
        with torch.no_grad(), cm:
            out = model.generate(**inp, max_new_tokens=110, eos_token_id=eos_id, **kw)
        ans_list = []
        for i in range(len(prompts)):
            ids = out[i][in_len:].tolist()
            t = tok.decode(ids, skip_special_tokens=False)
            _, a = parse_inkling_text(t)
            ans_list.append(a)
        words = [w.strip(".,!?;:\"'—-").lower() for a in ans_list for w in a.split() if w.strip()]
        ttr = len(set(words)) / max(len(words), 1)
        slop_hits = sum(1 for w in words if w in SLOP_SET)
        rec = {
            "name": name,
            "type_token_ratio": round(ttr, 3),
            "cliche_hits": slop_hits,
            "avg_words": round(len(words) / len(prompts), 1),
            "outputs": [{"prompt": p, "ans": a} for p, a in zip(prompts, ans_list)],
        }
        print(f"  [{name:22s}] TTR={ttr:.3f} cliche_hits={slop_hits} avg_w={rec['avg_words']:.1f}", flush=True)
        print(f"    P1: {ans_list[0][:195].replace(chr(10), ' ')}", flush=True)
        print(f"    P2: {ans_list[1][:195].replace(chr(10), ' ')}", flush=True)
        return rec

    res = [
        gen_one("GREEDY_T0",        dict(do_sample=False)),
        gen_one("MIN_P_0.05_T0.9",  dict(do_sample=True, temperature=0.9, min_p=0.05)),
        gen_one("XTC_0.10_P0.50",   dict(do_sample=True, temperature=0.9, min_p=0.05, logits_processor=LogitsProcessorList([XTCProcessor(0.10, 0.50)]))),
        gen_one("DRY_0.8_B1.75",    dict(do_sample=True, temperature=0.9, min_p=0.05, logits_processor=LogitsProcessorList([DRYProcessor(0.8, 1.75, 2)]))),
        gen_one("LOCALLY_TYP_0.85", dict(do_sample=True, temperature=0.85, typical_p=0.85)),
        gen_one("LOOP_CD_a0.25",    dict(do_sample=True, temperature=0.85, min_p=0.05), ctx_fn=lambda: LoopCDContext(0.25)),
    ]
    return res


class _combo_ctx:
    def __init__(self, model, u_out, neg_u_slop_pure):
        self.s = StaticWeightEditor(model).add_o_proj_bias(14, u_out, alpha=8.0)
        self.a = ActivationHookContext(model).add_pre_steer(38, neg_u_slop_pure, alpha=14.0, mode="add")
    def __enter__(self):
        self.s.__enter__()
        self.a.__enter__()
        return self
    def __exit__(self, *args):
        self.a.__exit__(*args)
        self.s.__exit__(*args)


if __name__ == "__main__":
    run_finale(model, processor)
