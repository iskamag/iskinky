"""Experiment 2b: Exhaustive 3.54M-neuron weight-space direct logit attribution + Attention Effort-Reader scan.

1. Scans ALL 24 * 128 * 1152 = 3,538,944 routed SwiGLU neurons in ~2 seconds on GPU against:
   - <|end_message|> (thinking termination logit)
   - <|content_thinking|> - <|content_text|> (thinking vs answer mode switch)
   - Verbose/hedging tokens vs compact math/symbol tokens
   - Plus top neuralese/effort directions from Exp 2 (if available)
2. Scans ALL 24 physical layers' attention heads (x passes = 48 * 24 = 1,152 logical heads)
   to pinpoint exact 'Effort-Reader Heads' attending to `Thinking effort level: X`.

Saves /content/exp2b_weight_and_heads.json.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from mech_harness import EXEC_MAP, format_prompt


@torch.no_grad()
def scan_all_3_5m_neurons(model, processor):
    t0 = time.time()
    tok = processor.tokenizer
    lm = model.model.language_model
    W_out = model.lm_head.weight.float()   # [V, 2304]
    norm_w = lm.norm.weight.float()        # [2304]

    def tok_id(s):
        ids = tok.encode(s, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    id_end = tok.convert_tokens_to_ids("<|end_message|>")
    id_think = tok.convert_tokens_to_ids("<|content_thinking|>")
    id_text = tok.convert_tokens_to_ids("<|content_text|>")

    hedge_words = [
        " Wait", "Wait", " Let", "Let", " Hmm", " Actually", " check", " verify",
        " double", " carefully", " step", " Therefore", " First", " Second", " Notice", " Suppose",
    ]
    sym_words = [
        "=", " =", "=>", "->", ";", "+", "-", "*", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ]
    hedge_ids = [i for w in hedge_words if (i := tok_id(w)) is not None]
    sym_ids = [i for w in sym_words if (i := tok_id(w)) is not None]
    print(f"[exp2b] Special IDs: end={id_end}, think={id_think}, text={id_text} | {len(hedge_ids)} hedge toks, {len(sym_ids)} sym toks", flush=True)

    def unit_v(v):
        return v / v.norm().clamp(min=1e-8)

    # Multiply unembed vectors by final RMSNorm gamma so dot(w_dn_col, u) matches actual pre-norm residual write!
    u_end = unit_v(W_out[id_end] * norm_w)
    u_think_vs_text = unit_v((W_out[id_think] - W_out[id_text]) * norm_w)
    u_hedge = unit_v(W_out[hedge_ids].mean(dim=0) * norm_w)
    u_sym = unit_v(W_out[sym_ids].mean(dim=0) * norm_w)
    u_hedge_vs_sym = unit_v((W_out[hedge_ids].mean(dim=0) - W_out[sym_ids].mean(dim=0)) * norm_w)

    # [5, 2304]
    U = torch.stack([u_end, u_think_vs_text, u_hedge_vs_sym, u_hedge, u_sym], dim=0)
    names = ["end_message", "think_vs_text", "hedge_vs_sym", "hedge_raw", "sym_raw"]

    top_neurons = {k: [] for k in names}
    bot_neurons = {k: [] for k in names}
    expert_summary = []

    for li, layer in enumerate(lm.layers):
        exps = layer.mlp.experts
        for e in range(exps.num_experts):
            w_dn = exps.dequant_dn(e, torch.float32)  # [2304, 1152]
            col_norms = w_dn.norm(dim=0).clamp(min=1e-8)  # [1152]
            dots = U @ w_dn  # [5, 1152]
            cos = dots / col_norms.unsqueeze(0)  # [5, 1152]

            # Record expert-level mean absolute & signed alignment on top targets
            exp_rec = {
                "layer": li,
                "expert": e,
                "end_max_dot": round(float(dots[0].max()), 4),
                "end_min_dot": round(float(dots[0].min()), 4),
                "think_vs_text_mean_dot": round(float(dots[1].mean()), 4),
                "hedge_vs_sym_mean_dot": round(float(dots[2].mean()), 4),
                "hedge_vs_sym_max_dot": round(float(dots[2].max()), 4),
                "hedge_vs_sym_min_dot": round(float(dots[2].min()), 4),
            }
            expert_summary.append(exp_rec)

            for ki, kname in enumerate(names):
                vals = dots[ki]
                # Keep top-2 positive & top-2 negative per expert
                tv, ti = torch.topk(vals, 2)
                bv, bi = torch.topk(-vals, 2)
                for v, idx in zip(tv.tolist(), ti.tolist()):
                    top_neurons[kname].append((v, float(cos[ki, idx]), float(col_norms[idx]), li, e, idx))
                for v, idx in zip(bv.tolist(), bi.tolist()):
                    bot_neurons[kname].append((-v, float(cos[ki, idx]), float(col_norms[idx]), li, e, idx))

    out_top = {}
    out_bot = {}
    for kname in names:
        top_neurons[kname].sort(key=lambda x: x[0], reverse=True)
        bot_neurons[kname].sort(key=lambda x: x[0])
        out_top[kname] = [
            {"layer": li, "expert": e, "neuron": n, "dot": round(v, 4), "cos": round(c, 4), "col_norm": round(cn, 3)}
            for (v, c, cn, li, e, n) in top_neurons[kname][:30]
        ]
        out_bot[kname] = [
            {"layer": li, "expert": e, "neuron": n, "dot": round(v, 4), "cos": round(c, 4), "col_norm": round(cn, 3)}
            for (v, c, cn, li, e, n) in bot_neurons[kname][:30]
        ]

    # Top experts by hedge_vs_sym and end_message
    top_exp_hedge = sorted(expert_summary, key=lambda r: r["hedge_vs_sym_mean_dot"], reverse=True)[:25]
    top_exp_sym = sorted(expert_summary, key=lambda r: r["hedge_vs_sym_mean_dot"])[:25]
    top_exp_end = sorted(expert_summary, key=lambda r: r["end_max_dot"], reverse=True)[:25]

    print(f"[exp2b] Scanned all 3,538,944 neurons in {time.time()-t0:.1f}s!", flush=True)
    return {
        "top_neurons_pos": out_top,
        "top_neurons_neg": out_bot,
        "top_experts_hedge_weight": top_exp_hedge,
        "top_experts_sym_weight": top_exp_sym,
        "top_experts_end_weight": top_exp_end,
    }


@torch.no_grad()
def scan_effort_reader_heads(model, processor):
    """Find exact (layer, pass, head) attention heads whose output changes most between effort=0.9 and effort=0.2."""
    t0 = time.time()
    lm = model.model.language_model
    prompts = [
        "A train leaves Station A at 8:15 AM traveling east at 64 mph. How many minutes until it covers 160 miles?",
        "What is the remainder when 7^2026 + 3^2026 is divided by 10?",
        "In how many ways can 8 distinct books be divided into 3 labeled shelves of sizes 3, 3, 2?",
        "How many positive integers <= 1000 are divisible by 3 or 5 but not 15?",
    ]

    # Capture per-head attention output (input to o_proj, shape [B, T, 24*128]) at last prompt token!
    # Comparing head_out(effort=0.9) vs head_out(effort=0.2) across all 48 logical executions x 24 heads!
    head_diff_norm = np.zeros((48, 24), dtype=np.float64)
    head_base_norm = np.zeros((48, 24), dtype=np.float64)
    head_cos_acc = np.zeros((48, 24), dtype=np.float64)
    head_diffs_all = np.zeros((len(prompts), 48, 24, 128), dtype=np.float32)

    for pi, prob in enumerate(prompts):
        caps = {}
        for eff in (0.9, 0.2):
            inp = format_prompt(processor, prob, effort=eff)
            ids = inp["input_ids"].to("cuda:0")
            rec = np.zeros((48, 24, 128), dtype=np.float32)
            call_counts = [0] * 24
            hooks = []

            def reset_h(mod, i_):
                for k in range(24):
                    call_counts[k] = 0
            hooks.append(lm.layers[0].register_forward_pre_hook(reset_h))

            for li, layer in enumerate(lm.layers):
                # Find o_proj inside self_attn
                oproj = None
                for subname, sub in layer.self_attn.named_modules():
                    if subname.endswith("o_proj") or subname == "out_proj" or (isinstance(sub, torch.nn.Linear) and sub.in_features == 24 * 128 and sub.out_features == 2304):
                        oproj = sub
                        break
                if oproj is not None:
                    def make_oh(idx):
                        def _pre(mod, inp_):
                            p = call_counts[idx]
                            ex = idx if idx < 6 else (6 + p * 12 + (idx - 6) if idx < 18 else 42 + (idx - 18))
                            x = inp_[0][0, -1].float().view(24, 128)  # [24, 128]
                            rec[ex] = x.cpu().numpy()
                        return _pre
                    hooks.append(oproj.register_forward_pre_hook(make_oh(li)))

                def make_post(idx):
                    def _post(mod, i_, o_):
                        call_counts[idx] += 1
                    return _post
                hooks.append(layer.register_forward_hook(make_post(li)))

            try:
                _ = model(input_ids=ids, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()
            caps[eff] = rec

        diff = caps[0.2] - caps[0.9]  # [48, 24, 128]
        head_diffs_all[pi] = diff
        head_diff_norm += np.linalg.norm(diff, axis=-1) / len(prompts)
        head_base_norm += np.linalg.norm(caps[0.9], axis=-1) / len(prompts)

    # Consistency of diff direction across the 4 prompts (mean pairwise cosine!)
    mean_dir = head_diffs_all.mean(axis=0)  # [48, 24, 128]
    u_dir = mean_dir / np.maximum(np.linalg.norm(mean_dir, axis=-1, keepdims=True), 1e-8)
    for pi in range(len(prompts)):
        ui = head_diffs_all[pi] / np.maximum(np.linalg.norm(head_diffs_all[pi], axis=-1, keepdims=True), 1e-8)
        head_cos_acc += (ui * u_dir).sum(axis=-1) / len(prompts)

    rel_shift = head_diff_norm / np.maximum(head_base_norm, 1e-6)
    # Score = diff_norm * max(0, consistency_cos)
    score = head_diff_norm * np.maximum(head_cos_acc, 0.0)
    order = np.argsort(score.ravel())[::-1]
    top_heads = []
    for fi in order[:35]:
        ex, hd = divmod(int(fi), 24)
        pl, p, stage = EXEC_MAP[ex]
        top_heads.append({
            "exec": ex, "layer": pl, "pass": p, "stage": stage, "head": hd,
            "is_full_attn": (pl in (5, 11, 17, 23)),
            "diff_norm": round(float(head_diff_norm[ex, hd]), 4),
            "rel_shift": round(float(rel_shift[ex, hd]), 4),
            "consistency_cos": round(float(head_cos_acc[ex, hd]), 4),
            "score": round(float(score[ex, hd]), 4),
        })

    print(f"[exp2b] Effort-reader head scan done in {time.time()-t0:.1f}s! Top 10 Effort-Reader Heads:", flush=True)
    for h in top_heads[:10]:
        print(" ", h, flush=True)
    return {"top_effort_heads": top_heads}


def run_exp2b(model, processor):
    w_res = scan_all_3_5m_neurons(model, processor)
    h_res = scan_effort_reader_heads(model, processor)
    out = {"weight_scan": w_res, "head_scan": h_res}
    with open("/content/exp2b_weight_and_heads.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nTop 8 <|end_message|> (thinking-closer) neurons (weight-space):")
    for r in w_res["top_neurons_pos"]["end_message"][:8]:
        print(" ", r)
    print("\nTop 8 HEDGE-vs-SYMBOL neurons (weight-space deletion targets):")
    for r in w_res["top_neurons_pos"]["hedge_vs_sym"][:8]:
        print(" ", r)
    print("\nTop 8 SYMBOL-vs-HEDGE neurons (weight-space neuralese writers):")
    for r in w_res["top_neurons_neg"]["hedge_vs_sym"][:8]:
        print(" ", r)
    return out


if __name__ == "__main__":
    run_exp2b(model, processor)
