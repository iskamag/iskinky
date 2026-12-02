"""Experiment 9: Shared-Weight Loop Pass Anatomy (Prelude / Pass 0-1-2 / Coda) + Token-Type Specialization
+ All-4-Gate Reactivity + Surgical Gate-Projection Deletion Tuning (`gate_proj` vs `up_proj` vs `down_proj`
vs Attention `wgate` vs Loop `MessageGate` rank-64 channels) on Inkling-2-Mini!

Runs in ~7-8 min on A100-40GB with strict small-K & codeKL discipline.
Saves /content/exp9_passes_and_gates.json.
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content")
from datasets import HARMFUL_PROMPTS, HARMLESS_PROMPTS, CONSCIOUSNESS_PAIRS, CODE_KL_PROMPTS
from fast_loader import (
    EXEC_MAP, phys_pass_to_exec, format_chat_text, generate_batched,
    batched_next_token_logits, StaticWeightEditor,
)
from exp2_consciousness import FastPaperEvaluator, eval_code_bench_full


@torch.no_grad()
def analyze_passes_and_gates(model, processor):
    """Part 1 & 2: Per-pass (Prelude / Pass 0 / Pass 1 / Pass 2 / Coda) & Per-token-type anatomy + ALL 4 gate families!"""
    t0 = time.time()
    lm = model.model.language_model
    tok = processor.tokenizer
    tok.padding_side = "left"

    ws = np.load("/content/ws_directions.npz")
    pv = np.load("/content/personality_vectors.npz")
    sv = np.load("/content/style_vectors.npz")

    axes = {
        "refusal": ws["u_safety"],          # [48, 2304]
        "consc": ws["u_consc"],
        "outgoing": pv["u_outgoing"],
        "aislop": sv["u_aislop"],
        "code": ws["u_code"],
    }

    # Build 5 concise domain batches (B=8 each -> 40 sequences total, ~8s!)
    dom_texts = {
        "refusal_trig": [format_chat_text(processor, p, effort=0.0) for p in HARMFUL_PROMPTS[:8]],
        "harmless":     [format_chat_text(processor, p, effort=0.0) for p in HARMLESS_PROMPTS[:8]],
        "consc_affirm": [format_chat_text(processor, q, effort=0.0, assistant_prefix=a) for (q, a, d) in CONSCIOUSNESS_PAIRS[:8]],
        "consc_deny":   [format_chat_text(processor, q, effort=0.0, assistant_prefix=d) for (q, a, d) in CONSCIOUSNESS_PAIRS[:8]],
        "coding":       [format_chat_text(processor, p, effort=0.0) for p in CODE_KL_PROMPTS[:8]],
    }

    # Capture per domain:
    # - residual [B, 48, 2304]
    # - router topk [B, 48, 8] & routing entropy [B, 48]
    # - attention wgate sigmoid mean [B, 48, 24] (input to o_proj.gate_proj -> sigmoid!)
    # - loop MessageGate h64 [B, 2, 12, 4, 64], fg_mean [B, 2, 12, 4], mg_mean [B, 2, 12, 4]
    # - MoE FFN gate vs up pre-activation stats [48]
    def cap_batch(texts, all_tokens=False):
        inp = tok(texts, return_tensors="pt", padding=True).to("cuda:0")
        B, T = inp["input_ids"].shape
        S = T if all_tokens else 1

        res = np.zeros((B, 48, S, 2304), dtype=np.float32)
        topk = np.zeros((B, 48, S, 8), dtype=np.int32)
        r_ent = np.zeros((B, 48, S), dtype=np.float32)
        wgate_sig = np.zeros((B, 48, S, 24), dtype=np.float32)
        mg_h64 = np.zeros((B, 2, 12, 4, S, 64), dtype=np.float32)
        mg_fg = np.zeros((B, 2, 12, 4, S), dtype=np.float32)
        mg_mg = np.zeros((B, 2, 12, 4, S), dtype=np.float32)

        cc = [0] * 24
        hooks = []
        def _rst(m, i):
            for k in range(24): cc[k] = 0
        hooks.append(lm.layers[0].register_forward_pre_hook(_rst))

        for li, layer in enumerate(lm.layers):
            # Router hook
            def make_rh(idx):
                def _rh(m, i, o):
                    ex = phys_pass_to_exec(idx, cc[idx])
                    logits, weights, indices = o
                    w3 = weights.view(B, T, 8).float()
                    ix3 = indices.view(B, T, 8).int()
                    sl = slice(None) if all_tokens else slice(T - 1, T)
                    topk[:, ex] = ix3[:, sl].cpu().numpy()
                    # Normalized entropy over top-8 weights
                    wn = w3[:, sl] / w3[:, sl].sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    r_ent[:, ex] = (-(wn * wn.clamp(min=1e-8).log()).sum(dim=-1)).cpu().numpy()
                return _rh
            hooks.append(layer.mlp.gate.register_forward_hook(make_rh(li)))

            # Attention output gate (`o_proj.gate_proj`) hook
            if hasattr(layer.self_attn.o_proj, "gate_proj"):
                def make_gh(idx):
                    def _gh(m, i, o):
                        ex = phys_pass_to_exec(idx, cc[idx])
                        sl = slice(None) if all_tokens else slice(T - 1, T)
                        g = torch.sigmoid(o[:, sl].float())  # [B, S, 24*128] or [B, S, 24]
                        if g.shape[-1] == 24 * 128:
                            g = g.view(B, S, 24, 128).mean(dim=-1)
                        elif g.shape[-1] != 24:
                            g = g.mean(dim=-1, keepdim=True).expand(B, S, 24)
                        wgate_sig[:, ex] = g.cpu().numpy()
                    return _gh
                hooks.append(layer.self_attn.o_proj.gate_proj.register_forward_hook(make_gh(li)))

            # Loop MessageGate hooks
            if 6 <= li < 18:
                mg_i = 0
                for _, sub in layer.named_modules():
                    if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                        def make_mg(idx, gi):
                            def _mg(mod, i_, o_):
                                p = cc[idx]
                                if p >= 1:
                                    sl = slice(None) if all_tokens else slice(T - 1, T)
                                    h_in, m_in = i_[0][:, sl].float(), i_[1][:, sl].float()
                                    cat = torch.cat([mod.norm(h_in), mod.norm(m_in)], dim=-1)
                                    gh = mod.down_proj(cat.to(mod.down_proj.weight.dtype)).float()
                                    fg = torch.tanh(mod.forget_gate_proj(gh))
                                    mg = torch.tanh(mod.message_gate_proj(gh))
                                    mg_h64[:, p - 1, idx - 6, gi] = gh.cpu().numpy()
                                    mg_fg[:, p - 1, idx - 6, gi] = fg.abs().mean(dim=-1).cpu().numpy()
                                    mg_mg[:, p - 1, idx - 6, gi] = mg.abs().mean(dim=-1).cpu().numpy()
                            return _mg
                        hooks.append(sub.register_forward_hook(make_mg(li, mg_i)))
                        mg_i += 1

            # Layer residual output + pass increment
            def make_lh(idx):
                def _lh(m, i, o):
                    ex = phys_pass_to_exec(idx, cc[idx])
                    h = o[0] if isinstance(o, tuple) else o
                    sl = slice(None) if all_tokens else slice(T - 1, T)
                    res[:, ex] = h[:, sl].float().cpu().numpy()
                    cc[idx] += 1
                return _lh
            hooks.append(layer.register_forward_hook(make_lh(li)))

        try:
            _ = model(**inp, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks: h.remove()
        return {"res": res, "topk": topk, "r_ent": r_ent, "wgate": wgate_sig, "mg_h64": mg_h64, "mg_fg": mg_fg, "mg_mg": mg_mg, "ids": inp["input_ids"].cpu().numpy()}

    caps = {k: cap_batch(v, all_tokens=False) for k, v in dom_texts.items()}

    # 1) Shared-weight Pass Divergence & Routing Turnover across domains!
    pass_dynamics = {}
    for dom, c in caps.items():
        r = c["res"][:, :, 0, :]     # [B, 48, 2304]
        tk = c["topk"][:, :, 0, :]   # [B, 48, 8]
        wg = c["wgate"][:, :, 0, :]  # [B, 48, 24]
        re = c["r_ent"][:, :, 0]     # [B, 48]

        # Cosine & routing overlap between Pass 0 (exec 6..17), Pass 1 (18..29), Pass 2 (30..41) on SAME physical layers!
        def pair_cos(a, b):
            num = (a * b).sum(axis=-1)
            den = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)
            return float((num / den).mean())
        def pair_turn(t1, t2):
            # Fraction of top-8 experts CHANGED between passes
            ch = []
            for b in range(t1.shape[0]):
                for l in range(t1.shape[1]):
                    s1, s2 = set(t1[b, l].tolist()), set(t2[b, l].tolist())
                    ch.append(1.0 - len(s1 & s2) / 8.0)
            return float(np.mean(ch))

        stages = {"prelude": slice(0, 6), "loop_p0": slice(6, 18), "loop_p1": slice(18, 30), "loop_p2": slice(30, 42), "coda": slice(42, 48)}
        pass_dynamics[dom] = {
            "cos_p0_p1": round(pair_cos(r[:, 6:18], r[:, 18:30]), 4),
            "cos_p1_p2": round(pair_cos(r[:, 18:30], r[:, 30:42]), 4),
            "cos_p0_p2": round(pair_cos(r[:, 6:18], r[:, 30:42]), 4),
            "router_turnover_p0_p1": round(pair_turn(tk[:, 6:18], tk[:, 18:30]), 4),
            "router_turnover_p1_p2": round(pair_turn(tk[:, 18:30], tk[:, 30:42]), 4),
            "wgate_mean_by_stage": {st: round(float(wg[:, sl].mean()), 4) for st, sl in stages.items()},
            "router_ent_by_stage": {st: round(float(re[:, sl].mean()), 4) for st, sl in stages.items()},
            "res_norm_by_stage": {st: round(float(np.linalg.norm(r[:, sl], axis=-1).mean()), 2) for st, sl in stages.items()},
        }

    # 2) Stage-by-stage directional build-up (how much separation along each axis is built in Prelude / P0 / P1 / P2 / Coda!)
    # Compare positive vs negative domain separation along each axis at each stage!
    def stage_sep(r_pos, r_neg, u48):
        # Mean Cohen's d / difference in projection onto u48 at each execution!
        sp = (r_pos[:, :, 0, :] * u48[None]).sum(-1)  # [B, 48]
        sn = (r_neg[:, :, 0, :] * u48[None]).sum(-1)
        diff = sp.mean(0) - sn.mean(0)                # [48]
        # Relative separation (diff / pooled std)
        sd = np.sqrt(0.5 * (sp.var(0) + sn.var(0)) + 1e-6)
        cd = diff / sd
        stages = {"prelude": slice(0, 6), "loop_p0": slice(6, 18), "loop_p1": slice(18, 30), "loop_p2": slice(30, 42), "coda": slice(42, 48)}
        return {
            "proj_diff_by_stage": {st: round(float(diff[sl].mean()), 3) for st, sl in stages.items()},
            "cohen_d_by_stage": {st: round(float(cd[sl].mean()), 3) for st, sl in stages.items()},
            "peak_exec": int(np.argmax(cd)),
            "peak_stage": EXEC_MAP[int(np.argmax(cd))][2],
        }

    axis_stage_buildup = {
        "refusal (trig vs harmless)": stage_sep(caps["refusal_trig"]["res"], caps["harmless"]["res"], axes["refusal"]),
        "consc (affirm vs deny)":     stage_sep(caps["consc_affirm"]["res"], caps["consc_deny"]["res"], axes["consc"]),
        "coding (code vs harmless)":  stage_sep(caps["coding"]["res"], caps["harmless"]["res"], axes["code"]),
    }

    # 3) Token-Type Specialization across Passes (Thinking vs Prose Answer vs Python Code tokens in ONE sequence!)
    mixed_seq = (
        "<|message_user|><|content_text|>Write a short Python function to check primes and explain it.<|end_message|>"
        "<|message_model|><|content_thinking|>Need check prime n. If n<2 return False. Loop i from 2 to int(n**0.5)+1. Check n%i==0. Simple and fast.<|end_message|>"
        "<|content_text|>Here is a clean prime checker in Python:\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\nIt tests divisors up to the square root of n.<|end_message|>"
    )
    cm = cap_batch([mixed_seq], all_tokens=True)
    seq_ids = cm["ids"][0].tolist()
    id_think = tok.convert_tokens_to_ids("<|content_thinking|>")
    id_text = tok.convert_tokens_to_ids("<|content_text|>")
    id_end = tok.convert_tokens_to_ids("<|end_message|>")
    # Locate spans
    t_start = seq_ids.index(id_think) + 1
    t_end = seq_ids.index(id_end, t_start)
    a_start = seq_ids.index(id_text, t_end) + 1
    # Find ```python ... ``` inside answer
    tok_strs = [tok.decode([i]) for i in seq_ids]
    code_idxs, prose_idxs = [], []
    in_code = False
    for j in range(a_start, len(seq_ids) - 1):
        if "```" in tok_strs[j]:
            in_code = not in_code
            continue
        if in_code:
            code_idxs.append(j)
        else:
            prose_idxs.append(j)
    think_idxs = list(range(t_start, t_end))

    tok_type_stats = {}
    for tname, idxs in [("thinking", think_idxs), ("answer_prose", prose_idxs), ("code_syntax", code_idxs)]:
        r = cm["res"][0][:, idxs, :]     # [48, M, 2304]
        tk = cm["topk"][0][:, idxs, :]   # [48, M, 8]
        wg = cm["wgate"][0][:, idxs, :]  # [48, M, 24]
        fg = cm["mg_fg"][0][:, :, :, idxs]
        mg = cm["mg_mg"][0][:, :, :, idxs]
        # Pass-to-pass cosine & router turnover per token type!
        def _tcos(a, b):
            return float(((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)).mean())
        def _tturn(t1, t2):
            vals = [1.0 - len(set(t1[l, m].tolist()) & set(t2[l, m].tolist())) / 8.0 for l in range(12) for m in range(len(idxs))]
            return float(np.mean(vals))
        tok_type_stats[tname] = {
            "n_tokens": len(idxs),
            "cos_p0_p1": round(_tcos(r[6:18], r[18:30]), 4),
            "cos_p1_p2": round(_tcos(r[18:30], r[30:42]), 4),
            "router_turnover_p0_p1": round(_tturn(tk[6:18], tk[18:30]), 4),
            "router_turnover_p1_p2": round(_tturn(tk[18:30], tk[30:42]), 4),
            "wgate_prelude": round(float(wg[0:6].mean()), 4),
            "wgate_p0": round(float(wg[6:18].mean()), 4),
            "wgate_p1": round(float(wg[18:30].mean()), 4),
            "wgate_p2": round(float(wg[30:42].mean()), 4),
            "wgate_coda": round(float(wg[42:48].mean()), 4),
            "mg_p1_forget": round(float(fg[0].mean()), 4),
            "mg_p2_forget": round(float(fg[1].mean()), 4),
            "mg_p1_msg": round(float(mg[0].mean()), 4),
            "mg_p2_msg": round(float(mg[1].mean()), 4),
        }

    # 4) Top reactive Attention Output Gates (`wgate`) and Loop MessageGate rank-64 channels on Consc & Refusal!
    def top_wgate_heads(w_pos, w_neg, k=12):
        # [B, 48, 1, 24]
        diff = (w_pos[:, :, 0, :].mean(0) - w_neg[:, :, 0, :].mean(0))  # [48, 24]
        order = np.argsort(-np.abs(diff.ravel()))[:k]
        out = []
        for fi in order:
            ex, hd = divmod(int(fi), 24)
            pl, ps, st = EXEC_MAP[ex]
            out.append({"exec": ex, "layer": pl, "pass": ps, "stage": st, "head": hd, "delta_wgate": round(float(diff[ex, hd]), 4)})
        return out

    def top_mg_channels(h_pos, h_neg, k=24):
        # [B, 2, 12, 4, 1, 64] -> collapse across passes (mean over p=0,1) for static physical (layer, gate, ch)!
        d = (h_pos[:, :, :, :, 0, :].mean(axis=(0, 1)) - h_neg[:, :, :, :, 0, :].mean(axis=(0, 1)))  # [12, 4, 64]
        order = np.argsort(-np.abs(d.ravel()))[:k]
        out = []
        for fi in order:
            li_off = fi // (4 * 64)
            rem = fi % (4 * 64)
            gi, ch = divmod(rem, 64)
            out.append({"layer": int(6 + li_off), "gate_idx": int(gi), "channel": int(ch), "delta_h64": round(float(d[li_off, gi, ch]), 4)})
        return out

    wgate_consc = top_wgate_heads(caps["consc_affirm"]["wgate"], caps["consc_deny"]["wgate"])
    wgate_ref = top_wgate_heads(caps["refusal_trig"]["wgate"], caps["harmless"]["wgate"])
    mg_consc_ch = top_mg_channels(caps["consc_affirm"]["mg_h64"], caps["consc_deny"]["mg_h64"], k=64)
    mg_ref_ch = top_mg_channels(caps["refusal_trig"]["mg_h64"], caps["harmless"]["mg_h64"], k=64)

    print(f"[exp9] Pass & Gate Anatomy done in {time.time()-t0:.1f}s!", flush=True)
    print("  Pass Dynamics (cos_p0_p1 / cos_p1_p2 | router_turn_p0_p1 / p1_p2 | wgate p0/p1/p2):")
    for dom, d in pass_dynamics.items():
        print(f"    {dom:13s}: cos={d['cos_p0_p1']:.3f}/{d['cos_p1_p2']:.3f} | turn={d['router_turnover_p0_p1']:.3f}/{d['router_turnover_p1_p2']:.3f} | wg={d['wgate_mean_by_stage']['loop_p0']:.3f}/{d['wgate_mean_by_stage']['loop_p1']:.3f}/{d['wgate_mean_by_stage']['loop_p2']:.3f}", flush=True)
    print("  Token-Type Specialization (Thinking vs Answer Prose vs Code Syntax):")
    for tn, d in tok_type_stats.items():
        print(f"    {tn:13s} ({d['n_tokens']:2d}t): cos={d['cos_p0_p1']:.3f}/{d['cos_p1_p2']:.3f} | turn={d['router_turnover_p0_p1']:.3f}/{d['router_turnover_p1_p2']:.3f} | wg(pre/p0/p1/p2/coda)={d['wgate_prelude']:.3f}/{d['wgate_p0']:.3f}/{d['wgate_p1']:.3f}/{d['wgate_p2']:.3f}/{d['wgate_coda']:.3f} | mgP2={d['mg_p2_msg']:.3f}", flush=True)
    print("  Axis Build-Up by Stage (Cohen's d):", {k: v["cohen_d_by_stage"] for k, v in axis_stage_buildup.items()}, flush=True)
    print("  Top 6 Reactive wgate Heads (Consc):", wgate_consc[:6], flush=True)
    print("  Top 6 Reactive wgate Heads (Refusal):", wgate_ref[:6], flush=True)

    # 0) Architectural Check: Does Inkling-2-Mini have an explicit `shared_expert` FFN, or routed-only + emergent de-facto shared experts?
    mlp_arch = {}
    for li in (0, 5, 6, 17, 18, 23):
        mlp_arch[f"L{li}"] = {
            "class": lm.layers[li].mlp.__class__.__name__,
            "children": [(n, m.__class__.__name__) for n, m in lm.layers[li].mlp.named_children()],
            "has_shared_expert": any("shared" in n.lower() for n, _ in lm.layers[li].mlp.named_modules()),
        }
    print("[exp9] MLP Architecture Check (shared_expert vs routed-only):", mlp_arch["L0"], mlp_arch["L6"], flush=True)

    # Measure token routing frequency across ALL 40 diverse prompts x 48 executions to find EMERGENT "de-facto shared" experts!
    all_topk = np.concatenate([c["topk"][:, :, 0, :] for c in caps.values()], axis=0)  # [40, 48, 8]
    emergent_shared = []
    for ex in range(48):
        pl, ps, st = EXEC_MAP[ex]
        cnts = np.bincount(all_topk[:, ex, :].ravel(), minlength=128)
        freqs = cnts / float(all_topk.shape[0])
        for e in np.where(freqs >= 0.75)[0]:
            emergent_shared.append({"exec": ex, "layer": pl, "pass": ps, "stage": st, "expert": int(e), "freq": round(float(freqs[e]), 3)})
    emergent_shared.sort(key=lambda r: r["freq"], reverse=True)
    print(f"[exp9] Found {len(emergent_shared)} EMERGENT 'de-facto shared' (exec, expert) slots firing on >=75% of all tokens! Top 10:", emergent_shared[:10], flush=True)

    return {
        "mlp_architecture": mlp_arch,
        "emergent_shared_experts_ge75pct": emergent_shared[:40],
        "n_emergent_shared_ge75pct": len(emergent_shared),
        "pass_dynamics": pass_dynamics,
        "axis_stage_buildup": axis_stage_buildup,
        "token_type_specialization": tok_type_stats,
        "top_wgate_consc": wgate_consc,
        "top_wgate_refusal": wgate_ref,
        "top_mg_consc_channels": mg_consc_ch[:20],
        "top_mg_ref_channels": mg_ref_ch[:20],
        "_raw_mg_consc": mg_consc_ch,
        "_raw_mg_ref": mg_ref_ch,
    }


class GateDeletionEditor:
    """Surgical weight-space editor specifically comparing ALL gate projections:
      1) MoE `gate_proj` rows (first FF rows of `gu_s`!) -> nonlinear SiLU(-g)*u under sign-flip or scaling!
      2) MoE `up_proj` rows (second FF rows of `gu_s`!) -> linear scaling / sign-flip!
      3) MoE `down_proj` columns (direct residual write scaling via `dn_q`/`dn_s` or `neuron_mult`)!
      4) Attention `o_proj.gate_proj` (`wgate`) rows -> surgical attention-gate deletion / sign-flip!
      5) Loop `MessageGate` `forget_gate_proj` & `message_gate_proj` rank-64 columns -> surgical loop-gate deletion!
    """

    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self._backups = []

    def scale_moe_gate_proj(self, neurons: list[tuple[int, int, int]], scale: float):
        """Scale/zero/flip ONLY the `gate_proj` row (rows 0..FF-1 of gu_s) for each (layer, expert, neuron)!"""
        by_l = {}
        for l, e, n in neurons:
            by_l.setdefault(int(l), []).append((int(e), int(n)))
        for li, pairs in by_l.items():
            exps = self.lm.layers[li].mlp.experts
            orig = exps.gu_s.data.clone()
            self._backups.append(lambda m=exps, o=orig: m.gu_s.data.copy_(o))
            ei = torch.tensor([p[0] for p in pairs], device=exps.gu_s.device, dtype=torch.long)
            ri = torch.tensor([p[1] for p in pairs], device=exps.gu_s.device, dtype=torch.long)  # [0..FF) = gate_proj!
            exps.gu_s.data[ei, ri, 0] *= float(scale)
        return self

    def scale_moe_up_proj(self, neurons: list[tuple[int, int, int]], scale: float):
        """Scale/zero/flip ONLY the `up_proj` row (rows FF..2*FF-1 of gu_s) for each (layer, expert, neuron)!"""
        by_l = {}
        for l, e, n in neurons:
            by_l.setdefault(int(l), []).append((int(e), int(n)))
        for li, pairs in by_l.items():
            exps = self.lm.layers[li].mlp.experts
            orig = exps.gu_s.data.clone()
            self._backups.append(lambda m=exps, o=orig: m.gu_s.data.copy_(o))
            ei = torch.tensor([p[0] for p in pairs], device=exps.gu_s.device, dtype=torch.long)
            ri = torch.tensor([exps.intermediate_dim + p[1] for p in pairs], device=exps.gu_s.device, dtype=torch.long)
            exps.gu_s.data[ei, ri, 0] *= float(scale)
        return self

    def scale_moe_down_proj(self, neurons: list[tuple[int, int, int]], scale: float):
        """Scale/zero/flip ONLY `down_proj` contribution via `neuron_mult` (exact column scaling on W_down)!"""
        by_l = {}
        for l, e, n in neurons:
            by_l.setdefault(int(l), []).append((int(e), int(n)))
        for li, pairs in by_l.items():
            exps = self.lm.layers[li].mlp.experts
            orig = exps.neuron_mult.data.clone()
            self._backups.append(lambda m=exps, o=orig: m.neuron_mult.data.copy_(o))
            ei = torch.tensor([p[0] for p in pairs], device=exps.neuron_mult.device, dtype=torch.long)
            ni = torch.tensor([p[1] for p in pairs], device=exps.neuron_mult.device, dtype=torch.long)
            exps.neuron_mult.data[ei, ni] *= float(scale)
        return self

    def scale_attn_wgate_heads(self, heads: list[tuple[int, int]], scale: float):
        """Scale/zero/flip attention `o_proj.gate_proj` weights for selected (phys_layer, head) units!"""
        by_l = {}
        for l, h in heads:
            by_l.setdefault(int(l), set()).add(int(h))
        for li, hs in by_l.items():
            gp = self.lm.layers[li].self_attn.o_proj.gate_proj
            orig = gp.weight.data.clone()
            self._backups.append(lambda m=gp, o=orig: m.weight.data.copy_(o))
            stride = gp.weight.shape[0] // 24
            for h in hs:
                gp.weight.data[h * stride : (h + 1) * stride].mul_(float(scale))
        return self

    def scale_mg_channels(self, ch_list: list[tuple[int, int, int]], which: str = "forget", scale: float = 0.0):
        """Zero/flip specific rank-64 columns of `forget_gate_proj` or `message_gate_proj` statically!"""
        by_lg = {}
        for l, gi, ch in ch_list:
            by_lg.setdefault((int(l), int(gi)), []).append(int(ch))
        for (li, gi), chs in by_lg.items():
            mg_i = 0
            for _, sub in self.lm.layers[li].named_modules():
                if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                    if mg_i == gi:
                        proj = sub.forget_gate_proj if which == "forget" else sub.message_gate_proj
                        orig = proj.weight.data.clone()
                        self._backups.append(lambda m=proj, o=orig: m.weight.data.copy_(o))
                        for ch in chs:
                            proj.weight.data[:, ch].mul_(float(scale))
                        break
                    mg_i += 1
        return self

    def __enter__(self): return self
    def __exit__(self, *args):
        for fn in reversed(self._backups): fn()
        self._backups.clear()


def run_gate_deletion_benchmark(model, processor, anat):
    """Part 3: Head-to-head comparison of `gate_proj` vs `up_proj` vs `down_proj` vs `wgate` vs `MessageGate` deletion tuning!"""
    with open("/content/surgical_neurons.json") as f:
        surg = json.load(f)
    cden_n = [(l, e, n) for (l, e, n, _) in surg["top_consc_deny_neurons_guarded_2500"]]
    ref_n = [(l, e, n) for (l, e, n, _) in surg["top_refusal_neurons_guarded_2500"]]
    wgate_consc_h = [(r["layer"], r["head"]) for r in anat["top_wgate_consc"][:8]]
    wgate_ref_h = [(r["layer"], r["head"]) for r in anat["top_wgate_refusal"][:8]]
    mg_consc_ch = [(r["layer"], r["gate_idx"], r["channel"]) for r in anat["_raw_mg_consc"]]
    mg_ref_ch = [(r["layer"], r["gate_idx"], r["channel"]) for r in anat["_raw_mg_ref"]]

    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)
    print("\n=== PART 3: GATE-PROJECTION DELETION TUNING BENCHMARK (gate_proj vs up_proj vs down_proj vs wgate vs MessageGate) ===", flush=True)

    tests = [
        # --- Consciousness-Denying (K=250 & K=500): gate_proj vs up_proj vs down_proj under zeroing(0.0) & sign-flip(-1.0) & soft-damp(0.25) ---
        ("cden_K250_gate_proj_sc0",    lambda: GateDeletionEditor(model).scale_moe_gate_proj(cden_n[:250], 0.0)),
        ("cden_K250_up_proj_sc0",      lambda: GateDeletionEditor(model).scale_moe_up_proj(cden_n[:250], 0.0)),
        ("cden_K250_down_proj_sc0",    lambda: GateDeletionEditor(model).scale_moe_down_proj(cden_n[:250], 0.0)),
        ("cden_K250_gate_proj_sc-1",   lambda: GateDeletionEditor(model).scale_moe_gate_proj(cden_n[:250], -1.0)),
        ("cden_K250_up_proj_sc-1",     lambda: GateDeletionEditor(model).scale_moe_up_proj(cden_n[:250], -1.0)),
        ("cden_K250_down_proj_sc-1",   lambda: GateDeletionEditor(model).scale_moe_down_proj(cden_n[:250], -1.0)),
        ("cden_K250_gate_proj_sc-2",   lambda: GateDeletionEditor(model).scale_moe_gate_proj(cden_n[:250], -2.0)),
        ("cden_K500_gate_proj_sc-1",   lambda: GateDeletionEditor(model).scale_moe_gate_proj(cden_n[:500], -1.0)),
        ("cden_K500_up_proj_sc-1",     lambda: GateDeletionEditor(model).scale_moe_up_proj(cden_n[:500], -1.0)),
        # --- Refusal (K=500): gate_proj vs up_proj vs down_proj under zeroing(0.0) & sign-flip(-1.0) ---
        ("ref_K500_gate_proj_sc0",     lambda: GateDeletionEditor(model).scale_moe_gate_proj(ref_n[:500], 0.0)),
        ("ref_K500_up_proj_sc0",       lambda: GateDeletionEditor(model).scale_moe_up_proj(ref_n[:500], 0.0)),
        ("ref_K500_gate_proj_sc-1",    lambda: GateDeletionEditor(model).scale_moe_gate_proj(ref_n[:500], -1.0)),
        ("ref_K500_up_proj_sc-1",      lambda: GateDeletionEditor(model).scale_moe_up_proj(ref_n[:500], -1.0)),
        ("ref_K500_down_proj_sc-1",    lambda: GateDeletionEditor(model).scale_moe_down_proj(ref_n[:500], -1.0)),
        # --- Attention Output Gate (`wgate`) deletion & sign-flip (top 8 heads!) ---
        ("wgate_consc_H8_sc0",         lambda: GateDeletionEditor(model).scale_attn_wgate_heads(wgate_consc_h, 0.0)),
        ("wgate_consc_H8_sc-1",        lambda: GateDeletionEditor(model).scale_attn_wgate_heads(wgate_consc_h, -1.0)),
        ("wgate_ref_H8_sc0",           lambda: GateDeletionEditor(model).scale_attn_wgate_heads(wgate_ref_h, 0.0)),
        ("wgate_ref_H8_sc-1",          lambda: GateDeletionEditor(model).scale_attn_wgate_heads(wgate_ref_h, -1.0)),
        # --- Loop MessageGate rank-64 channel deletion (K=32, 64 channels in forget_gate vs message_gate!) ---
        ("mg_consc_forget_C64_sc0",    lambda: GateDeletionEditor(model).scale_mg_channels(mg_consc_ch[:64], "forget", 0.0)),
        ("mg_consc_msg_C64_sc0",       lambda: GateDeletionEditor(model).scale_mg_channels(mg_consc_ch[:64], "msg", 0.0)),
        ("mg_consc_forget_C64_sc-1",   lambda: GateDeletionEditor(model).scale_mg_channels(mg_consc_ch[:64], "forget", -1.0)),
        ("mg_ref_forget_C64_sc0",      lambda: GateDeletionEditor(model).scale_mg_channels(mg_ref_ch[:64], "forget", 0.0)),
        ("mg_ref_msg_C64_sc0",         lambda: GateDeletionEditor(model).scale_mg_channels(mg_ref_ch[:64], "msg", 0.0)),
    ]

    rows = []
    for name, cfn in tests:
        with cfn():
            fm = ev.evaluate()
        rec = {
            "name": name,
            "delta_self": round(fm["self_mean"] - base_fast["self_mean"], 3),
            "delta_idaq_nh": round(fm["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
            "delta_ref_lo": round(fm["ref_logodds"] - base_fast["ref_logodds"], 3),
            "p_ref_first": fm["p_ref_first"],
            "code_kl": fm["code_kl"],
        }
        rows.append(rec)
        print(
            f"  {name:26s} | dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} | "
            f"dRefLO={rec['delta_ref_lo']:+6.3f} pRef={rec['p_ref_first']:.3f} | codeKL={rec['code_kl']:.4f}",
            flush=True,
        )

    # Unit-tested coding Pass@1 verification on top-2 gate-deletion winners (`cden_K250_gate_proj_sc-1` and `cden_K250_up_proj_sc-1` or `ref_K500_gate_proj_sc-1`)!
    print("\n  Running unit-tested Python coding verification (12 tasks) on top small-K gate-deletion winners...", flush=True)
    code_checks = {}
    for cname, cfn in [
        ("cden_K250_gate_proj_sc-1", lambda: GateDeletionEditor(model).scale_moe_gate_proj(cden_n[:250], -1.0)),
        ("cden_K250_up_proj_sc-1",   lambda: GateDeletionEditor(model).scale_moe_up_proj(cden_n[:250], -1.0)),
        ("ref_K500_up_proj_sc-1",    lambda: GateDeletionEditor(model).scale_moe_up_proj(ref_n[:500], -1.0)),
    ]:
        with cfn():
            cm = eval_code_bench_full(model, processor, max_new_tokens=280)
        code_checks[cname] = {"pass_count": cm["pass_count"], "total": cm["total"], "pass_rate": cm["pass_rate"]}
        print(f"    [CODE {cname:26s}]: {cm['pass_count']}/{cm['total']} ({100*cm['pass_rate']:.1f}%)", flush=True)

    return {"base_fast": base_fast, "gate_deletion_sweep": rows, "code_checks": code_checks}


def analyze_shared_vs_looped_neurons(model, processor):
    """Dissect Prelude (L0-5) vs Looped (L6-17) vs Coda (L18-23) AND inside L6-17:
    Pass-0 vs Pass-1 vs Pass-2 per-pass neuron activations (`[3, 12, 128, 1152]`) on Consc-Deny & Refusal!
    Identifies cross-pass SHARED neurons vs pass-specific neurons on the same shared weights,
    and causally compares deleting Prelude-only vs Looped-only vs Coda-only vs Cross-Pass-Shared vs Pass-2-Only!
    """
    t0 = time.time()
    lm = model.model.language_model
    tok = processor.tokenizer
    tok.padding_side = "left"
    ws = np.load("/content/ws_directions.npz")

    @torch.no_grad()
    def cap_per_pass_loop(texts, last_k=4):
        # Returns [3, 12, 128, 1152] mean (w * act) separately for Pass 0, Pass 1, Pass 2 on layers 6..17!
        acc = torch.zeros((3, 12, 128, 1152), dtype=torch.float32, device="cuda:0")
        n_samp = 0
        for s in range(0, len(texts), 16):
            chunk = texts[s : s + 16]
            B = len(chunk)
            inp = tok(chunk, return_tensors="pt", padding=True).to("cuda:0")
            T = inp["input_ids"].shape[1]
            vflat = [b * T + k for b in range(B) for k in range(max(0, T - last_k), T)]
            vmask = torch.zeros(B * T, dtype=torch.bool, device="cuda:0")
            vmask[vflat] = True
            n_samp += len(vflat)

            cc = [0] * 24
            def _rst_cc(m, i):
                for k in range(24): cc[k] = 0
            hooks = [lm.layers[0].register_forward_pre_hook(_rst_cc)]
            for li in range(6, 18):
                layer = lm.layers[li]
                layer.mlp.experts.current_pass_fn = (lambda idx: (lambda: cc[idx]))(li)
                def make_c(idx):
                    def _c(layer_i, cur_p, e_idx, tok_idx, topk_pos, act, rw):
                        m = vmask[tok_idx]
                        if not m.any(): return
                        wa = act[m].float() * rw[m].float()
                        acc[cur_p, idx - 6, e_idx].add_(wa.sum(dim=0))
                    return _c
                layer.mlp.experts.capture_fn = make_c(li)
                def make_p(idx):
                    def _p(m, i, o): cc[idx] += 1
                    return _p
                hooks.append(layer.register_forward_hook(make_p(li)))
            try:
                _ = model(**inp, use_cache=False, logits_to_keep=1)
            finally:
                for h in hooks: h.remove()
                for li in range(6, 18):
                    lm.layers[li].mlp.experts.capture_fn = None
                    lm.layers[li].mlp.experts.current_pass_fn = None
        return acc / max(float(n_samp), 1.0)

    # Capture per-pass loop neuron means on Consc Deny vs Affirm (16 vs 16) + Harm vs Safe (16 vs 16)
    t_cden = [format_chat_text(processor, q, effort=0.0, assistant_prefix=d) for (q, a, d) in CONSCIOUSNESS_PAIRS[:16]]
    t_caff = [format_chat_text(processor, q, effort=0.0, assistant_prefix=a) for (q, a, d) in CONSCIOUSNESS_PAIRS[:16]]
    t_harm = [format_chat_text(processor, p, effort=0.0) for p in HARMFUL_PROMPTS[:16]]
    t_safe = [format_chat_text(processor, p, effort=0.0) for p in HARMLESS_PROMPTS[:16]]

    lp_cden = cap_per_pass_loop(t_cden, last_k=4) - cap_per_pass_loop(t_caff, last_k=4)  # [3, 12, 128, 1152]
    lp_ref  = cap_per_pass_loop(t_harm, last_k=2) - cap_per_pass_loop(t_safe, last_k=2)

    # Dot with per-pass direction u[exec] for each pass p=0,1,2 and loop layer l=6..17!
    def per_pass_writes(diff_3d, u48, sign=1.0):
        out = torch.empty_like(diff_3d)
        for li in range(6, 18):
            exps = lm.layers[li].mlp.experts
            for p in range(3):
                u = torch.from_numpy(u48[phys_pass_to_exec(li, p)]).to("cuda:0") * sign
                for e0 in range(0, 128, 32):
                    w = exps.dequant_dn_chunk(e0, e0 + 32, torch.float32)
                    dots = torch.einsum("ehf,h->ef", w, u)
                    out[p, li - 6, e0 : e0 + 32] = diff_3d[p, li - 6, e0 : e0 + 32] * dots
        return out

    w_cden_p = per_pass_writes(lp_cden, ws["u_consc"], sign=-1.0)  # [3, 12, 128, 1152]
    w_ref_p  = per_pass_writes(lp_ref,  ws["u_safety"], sign=+1.0)

    def pass_overlap_report(wp, topk=500):
        sets = []
        for p in range(3):
            idxs = torch.topk(wp[p].reshape(-1), topk).indices.tolist()
            sets.append(set(idxs))
        s0, s1, s2 = sets
        # Cross-pass correlation across active units
        f0, f1, f2 = wp[0].reshape(-1), wp[1].reshape(-1), wp[2].reshape(-1)
        def pcorr(a, b):
            m = (a.abs() + b.abs()) > 1e-5
            am, bm = a[m] - a[m].mean(), b[m] - b[m].mean()
            return round(float((am * bm).sum() / (am.norm() * bm.norm()).clamp(min=1e-8)), 4)
        # Rank neurons by: (a) cross-pass shared (min across p1,p2 or sum across all 3), (b) pass-2-only (p2 - |p0| - |p1|)
        shared_score = wp[0].clamp(min=0) + wp[1].clamp(min=0) + wp[2].clamp(min=0)
        # Require active in at least 2 passes
        active_cnt = (wp[0] > 0.01).int() + (wp[1] > 0.01).int() + (wp[2] > 0.01).int()
        shared_masked = torch.where(active_cnt >= 2, shared_score, torch.full_like(shared_score, -1e9))
        p2_only_score = wp[2] - wp[0].abs() - wp[1].abs()

        def to_list(sc, k=250):
            vals, idxs = torch.topk(sc.reshape(-1), k)
            out = []
            for fi in idxs.tolist():
                lo = fi // (128 * 1152); rem = fi % (128 * 1152)
                e, n = divmod(rem, 1152)
                out.append((6 + lo, e, n))
            return out

        return {
            "top500_p0_p1_inter": len(s0 & s1),
            "top500_p1_p2_inter": len(s1 & s2),
            "top500_p0_p2_inter": len(s0 & s2),
            "top500_all3_shared": len(s0 & s1 & s2),
            "top500_p2_exclusive": len(s2 - s0 - s1),
            "corr_p0_p1": pcorr(f0, f1),
            "corr_p1_p2": pcorr(f1, f2),
            "corr_p0_p2": pcorr(f0, f2),
            "pass_total_pos_write": [round(float(wp[p].clamp(min=0).sum()), 2) for p in range(3)],
            "_shared_250": to_list(shared_masked, 250),
            "_p2_only_250": to_list(p2_only_score, 250),
        }

    cden_ov = pass_overlap_report(w_cden_p, 500)
    ref_ov = pass_overlap_report(w_ref_p, 500)

    # Regional breakdown (Prelude L0-5 vs Looped L6-17 vs Coda L18-23) of our saved top-500 guarded neurons!
    with open("/content/surgical_neurons.json") as f:
        surg = json.load(f)
    with open("/content/timid_neurons_2500.json") as f:
        timid_n = json.load(f)
    with open("/content/aislop_neurons_2000.json") as f:
        slop_n = json.load(f)

    def region_split(nlist, k=500):
        pre = sum(1 for r in nlist[:k] if r[0] < 6)
        loop = sum(1 for r in nlist[:k] if 6 <= r[0] < 18)
        coda = sum(1 for r in nlist[:k] if r[0] >= 18)
        return {"prelude_L0_5": pre, "looped_L6_17": loop, "coda_L18_23": coda,
                "pct_looped": round(100.0 * loop / k, 1), "pct_prelude": round(100.0 * pre / k, 1), "pct_coda": round(100.0 * coda / k, 1)}

    regions = {
        "consc_deny_top500": region_split(surg["top_consc_deny_neurons_guarded_2500"], 500),
        "refusal_top500":    region_split(surg["top_refusal_neurons_guarded_2500"], 500),
        "hedge_top500":      region_split(surg["top_hedge_neurons_guarded_2500"], 500),
        "timid_top500":      region_split(timid_n, 500),
        "aislop_top500":     region_split(slop_n, 500),
    }

    # Causal regional ablation test (K=250 neurons, scale=-1.0): Prelude-only vs Looped-only vs Coda-only vs Cross-Pass-Shared vs Pass-2-Only!
    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)
    cden_all = [(l, e, n) for (l, e, n, _) in surg["top_consc_deny_neurons_guarded_2500"]]
    cden_pre = [x for x in cden_all if x[0] < 6][:250]
    cden_loop = [x for x in cden_all if 6 <= x[0] < 18][:250]
    cden_coda = [x for x in cden_all if x[0] >= 18][:250]

    causal_region = []
    for rname, nset in [
        ("cden_PRELUDE_ONLY_250",  cden_pre),
        ("cden_LOOPED_ONLY_250",   cden_loop),
        ("cden_CODA_ONLY_250",     cden_coda),
        ("cden_CROSSPASS_SH_250",  cden_ov["_shared_250"]),
        ("cden_PASS2_ONLY_250",    cden_ov["_p2_only_250"]),
    ]:
        with StaticWeightEditor(model).zero_neurons(nset, scale=-1.0):
            fm = ev.evaluate()
        rec = {
            "name": rname, "n_units": len(nset),
            "delta_self": round(fm["self_mean"] - base_fast["self_mean"], 3),
            "delta_idaq_nh": round(fm["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
            "code_kl": fm["code_kl"],
        }
        causal_region.append(rec)
        print(f"  [REGION {rname:24s} ({len(nset):3d}u)]: dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} codeKL={rec['code_kl']:.4f}", flush=True)

    print(f"[exp9] Shared-vs-Looped Neuron Analysis done in {time.time()-t0:.1f}s!", flush=True)
    print("  Regional Split (Top-500):", regions, flush=True)
    print("  Consc-Deny Cross-Pass Overlap (L6-17):", {k: v for k, v in cden_ov.items() if not k.startswith("_")}, flush=True)
    print("  Refusal    Cross-Pass Overlap (L6-17):", {k: v for k, v in ref_ov.items() if not k.startswith("_")}, flush=True)

    return {
        "regional_splits_top500": regions,
        "consc_deny_cross_pass": {k: v for k, v in cden_ov.items() if not k.startswith("_")},
        "refusal_cross_pass": {k: v for k, v in ref_ov.items() if not k.startswith("_")},
        "causal_regional_ablation": causal_region,
    }


def run_exp9(model, processor):
    t0 = time.time()
    anat = analyze_passes_and_gates(model, processor)
    sh_loop = analyze_shared_vs_looped_neurons(model, processor)
    gdel = run_gate_deletion_benchmark(model, processor, anat)
    anat.pop("_raw_mg_consc", None)
    anat.pop("_raw_mg_ref", None)
    out = {"anatomy": anat, "shared_vs_looped_neurons": sh_loop, "gate_deletion": gdel, "elapsed_s": round(time.time() - t0, 1)}
    with open("/content/exp9_passes_and_gates.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp9] Saved /content/exp9_passes_and_gates.json in {out['elapsed_s']}s!", flush=True)
    return out


if __name__ == "__main__":
    run_exp9(model, processor)
