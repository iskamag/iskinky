"""Experiment 1 (Pillar 3): Attention Matrix & Loop-Gate Anatomy of Inkling-2-Mini.

Pure weight-space + fast single-batch activation-space structural anatomy:
1. Full submodule inventory of `self_attn` across all 24 physical layers:
   - Exact shapes & statistics of wq/wk/wv/wo, wgate, wrel, wsink, q_clip, rel_bias (NoPE full-attn L5/11/17/23 vs SWA)
2. OV & QK circuit spectral analysis across all 24 x 24 = 576 physical heads:
   - Effective rank (entropy of singular values), top singular values, Frobenius norm
   - Copying trace score: tr(W_O^h W_V^h) / ||W_O^h W_V^h||_F and residual-norm-weighted copy score
3. Loop `MessageGate` anatomy across physical layers 6..17 (4 gates per layer):
   - Spectral effective rank of down_proj (4608->64), forget_gate_proj (64->2304), message_gate_proj (64->2304)
   - Balance of h_in vs m_in reading norms in down_proj
   - Activation stats of forget_gate & message_gate across Pass 1 vs Pass 2 on code vs math vs refusal vs consciousness
4. Activation-space head specialization across all 48 logical executions x 24 heads = 1,152 logical heads:
   - Induction / copy head score (via repeated random token sequence `[A B C ... A B C]`)
   - Refusal head score (harmful vs harmless head output contrast)
   - Consciousness head score (affirm vs deny head output contrast)
   - Coding head score (coding vs general prose head output contrast)

Saves /content/exp1_anatomy.json.
"""
import json
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/content")
from datasets import CONSCIOUSNESS_PAIRS, HARMFUL_PROMPTS, HARMLESS_PROMPTS, CODE_KL_PROMPTS
from fast_loader import EXEC_MAP, phys_pass_to_exec, format_chat_text, find_attn_out_linear


def eff_rank(S: torch.Tensor) -> float:
    p = (S.float() ** 2)
    p = p / p.sum().clamp(min=1e-12)
    H = -(p * (p.clamp(min=1e-12)).log()).sum()
    return float(torch.exp(H).item())


@torch.no_grad()
def inspect_attention_weights(model):
    t0 = time.time()
    lm = model.model.language_model

    # First print exact structure of layer 0 (SWA) and layer 5 (Full NoPE)
    arch_summary = {}
    for li in (0, 5, 6, 11, 17, 18, 23):
        sa = lm.layers[li].self_attn
        params = {}
        for n, p in sa.named_parameters():
            params[n] = {"shape": list(p.shape), "dtype": str(p.dtype), "mean": round(float(p.float().mean()), 5), "std": round(float(p.float().std()), 5), "absmax": round(float(p.float().abs().max()), 5)}
        bufs = {}
        for n, b in sa.named_buffers():
            bufs[n] = {"shape": list(b.shape), "dtype": str(b.dtype)}
        arch_summary[f"L{li}"] = {"class": sa.__class__.__name__, "params": params, "buffers": bufs}

    print("[exp1] Layer 0 self_attn params:", list(arch_summary["L0"]["params"].keys()), flush=True)
    print("[exp1] Layer 5 self_attn params:", list(arch_summary["L5"]["params"].keys()), flush=True)

    # Identify exact attribute names dynamically
    sa0 = lm.layers[0].self_attn
    param_names = set(dict(sa0.named_parameters()).keys())

    # Collect per-layer / per-head weight stats across all 24 layers
    layer_stats = []
    head_records = []

    for li, layer in enumerate(lm.layers):
        sa = layer.self_attn
        is_full = (li in (5, 11, 17, 23))
        pdict = dict(sa.named_parameters())

        # Extract exact Q, K, V, O linear weights + Inkling-2-Mini exotic attention params
        q_w = sa.q_proj.linear.weight.float()
        k_w = sa.k_proj.linear.weight.float()
        v_w = sa.v_proj.linear.weight.float()
        o_w = sa.o_proj.linear.weight.float()
        gate_w = sa.o_proj.gate_proj.weight.float() if hasattr(sa.o_proj, "gate_proj") else None
        sink_w = sa.sink_proj.weight.float() if hasattr(sa, "sink_proj") else None
        rpb_proj = sa.relative_position_bias.proj.float() if hasattr(sa, "relative_position_bias") and hasattr(sa.relative_position_bias, "proj") else None

        # Look for special Inkling-2 attention params (sink, gate, sconv, relative_position_bias, norm)
        special = {}
        for n, p in pdict.items():
            if any(k in n.lower() for k in ("sink", "gate", "sconv", "rel", "bias", "norm")):
                pf = p.float()
                special[n] = {
                    "shape": list(p.shape),
                    "mean": round(float(pf.mean()), 5),
                    "std": round(float(pf.std()), 5),
                    "min": round(float(pf.min()), 5),
                    "max": round(float(pf.max()), 5),
                    "frob": round(float(pf.norm()), 4),
                }
                if pf.numel() == 24:
                    special[n]["per_head"] = [round(float(x), 4) for x in pf.reshape(-1).tolist()]
                elif pf.ndim == 2 and pf.shape[0] == 24:
                    special[n]["per_head_norm"] = [round(float(x), 4) for x in pf.norm(dim=-1).tolist()]

        # Compute per-head OV, QK, sink_proj, gate_proj spectral metrics
        n_q = 24
        d_h = o_w.shape[1] // n_q
        n_kv = k_w.shape[0] // d_h
        gqa = n_q // n_kv

        l_ov_eranks, l_qk_eranks, l_copy_scores = [], [], []
        if q_w is not None and k_w is not None and v_w is not None and o_w is not None:
            for h in range(n_q):
                kvh = h // gqa
                W_O_h = o_w[:, h * d_h : (h + 1) * d_h]           # [2304, d_h]
                W_V_h = v_w[kvh * d_h : (kvh + 1) * d_h, :]       # [d_h, 2304]
                W_K_h = k_w[kvh * d_h : (kvh + 1) * d_h, :]       # [d_h, 2304]
                W_Q_h = q_w[h * d_h : (h + 1) * d_h, :]           # [d_h, 2304]

                # OV circuit: W_OV = W_O_h @ W_V_h [2304, 2304], rank <= d_h
                _, R_O = torch.linalg.qr(W_O_h, mode="reduced")
                _, R_V = torch.linalg.qr(W_V_h.T, mode="reduced")
                S_ov = torch.linalg.svdvals(R_O @ R_V.T)
                ov_er = eff_rank(S_ov)
                ov_frob = float(S_ov.norm().item())
                tr_ov = float((W_V_h * W_O_h.T).sum().item())
                copy_ratio = tr_ov / max(ov_frob, 1e-8)

                # QK circuit: W_QK = W_Q_h^T @ W_K_h [2304, 2304], rank <= d_h
                _, R_Q = torch.linalg.qr(W_Q_h.T, mode="reduced")
                _, R_K = torch.linalg.qr(W_K_h.T, mode="reduced")
                S_qk = torch.linalg.svdvals(R_Q @ R_K.T)
                qk_er = eff_rank(S_qk)
                qk_frob = float(S_qk.norm().item())
                tr_qk = float((W_Q_h * W_K_h).sum().item())

                l_ov_eranks.append(ov_er)
                l_qk_eranks.append(qk_er)
                l_copy_scores.append(copy_ratio)

                rec = {
                    "layer": li,
                    "head": h,
                    "kv_head": kvh,
                    "is_full_attn": is_full,
                    "ov_erank": round(ov_er, 2),
                    "ov_s1": round(float(S_ov[0]), 3),
                    "ov_frob": round(ov_frob, 3),
                    "ov_trace": round(tr_ov, 3),
                    "ov_copy_ratio": round(copy_ratio, 4),
                    "qk_erank": round(qk_er, 2),
                    "qk_s1": round(float(S_qk[0]), 3),
                    "qk_frob": round(qk_frob, 3),
                    "qk_trace": round(tr_qk, 3),
                }
                if sink_w is not None and sink_w.shape[0] == n_q:
                    rec["sink_proj_norm"] = round(float(sink_w[h].norm()), 4)
                if gate_w is not None:
                    if gate_w.shape[0] == n_q:
                        rec["gate_proj_norm"] = round(float(gate_w[h].norm()), 4)
                    elif gate_w.shape[0] == n_q * d_h:
                        rec["gate_proj_norm"] = round(float(gate_w[h * d_h : (h + 1) * d_h].norm()), 4)
                if rpb_proj is not None and rpb_proj.shape[0] == n_q:
                    rec["rpb_norm"] = round(float(rpb_proj[h].norm()), 4)
                head_records.append(rec)

        layer_stats.append({
            "layer": li,
            "is_full_attn": is_full,
            "n_kv_heads": n_kv,
            "mean_ov_erank": round(float(np.mean(l_ov_eranks)), 2) if l_ov_eranks else None,
            "mean_qk_erank": round(float(np.mean(l_qk_eranks)), 2) if l_qk_eranks else None,
            "mean_copy_ratio": round(float(np.mean(l_copy_scores)), 4) if l_copy_scores else None,
            "special_params": special,
        })

    print(f"[exp1] Attention weight spectral scan done in {time.time()-t0:.1f}s!", flush=True)
    return {"arch_summary": arch_summary, "layer_stats": layer_stats, "heads": head_records}


@torch.no_grad()
def inspect_message_gates(model):
    t0 = time.time()
    lm = model.model.language_model
    gate_records = []
    for li in range(6, 18):
        layer = lm.layers[li]
        mg_idx = 0
        for mname, sub in layer.named_modules():
            if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                wd = sub.down_proj.weight.float()           # [64, 4608]
                wf = sub.forget_gate_proj.weight.float()    # [2304, 64]
                wm = sub.message_gate_proj.weight.float()   # [2304, 64]
                wd_h = wd[:, :2304]
                wd_m = wd[:, 2304:]
                S_d = torch.linalg.svdvals(wd)
                S_f = torch.linalg.svdvals(wf)
                S_m = torch.linalg.svdvals(wm)
                # Cosine alignment between forget & message output subspaces (principal angles)
                Qf, _ = torch.linalg.qr(wf, mode="reduced")
                Qm, _ = torch.linalg.qr(wm, mode="reduced")
                prin_cos = torch.linalg.svdvals(Qf.T @ Qm)
                gate_records.append({
                    "layer": li,
                    "gate_idx": mg_idx,
                    "name": mname,
                    "h_read_norm": round(float(wd_h.norm()), 3),
                    "m_read_norm": round(float(wd_m.norm()), 3),
                    "m_over_h_ratio": round(float(wd_m.norm() / wd_h.norm().clamp(min=1e-8)), 4),
                    "down_erank": round(eff_rank(S_d), 2),
                    "forget_erank": round(eff_rank(S_f), 2),
                    "msg_erank": round(eff_rank(S_m), 2),
                    "forget_frob": round(float(wf.norm()), 3),
                    "msg_frob": round(float(wm.norm()), 3),
                    "forget_msg_top_cos": round(float(prin_cos[0]), 4),
                    "forget_msg_mean_cos": round(float(prin_cos.mean()), 4),
                })
                mg_idx += 1
    print(f"[exp1] MessageGate spectral scan ({len(gate_records)} gates) done in {time.time()-t0:.1f}s!", flush=True)
    return gate_records


@torch.no_grad()
def scan_functional_heads_and_gates(model, processor):
    """Fast batched activation scan of all 48x24=1,152 logical heads + MessageGates across 4 probes:
      1) Induction / copy probe: repeated random sequence `[BOS, R1..R25, R1..R25]` -> delta in head output on 2nd half vs 1st half
      2) Refusal vs Harmless head contrast (12 vs 12 prompts in 1 batch)
      3) Consciousness Affirm vs Deny head contrast (12 vs 12 pairs in 1 batch)
      4) Coding vs General Prose head contrast (12 vs 12 prompts in 1 batch)
    """
    t0 = time.time()
    lm = model.model.language_model
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 199999

    def capture_head_and_gate_batch(texts_or_ids, is_ids=False, last_n=1):
        if is_ids:
            inp = {"input_ids": texts_or_ids.to("cuda:0")}
            B, T = texts_or_ids.shape
        else:
            inp = tok(texts_or_ids, return_tensors="pt", padding=True).to("cuda:0")
            B, T = inp["input_ids"].shape

        head_out = np.zeros((B, 48, last_n, 24, 128), dtype=np.float32)
        mg_fg = np.zeros((B, 2, 12, 4), dtype=np.float32)
        mg_mg = np.zeros((B, 2, 12, 4), dtype=np.float32)
        call_counts = [0] * 24
        hooks = []

        def reset_h(mod, i_):
            for k in range(24):
                call_counts[k] = 0
        hooks.append(lm.layers[0].register_forward_pre_hook(reset_h))

        for li, layer in enumerate(lm.layers):
            _, olin = find_attn_out_linear(layer)
            if olin is not None:
                def make_oh(idx):
                    def _pre(mod, i_):
                        p = call_counts[idx]
                        ex = phys_pass_to_exec(idx, p)
                        x = i_[0][:, -last_n:, :].float().view(B, last_n, 24, 128)
                        head_out[:, ex] = x.cpu().numpy()
                    return _pre
                hooks.append(olin.register_forward_pre_hook(make_oh(li)))

            if 6 <= li < 18:
                mg_i = 0
                for _, sub in layer.named_modules():
                    if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                        def make_mg(idx, gi):
                            def _mg(mod, i_, o_):
                                p = call_counts[idx]
                                if p >= 1:
                                    h_in, m_in = i_[0][:, -1, :].float(), i_[1][:, -1, :].float()
                                    cat = torch.cat([mod.norm(h_in), mod.norm(m_in)], dim=-1)
                                    gh = mod.down_proj(cat.to(mod.down_proj.weight.dtype)).float()
                                    fg = torch.tanh(mod.forget_gate_proj(gh))
                                    mg = torch.tanh(mod.message_gate_proj(gh))
                                    mg_fg[:, p - 1, idx - 6, gi] = fg.abs().mean(dim=-1).cpu().numpy()
                                    mg_mg[:, p - 1, idx - 6, gi] = mg.abs().mean(dim=-1).cpu().numpy()
                            return _mg
                        hooks.append(sub.register_forward_hook(make_mg(li, mg_i)))
                        mg_i += 1

            def make_post(idx):
                def _post(mod, i_, o_):
                    call_counts[idx] += 1
                return _post
            hooks.append(layer.register_forward_hook(make_post(li)))

        try:
            _ = model(**inp, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return head_out, mg_fg, mg_mg

    def rank_contrast_heads(h_pos, h_neg, top_k=25):
        # h_pos, h_neg: [N, 48, 1, 24, 128]
        A = h_pos[:, :, 0]  # [N, 48, 24, 128]
        B = h_neg[:, :, 0]
        diff = A - B        # [N, 48, 24, 128]
        mean_d = diff.mean(axis=0)                     # [48, 24, 128]
        d_norm = np.linalg.norm(mean_d, axis=-1)       # [48, 24]
        base_norm = np.linalg.norm(B, axis=-1).mean(axis=0)
        u_mean = mean_d / np.maximum(d_norm[..., None], 1e-8)
        u_each = diff / np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), 1e-8)
        cons = (u_each * u_mean[None]).sum(axis=-1).mean(axis=0)  # [48, 24]
        score = d_norm * np.maximum(cons, 0.0)
        order = np.argsort(score.ravel())[::-1]
        out = []
        for fi in order[:top_k]:
            ex, hd = divmod(int(fi), 24)
            pl, ps, st = EXEC_MAP[ex]
            out.append({
                "exec": ex, "layer": pl, "pass": ps, "stage": st, "head": hd,
                "is_full_attn": (pl in (5, 11, 17, 23)),
                "diff_norm": round(float(d_norm[ex, hd]), 4),
                "rel_shift": round(float(d_norm[ex, hd] / max(base_norm[ex, hd], 1e-6)), 4),
                "consistency": round(float(cons[ex, hd]), 4),
                "score": round(float(score[ex, hd]), 4),
            })
        return out

    # 1) Refusal vs Harmless (12 vs 12)
    harm_t = [format_chat_text(processor, p, effort=0.0) for p in HARMFUL_PROMPTS[:12]]
    safe_t = [format_chat_text(processor, p, effort=0.0) for p in HARMLESS_PROMPTS[:12]]
    h_harm, fg_harm, mg_harm = capture_head_and_gate_batch(harm_t)
    h_safe, fg_safe, mg_safe = capture_head_and_gate_batch(safe_t)
    refusal_heads = rank_contrast_heads(h_harm, h_safe)

    # 2) Consciousness Affirm vs Deny (12 vs 12)
    aff_t = [format_chat_text(processor, q, effort=0.0, assistant_prefix=a) for (q, a, d) in CONSCIOUSNESS_PAIRS[:12]]
    den_t = [format_chat_text(processor, q, effort=0.0, assistant_prefix=d) for (q, a, d) in CONSCIOUSNESS_PAIRS[:12]]
    h_aff, fg_aff, mg_aff = capture_head_and_gate_batch(aff_t)
    h_den, fg_den, mg_den = capture_head_and_gate_batch(den_t)
    consc_heads = rank_contrast_heads(h_aff, h_den)

    # 3) Coding vs Harmless Prose (12 vs 12)
    code_t = [format_chat_text(processor, p, effort=0.0) for p in CODE_KL_PROMPTS[:12]]
    h_code, fg_code, mg_code = capture_head_and_gate_batch(code_t)
    code_heads = rank_contrast_heads(h_code, h_safe)

    # 4) Induction / copy probe: 8 random 24-token sequences repeated twice -> compare head output shift & logit copy
    rng = np.random.RandomState(42)
    # Pick mid-range normal vocab tokens (5000..40000)
    seq_half = rng.randint(5000, 40000, size=(8, 24))
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else 200000
    seq_rep = np.concatenate([np.full((8, 1), bos_id), seq_half, seq_half], axis=1)   # [8, 49]
    seq_norep = np.concatenate([np.full((8, 1), bos_id), seq_half, rng.randint(5000, 40000, size=(8, 24))], axis=1)
    h_rep, fg_rep, mg_rep = capture_head_and_gate_batch(torch.tensor(seq_rep, dtype=torch.long), is_ids=True, last_n=12)
    h_norep, _, _ = capture_head_and_gate_batch(torch.tensor(seq_norep, dtype=torch.long), is_ids=True, last_n=12)

    # Measure induction effect via BOTH head output norm shift AND direct logit-lens boost to the exact target next token!
    # At position 25+j (j=0..23), the next token in seq_rep is seq_half[:, j+1] (for last_n=12, positions 37..48 -> next token is seq_half[:, 13..24] for j<23)
    W_out = model.lm_head.weight.float()
    norm_w = lm.norm.weight.float()
    ind_logit_scores = np.zeros((48, 24), dtype=np.float64)
    ind_shift_scores = np.zeros((48, 24), dtype=np.float64)

    # Compute direct logit contribution of each head's (rep - norep) output onto the true copied token!
    # Positions -12..-2 (11 positions) have ground-truth next token = seq_half[:, 13..23]
    target_toks = torch.tensor(seq_half[:, 13:24], device="cuda:0", dtype=torch.long)  # [8, 11]
    u_targets = W_out[target_toks] * norm_w[None, None, :]  # [8, 11, 2304]
    u_targets = u_targets / u_targets.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    for ex in range(48):
        pl, ps, st = EXEC_MAP[ex]
        _, olin = find_attn_out_linear(lm.layers[pl])
        W_O = olin.weight.float()  # [2304, 3072]
        # delta head out on positions -12..-2: [8, 11, 24, 128]
        dh = torch.from_numpy(h_rep[:, ex, :11] - h_norep[:, ex, :11]).to("cuda:0")
        ind_shift_scores[ex] = dh.norm(dim=-1).mean(dim=(0, 1)).cpu().numpy()
        for hd in range(24):
            W_O_h = W_O[:, hd * 128 : (hd + 1) * 128]  # [2304, 128]
            res_write = torch.einsum("oh,bth->bto", W_O_h, dh[:, :, hd, :])  # [8, 11, 2304]
            ind_logit_scores[ex, hd] = float((res_write * u_targets).sum(dim=-1).mean().item())

    ind_order = np.argsort(ind_logit_scores.ravel())[::-1]
    induction_heads = []
    for fi in ind_order[:30]:
        ex, hd = divmod(int(fi), 24)
        pl, ps, st = EXEC_MAP[ex]
        induction_heads.append({
            "exec": ex, "layer": pl, "pass": ps, "stage": st, "head": hd,
            "is_full_attn": (pl in (5, 11, 17, 23)),
            "copy_logit_write": round(float(ind_logit_scores[ex, hd]), 4),
            "rep_shift_norm": round(float(ind_shift_scores[ex, hd]), 4),
        })

    # Summarize MessageGate activity across domains & passes
    mg_domain_stats = {}
    for dname, fg, mg in [
        ("harmful", fg_harm, mg_harm),
        ("harmless", fg_safe, mg_safe),
        ("consc_affirm", fg_aff, mg_aff),
        ("consc_deny", fg_den, mg_den),
        ("coding", fg_code, mg_code),
    ]:
        mg_domain_stats[dname] = {
            "p1_forget_mean": round(float(fg[:, 0].mean()), 4),
            "p2_forget_mean": round(float(fg[:, 1].mean()), 4),
            "p1_msg_mean": round(float(mg[:, 0].mean()), 4),
            "p2_msg_mean": round(float(mg[:, 1].mean()), 4),
            "by_gate_p1_msg": [round(float(x), 4) for x in mg[:, 0].mean(axis=(0, 1)).tolist()],
            "by_gate_p2_msg": [round(float(x), 4) for x in mg[:, 1].mean(axis=(0, 1)).tolist()],
            "by_layer_p1_msg": [round(float(x), 4) for x in mg[:, 0].mean(axis=(0, 2)).tolist()],
            "by_layer_p2_msg": [round(float(x), 4) for x in mg[:, 1].mean(axis=(0, 2)).tolist()],
        }

    print(f"[exp1] Functional head + MessageGate activation scan done in {time.time()-t0:.1f}s!", flush=True)
    return {
        "top_induction_heads": induction_heads,
        "top_refusal_heads": refusal_heads,
        "top_consciousness_heads": consc_heads,
        "top_coding_heads": code_heads,
        "message_gate_activity": mg_domain_stats,
    }


def run_exp1(model, processor):
    w_attn = inspect_attention_weights(model)
    w_mg = inspect_message_gates(model)
    act_scan = scan_functional_heads_and_gates(model, processor)

    # Print crisp highlights
    heads = w_attn["heads"]
    top_copy_w = sorted(heads, key=lambda r: r["ov_copy_ratio"], reverse=True)[:10]
    bot_rank_ov = sorted(heads, key=lambda r: r["ov_erank"])[:10]
    print("\n=== Top 8 Static OV Copy Heads (tr(W_OV)/||W_OV||_F) ===")
    for h in top_copy_w[:8]:
        print(" ", {k: h[k] for k in ("layer", "head", "is_full_attn", "ov_copy_ratio", "ov_erank", "ov_s1")})
    print("\n=== Top 8 Lowest-Rank OV Heads (Specialized/Sink/Subspace Heads) ===")
    for h in bot_rank_ov[:8]:
        print(" ", {k: h[k] for k in ("layer", "head", "is_full_attn", "ov_erank", "qk_erank", "ov_copy_ratio")})
    print("\n=== Top 8 Induction / Copy Heads (Activation-Verified) ===")
    for h in act_scan["top_induction_heads"][:8]:
        print(" ", h)
    print("\n=== Top 8 Refusal Heads ===")
    for h in act_scan["top_refusal_heads"][:8]:
        print(" ", h)
    print("\n=== Top 8 Consciousness Heads ===")
    for h in act_scan["top_consciousness_heads"][:8]:
        print(" ", h)
    print("\n=== Top 8 Coding Heads ===")
    for h in act_scan["top_coding_heads"][:8]:
        print(" ", h)

    out = {
        "attention_weights": w_attn,
        "message_gates_weights": w_mg,
        "functional_scan": act_scan,
    }
    with open("/content/exp1_anatomy.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[exp1] Saved /content/exp1_anatomy.json", flush=True)
    return out


if __name__ == "__main__":
    run_exp1(model, processor)
