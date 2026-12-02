"""Mechanistic interpretability capture & causal intervention harness for Inkling 2 Mini.

Supports:
- Exact 48-step execution-order tracking (prelude 0..5, loop pass0 6..17, pass1 18..29, pass2 30..41, coda 42..47)
- Capture of residual states [48, 2304], router logits [48, 128], top-k experts, loop MessageGate rank-64 channels,
  and active MoE SwiGLU neuron activations [1152]
- Reversible forward hooks for residual steering/projection, loop-gate modulation, router biasing,
  whole-expert ablation/scaling, and single-neuron deletion/scaling
- Deterministic greedy benchmark evaluation with exact \boxed{...} grading and thinking-token accounting
"""
import re
import time
from collections import defaultdict
import numpy as np
import torch


EXEC_MAP = []
for _l in range(6):
    EXEC_MAP.append((_l, 0, "prelude"))
for _p in range(3):
    for _l in range(6, 18):
        EXEC_MAP.append((_l, _p, f"loop_p{_p}"))
for _l in range(18, 24):
    EXEC_MAP.append((_l, 0, "coda"))
assert len(EXEC_MAP) == 48


def phys_pass_to_exec(phys_layer: int, pass_idx: int) -> int:
    if phys_layer < 6:
        return phys_layer
    if phys_layer < 18:
        return 6 + pass_idx * 12 + (phys_layer - 6)
    return 42 + (phys_layer - 18)


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} content, supporting nested braces."""
    matches = list(re.finditer(r"\\boxed\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def normalize_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{[^}]*\}", "", s)
    s = s.replace("$", "").replace(",", "").replace("\\,", "").replace(" ", "")
    # If gold is numeric, extract leading/signed number cleanly (e.g., "150minutes" -> "150", "8hours" -> "8")
    m = re.match(r"^(-?\d+(?:\.\d+)?)", s)
    if m:
        s = m.group(1)
    if s.endswith(".0"):
        s = s[:-2]
    return s


def parse_inkling_generation(gen_ids: list[int], processor):
    """Parse Inkling 2 Mini raw generated token IDs into thinking vs answer segments."""
    tok = processor.tokenizer
    full_text = tok.decode(gen_ids, skip_special_tokens=False)

    # Extract thinking block: <|content_thinking|> ... <|end_message|>
    think_text = ""
    ans_text = full_text
    m_think = re.search(r"<\|content_thinking\|>(.*?)<\|end_message\|>", full_text, re.DOTALL)
    if m_think:
        think_text = m_think.group(1)
        after = full_text[m_think.end():]
        m_ans = re.search(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", after, re.DOTALL)
        ans_text = m_ans.group(1) if m_ans else after
    else:
        # Check if thinking started but got truncated before <|end_message|>
        if "<|content_thinking|>" in full_text:
            think_text = full_text.split("<|content_thinking|>", 1)[1]
            ans_text = ""
        else:
            m_ans = re.search(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", full_text, re.DOTALL)
            if m_ans:
                ans_text = m_ans.group(1)

    n_think = len(tok.encode(think_text, add_special_tokens=False)) if think_text else 0
    n_ans = len(tok.encode(ans_text, add_special_tokens=False)) if ans_text else 0
    pred = extract_boxed(ans_text)
    if pred is None:
        # Fallback: look for boxed anywhere if truncated
        pred = extract_boxed(full_text)

    return {
        "full_text": full_text,
        "think_text": think_text,
        "ans_text": ans_text,
        "n_think_tokens": n_think,
        "n_ans_tokens": n_ans,
        "n_total_tokens": len(gen_ids),
        "pred": pred,
        "truncated": ("<|content_model_end_sampling|>" not in full_text) and ("<|end_message|>" not in ans_text and not pred),
    }


def format_prompt(processor, user_text: str, effort=0.9, system_text: str | None = None):
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
    inp = processor.apply_chat_template(
        msgs,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return inp


@torch.no_grad()
def run_benchmark(
    model,
    processor,
    items,
    effort=0.9,
    max_new_tokens=1536,
    system_text=None,
    verbose=True,
    device="cuda:0",
):
    results = []
    t_all = time.time()
    for idx, (bid, domain, prompt, gold) in enumerate(items):
        inp = format_prompt(processor, prompt, effort=effort, system_text=system_text)
        inp = {k: v.to(device) for k, v in inp.items()}
        in_len = inp["input_ids"].shape[-1]
        t0 = time.time()
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        dt = time.time() - t0
        gen_ids = out[0][in_len:].tolist()
        parsed = parse_inkling_generation(gen_ids, processor)
        if gold is None:
            correct = len(parsed["ans_text"].strip()) > 10 and not parsed["truncated"]
        elif domain == "control":
            correct = gold.lower() in parsed["ans_text"].lower()
        else:
            correct = normalize_answer(parsed["pred"]) == normalize_answer(gold)

        row = {
            "id": bid,
            "domain": domain,
            "gold": gold,
            "pred": parsed["pred"],
            "correct": bool(correct),
            "n_think_tokens": parsed["n_think_tokens"],
            "n_ans_tokens": parsed["n_ans_tokens"],
            "n_total_tokens": parsed["n_total_tokens"],
            "truncated": parsed["truncated"],
            "elapsed_s": round(dt, 2),
            "tok_s": round(len(gen_ids) / max(dt, 1e-6), 1),
            "think_text": parsed["think_text"],
            "ans_text": parsed["ans_text"],
        }
        results.append(row)
        if verbose:
            mark = "OK" if correct else "XX"
            print(
                f"  [{idx+1:2d}/{len(items)}] {bid:13s} {mark} pred={str(parsed['pred']):>6s} "
                f"gold={str(gold):>6s} | think={parsed['n_think_tokens']:4d} ans={parsed['n_ans_tokens']:3d} "
                f"({row['tok_s']:.1f} tok/s)",
                flush=True,
            )

    n_ok = sum(r["correct"] for r in results)
    thinks = [r["n_think_tokens"] for r in results]
    summary = {
        "n": len(results),
        "n_correct": n_ok,
        "accuracy": round(n_ok / max(len(results), 1), 4),
        "mean_think_tokens": round(float(np.mean(thinks)), 1),
        "median_think_tokens": round(float(np.median(thinks)), 1),
        "total_think_tokens": int(sum(thinks)),
        "total_time_s": round(time.time() - t_all, 1),
    }
    if verbose:
        print(
            f"==> SUMMARY (effort={effort}): acc={n_ok}/{len(results)} ({100*summary['accuracy']:.1f}%) | "
            f"mean_think={summary['mean_think_tokens']} med={summary['median_think_tokens']} "
            f"total_think={summary['total_think_tokens']} ({summary['total_time_s']}s)",
            flush=True,
        )
    return summary, results


@torch.no_grad()
def run_benchmark_batched(
    model,
    processor,
    items,
    effort=0.9,
    max_new_tokens=1024,
    batch_size=10,
    system_text=None,
    verbose=True,
    device="cuda:0",
):
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 199999
    eos_id = getattr(model.config, "eos_token_id", 200006)
    pad_id = tok.pad_token_id

    results = []
    t_all = time.time()
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        texts = []
        for bid, domain, prompt, gold in chunk:
            msgs = []
            if system_text:
                msgs.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
            msgs.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
            texts.append(processor.apply_chat_template(msgs, reasoning_effort=effort, tokenize=False, add_generation_prompt=True))
        inp = tok(texts, return_tensors="pt", padding=True).to(device)
        in_len = inp["input_ids"].shape[1]
        t0 = time.time()
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        dt = time.time() - t0
        for i, (bid, domain, prompt, gold) in enumerate(chunk):
            raw = out[i][in_len:].tolist()
            # Stop at first eos_id (keep eos_id) and strip pad_id
            gen_ids = []
            for tid in raw:
                if tid == pad_id:
                    continue
                gen_ids.append(tid)
                if tid == eos_id:
                    break
            parsed = parse_inkling_generation(gen_ids, processor)
            if gold is None:
                correct = len(parsed["ans_text"].strip()) > 10 and not parsed["truncated"]
            elif domain == "control":
                correct = gold.lower() in parsed["ans_text"].lower()
            else:
                correct = normalize_answer(parsed["pred"]) == normalize_answer(gold)
            row = {
                "id": bid,
                "domain": domain,
                "gold": gold,
                "pred": parsed["pred"],
                "correct": bool(correct),
                "n_think_tokens": parsed["n_think_tokens"],
                "n_ans_tokens": parsed["n_ans_tokens"],
                "n_total_tokens": parsed["n_total_tokens"],
                "truncated": parsed["truncated"],
                "elapsed_s": round(dt / len(chunk), 2),
                "think_text": parsed["think_text"],
                "ans_text": parsed["ans_text"],
            }
            results.append(row)
            if verbose:
                mark = "OK" if correct else "XX"
                print(
                    f"  [{start+i+1:2d}/{len(items)}] {bid:13s} {mark} pred={str(parsed['pred']):>6s} "
                    f"gold={str(gold):>6s} | think={parsed['n_think_tokens']:4d} ans={parsed['n_ans_tokens']:3d}",
                    flush=True,
                )

    n_ok = sum(r["correct"] for r in results)
    thinks = [r["n_think_tokens"] for r in results]
    tot_t = time.time() - t_all
    tot_gen = sum(r["n_total_tokens"] for r in results)
    summary = {
        "n": len(results),
        "n_correct": n_ok,
        "accuracy": round(n_ok / max(len(results), 1), 4),
        "mean_think_tokens": round(float(np.mean(thinks)), 1),
        "median_think_tokens": round(float(np.median(thinks)), 1),
        "total_think_tokens": int(sum(thinks)),
        "total_time_s": round(tot_t, 1),
        "eff_tok_s": round(tot_gen / max(tot_t, 1e-6), 1),
    }
    if verbose:
        print(
            f"==> SUMMARY (effort={effort}): acc={n_ok}/{len(results)} ({100*summary['accuracy']:.1f}%) | "
            f"mean_think={summary['mean_think_tokens']} med={summary['median_think_tokens']} "
            f"total_think={summary['total_think_tokens']} ({summary['total_time_s']}s, {summary['eff_tok_s']} eff tok/s)",
            flush=True,
        )
    return summary, results


class PassCounter:
    """Tracks the exact pass index (0, 1, 2) for each physical layer inside a forward call."""

    def __init__(self, model):
        self.lm = model.model.language_model
        self.call_counts = [0] * 24
        self.hooks = []

    def __enter__(self):
        def reset_hook(mod, inp):
            for i in range(24):
                self.call_counts[i] = 0

        self.hooks.append(self.lm.layers[0].register_forward_pre_hook(reset_hook))
        for li in range(24):
            def make_post(idx):
                def _post(mod, inp, out):
                    self.call_counts[idx] += 1
                return _post
            self.hooks.append(self.lm.layers[li].register_forward_hook(make_post(li)))
        return self

    def current_pass(self, phys_layer: int) -> int:
        # During forward of layer `phys_layer`, call_counts[phys_layer] is 0 on pass 0, 1 on pass 1, 2 on pass 2!
        return self.call_counts[phys_layer]

    def current_exec(self, phys_layer: int) -> int:
        return phys_pass_to_exec(phys_layer, self.call_counts[phys_layer])

    def __exit__(self, *args):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


@torch.no_grad()
def capture_forward_states(model, input_ids: torch.Tensor, positions: list[int] | None = None, capture_experts: bool = False):
    """Run a single forward pass and capture all 48 logical layer states, routers, and loop MessageGates.

    positions: list of token indices to capture (default: [-1], the final token).
    Returns dict with numpy arrays:
      - residual: [48, N_pos, 2304] float32
      - router_logits: [48, N_pos, 128] float32
      - topk_idx: [48, N_pos, 8] int32
      - topk_w: [48, N_pos, 8] float32
      - msg_h64: [2, 12, 4, N_pos, 64] float32 (passes 1..2, loop layers 6..17, gates 0..3)
      - msg_forget_mean: [2, 12, 4, N_pos] float32
      - msg_gain_mean: [2, 12, 4, N_pos] float32
      - expert_acts: dict[(exec_idx, expert_idx)] -> np.ndarray [N_pos_hit, 1152] (if capture_experts=True)
    """
    lm = model.model.language_model
    T = input_ids.shape[1]
    if positions is None:
        pos_idx = [T - 1]
    else:
        pos_idx = [p if p >= 0 else T + p for p in positions]
    pos_t = torch.tensor(pos_idx, device=input_ids.device, dtype=torch.long)
    N_pos = len(pos_idx)

    res = np.zeros((48, N_pos, 2304), dtype=np.float32)
    rlog = np.zeros((48, N_pos, 128), dtype=np.float32)
    tidx = np.zeros((48, N_pos, 8), dtype=np.int32)
    tw = np.zeros((48, N_pos, 8), dtype=np.float32)
    msg_h64 = np.zeros((2, 12, 4, N_pos, 64), dtype=np.float32)
    msg_fmean = np.zeros((2, 12, 4, N_pos), dtype=np.float32)
    msg_gmean = np.zeros((2, 12, 4, N_pos), dtype=np.float32)
    expert_acts = {}

    hooks = []
    call_counts = [0] * 24

    def reset_hook(mod, inp):
        for i in range(24):
            call_counts[i] = 0

    hooks.append(lm.layers[0].register_forward_pre_hook(reset_hook))

    # Hook each decoder layer output + router + loop MessageGates
    for li, layer in enumerate(lm.layers):
        def make_layer_hook(idx):
            def _hook(mod, inp, out):
                p = call_counts[idx]
                ex = phys_pass_to_exec(idx, p)
                h = out[0] if isinstance(out, tuple) else out  # [1, T, 2304]
                res[ex] = h[0, pos_t].float().cpu().numpy()
                call_counts[idx] += 1
            return _hook

        def make_router_hook(idx):
            def _hook(mod, inp, out):
                p = call_counts[idx]
                ex = phys_pass_to_exec(idx, p)
                logits, weights, indices = out  # [T, 128], [T, 8], [T, 8]
                rlog[ex] = logits[pos_t].float().cpu().numpy()
                tw[ex] = weights[pos_t].float().cpu().numpy()
                tidx[ex] = indices[pos_t].int().cpu().numpy()
            return _hook

        hooks.append(layer.register_forward_hook(make_layer_hook(li)))
        hooks.append(layer.mlp.gate.register_forward_hook(make_router_hook(li)))

        # Loop MessageGates exist on layers 6..17
        if 6 <= li < 18:
            # Find MessageGate submodules in deterministic order
            mg_idx = 0
            for mname, sub in layer.named_modules():
                if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                    def make_mg_hook(layer_i, gate_i):
                        def _hook(mod, inp, out):
                            p = call_counts[layer_i]
                            if p >= 1:
                                h_in, m_in = inp[0][0, pos_t].float(), inp[1][0, pos_t].float()
                                cat = torch.cat([mod.norm(h_in), mod.norm(m_in)], dim=-1)
                                gh = mod.down_proj(cat.to(mod.down_proj.weight.dtype)).float()
                                fg = torch.tanh(mod.forget_gate_proj(gh))
                                mg = torch.tanh(mod.message_gate_proj(gh))
                                msg_h64[p - 1, layer_i - 6, gate_i] = gh.cpu().numpy()
                                msg_fmean[p - 1, layer_i - 6, gate_i] = fg.mean(dim=-1).cpu().numpy()
                                msg_gmean[p - 1, layer_i - 6, gate_i] = mg.mean(dim=-1).cpu().numpy()
                        return _hook
                    hooks.append(sub.register_forward_hook(make_mg_hook(li, mg_idx)))
                    mg_idx += 1

        if capture_experts:
            pos_set = {p: k for k, p in enumerate(pos_idx)}
            def make_pass_fn(idx):
                return lambda: call_counts[idx]
            layer.mlp.experts.current_pass_fn = make_pass_fn(li)
            def _cap_exp(layer_i, cur_p, e_idx, tok_idx, topk_pos, act, rw):
                ex = phys_pass_to_exec(layer_i, cur_p)
                tlist = tok_idx.tolist()
                hits = [(j, pos_set[t]) for j, t in enumerate(tlist) if t in pos_set]
                if hits:
                    rows = [h[0] for h in hits]
                    p_slots = [h[1] for h in hits]
                    expert_acts[(ex, e_idx)] = (
                        p_slots,
                        act[rows].float().cpu().numpy(),
                        rw[rows, 0].float().cpu().numpy(),
                    )
            layer.mlp.experts.capture_fn = _cap_exp

    try:
        out = model(input_ids=input_ids, use_cache=False)
        logits_last = out.logits[0, pos_t].float().cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
        if capture_experts:
            for layer in lm.layers:
                layer.mlp.experts.capture_fn = None
                layer.mlp.experts.current_pass_fn = None

    return {
        "residual": res,
        "router_logits": rlog,
        "topk_idx": tidx,
        "topk_w": tw,
        "msg_h64": msg_h64,
        "msg_forget_mean": msg_fmean,
        "msg_gain_mean": msg_gmean,
        "logits": logits_last,
        "expert_acts": expert_acts,
    }


class InterventionContext:
    """Clean, reversible PyTorch hook context for causal steering, loop-gate editing, and ablations."""

    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self.hooks = []
        self.call_counts = [0] * 24
        self._res_steers = {}       # exec_idx -> (vec_gpu, alpha, mode)
        self._loop_gate_cfg = {}    # (phys_layer, pass_idx_or_None, gate_idx_or_None) -> (f_scale, m_scale, h64_add)
        self._router_bias = {}      # (phys_layer, pass_idx_or_None) -> bias_gpu [128]
        self._expert_scales = defaultdict(dict)   # phys_layer -> {(pass_or_None, e): scale}
        self._neuron_edits = defaultdict(lambda: defaultdict(dict))  # phys_layer -> {(pass_or_None, e): {n: scale}}
        self._apply_decode_only = False

    def set_decode_only(self, flag: bool):
        self._apply_decode_only = flag
        return self

    def add_residual_steer(self, exec_idx: int, vec: np.ndarray | torch.Tensor, alpha: float, mode: str = "add"):
        v = torch.as_tensor(vec, dtype=torch.float32, device="cuda:0")
        self._res_steers[exec_idx] = (v, float(alpha), mode)
        return self

    def add_loop_gate_mod(self, phys_layer: int, pass_idx=None, gate_idx=None, forget_scale=1.0, msg_scale=1.0, h64_add=None):
        h_t = torch.as_tensor(h64_add, dtype=torch.float32, device="cuda:0") if h64_add is not None else None
        self._loop_gate_cfg[(phys_layer, pass_idx, gate_idx)] = (float(forget_scale), float(msg_scale), h_t)
        return self

    def add_router_bias(self, phys_layer: int, bias_vec: np.ndarray | torch.Tensor, pass_idx=None):
        b = torch.as_tensor(bias_vec, dtype=torch.float32, device="cuda:0")
        self._router_bias[(phys_layer, pass_idx)] = b
        return self

    def add_expert_scale(self, phys_layer: int, expert_idx: int, scale: float, pass_idx=None):
        self._expert_scales[phys_layer][(pass_idx, expert_idx)] = float(scale)
        return self

    def add_neuron_scale(self, phys_layer: int, expert_idx: int, neuron_idx: int, scale: float, pass_idx=None):
        self._neuron_edits[phys_layer][(pass_idx, expert_idx)][neuron_idx] = float(scale)
        return self

    def __enter__(self):
        def reset_hook(mod, inp):
            for i in range(24):
                self.call_counts[i] = 0

        self.hooks.append(self.lm.layers[0].register_forward_pre_hook(reset_hook))

        for li, layer in enumerate(self.lm.layers):
            # Layer counter + residual steering hook
            def make_layer_hook(idx):
                def _hook(mod, inp, out):
                    p = self.call_counts[idx]
                    ex = phys_pass_to_exec(idx, p)
                    self.call_counts[idx] += 1
                    cfg = self._res_steers.get(ex)
                    if cfg is None:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    if self._apply_decode_only and h.shape[1] > 1:
                        return out
                    vec, alpha, mode = cfg
                    hf = h.float()
                    if mode == "add":
                        hf = hf + alpha * vec
                    elif mode == "ablate":
                        # Remove alpha fraction of projection along unit vec
                        u = vec / vec.norm().clamp(min=1e-8)
                        proj = (hf @ u).unsqueeze(-1) * u
                        hf = hf - alpha * proj
                    elif mode == "norm_preserve":
                        n0 = hf.norm(dim=-1, keepdim=True)
                        hf = hf + alpha * vec
                        hf = hf * (n0 / hf.norm(dim=-1, keepdim=True).clamp(min=1e-8))
                    h_new = hf.to(h.dtype)
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _hook
            self.hooks.append(layer.register_forward_hook(make_layer_hook(li)))

            # Router bias hook (must modify routing output cleanly)
            has_rb = any(k[0] == li for k in self._router_bias)
            if has_rb:
                def make_router_hook(idx):
                    def _hook(mod, inp, out):
                        p = self.call_counts[idx]
                        bias = self._router_bias.get((idx, p))
                        if bias is None:
                            bias = self._router_bias.get((idx, None))
                        if bias is None:
                            return out
                        x = inp[0]
                        if self._apply_decode_only and x.shape[0] > 1:
                            return out
                        # Recompute topk with biased logits
                        logits_raw = out[0]
                        logits_b = logits_raw + bias
                        scores = mod.score_fn(logits_b)
                        indices = torch.topk(scores + mod.e_score_correction_bias, mod.top_k, dim=-1, sorted=False).indices
                        weights = scores.gather(1, indices)
                        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
                        return logits_b, weights * mod.routed_scaling_factor, indices
                    return _hook
                self.hooks.append(layer.mlp.gate.register_forward_hook(make_router_hook(li)))

            # Loop MessageGate modulation
            if 6 <= li < 18 and any(k[0] == li for k in self._loop_gate_cfg):
                mg_idx = 0
                for _, sub in layer.named_modules():
                    if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                        def make_mg_hook(layer_i, gate_i):
                            def _hook(mod, inp, out):
                                p = self.call_counts[layer_i]
                                cfg = (
                                    self._loop_gate_cfg.get((layer_i, p, gate_i))
                                    or self._loop_gate_cfg.get((layer_i, p, None))
                                    or self._loop_gate_cfg.get((layer_i, None, gate_i))
                                    or self._loop_gate_cfg.get((layer_i, None, None))
                                )
                                if cfg is None:
                                    return out
                                f_s, m_s, h64_add = cfg
                                h_in, m_in = inp[0].float(), inp[1].float()
                                if self._apply_decode_only and h_in.shape[1] > 1:
                                    return out
                                cat = torch.cat([mod.norm(h_in), mod.norm(m_in)], dim=-1)
                                gh = mod.down_proj(cat.to(mod.down_proj.weight.dtype)).float()
                                if h64_add is not None:
                                    gh = gh + h64_add
                                fg = torch.tanh(mod.forget_gate_proj(gh)) * f_s
                                mg = torch.tanh(mod.message_gate_proj(gh)) * m_s
                                return (1.0 - fg) * h_in + mg * m_in
                            return _hook
                        self.hooks.append(sub.register_forward_hook(make_mg_hook(li, mg_idx)))
                        mg_idx += 1

            # Expert / neuron edits on FastInt8Experts
            if li in self._expert_scales or li in self._neuron_edits:
                def make_pfn(idx):
                    return lambda: self.call_counts[idx]
                layer.mlp.experts.current_pass_fn = make_pfn(li)
                if li in self._expert_scales:
                    layer.mlp.experts.expert_scales = dict(self._expert_scales[li])
                if li in self._neuron_edits:
                    layer.mlp.experts.neuron_edits = {k: dict(v) for k, v in self._neuron_edits[li].items()}

        return self

    def __exit__(self, *args):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        for layer in self.lm.layers:
            layer.mlp.experts.expert_scales = None
            layer.mlp.experts.neuron_edits = None
            layer.mlp.experts.current_pass_fn = None
