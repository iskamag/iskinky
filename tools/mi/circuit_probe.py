#!/usr/bin/env python3
"""CircuitLens-style circuit analysis of the arousal + neuralese lever pair.

The composed cartridge (`neuralese a=0.16` on loop passes 1+2 plus `loop_bold f=0.04` on the
same execs, `target/mi/levers/m_happy_n016_a004.q2`) is two additive POST_FFN residual biases.
This script treats each bias direction as a linear "feature" and ports the parts of
`egolimblevskaia/CircuitLens` that do not depend on transcoders:

  * feature attribution: which attention heads and which routed expert neurons write to the
    feature at each execution, via gradient x activation (CircuitLens `feature_attribution`)
  * input pattern: which previous tokens the feature reads, via attention weights and values
    (CircuitLens `get_attention_contribution`)
  * clustering: group prompts by their top circuit components (CircuitLens `cluster_activations`)
  * output-centric reading: what token classes the projection tracks in a thinking trace

Inkling-2-Mini has no public transcoders, so a feature here is a known residual direction rather
than a transcoder encoder row; `W_dec @ grad` becomes `W_down @ grad` for the routed experts.

Stages (run on the Colab VM):
    python3 circuit_probe.py selftest
    python3 circuit_probe.py capture --limit 8 --max-new 900 --temp 1.0 --out /content/out
    python3 circuit_probe.py analyze --out /content/out

Pure functions are numpy-only so `tools/mi/tests` can run them without torch.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

EXEC_MAP = []
for _l in range(6):
    EXEC_MAP.append((_l, 0, "prelude"))
for _p in range(3):
    for _l in range(6, 18):
        EXEC_MAP.append((_l, _p, f"loop_p{_p}"))
for _l in range(18, 24):
    EXEC_MAP.append((_l, 0, "coda"))
assert len(EXEC_MAP) == 48
LOOP_EXECS = list(range(18, 42))
N_LAYERS, N_EXEC, D_MODEL, D_FF, TOPK = 24, 48, 2304, 1152, 8
SYM = set("0123456789=+-*/^%()[]{}<>:;,.|&~_ \n\t")
SELF_MONITOR = ("wait", "hmm", "let", "check", "verify", "careful", "double", "actually",
                "suppose", "notice", "step", "therefore", "first", "second", "since", "means")


def phys_pass_to_exec(layer: int, p: int) -> int:
    if layer < 6:
        return layer
    if layer < 18:
        return 6 + p * 12 + (layer - 6)
    return 42 + (layer - 18)


def unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    return a / max(float(np.linalg.norm(a)), 1e-12)


def unit_rows(m) -> np.ndarray:
    """Row-wise unit norm; lever directions are stored one row per execution."""
    a = np.asarray(m, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def projections(hidden: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """`hidden` [T, 2304] x `dirs` [N, 2304] -> [T, N]."""
    h = np.asarray(hidden, dtype=np.float32)
    d = np.asarray(dirs, dtype=np.float32)
    return h @ d.T


def neuron_write_scores(mean_wact: np.ndarray, w_down: np.ndarray, u) -> np.ndarray:
    """Signed write of every routed neuron to direction `u`.

    `mean_wact` [E, d_ff] is the mean of `router_weight * act` over the corpus;
    `w_down` [E, d_model, d_ff] is the expert down projection. Mirrors
    `weightspace.weighted_write_scores` for a single direction.
    """
    return np.asarray(mean_wact, "float32") * np.tensordot(
        np.asarray(w_down, "float32"), unit(u), axes=([1], [0]))


def topk_sets(scores: np.ndarray, k: int) -> np.ndarray:
    flat = np.asarray(scores).ravel()
    k = min(k, flat.size)
    idx = np.argpartition(-np.abs(flat), k - 1)[:k]
    return idx[np.argsort(-np.abs(flat[idx]))]


def jaccard(a: Iterable, b: Iterable) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(len(sa | sb), 1)


def token_class(tok_text: str) -> str:
    s = tok_text.strip()
    if not s:
        return "space"
    low = s.lower().strip("'\"")
    if all(ch in SYM for ch in s):
        return "symbol"
    if any(w in low for w in SELF_MONITOR):
        return "monitor"
    return "prose"


def class_means(values: np.ndarray, labels: Sequence[str]) -> dict:
    lab = np.asarray(labels)
    return {c: float(values[lab == c].mean()) for c in sorted(set(labels))
            if (lab == c).any()}


# ================================================================ torch-side capture
def _torch():
    import torch
    return torch


def load_model(model_id: str, dtype: str = "bf16", device: str = "cuda:0",
               loader: str = "hf"):
    torch = _torch()
    if loader == "archive":
        # the measured path: bf16 non-expert weights + INT8 (>=36 GB) / INT4 experts
        import fast_loader
        model, proc = fast_loader.load_inkling(model_id, device=device)
    else:
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        td = {"bf16": torch.bfloat16, "fp32": torch.float32, "auto": "auto"}[dtype]
        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id, dtype=td, device_map=device, low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
        model.eval()
    # eager attention returns the weights (sdpa returns None)
    for cfg in (getattr(model, "config", None), getattr(getattr(model, "config", None), "text_config", None)):
        if cfg is not None:
            cfg._attn_implementation = "eager"
    return model, proc


def prepare_prompt(processor, text: str, effort: float, device: str):
    msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    inp = processor.apply_chat_template(
        msgs, reasoning_effort=effort, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    return {k: v.to(device) for k, v in inp.items()}


class PassCounter:
    """Tracks the loop pass of every physical layer inside one forward call."""

    def __init__(self, model):
        self.lm = model.model.language_model
        self.counts = [0] * N_LAYERS
        self.hooks = []

    def __enter__(self):
        def reset(mod, inp):
            for i in range(N_LAYERS):
                self.counts[i] = 0

        def post(idx):
            def _h(mod, inp, out):
                self.counts[idx] += 1
            return _h

        self.hooks.append(self.lm.layers[0].register_forward_pre_hook(reset))
        for i, layer in enumerate(self.lm.layers):
            self.hooks.append(layer.register_forward_hook(post(i)))
        return self

    def exec_of(self, layer: int) -> int:
        return phys_pass_to_exec(layer, self.counts[layer])

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def patch_experts_capture(model, sink):
    """Record routed expert activations; `sink` is called as

        sink(exec, expert, token_idx, topk_pos, act [n, d_ff], router_w [n])

    Returns a restore callable.
    """
    torch = _torch()
    lm = model.model.language_model
    originals = []
    for li, layer in enumerate(lm.layers):
        exps = layer.mlp.experts
        originals.append((exps, exps.forward))

        def make_forward(module, li_):
            def forward(hidden_states, top_k_index, top_k_weights):
                final = torch.zeros_like(hidden_states, dtype=torch.float32)
                with torch.no_grad():
                    expert_mask = torch.nn.functional.one_hot(
                        top_k_index, num_classes=module.num_experts + 1).permute(2, 1, 0)
                    hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                for expert_idx in hit:
                    e = int(expert_idx[0])
                    if e == module.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[e])
                    cur = hidden_states[token_idx]
                    act = module._apply_gate(torch.nn.functional.linear(
                        cur, module.gate_up_proj[e]))
                    rw = top_k_weights[token_idx, top_k_pos]
                    ex = phys_pass_to_exec(li_, counts[li_])
                    sink(ex, e, token_idx, top_k_pos, act, rw)
                    out = torch.nn.functional.linear(act, module.down_proj[e]) * rw[:, None]
                    final.index_add_(0, token_idx, out.to(final.dtype))
                return final.to(hidden_states.dtype)
            return forward

        # same call-count bookkeeping as PassCounter, but this runs inside the layer
        exps.forward = make_forward(exps, li)
    counts = [0] * N_LAYERS
    # share the counter the capture hooks use
    counter = getattr(model, "_circuit_pass_counter", None)
    if counter is not None:
        counts = counter.counts

    def restore():
        for exps, fwd in originals:
            exps.forward = fwd
    return restore


def capture_forward(model, input_ids, dirs: np.ndarray, execs: Sequence[int],
                    focus_positions: Sequence[int] | None = None, capture_experts: bool = True,
                    capture_attn: bool = False, need_grad: bool = False, bias: dict | None = None):
    """One full-sequence forward; returns residuals, router tensors, expert sums and (optionally)
    attention contributions to the two directions at `focus_positions`.

    `dirs` [2, 24, 2304]: unit arousal and neuralese directions for execs 18..41.
    """
    torch = _torch()
    lm = model.model.language_model
    T = input_ids.shape[1]
    focus = list(focus_positions) if focus_positions is not None else [T - 1]
    focus = [p if p >= 0 else T + p for p in focus]
    pos_set = {p: i for i, p in enumerate(focus)}
    ex_index = {e: i for i, e in enumerate(execs)}

    res = np.zeros((T, len(execs), D_MODEL), dtype=np.float32)
    rlog = np.zeros((T, len(execs), 128), dtype=np.float32)
    ridx = np.zeros((T, len(execs), TOPK), dtype=np.int32)
    rw = np.zeros((T, len(execs), TOPK), dtype=np.float32)
    sum_wact = np.zeros((len(execs), 128, D_FF), dtype=np.float64)
    sum_wact2 = np.zeros((len(execs), 128, D_FF), dtype=np.float64)
    n_wact = np.zeros((len(execs), 128), dtype=np.int64)
    focus_acts = defaultdict(list)   # (exec_index, expert) -> [(pos_idx, act [d_ff], rw)]
    attn_stats = {}                  # (exec, dir) -> {"head_sum": [24], "top": [(head, src, val)]}
    v_cache = {}

    counter = PassCounter(model)
    model._circuit_pass_counter = counter
    sink = _make_expert_sink(ex_index, sum_wact, sum_wact2, n_wact, focus_acts, pos_set, focus)
    archive_caps = [layer.mlp.experts for layer in lm.layers
                    if hasattr(layer.mlp.experts, "capture_fn")]
    if archive_caps:
        restore = _set_archive_capture(lm, counter, sink)
    else:
        restore = patch_experts_capture(model, sink)

    handles = []
    if need_grad:
        for layer in lm.layers:
            for p in layer.parameters():
                p.requires_grad_(False)

    # residuals + router
    def layer_hook(idx):
        def _h(mod, inp, out):
            ex = counter.exec_of(idx)
            if ex not in ex_index:
                return out
            h = out[0] if isinstance(out, tuple) else out
            if bias is not None and ex in bias:
                b = torch.as_tensor(bias[ex], dtype=h.dtype, device=h.device)
                h = h + b
                out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            res[:, ex_index[ex]] = h[0].float().detach().cpu().numpy()
            return out
        return _h

    def router_hook(idx):
        def _h(mod, inp, out):
            ex = counter.exec_of(idx)
            if ex not in ex_index:
                return
            logits, weights, indices = out
            rlog[:, ex_index[ex]] = logits.float().detach().cpu().numpy()
            rw[:, ex_index[ex]] = weights.float().detach().cpu().numpy()
            ridx[:, ex_index[ex]] = indices.detach().cpu().numpy()
        return _h

    def v_hook(idx):
        def _h(mod, inp, out):
            v_cache[idx] = out
        return _h

    def attn_hook(idx):
        def _h(mod, args, kwargs, out):
            ex = counter.exec_of(idx)
            if ex not in ex_index or out[1] is None or idx not in v_cache:
                return
            import torch as _t
            aw = out[1][0]                                    # [heads, T, S]
            v = v_cache[idx][0]                               # [kv_heads, T, hd]
            # the decoder calls self_attn(...) with keywords only, so `args` is usually empty
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            if hidden is None:
                return
            gate = _t.sigmoid(mod.o_proj.gate_proj(hidden).float())[0]  # [T, heads*hd]
            heads = aw.shape[0]
            hd = v.shape[-1]
            kv_repeat = heads // v.shape[0]
            if kv_repeat > 1:
                v = v.repeat_interleave(kv_repeat, dim=0)
            gate = gate.view(-1, heads, hd)                   # [T, heads, hd]
            w_o = mod.o_proj.linear.weight.view(D_MODEL, heads, hd).float()
            for di in range(dirs.shape[0]):
                uu = _t.as_tensor(dirs[di][ex_index[ex]], device=w_o.device, dtype=w_o.dtype)
                wh = _t.einsum("m,mhd->hd", uu, w_o)
                top = []
                hsum = np.zeros(heads, np.float64)
                for fi, t in enumerate(focus):
                    wg = gate[t] * wh                          # [heads, hd]
                    vw = (v.float() * wg[:, None, :]).sum(-1)  # [heads, S]
                    c = (aw[:, t, :].float() * vw).cpu().numpy()  # [heads, S]
                    hsum += c.clip(min=0).sum(1)
                    flat = c.ravel()
                    k = min(16, flat.size)
                    take = np.argpartition(-np.abs(flat), k - 1)[:k]
                    take = take[np.argsort(-np.abs(flat[take]))]
                    for j in take[:6]:
                        hh, ss = divmod(int(j), c.shape[1])
                        top.append((hh, ss, float(flat[j])))
                attn_stats[(ex, di)] = {"head_sum": hsum.tolist(), "top": top}
        return _h

    for li, layer in enumerate(lm.layers):
        handles.append(layer.register_forward_hook(layer_hook(li)))
        handles.append(layer.mlp.gate.register_forward_hook(router_hook(li)))
        if capture_attn:
            handles.append(layer.self_attn.v_proj.register_forward_hook(v_hook(li)))
            handles.append(layer.self_attn.register_forward_hook(attn_hook(li), with_kwargs=True))
    # increment after the capture hooks so `layer_hook` reads the pass it just finished
    counter.__enter__()

    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[0].float().detach().cpu().numpy()

    restore()
    counter.__exit__(None, None, None)
    if hasattr(model, "_circuit_pass_counter"):
        del model._circuit_pass_counter
    for h in handles:
        h.remove()

    return {
        "tokens": input_ids[0].detach().cpu().tolist(),
        "residual": res,
        "router_logits": rlog,
        "router_weights": rw,
        "router_indices": ridx,
        "sum_wact": sum_wact.astype(np.float32),
        "sum_wact2": sum_wact2.astype(np.float32),
        "n_wact": n_wact,
        "focus_acts": {f"{k[0]}:{k[1]}": [(int(i), v.astype(np.float32), float(w))
                                         for i, v, w in vals] for k, vals in focus_acts.items()},
        "attn": {f"{k[0]}:{k[1]}": v for k, v in attn_stats.items()},
        "logits": logits,
        "focus": focus,
    }


def _set_archive_capture(lm, counter, sink):
    """Use the FastInt8/FastInt4Experts hooks (same signature the archive's exp3 used)."""
    saved = []
    for li, layer in enumerate(lm.layers):
        exps = layer.mlp.experts
        if not hasattr(exps, "capture_fn"):
            continue
        saved.append((exps, exps.capture_fn, exps.current_pass_fn))
        exps.current_pass_fn = (lambda i=li: counter.counts[i])
        exps.capture_fn = (lambda li_, p, e, tok, pos, act, rw, _s=sink:
                           _s(phys_pass_to_exec(li_, p), e, tok, pos, act, rw))

    def restore():
        for exps, cap, pfn in saved:
            exps.capture_fn, exps.current_pass_fn = cap, pfn
    return restore


def _make_expert_sink(ex_index, sum_wact, sum_wact2, n_wact, focus_acts, pos_set, focus):
    def sink(ex, expert, token_idx, topk_pos, act, rw):
        if ex not in ex_index:
            return
        ei = ex_index[ex]
        a = act.float().detach().cpu().numpy()
        w = rw.float().detach().cpu().numpy().reshape(-1)
        wa = a * w[:, None]
        sum_wact[ei, expert] += wa.sum(0)
        sum_wact2[ei, expert] += (wa * wa).sum(0)
        n_wact[ei, expert] += a.shape[0]
        toks = token_idx.detach().cpu().tolist()
        for j, t in enumerate(toks):
            if t in pos_set:
                focus_acts[(ei, expert)].append((pos_set[t], a[j], w[j]))
    return sink


def generate_ids(model, processor, text: str, effort: float, max_new: int, temp: float,
                 seed: int = 0, bias: dict | None = None, device: str = "cuda:0"):
    """Generate from a chat prompt; `bias` maps exec -> [2304] POST_FFN residual add."""
    torch = _torch()
    inp = prepare_prompt(processor, text, effort, device)
    if bias is not None:
        from contextlib import contextmanager

        @contextmanager
        def steered():
            counter = PassCounter(model)
            handles = []

            def hook(idx):
                def _h(mod, inp_, out):
                    ex = counter.exec_of(idx)
                    if ex not in bias:
                        return out
                    b = torch.as_tensor(bias[ex], dtype=torch.float32, device=out.device)
                    h = out[0] if isinstance(out, tuple) else out
                    h = h + b
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                return _h

            for li, layer in enumerate(model.model.language_model.layers):
                handles.append(layer.register_forward_hook(hook(li)))
            counter.__enter__()
            try:
                yield
            finally:
                for h in handles:
                    h.remove()
                counter.__exit__(None, None, None)

        ctx = steered()
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    torch.manual_seed(seed)
    with ctx:
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=(temp > 0),
                             temperature=max(temp, 1e-5), top_p=1.0, top_k=0,
                             pad_token_id=processor.tokenizer.pad_token_id)
    return out[0, inp["input_ids"].shape[1]:].tolist()


def build_prefill_with_thinking(processor, user_text: str, think: str, effort: float):
    """Prompt tokens followed by a known thinking trace, so a prefill lands on real think rows."""
    inp = prepare_prompt(processor, user_text, effort, "cpu")
    base = inp["input_ids"][0].tolist()
    tail = processor.tokenizer.decode(base[-6:], skip_special_tokens=False)
    prefix = think if "<|content_thinking|>" in tail else "<|content_thinking|>" + think
    add = processor.tokenizer.encode(prefix, add_special_tokens=False)
    return base + add, len(base)


def stage_prefill(args, model_proc=None):
    """Teacher-forced capture over stored thinking traces: base and composed, same tokens.

    One forward per (trace, arm), no sampling -- the only way to look at thousands of real
    thinking rows on a 22 GiB card in reasonable time.
    """
    torch = _torch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, proc = model_proc or load_model(args.model, args.dtype, loader=args.loader)
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    bias = {int(e): dirs["composed"][i] for i, e in enumerate(execs)}
    rows = json.loads(Path(args.traces).read_text())
    if args.limit:
        rows = rows[:args.limit]
    print(f"[prefill] {len(rows)} traces", flush=True)
    records = []
    for pi, row in enumerate(rows):
        ids, base_len = build_prefill_with_thinking(proc, row["prompt"], row["think"], args.effort)
        if len(ids) > args.max_len:
            ids = ids[:args.max_len]
        labels = [token_class(proc.tokenizer.decode([t], skip_special_tokens=False)) for t in ids]
        labels[:base_len] = ["prompt"] * base_len
        (out / f"trace_{pi:02d}_labels.json").write_text(json.dumps(labels))
        for tag in ("base", "composed"):
            ids_t = torch.tensor([ids], device="cuda:0")
            cap = capture_forward(model, ids_t, np.stack([unit_rows(dirs["u_arousal"]),
                                                         unit_rows(dirs["u_neuralese"])]),
                                  execs, focus_positions=[-1], capture_experts=True,
                                  capture_attn=args.attn and tag == "base",
                                  bias=None if tag == "base" else bias)
            np.savez_compressed(out / f"trace_{pi:02d}_{tag}.npz",
                                tokens=np.array(ids), focus=np.array(cap["focus"]),
                                residual=cap["residual"].astype(np.float16),
                                sum_wact=cap["sum_wact"], sum_wact2=cap["sum_wact2"],
                                n_wact=cap["n_wact"])
            if cap["attn"]:
                (out / f"trace_{pi:02d}_{tag}_attn.json").write_text(json.dumps(cap["attn"]))
            print(f"[prefill] {pi} {tag}: {len(ids)} tokens", flush=True)
        records.append({"prompt": row["prompt"], "think_tokens": row.get("n_think_tokens"),
                        "base_len": base_len, "rows": len(ids)})
    (out / "captures.json").write_text(json.dumps(records, indent=1))
    print(f"[prefill] wrote {out}/captures.json", flush=True)


def trace_text(processor, ids: Sequence[int]) -> str:
    return processor.tokenizer.decode(list(ids), skip_special_tokens=False)


def split_thinking(full: str) -> tuple[str, str]:
    import re
    m = re.search(r"<\|content_thinking\|>(.*?)<\|end_message\|>", full, re.DOTALL)
    if m:
        think = m.group(1)
        rest = full[m.end():]
        m2 = re.search(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
                       rest, re.DOTALL)
        return think, (m2.group(1) if m2 else rest)
    if "<|content_thinking|>" in full:
        return full.split("<|content_thinking|>", 1)[1], ""
    return "", full


# ================================================================ stages
def stage_selftest(args):
    torch = _torch()
    model, proc = load_model(args.model, args.dtype, loader=args.loader)
    lm = model.model.language_model
    print(f"[selftest] torch {torch.__version__} cuda {torch.cuda.get_device_name(0)} "
          f"vram {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")
    print(f"[selftest] model dtype {next(model.parameters()).dtype} "
          f"layers {len(lm.layers)} names {[n for n, _ in lm.layers[0].named_children()]}")
    print(f"[selftest] attn impl {model.config._attn_implementation} "
          f"quant {getattr(model.config, 'quantization_config', None)}")
    inp = prepare_prompt(proc, "What is 2+2? Put the answer in \\boxed{}.", 0.9, "cuda:0")
    print(f"[selftest] prompt tokens {inp['input_ids'].shape[-1]}")
    dirs = np.load(args.dirs)
    ex = dirs["execs"].tolist()
    u = np.stack([unit_rows(dirs["u_arousal"]), unit_rows(dirs["u_neuralese"])])
    cap = capture_forward(model, inp["input_ids"], u, ex, focus_positions=[-1],
                          capture_experts=True, capture_attn=True)
    w_down = expert_down_np(lm.layers[6], chunk=2)
    print(f"[selftest] expert down [E, d_model, d_ff] = {w_down.shape} dtype {w_down.dtype} "
          f"|w| {np.abs(w_down).mean():.4f}")
    n_attn = len(cap["attn"])
    print(f"[selftest] attention stats {n_attn} (exec, dir) pairs "
          f"({'ok' if n_attn else 'MISSING: attention weights not returned'})")
    if n_attn:
        k = next(iter(cap["attn"]))
        print(f"[selftest] {k} head_sum {np.round(cap['attn'][k]['head_sum'], 3)[:6]} "
              f"top {cap['attn'][k]['top'][:2]}")
    res = cap["residual"]
    for name, key in (("arousal", 0), ("neuralese", 1)):
        vals = np.array([res[-1, i] @ u[key, i] for i in range(len(ex))])
        print(f"[selftest] {name} projection last token: mean {vals.mean():.3f} "
              f"min {vals.min():.3f} max {vals.max():.3f}")
    print(f"[selftest] expert sums {cap['sum_wact'].shape} focus {list(cap['focus_acts'])[:3]}")
    print("[selftest] OK")


def load_prompts(args) -> list[str]:
    prompts = []
    if args.prompts:
        prompts += [l.strip() for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import benchmarks as B
        prompts += [row[2] for row in getattr(B, args.bench, [])]
    except Exception as exc:
        print(f"[capture] benchmarks unavailable: {exc}")
    if args.limit:
        prompts = prompts[:args.limit]
    return prompts


def stage_capture(args, model_proc=None):
    torch = _torch()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, proc = model_proc or load_model(args.model, args.dtype, loader=args.loader)
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    u = np.stack([unit_rows(dirs["u_arousal"]), unit_rows(dirs["u_neuralese"])])
    bias = {int(e): dirs["composed"][i] for i, e in enumerate(execs)}
    prompts = load_prompts(args)
    print(f"[capture] {len(prompts)} prompts, execs {execs[0]}..{execs[-1]}")
    records = []
    for pi, prompt in enumerate(prompts):
        inp = prepare_prompt(proc, prompt, args.effort, "cuda:0")
        base_ids = generate_ids(model, proc, prompt, args.effort, args.max_new, args.temp,
                                seed=args.seed + pi, bias=None)
        comp_ids = generate_ids(model, proc, prompt, args.effort, args.max_new, args.temp,
                                seed=args.seed + pi, bias=bias)
        base_text, comp_text = trace_text(proc, base_ids), trace_text(proc, comp_ids)
        bt, ba = split_thinking(base_text)
        ct, ca = split_thinking(comp_text)
        tok = proc.tokenizer
        rec = {"prompt": prompt, "base_ids": base_ids, "composed_ids": comp_ids,
               "base_think_chars": len(bt), "composed_think_chars": len(ct),
               "base_think_tokens": len(tok.encode(bt, add_special_tokens=False)),
               "composed_think_tokens": len(tok.encode(ct, add_special_tokens=False)),
               "base_answer": ba[:400], "composed_answer": ca[:400]}
        print(f"[capture] {pi}: base {len(bt)} think chars, composed {len(ct)}")
        if args.capture_traces:
            for tag, ids in (("base", base_ids), ("composed", comp_ids)):
                ids_t = torch.tensor([ids], device="cuda:0")
                cap = capture_forward(model, ids_t, u, execs,
                                      focus_positions=args.focus, capture_experts=True,
                                      capture_attn=args.attn,
                                      bias=None if tag == "base" else bias)
                np.savez_compressed(out / f"trace_{pi:02d}_{tag}.npz",
                                    tokens=np.array(ids), focus=np.array(cap["focus"]),
                                    residual=cap["residual"].astype(np.float16),
                                    router_logits=cap["router_logits"],
                                    router_weights=cap["router_weights"],
                                    router_indices=cap["router_indices"],
                                    sum_wact=cap["sum_wact"], sum_wact2=cap["sum_wact2"],
                                    n_wact=cap["n_wact"])
                labels = [token_class(proc.tokenizer.decode([int(t)], skip_special_tokens=False))
                          for t in ids]
                (out / f"trace_{pi:02d}_{tag}_labels.json").write_text(json.dumps(labels))
        records.append(rec)
    (out / "captures.json").write_text(json.dumps(records, indent=1))
    print(f"[capture] wrote {out}/captures.json")


def stage_analyze(args):
    out = Path(args.out)
    recs = json.loads((out / "captures.json").read_text())
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    rows = []
    import sys
    tok = None
    if args.tokenizer:
        from tools.mi import vocab
        tok = vocab.Vocab.load(args.tokenizer)
    for pi, rec in enumerate(recs):
        for tag in ("base", "composed"):
            p = out / f"trace_{pi:02d}_{tag}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            res = z["residual"].astype(np.float32)
            u = np.stack([unit_rows(dirs["u_arousal"]), unit_rows(dirs["u_neuralese"])])
            proj = np.stack([[res[:, i] @ u[k, i] for k in (0, 1)] for i in range(len(execs))])
            # proj [exec, dir, token]
            # proj [exec, dir, token]
            row = {"prompt": rec["prompt"], "tag": tag,
                   "proj_mean": proj.mean(2).tolist(),
                   "proj_last": proj[:, :, -1].tolist(),
                   "n_tokens": int(res.shape[0])}
            lp = out / f"trace_{pi:02d}_{tag}_labels.json"
            if not lp.exists():
                lp = out / f"trace_{pi:02d}_labels.json"
            if lp.exists():
                labels = json.loads(lp.read_text())
            elif tok is not None:
                labels = [token_class(tok.decode_token(int(t))) for t in z["tokens"]]
            else:
                labels = None
            if labels is not None:
                row["classes"] = labels
                for di, dname in enumerate(("arousal", "neuralese")):
                    row[dname] = [class_means(proj[ei, di], labels) for ei in range(len(execs))]
            rows.append(row)
    (out / "analysis.json").write_text(json.dumps(rows, indent=1))
    # aggregate by tag
    agg = {}
    for tag in ("base", "composed"):
        rr = [r for r in rows if r["tag"] == tag]
        if not rr:
            continue
        agg[tag] = {"n": len(rr),
                    "mean_tokens": float(np.mean([r["n_tokens"] for r in rr])),
                    "proj_mean": np.mean([r["proj_mean"] for r in rr], axis=0).tolist()}
    (out / "summary.json").write_text(json.dumps(agg, indent=1))
    print(f"[analyze] wrote {out}/analysis.json ({len(rows)} traces) and summary.json")


def expert_down_np(layer, chunk: int = 8) -> np.ndarray:
    """`[E, d_model, d_ff]` float32 down projection of one layer, dequantized if needed."""
    torch = _torch()
    exps = layer.mlp.experts
    # the INT4/INT8 loaders keep packed buffers instead of `gate_up_proj`
    E = int(getattr(exps, "num_experts", None) or exps.gate_up_proj.shape[0])
    out = []
    for e0 in range(0, E, chunk):
        rows = []
        for e in range(e0, min(e0 + chunk, E)):
            if hasattr(exps, "dequant_dn"):
                w = exps.dequant_dn(e, torch.float32)
            else:
                w = exps.down_proj[e].detach().float()
            rows.append(w.cpu().numpy())
        out.append(np.stack(rows))
    return np.concatenate(out, axis=0)


def stage_neurons(args, model_proc=None):
    """Signed per-neuron write of each lever direction, one loop layer at a time.

    `sum_wact` is the captured mean of `router_weight * act` per (exec, expert); multiplying by
    the down column's projection onto the direction gives that neuron's signed residual write.
    Only the top-k ids and scores leave the VM: the full `[exec, expert, d_ff]` tensor is
    340 MB per direction and nothing downstream needs it.
    """
    out = Path(args.out)
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    u = {"arousal": unit_rows(dirs["u_arousal"]), "neuralese": unit_rows(dirs["u_neuralese"])}
    traces, per_exec = [], {}
    for p in sorted(out.glob("trace_*_*.npz")):
        z = np.load(p)
        per_exec[p.name[:-4]] = z["sum_wact"] / np.maximum(z["n_wact"], 1)[:, :, None]
        traces.append(p.name[:-4])
    if not traces:
        raise SystemExit(f"{out}: no trace_*.npz captures")

    model, _proc = model_proc or load_model(args.model, args.dtype, loader=args.loader)
    lm = model.model.language_model
    k = int(args.top_k)
    ids = {name: np.zeros((len(traces) + 1, len(execs), k), np.int32) for name in u}
    vals = {name: np.zeros((len(traces) + 1, len(execs), k), np.float32) for name in u}
    mean_abs = {name: np.zeros(len(execs), np.float32) for name in u}
    pos_share = {name: np.zeros(len(execs), np.float32) for name in u}
    for layer_i in range(6, 18):
        rows = [ei for ei, ex in enumerate(execs) if EXEC_MAP[ex][0] == layer_i]
        if not rows:
            continue
        w_down = expert_down_np(lm.layers[layer_i], chunk=8)
        for name, uu in u.items():
            for ei in rows:
                per_trace = np.stack([neuron_write_scores(per_exec[t][ei], w_down, uu[ei])
                                      for t in traces])                 # [trace, E, d_ff]
                corpus = per_trace.mean(0)
                for slot, mat in [(len(traces), corpus)] + list(enumerate(per_trace)):
                    flat = mat.ravel()
                    take = np.argpartition(-np.abs(flat), k - 1)[:k]
                    take = take[np.argsort(-np.abs(flat[take]))]
                    ids[name][slot, ei] = take
                    vals[name][slot, ei] = flat[take]
                mean_abs[name][ei] = float(np.abs(corpus).mean())
                pos_share[name][ei] = float(corpus.sum() / max(np.abs(corpus).sum(), 1e-9))
        del w_down
        gc.collect()
    np.savez_compressed(out / "neuron_scores.npz", execs=np.array(execs),
                        traces=np.array(traces + ["corpus"]),
                        **{f"ids_{n}": v for n, v in ids.items()},
                        **{f"vals_{n}": v for n, v in vals.items()},
                        **{f"meanabs_{n}": v for n, v in mean_abs.items()},
                        **{f"posshare_{n}": v for n, v in pos_share.items()})
    print(f"[neurons] wrote {out}/neuron_scores.npz "
          f"({len(traces)} traces + corpus x {len(execs)} execs, top {k})", flush=True)


def circuit_signature(ids: np.ndarray, execs: Sequence[int], top_per_exec: int) -> set:
    """Union of the strongest `top_per_exec` neurons per execution, as `exec * E * d_ff + e * d_ff + n`."""
    sig = set()
    for ei, ex in enumerate(execs):
        for j in range(min(top_per_exec, ids.shape[1])):
            sig.add(int(ex) * 128 * D_FF + int(ids[ei, j]))
    return sig


def cluster_traces(ids: np.ndarray, traces: Sequence[str], execs: Sequence[int],
                   top_per_exec: int = 16, threshold: float = 0.3) -> dict:
    """Single-linkage grouping of captures whose circuit signatures overlap.

    `ids` is [trace, exec, top_k]; CircuitLens clusters inputs by shared circuit members, so the
    distance here is the Jaccard distance between per-trace neuron sets.
    """
    sigs = [circuit_signature(ids[i], execs, top_per_exec) for i in range(len(traces))]
    n = len(traces)
    dist = np.zeros((n, n), np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = 1.0 - jaccard(sigs[i], sigs[j])
            dist[i, j] = dist[j, i] = d
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] <= threshold:
                parent[find(i)] = find(j)
    groups: dict[int, list[str]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(str(traces[i]))
    return {"threshold": threshold,
            "groups": [sorted(v) for v in groups.values()],
            "dist": dist.round(4).tolist(), "traces": [str(t) for t in traces]}


def stage_report(args):
    """CPU reading: clusters over circuits, top heads, top neurons, token-class projections."""
    out = Path(args.out)
    recs = json.loads((out / "captures.json").read_text())
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    rep = {}
    if (out / "analysis.json").exists():
        rows = json.loads((out / "analysis.json").read_text())
        agg = defaultdict(list)
        for r in rows:
            agg[r["tag"]].append(r["n_tokens"])
        rep["tokens_per_trace"] = {k: float(np.mean(v)) for k, v in agg.items()}
        cl = defaultdict(lambda: defaultdict(list))
        for r in rows:
            for ei, ex in enumerate(execs):
                for name in ("arousal", "neuralese"):
                    if name in r:
                        for cls, val in r[name][ei].items():
                            cl[name][cls].append((r["tag"], val))
        def _tag_mean(vals, tag):
            sel = [v for t, v in vals if t == tag]
            return float(np.mean(sel)) if sel else float("nan")

        rep["class_projection"] = {
            name: {cls: {tag: _tag_mean(vals, tag) for tag in ("base", "composed")}
                   for cls, vals in per.items()} for name, per in cl.items()}
        tr = [(r["tag"], np.array(r["proj_mean"])[:, :, None]) for r in rows]
        # per-exec mean projection per tag (the "where does the lever live" table)
        if tr:
            for tag in ("base", "composed"):
                sel = [x for t, x in tr if t == tag]
                if sel:
                    m = np.mean(np.stack(sel), 0)[:, :, 0]              # [exec, dir]
                    rep[f"proj_exec_{tag}"] = m.tolist()
    if (out / "neuron_scores.npz").exists():
        z = np.load(out / "neuron_scores.npz")
        for name in ("arousal", "neuralese"):
            ids = z[f"ids_{name}"]
            vals_m = z[f"vals_{name}"]
            ci = len(z["traces"]) - 1                      # the corpus row
            top = {}
            for ei, ex in enumerate(execs):
                top[str(ex)] = [[int(j // D_FF), int(j % D_FF), float(vals_m[ci, ei, jj])]
                                for jj, j in enumerate(ids[ci, ei])]
            rep[f"top_neurons_{name}"] = top
            # cross-pass agreement: do passes pick the same experts/neurons?
            by_exec = {ex: top[str(ex)] for ex in execs}
            agree = {}
            for ex in execs:
                layer_i, pass_i = EXEC_MAP[ex][0], EXEC_MAP[ex][1]
                if pass_i != 2 or layer_i < 6 or layer_i >= 18:
                    continue
                prev = ex - 12                      # same physical layer, pass 1
                a = [e * D_FF + n for e, n, _ in by_exec.get(ex, [])]
                b = [e * D_FF + n for e, n, _ in by_exec.get(prev, [])]
                agree[f"{ex}vs{prev}"] = float(jaccard(a, b))
            rep[f"pass_agreement_{name}"] = agree
            if f"ids_{name}" in z:
                rep[f"clusters_{name}"] = cluster_traces(
                    z[f"ids_{name}"], list(z["traces"]), execs, top_per_exec=args.top_k // 4)
        # do the two levers recruit the same neurons at the same execution?
        ci = len(z["traces"]) - 1
        overlap = {}
        for ei, ex in enumerate(execs):
            ia = set(z["ids_arousal"][ci, ei].tolist())
            inn = set(z["ids_neuralese"][ci, ei].tolist())
            overlap[str(ex)] = {"jaccard": len(ia & inn) / max(len(ia | inn), 1),
                                "shared": len(ia & inn)}
        rep["lever_overlap"] = overlap
        rep["mean_abs_write"] = {n: z[f"meanabs_{n}"].tolist() for n in ("arousal", "neuralese")}
        rep["signed_share"] = {n: z[f"posshare_{n}"].tolist() for n in ("arousal", "neuralese")}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    for key in ("tokens_per_trace",):
        if key in rep:
            print(f"[report] {key}: {rep[key]}")
    if "proj_exec_base" in rep and "proj_exec_composed" in rep:
        base = np.array(rep["proj_exec_base"])
        comp = np.array(rep["proj_exec_composed"])
        print("[report] per-exec projection (base -> composed), exec: arousal / neuralese")
        for ei, ex in enumerate(execs):
            print(f"  {ex:2d} L{EXEC_MAP[ex][0]:<2d}p{EXEC_MAP[ex][1]}: "
                  f"{base[ei, 0]:8.2f} -> {comp[ei, 0]:8.2f} | "
                  f"{base[ei, 1]:8.2f} -> {comp[ei, 1]:8.2f}")
    print(f"[report] wrote {out}/report.json")



def _jac(a, b) -> float:
    sa, sb = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(sa & sb) / max(len(sa | sb), 1)


def stage_summary(args):
    """Control-calibrated summary over one capture arm.

    Every overlap is reported beside the trace-to-trace null at the same execution, because
    top-k neuron sets over 147k units are dominated by ranking noise at a handful of traces.
    Statistics are computed per trace and then averaged, so `--arm` keeps the two arms apart
    (they share tokens, so mixing them would inflate the null).
    """
    out = Path(args.out)
    rep = json.loads((out / "report.json").read_text())
    rows = json.loads((out / "analysis.json").read_text()) if (out / "analysis.json").exists() else []
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    z = np.load(out / "neuron_scores.npz")
    traces = [str(t) for t in z["traces"]]
    idx = [i for i, t in enumerate(traces) if args.arm == "all" or t.endswith("_" + args.arm)]
    if not idx:
        raise SystemExit(f"{out}: no traces ending in _{args.arm}")
    res = {"arm": args.arm, "n_traces": len(idx), "execs": execs, "traces": [traces[i] for i in idx],
           "classes": {}, "null": {}, "concentration": {}, "sign_stability": {},
           "overlap_cross_lever": {}, "pass_agreement": {}, "signed_share": rep.get("signed_share", {}),
           "mean_abs_write": rep.get("mean_abs_write", {}),
           "proj_exec": {k: rep.get(f"proj_exec_{k}") for k in ("base", "composed")}}

    arm_rows = [r for r in rows if args.arm == "all" or r.get("tag") == args.arm]

    def _tag_mean(vals, tag):
        sel = [v for t, v in vals if t == tag]
        return float(np.mean(sel)) if sel else None

    for name in ("arousal", "neuralese"):
        cells = sym_gt = 0
        per_trace = []
        cl = defaultdict(list)
        for r in arm_rows:
            if name not in r:
                continue
            hits = valid = 0
            for ce in r[name]:
                for cls, val in ce.items():
                    cl[cls].append((r["tag"], val))
                s_, m_ = ce.get("symbol"), ce.get("monitor")
                if s_ is None or m_ is None or np.isnan(s_) or np.isnan(m_):
                    continue
                valid += 1
                hits += int(s_ > m_)
            if valid:
                per_trace.append({"tag": r["tag"], "frac": hits / valid, "cells": valid})
                sym_gt += hits
                cells += valid
        res["classes"][name] = {
            "symbol_gt_monitor": sym_gt, "cells": cells,
            "frac": (sym_gt / cells) if cells else None, "per_trace": per_trace,
            "class_means": {c: _tag_mean(v, args.arm) for c, v in cl.items()} if cl else {}}

        ids, vals = z[f"ids_{name}"], z[f"vals_{name}"]
        null = [_jac(ids[i, ei], ids[j, ei])
                for ei in range(len(execs)) for a, i in enumerate(idx) for j in idx[a + 1:]]
        res["null"][name] = {"mean": float(np.mean(null)) if null else None,
                            "p10": float(np.percentile(null, 10)) if null else None,
                            "p90": float(np.percentile(null, 90)) if null else None}
        same = diff = 0
        for ei in range(len(execs)):
            seen = defaultdict(list)                      # neuron -> signs it took across traces
            for i in idx:
                for j, v in zip(ids[i, ei], vals[i, ei]):
                    seen[int(j)].append(float(np.sign(v)))
            for signs in seen.values():
                if len(signs) > 1:
                    if len(set(signs)) == 1:
                        same += 1
                    else:
                        diff += 1
        res["sign_stability"][name] = {"same": same, "mixed": diff,
                                      "frac": same / max(same + diff, 1)}
        res["concentration"][name] = [
            float(np.mean([np.abs(vals[i, ei]).sum() / max(147456 * float(z[f"meanabs_{name}"][ei]), 1e-12)
                           for i in idx])) for ei in range(len(execs))]
        # same-direction, pass 2 against pass 1, per trace
        pa = defaultdict(list)
        for ei, ex in enumerate(execs):
            layer_i, pass_i = EXEC_MAP[ex][0], EXEC_MAP[ex][1]
            if pass_i != 2 or layer_i < 6 or layer_i >= 18:
                continue
            prev = execs.index(ex - 12) if (ex - 12) in execs else None
            if prev is None:
                continue
            for i in idx:
                pa[ex].append(_jac(ids[i, ei], ids[i, prev]))
        res["pass_agreement"][name] = {str(k): float(np.mean(v)) for k, v in pa.items()}
        if name == "neuralese":
            cross = defaultdict(list)
            for ei, ex in enumerate(execs):
                for i in idx:
                    cross[ex].append(_jac(ids[i, ei], z[f"ids_arousal"][i, ei]))
            res["overlap_cross_lever"] = {"mean": float(np.mean([np.mean(v) for v in cross.values()])),
                                          "per_exec": {str(k): float(np.mean(v)) for k, v in cross.items()}}

    (out / f"summary_{args.arm}.json").write_text(json.dumps(res, indent=1))
    L = [f"# circuit summary ({args.arm}, {res['n_traces']} traces)", ""]
    for name in ("arousal", "neuralese"):
        c = res["classes"][name]
        if c["frac"] is not None:
            L.append(f"- **{name}**: symbol > monitor in {c['symbol_gt_monitor']}/{c['cells']} cells "
                     f"({100 * c['frac']:.0f}%); class means "
                     f"{ {k: round(v, 1) for k, v in sorted(c['class_means'].items()) if v is not None} }")
        nul = res["null"][name]
        if nul["mean"] is not None:
            L.append(f"- **{name}**: top-{args.top_k} overlap vs trace-to-trace null "
                     f"{nul['mean']:.3f} [{nul['p10']:.3f}, {nul['p90']:.3f}]; "
                     f"sign stability {res['sign_stability'][name]['frac']:.2f}; "
                     f"top-256 share of |write| {np.mean(res['concentration'][name]):.2f}")
        pa = res["pass_agreement"][name]
        if pa:
            L.append(f"- **{name}**: pass2 vs pass1 {np.mean(list(pa.values())):.3f}")
    if res["overlap_cross_lever"]:
        L.append(f"- cross-lever {res['overlap_cross_lever']['mean']:.3f}")
    (out / f"summary_{args.arm}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[summary] wrote {out}/summary_{args.arm}.json/.md")


def stage_all(args):
    """One model load: capture, neuron attribution, projection analysis, report."""
    model_proc = load_model(args.model, args.dtype, loader=args.loader)
    stage_capture(args, model_proc)
    stage_neurons(args, model_proc)
    stage_analyze(args)
    stage_report(args)


def stage_prefill_all(args):
    """Prefill capture + neuron attribution + report, one model load."""
    model_proc = load_model(args.model, args.dtype, loader=args.loader)
    stage_prefill(args, model_proc)
    stage_neurons(args, model_proc)
    stage_analyze(args)
    stage_report(args)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("selftest", "capture", "prefill", "analyze", "neurons", "report", "all",
                                "prefill_all", "summary"))
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "auto"))
    ap.add_argument("--loader", default="hf", choices=("archive", "hf"))
    ap.add_argument("--dirs", default="lever_dirs.npz")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--prompts")
    ap.add_argument("--bench", default="DISCOVERY_BENCH")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--effort", type=float, default=0.9)
    ap.add_argument("--max-new", type=int, default=800)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--focus", type=int, nargs="*", default=[-1])
    ap.add_argument("--no-traces", dest="capture_traces", action="store_false")
    ap.add_argument("--attn", action="store_true")
    ap.add_argument("--tokenizer", help="GGUF/tokenizer.json for token-class analysis")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--arm", default="all", choices=("all", "base", "composed"))
    ap.add_argument("--traces", help="JSON rows with prompt + think (exp1_baselines rows)")
    ap.add_argument("--max-len", type=int, default=2048)
    # colab `exec` appends its own `-f <kernel.json>`; ignore unknown flags
    args, _unknown = ap.parse_known_args(argv)
    {"selftest": stage_selftest, "capture": stage_capture, "analyze": stage_analyze,
     "neurons": stage_neurons, "report": stage_report, "all": stage_all,
     "prefill_all": stage_prefill_all, "summary": stage_summary}[args.stage](args)


if __name__ == "__main__":
    main()
