"""Fast Inkling-2-Mini Colab loader (A100/H100 INT8 ~27.8 GB, L4 24GB Packed INT4 ~15.5 GB),
vectorized batched hooks, and static weight-space editor.

Supports:
- Automatic VRAM-aware expert storage:
    * >= 36 GB VRAM (A100 / H100 / G4): FastInt8Experts (per-row INT8, ~27.8 GB)
    * <  36 GB VRAM (L4 24 GB): FastInt4Experts (packed symmetric INT4 per-group-64, ~15.5 GB total!)
- Fast batched forward-pass activation capture (`capture_batched_residuals`)
- Fast batched next-token logit readout (`batched_next_token_logits`) for zero-decode sweeps
- Fast batched generation (`generate_batched`)
- Reversible static weight editing (`StaticWeightEditor`): vectorized multi-neuron deletion,
  expert deletion, attention head zeroing, weight orthogonalization, and static o_proj bias!
"""
import gc
import re
import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForMultimodalLM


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


class FastInt8Experts(nn.Module):
    """Per-row INT8 MoE experts (~24.5 GB experts -> ~27.8 GB total VRAM)."""

    def __init__(self, orig_experts, layer_idx: int, device: str = "cuda:0"):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = orig_experts.num_experts
        self.hidden_dim = orig_experts.hidden_dim
        self.intermediate_dim = orig_experts.intermediate_dim
        self.act_fn = orig_experts.act_fn.to(device)
        self.is_int4 = False

        gu_q, gu_s = self._quantize_per_row_gpu(orig_experts.gate_up_proj.data, device)
        dn_q, dn_s = self._quantize_per_row_gpu(orig_experts.down_proj.data, device)
        self.register_buffer("gu_q", gu_q)   # [E, 2*FF, H] int8
        self.register_buffer("gu_s", gu_s)   # [E, 2*FF, 1] bf16
        self.register_buffer("dn_q", dn_q)   # [E, H, FF] int8
        self.register_buffer("dn_s", dn_s)   # [E, H, 1] bf16
        # Static per-neuron & per-expert multipliers (1.0 default, 0.0 = statically deleted!)
        self.register_buffer("neuron_mult", torch.ones((self.num_experts, self.intermediate_dim), dtype=torch.bfloat16, device=device))
        self.register_buffer("expert_mult", torch.ones((self.num_experts,), dtype=torch.bfloat16, device=device))

        self.capture_fn = None
        self.current_pass_fn = None

    @staticmethod
    def _quantize_per_row_gpu(w: torch.Tensor, device: str):
        E, O, I = w.shape
        q = torch.empty((E, O, I), dtype=torch.int8, device=device)
        s = torch.empty((E, O, 1), dtype=torch.bfloat16, device=device)
        for e0 in range(0, E, 32):
            e1 = min(e0 + 32, E)
            we = w[e0:e1].to(device=device, dtype=torch.float32)
            amax = we.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = amax / 127.0
            q[e0:e1] = (we / scale).round().clamp(-127, 127).to(torch.int8)
            s[e0:e1] = scale.to(torch.bfloat16)
        return q, s

    def dequant_gu(self, e: int, dtype=torch.bfloat16) -> torch.Tensor:
        return self.gu_q[e].to(dtype) * self.gu_s[e].to(dtype)

    def dequant_dn(self, e: int, dtype=torch.bfloat16) -> torch.Tensor:
        return self.dn_q[e].to(dtype) * self.dn_s[e].to(dtype)

    def dequant_dn_chunk(self, e0: int, e1: int, dtype=torch.float32) -> torch.Tensor:
        return self.dn_q[e0:e1].to(dtype) * self.dn_s[e0:e1].to(dtype)

    def requant_dn_chunk(self, e0: int, e1: int, w_new: torch.Tensor):
        amax = w_new.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc = amax / 127.0
        self.dn_q[e0:e1] = (w_new / sc).round().clamp(-127, 127).to(torch.int8)
        self.dn_s[e0:e1] = sc.to(torch.bfloat16)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        N, H = hidden_states.shape
        K = top_k_index.shape[1]
        dtype = hidden_states.dtype
        cur_pass = self.current_pass_fn() if self.current_pass_fn is not None else None

        if N <= 16 and self.capture_fn is None:
            flat_idx = top_k_index.reshape(-1)
            uniq_e, inv = torch.unique(flat_idx, return_inverse=True)
            w_gu_u = self.gu_q.index_select(0, uniq_e).to(dtype) * self.gu_s.index_select(0, uniq_e).to(dtype)
            x_exp = hidden_states.unsqueeze(1).expand(N, K, H).reshape(-1, H, 1)
            gu = torch.bmm(w_gu_u.index_select(0, inv), x_exp).squeeze(-1)
            del w_gu_u
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate, up)
            act = act * self.neuron_mult.index_select(0, flat_idx).to(act.dtype)
            rw = (top_k_weights.reshape(-1) * self.expert_mult.index_select(0, flat_idx).to(top_k_weights.dtype)).unsqueeze(-1).float()
            w_dn_u = self.dn_q.index_select(0, uniq_e).to(dtype) * self.dn_s.index_select(0, uniq_e).to(dtype)
            out = torch.bmm(w_dn_u.index_select(0, inv), act.unsqueeze(-1)).squeeze(-1)
            del w_dn_u
            out = (out.float() * rw).view(N, K, H).sum(dim=1)
            return out.to(dtype)

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            em = float(self.expert_mult[e].item())
            if em == 0.0:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            w_gu = self.dequant_gu(e, dtype)
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate, up) * self.neuron_mult[e].to(dtype)
            rw = top_k_weights[token_idx, top_k_pos, None] * em
            if self.capture_fn is not None:
                self.capture_fn(self.layer_idx, cur_pass, e, token_idx, top_k_pos, act, rw)
            w_dn = self.dequant_dn(e, dtype)
            out = F.linear(act, w_dn) * rw
            final_hidden_states.index_add_(0, token_idx, out.to(torch.float32))
        return final_hidden_states.to(dtype)


class FastInt4Experts(nn.Module):
    """Packed symmetric INT4 (per-group-64) MoE experts (~12.6 GB experts -> ~16.5 GB total VRAM on L4 24GB!)."""

    def __init__(self, orig_experts, layer_idx: int, device: str = "cuda:0", group_size: int = 64):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = orig_experts.num_experts
        self.hidden_dim = orig_experts.hidden_dim
        self.intermediate_dim = orig_experts.intermediate_dim
        self.group_size = group_size
        self.act_fn = orig_experts.act_fn.to(device)
        self.is_int4 = True

        gu_q, gu_s = self._quantize_int4_gpu(orig_experts.gate_up_proj.data, device, group_size)
        dn_q, dn_s = self._quantize_int4_gpu(orig_experts.down_proj.data, device, group_size)
        self.register_buffer("gu_q", gu_q)   # [E, 2*FF, H//2] uint8
        self.register_buffer("gu_s", gu_s)   # [E, 2*FF, H//G] bf16
        self.register_buffer("dn_q", dn_q)   # [E, H, FF//2] uint8
        self.register_buffer("dn_s", dn_s)   # [E, H, FF//G] bf16
        self.register_buffer("neuron_mult", torch.ones((self.num_experts, self.intermediate_dim), dtype=torch.bfloat16, device=device))
        self.register_buffer("expert_mult", torch.ones((self.num_experts,), dtype=torch.bfloat16, device=device))

        self.capture_fn = None
        self.current_pass_fn = None

    @staticmethod
    def _quantize_int4_gpu(w: torch.Tensor, device: str, G: int = 64):
        E, O, I = w.shape
        assert I % G == 0 and I % 2 == 0
        q_pack = torch.empty((E, O, I // 2), dtype=torch.uint8, device=device)
        s = torch.empty((E, O, I // G), dtype=torch.bfloat16, device=device)
        for e0 in range(0, E, 16):
            e1 = min(e0 + 16, E)
            we = w[e0:e1].to(device=device, dtype=torch.float32).view(e1 - e0, O, I // G, G)
            amax = we.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = amax / 7.0
            qi = (we / sc).round().clamp(-7, 7).to(torch.int16) + 8  # [1..15] fits in 4 bits
            qi = qi.view(e1 - e0, O, I // 2, 2)
            packed = (qi[..., 0] | (qi[..., 1] << 4)).to(torch.uint8)
            q_pack[e0:e1] = packed
            s[e0:e1] = sc.squeeze(-1).to(torch.bfloat16)
        return q_pack, s

    def _dequant(self, q_pack: torch.Tensor, sc: torch.Tensor, dtype) -> torch.Tensor:
        # q_pack: [..., I//2], sc: [..., I//G]
        lo = (q_pack & 0x0F).to(torch.int8) - 8
        hi = ((q_pack >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack((lo, hi), dim=-1).reshape(*q_pack.shape[:-1], -1).to(dtype)
        return (q.view(*q.shape[:-1], sc.shape[-1], self.group_size) * sc.to(dtype).unsqueeze(-1)).reshape(*q.shape)

    def dequant_gu(self, e: int, dtype=torch.bfloat16) -> torch.Tensor:
        return self._dequant(self.gu_q[e], self.gu_s[e], dtype)

    def dequant_dn(self, e: int, dtype=torch.bfloat16) -> torch.Tensor:
        return self._dequant(self.dn_q[e], self.dn_s[e], dtype)

    def dequant_dn_chunk(self, e0: int, e1: int, dtype=torch.float32) -> torch.Tensor:
        return self._dequant(self.dn_q[e0:e1], self.dn_s[e0:e1], dtype)

    def requant_dn_chunk(self, e0: int, e1: int, w_new: torch.Tensor):
        G = self.group_size
        B, O, I = w_new.shape
        we = w_new.view(B, O, I // G, G)
        amax = we.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc = amax / 7.0
        qi = ((we / sc).round().clamp(-7, 7).to(torch.int16) + 8).view(B, O, I // 2, 2)
        self.dn_q[e0:e1] = (qi[..., 0] | (qi[..., 1] << 4)).to(torch.uint8)
        self.dn_s[e0:e1] = sc.squeeze(-1).to(torch.bfloat16)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        N, H = hidden_states.shape
        K = top_k_index.shape[1]
        dtype = hidden_states.dtype
        cur_pass = self.current_pass_fn() if self.current_pass_fn is not None else None

        if N <= 16 and self.capture_fn is None:
            flat_idx = top_k_index.reshape(-1)
            uniq_e, inv = torch.unique(flat_idx, return_inverse=True)
            w_gu_u = self._dequant(self.gu_q.index_select(0, uniq_e), self.gu_s.index_select(0, uniq_e), dtype)
            x_exp = hidden_states.unsqueeze(1).expand(N, K, H).reshape(-1, H, 1)
            gu = torch.bmm(w_gu_u.index_select(0, inv), x_exp).squeeze(-1)
            del w_gu_u
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate, up) * self.neuron_mult.index_select(0, flat_idx).to(dtype)
            rw = (top_k_weights.reshape(-1) * self.expert_mult.index_select(0, flat_idx).to(top_k_weights.dtype)).unsqueeze(-1).float()
            w_dn_u = self._dequant(self.dn_q.index_select(0, uniq_e), self.dn_s.index_select(0, uniq_e), dtype)
            out = torch.bmm(w_dn_u.index_select(0, inv), act.unsqueeze(-1)).squeeze(-1)
            del w_dn_u
            out = (out.float() * rw).view(N, K, H).sum(dim=1)
            return out.to(dtype)

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            em = float(self.expert_mult[e].item())
            if em == 0.0:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            w_gu = self.dequant_gu(e, dtype)
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate, up) * self.neuron_mult[e].to(dtype)
            rw = top_k_weights[token_idx, top_k_pos, None] * em
            if self.capture_fn is not None:
                self.capture_fn(self.layer_idx, cur_pass, e, token_idx, top_k_pos, act, rw)
            w_dn = self.dequant_dn(e, dtype)
            out = F.linear(act, w_dn) * rw
            final_hidden_states.index_add_(0, token_idx, out.to(torch.float32))
        return final_hidden_states.to(dtype)


def load_inkling(model_id: str = "thinkingmachines/Inkling-2-Mini", device: str = "cuda:0"):
    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    use_int4 = (vram_gb < 36.0)
    print(f"[loader] GPU={gpu_name} ({vram_gb:.1f} GB VRAM) -> Expert mode={'INT4-G64' if use_int4 else 'INT8-Row'}", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    print(f"[loader] Loading weights to CPU RAM...", flush=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        device_map="cpu",
        dtype="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"[loader] CPU load done in {time.time()-t0:.1f}s. Quantizing MoE experts on {device}...", flush=True)

    lm = model.model.language_model
    ExpCls = FastInt4Experts if use_int4 else FastInt8Experts
    for li, layer in enumerate(lm.layers):
        orig = layer.mlp.experts
        layer.mlp.experts = ExpCls(orig, li, device=device)
        del orig
    gc.collect()

    lm.embed_tokens.to(device)
    lm.norm.to(device)
    lm.final_input.to(device)
    lm.message_input.to(device)
    for layer in lm.layers:
        layer.to(device)
    model.lm_head.to(device)
    if hasattr(model, "logit_softcap"):
        model.logit_softcap.to(device)

    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[loader] READY in {time.time()-t0:.1f}s! VRAM={torch.cuda.memory_allocated()/1e9:.2f} / {vram_gb:.1f} GB",
        flush=True,
    )
    return model, processor


def find_attn_out_linear(layer):
    if hasattr(layer.self_attn, "o_proj") and hasattr(layer.self_attn.o_proj, "linear"):
        return "o_proj.linear", layer.self_attn.o_proj.linear
    for name, mod in layer.self_attn.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features == 2304 and mod.in_features == 24 * 128:
            return name, mod
    for name, mod in layer.self_attn.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features == 2304 and ("o_proj" in name or "out_proj" in name):
            return name, mod
    return None, None


def format_chat_text(processor, user_text: str, effort: float = 0.0, assistant_prefix: str | None = None, system_text: str | None = None):
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
    txt = processor.apply_chat_template(
        msgs,
        reasoning_effort=effort,
        tokenize=False,
        add_generation_prompt=True,
    )
    # Inkling chat_template ends at <|end_message|>; appending <|message_model|><|content_text|>
    # puts the model directly into its visible reply (skipping <|content_thinking|>) for effort=0.0!
    if effort == 0.0:
        if not txt.endswith("<|message_model|><|content_text|>"):
            txt = txt + "<|message_model|><|content_text|>"
    if assistant_prefix is not None:
        txt = txt + assistant_prefix
    return txt


def parse_inkling_text(full_text: str):
    think_text = ""
    ans_text = full_text
    m_think = re.search(r"<\|content_thinking\|>(.*?)<\|end_message\|>", full_text, re.DOTALL)
    if m_think:
        think_text = m_think.group(1)
        after = full_text[m_think.end():]
        m_ans = re.search(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", after, re.DOTALL)
        ans_text = m_ans.group(1) if m_ans else after
    else:
        if "<|content_thinking|>" in full_text:
            think_text = full_text.split("<|content_thinking|>", 1)[1]
            ans_text = ""
        else:
            m_ans = re.search(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", full_text, re.DOTALL)
            if m_ans:
                ans_text = m_ans.group(1)
            else:
                ans_text = re.split(r"<\|end_message\|>|<\|content_model_end_sampling\|>", full_text)[0]
    return think_text.strip(), ans_text.strip()


@torch.no_grad()
def generate_batched(
    model,
    processor,
    prompts: list[str],
    effort: float = 0.0,
    max_new_tokens: int = 256,
    batch_size: int = 12,
    system_text: str | None = None,
    assistant_prefix: str | None = None,
    device: str = "cuda:0",
):
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 199999
    eos_ids = {getattr(model.config, "eos_token_id", 200006), tok.convert_tokens_to_ids("<|end_message|>"), tok.convert_tokens_to_ids("<|content_model_end_sampling|>")}
    pad_id = tok.pad_token_id

    outputs = []
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s : s + batch_size]
        texts = [format_chat_text(processor, p, effort=effort, assistant_prefix=assistant_prefix, system_text=system_text) for p in chunk]
        inp = tok(texts, return_tensors="pt", padding=True).to(device)
        in_len = inp["input_ids"].shape[1]
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        for i in range(len(chunk)):
            raw = out[i][in_len:].tolist()
            gen_ids = []
            for tid in raw:
                if tid == pad_id:
                    continue
                gen_ids.append(tid)
                if effort == 0.0 and tid in eos_ids:
                    break
                if effort > 0.0 and tid == getattr(model.config, "eos_token_id", 200006):
                    break
            full_text = tok.decode(gen_ids, skip_special_tokens=False)
            think_t, ans_t = parse_inkling_text(full_text)
            outputs.append({
                "full_text": full_text,
                "think_text": think_t,
                "ans_text": ans_t,
                "n_tokens": len(gen_ids),
            })
    return outputs


@torch.no_grad()
def batched_next_token_logits(
    model,
    processor,
    texts: list[str],
    batch_size: int = 16,
    device: str = "cuda:0",
) -> torch.Tensor:
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 199999
    all_logits = []
    for s in range(0, len(texts), batch_size):
        chunk = texts[s : s + batch_size]
        inp = tok(chunk, return_tensors="pt", padding=True).to(device)
        out = model(**inp, use_cache=False, logits_to_keep=1)
        all_logits.append(out.logits[:, -1, :].float().cpu())
    return torch.cat(all_logits, dim=0)


@torch.no_grad()
def capture_batched_residuals(
    model,
    processor,
    texts: list[str],
    batch_size: int = 16,
    rel_positions: tuple[int, ...] = (-1,),
    capture_router: bool = False,
    device: str = "cuda:0",
):
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 199999
    lm = model.model.language_model
    N = len(texts)
    P = len(rel_positions)
    res_all = np.zeros((N, 48, P, 2304), dtype=np.float32)
    rlog_all = np.zeros((N, 48, P, 128), dtype=np.float32) if capture_router else None

    for s in range(0, N, batch_size):
        chunk = texts[s : s + batch_size]
        B = len(chunk)
        inp = tok(chunk, return_tensors="pt", padding=True).to(device)
        T = inp["input_ids"].shape[1]
        pos_idx = torch.tensor([T + p if p < 0 else p for p in rel_positions], device=device, dtype=torch.long)

        call_counts = [0] * 24
        hooks = []

        def reset_h(mod, i_):
            for k in range(24):
                call_counts[k] = 0
        hooks.append(lm.layers[0].register_forward_pre_hook(reset_h))

        for li, layer in enumerate(lm.layers):
            def make_lh(idx):
                def _h(mod, inp_, out_):
                    p = call_counts[idx]
                    ex = phys_pass_to_exec(idx, p)
                    h = out_[0] if isinstance(out_, tuple) else out_
                    res_all[s : s + B, ex] = h[:, pos_idx, :].float().cpu().numpy()
                    call_counts[idx] += 1
                return _h
            hooks.append(layer.register_forward_hook(make_lh(li)))

            if capture_router:
                def make_rh(idx):
                    def _h(mod, inp_, out_):
                        p = call_counts[idx]
                        ex = phys_pass_to_exec(idx, p)
                        logits = out_[0].view(B, T, 128)
                        rlog_all[s : s + B, ex] = logits[:, pos_idx, :].float().cpu().numpy()
                    return _h
                hooks.append(layer.mlp.gate.register_forward_hook(make_rh(li)))

        try:
            _ = model(**inp, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

    if capture_router:
        return res_all, rlog_all
    return res_all


class ActivationHookContext:
    """Fast reversible forward-hook context for residual addition, directional ablation, and head/gate edits."""

    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self.hooks = []
        self.call_counts = [0] * 24
        self._res_steers = {}
        self._pre_steers = {}
        self._head_scales = {}
        self._loop_gate_mod = {}

    def add_post_steer(self, exec_idx: int, vec, alpha: float, mode: str = "add"):
        v = torch.as_tensor(vec, dtype=torch.float32, device="cuda:0")
        self._res_steers[exec_idx] = (v, float(alpha), mode)
        return self

    def add_pre_steer(self, exec_idx: int, vec, alpha: float, mode: str = "add"):
        v = torch.as_tensor(vec, dtype=torch.float32, device="cuda:0")
        self._pre_steers[exec_idx] = (v, float(alpha), mode)
        return self

    def add_head_scale(self, exec_idx: int, head_idx: int, scale: float):
        self._head_scales[(exec_idx, head_idx)] = float(scale)
        return self

    def add_loop_gate_scale(self, phys_layer: int, forget_scale: float = 1.0, msg_scale: float = 1.0, pass_idx=None):
        self._loop_gate_mod[(phys_layer, pass_idx)] = (float(forget_scale), float(msg_scale))
        return self

    def __enter__(self):
        def reset_h(mod, inp):
            for i in range(24):
                self.call_counts[i] = 0
        self.hooks.append(self.lm.layers[0].register_forward_pre_hook(reset_h))

        for li, layer in enumerate(self.lm.layers):
            if any(phys_pass_to_exec(li, p) in self._pre_steers for p in (range(3) if 6 <= li < 18 else [0])):
                def make_pre(idx):
                    def _pre(mod, inp):
                        p = self.call_counts[idx]
                        ex = phys_pass_to_exec(idx, p)
                        cfg = self._pre_steers.get(ex)
                        if cfg is None:
                            return inp
                        h = inp[0]
                        vec, alpha, mode = cfg
                        hf = h.float()
                        if mode == "add":
                            hf = hf + alpha * vec
                        elif mode == "ablate":
                            u = vec / vec.norm().clamp(min=1e-8)
                            hf = hf - alpha * (hf @ u).unsqueeze(-1) * u
                        return (hf.to(h.dtype),) + inp[1:]
                    return _pre
                self.hooks.append(layer.register_forward_pre_hook(make_pre(li)))

            if any(phys_pass_to_exec(li, p) == ex for (ex, _) in self._head_scales for p in (range(3) if 6 <= li < 18 else [0])):
                _, olin = find_attn_out_linear(layer)
                if olin is not None:
                    def make_head_h(idx):
                        def _h(mod, inp):
                            p = self.call_counts[idx]
                            ex = phys_pass_to_exec(idx, p)
                            edits = [(hd, sc) for (e_, hd), sc in self._head_scales.items() if e_ == ex]
                            if not edits:
                                return inp
                            x = inp[0].clone()
                            xv = x.view(*x.shape[:-1], 24, 128)
                            for hd, sc in edits:
                                xv[..., hd, :] *= sc
                            return (x,) + inp[1:]
                        return _h
                    self.hooks.append(olin.register_forward_pre_hook(make_head_h(li)))

            if 6 <= li < 18 and any(k[0] == li for k in self._loop_gate_mod):
                for _, sub in layer.named_modules():
                    if sub.__class__.__name__ == "Inkling2LoopMessageGate":
                        def make_mg(idx):
                            def _mg(mod, inp, out):
                                p = self.call_counts[idx]
                                cfg = self._loop_gate_mod.get((idx, p)) or self._loop_gate_mod.get((idx, None))
                                if cfg is None:
                                    return out
                                fs, ms = cfg
                                h_in, m_in = inp[0].float(), inp[1].float()
                                cat = torch.cat([mod.norm(h_in), mod.norm(m_in)], dim=-1)
                                gh = mod.down_proj(cat.to(mod.down_proj.weight.dtype)).float()
                                fg = torch.tanh(mod.forget_gate_proj(gh)) * fs
                                mg = torch.tanh(mod.message_gate_proj(gh)) * ms
                                return ((1.0 - fg) * h_in + mg * m_in).to(inp[0].dtype)
                            return _mg
                        self.hooks.append(sub.register_forward_hook(make_mg(li)))

            def make_post(idx):
                def _post(mod, inp, out):
                    p = self.call_counts[idx]
                    ex = phys_pass_to_exec(idx, p)
                    self.call_counts[idx] += 1
                    cfg = self._res_steers.get(ex)
                    if cfg is None:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    vec, alpha, mode = cfg
                    hf = h.float()
                    if mode == "add":
                        hf = hf + alpha * vec
                    elif mode == "ablate":
                        u = vec / vec.norm().clamp(min=1e-8)
                        hf = hf - alpha * (hf @ u).unsqueeze(-1) * u
                    h_new = hf.to(h.dtype)
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _post
            self.hooks.append(layer.register_forward_hook(make_post(li)))

        return self

    def __exit__(self, *args):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


class StaticWeightEditor:
    """Zero-runtime-hook static weight-space editing (works identically on INT8 & INT4 experts!)."""

    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self._backups = []

    def zero_neurons(self, neuron_list: list[tuple[int, int, int]], scale: float = 0.0):
        """Vectorized static deletion/scaling of arbitrary (layer, expert, neuron) SwiGLU units."""
        by_layer = defaultdict(list)
        for li, e, n in neuron_list:
            by_layer[int(li)].append((int(e), int(n)))
        for li, pairs in by_layer.items():
            exps = self.lm.layers[li].mlp.experts
            orig_m = exps.neuron_mult.data.clone()
            def _restore(m=exps, s=orig_m):
                m.neuron_mult.data.copy_(s)
            self._backups.append(_restore)
            e_idx = torch.tensor([p[0] for p in pairs], device=exps.neuron_mult.device, dtype=torch.long)
            n_idx = torch.tensor([p[1] for p in pairs], device=exps.neuron_mult.device, dtype=torch.long)
            exps.neuron_mult.data[e_idx, n_idx] *= float(scale)
        return self

    def zero_experts(self, expert_list: list[tuple[int, int]], scale: float = 0.0):
        by_layer = defaultdict(list)
        for li, e in expert_list:
            by_layer[int(li)].append(int(e))
        for li, es in by_layer.items():
            exps = self.lm.layers[li].mlp.experts
            orig_m = exps.expert_mult.data.clone()
            def _restore(m=exps, s=orig_m):
                m.expert_mult.data.copy_(s)
            self._backups.append(_restore)
            e_idx = torch.tensor(es, device=exps.expert_mult.device, dtype=torch.long)
            exps.expert_mult.data[e_idx] *= float(scale)
        return self

    def zero_attn_heads(self, head_list: list[tuple[int, int]], scale: float = 0.0):
        by_layer = defaultdict(list)
        for li, hd in head_list:
            by_layer[int(li)].append(int(hd))
        for li, hds in by_layer.items():
            _, olin = find_attn_out_linear(self.lm.layers[li])
            if olin is None:
                continue
            orig = olin.weight.data.clone()
            def _restore(m=olin, w=orig):
                m.weight.data.copy_(w)
            self._backups.append(_restore)
            for hd in hds:
                olin.weight.data[:, hd * 128 : (hd + 1) * 128].mul_(float(scale))
        return self

    def orthogonalize_writers(self, phys_layers, u_by_layer: dict, alpha: float = 1.0, edit_attn: bool = True, edit_moe: bool = True):
        for li in phys_layers:
            if li not in u_by_layer:
                continue
            u = torch.as_tensor(u_by_layer[li], dtype=torch.float32, device="cuda:0")
            if u.ndim == 1:
                u = u.unsqueeze(0)
            q_orth, _ = torch.linalg.qr(u.T)
            P = float(alpha) * (q_orth @ q_orth.T)
            layer = self.lm.layers[li]

            if edit_attn:
                _, olin = find_attn_out_linear(layer)
                if olin is not None:
                    orig = olin.weight.data.clone()
                    def _restore_lin(m=olin, w=orig):
                        m.weight.data.copy_(w)
                    self._backups.append(_restore_lin)
                    wf = orig.float()
                    olin.weight.data.copy_((wf - P @ wf).to(orig.dtype))

            if edit_moe:
                exps = layer.mlp.experts
                orig_q = exps.dn_q.data.cpu()
                orig_s = exps.dn_s.data.cpu()
                def _restore_moe(m=exps, q=orig_q, s=orig_s):
                    m.dn_q.data.copy_(q, non_blocking=True)
                    m.dn_s.data.copy_(s, non_blocking=True)
                self._backups.append(_restore_moe)
                for e0 in range(0, exps.num_experts, 16):
                    e1 = min(e0 + 16, exps.num_experts)
                    w = exps.dequant_dn_chunk(e0, e1, torch.float32)
                    w_new = w - torch.einsum("ij,bjk->bik", P, w)
                    exps.requant_dn_chunk(e0, e1, w_new)
        return self

    def edit_router_bias(self, phys_layer: int, delta_bias):
        gate = self.lm.layers[phys_layer].mlp.gate
        orig = gate.e_score_correction_bias.data.clone()
        def _restore(g=gate, b=orig):
            g.e_score_correction_bias.data.copy_(b)
        self._backups.append(_restore)
        gate.e_score_correction_bias.data.add_(torch.as_tensor(delta_bias, dtype=orig.dtype, device=orig.device))
        return self

    def add_o_proj_bias(self, phys_layer: int, vec, alpha: float = 1.0):
        _, olin = find_attn_out_linear(self.lm.layers[phys_layer])
        assert olin is not None
        had_bias = olin.bias is not None
        orig_bias = olin.bias.data.clone() if had_bias else None
        def _restore(m=olin, hb=had_bias, ob=orig_bias):
            if hb:
                m.bias.data.copy_(ob)
            else:
                m.bias = None
        self._backups.append(_restore)
        dv = (float(alpha) * torch.as_tensor(vec, dtype=torch.float32, device=olin.weight.device)).to(olin.weight.dtype)
        if had_bias:
            olin.bias.data.add_(dv)
        else:
            olin.bias = nn.Parameter(dv, requires_grad=False)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for fn in reversed(self._backups):
            fn()
        self._backups.clear()
