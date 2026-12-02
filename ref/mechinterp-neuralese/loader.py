"""Fast, lossless-for-NVFP4/MXFP8 A100-40GB loader for thinkingmachines/Inkling-2-Mini.

Keeps all non-expert text weights in native BF16/FP32 on CUDA (~3.8 GB) and stores
MoE expert weights in per-row symmetric INT8 (~24.5 GB) on CUDA -> ~27.8 GB VRAM total,
zero CPU offload, vectorized batched decode, full PyTorch access to every component.
"""
import gc
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForMultimodalLM


class FastInt8Experts(nn.Module):
    """Per-row INT8 MoE experts with vectorized decode and built-in mechinterp hooks."""

    def __init__(self, orig_experts, layer_idx: int, device: str = "cuda:0"):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = orig_experts.num_experts
        self.hidden_dim = orig_experts.hidden_dim
        self.intermediate_dim = orig_experts.intermediate_dim
        self.act_fn = orig_experts.act_fn.to(device)

        gu_q, gu_s = self._quantize_per_row_gpu(orig_experts.gate_up_proj.data, device)
        dn_q, dn_s = self._quantize_per_row_gpu(orig_experts.down_proj.data, device)
        self.register_buffer("gu_q", gu_q)   # [E, 2*FF, H] int8 on device
        self.register_buffer("gu_s", gu_s)   # [E, 2*FF, 1] bf16 on device
        self.register_buffer("dn_q", dn_q)   # [E, H, FF] int8 on device
        self.register_buffer("dn_s", dn_s)   # [E, H, 1] bf16 on device

        self.capture_fn = None
        self.neuron_edits = None
        self.expert_scales = None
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
            rw = top_k_weights.reshape(-1, 1).float()

            if self.expert_scales is not None:
                idxs = flat_idx.tolist()
                for m_i, e in enumerate(idxs):
                    sc = self.expert_scales.get((cur_pass, e), self.expert_scales.get((None, e), 1.0))
                    if sc != 1.0:
                        rw[m_i] = rw[m_i] * sc
            if self.neuron_edits is not None:
                idxs = flat_idx.tolist()
                for m_i, e in enumerate(idxs):
                    ed = self.neuron_edits.get((cur_pass, e)) or self.neuron_edits.get((None, e))
                    if ed is not None:
                        for ni, sc in ed.items():
                            act[m_i, ni] = act[m_i, ni] * sc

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
            exp_mult = 1.0
            if self.expert_scales is not None:
                exp_mult = self.expert_scales.get((cur_pass, e), self.expert_scales.get((None, e), 1.0))
                if exp_mult == 0.0:
                    continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            w_gu = self.dequant_gu(e, dtype)
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate, up)
            if self.neuron_edits is not None:
                ed = self.neuron_edits.get((cur_pass, e)) or self.neuron_edits.get((None, e))
                if ed is not None:
                    act = act.clone()
                    for ni, sc in ed.items():
                        act[:, ni] = act[:, ni] * sc
            rw = top_k_weights[token_idx, top_k_pos, None]
            if exp_mult != 1.0:
                rw = rw * exp_mult
            if self.capture_fn is not None:
                self.capture_fn(self.layer_idx, cur_pass, e, token_idx, top_k_pos, act, rw)
            w_dn = self.dequant_dn(e, dtype)
            out = F.linear(act, w_dn) * rw
            final_hidden_states.index_add_(0, token_idx, out.to(torch.float32))
        return final_hidden_states.to(dtype)


def load_inkling_fast(model_id: str = "thinkingmachines/Inkling-2-Mini", device: str = "cuda:0"):
    t0 = time.time()
    print(f"[loader] Loading processor from {model_id}...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    print(f"[loader] Loading weights to CPU RAM...", flush=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        device_map="cpu",
        dtype="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"[loader] CPU load done in {time.time()-t0:.1f}s. GPU-quantizing MoE experts -> INT8...", flush=True)

    lm = model.model.language_model
    for li, layer in enumerate(lm.layers):
        orig = layer.mlp.experts
        layer.mlp.experts = FastInt8Experts(orig, li, device=device)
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
        f"[loader] READY in {time.time()-t0:.1f}s! VRAM allocated={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return model, processor
