"""Reversible static weight-space (parameter-level) ablation & editing for Inkling 2 Mini.

Supports zero-runtime-hook parameter modifications with exact in-memory backup/restore:
1) Weight orthogonalization (abliteration) on residual writers (attention o_proj + MoE down_proj)
   against any rank-k orthonormal prose basis Q[phys_layer, k, 2304] with strength alpha in (0, 1].
2) Static router bias editing via `layer.mlp.gate.e_score_correction_bias` (zero runtime hooks!).
3) Static MoE expert or single SwiGLU neuron weight zeroing / scaling.
"""
import numpy as np
import torch


def find_attn_out_linear(layer):
    """Locate the attention output projection Linear writing into residual stream (out_features == 2304)."""
    for name, mod in layer.self_attn.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.out_features == 2304 and mod.in_features == 24 * 128:
            return name, mod
    # Fallback: any Linear with out_features == 2304 inside o_proj / out_proj
    for name, mod in layer.self_attn.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.out_features == 2304 and ("o_proj" in name or "out_proj" in name):
            return name, mod
    return None, None


class StaticParamEditContext:
    """Applies static weight modifications in-place on GPU and restores exact original bytes on exit."""

    def __init__(self, model):
        self.model = model
        self.lm = model.model.language_model
        self._backups = []  # list of (restore_fn,)

    def orthogonalize_writers(
        self,
        phys_layers,
        basis_by_layer: dict,
        alpha: float = 1.0,
        edit_attn: bool = True,
        edit_moe: bool = True,
    ):
        """Project out `alpha` fraction of subspace Q [k, 2304] from o_proj and/or MoE down_proj weights."""
        for li in phys_layers:
            if li not in basis_by_layer:
                continue
            Q = torch.as_tensor(basis_by_layer[li], dtype=torch.float32, device="cuda:0")
            if Q.ndim == 1:
                Q = Q.unsqueeze(0)
            # Orthonormalize columns of Q.T -> [2304, k]
            q_orth, _ = torch.linalg.qr(Q.T)
            P = alpha * (q_orth @ q_orth.T)  # [2304, 2304]
            layer = self.lm.layers[li]

            if edit_attn:
                oname, olin = find_attn_out_linear(layer)
                if olin is not None:
                    orig = olin.weight.data.clone()
                    def _restore_lin(m=olin, w=orig):
                        m.weight.data.copy_(w)
                    self._backups.append(_restore_lin)
                    wf = orig.float()
                    # W' = W - P @ W
                    w_new = wf - P @ wf
                    olin.weight.data.copy_(w_new.to(orig.dtype))

            if edit_moe:
                exps = layer.mlp.experts
                orig_q = exps.dn_q.data.clone()
                orig_s = exps.dn_s.data.clone()
                def _restore_moe(m=exps, q=orig_q, s=orig_s):
                    m.dn_q.data.copy_(q)
                    m.dn_s.data.copy_(s)
                self._backups.append(_restore_moe)

                # Vectorized in chunks of 16 experts to stay lean on VRAM
                for e0 in range(0, exps.num_experts, 16):
                    e1 = min(e0 + 16, exps.num_experts)
                    w = exps.dn_q.data[e0:e1].float() * exps.dn_s.data[e0:e1].float()  # [B, 2304, 1152]
                    # Apply W' = W - P @ W along dim 1
                    w_new = w - torch.einsum("ij,bjk->bik", P, w)
                    amax = w_new.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                    sc = amax / 127.0
                    exps.dn_q.data[e0:e1] = (w_new / sc).round().clamp(-127, 127).to(torch.int8)
                    exps.dn_s.data[e0:e1] = sc.to(torch.bfloat16)

        return self

    def edit_router_bias(self, phys_layer: int, delta_bias: np.ndarray | torch.Tensor):
        """Permanently shift `e_score_correction_bias` (128 floats) on `phys_layer`."""
        gate = self.lm.layers[phys_layer].mlp.gate
        orig = gate.e_score_correction_bias.data.clone()
        def _restore(g=gate, b=orig):
            g.e_score_correction_bias.data.copy_(b)
        self._backups.append(_restore)
        db = torch.as_tensor(delta_bias, dtype=orig.dtype, device=orig.device)
        gate.e_score_correction_bias.data.add_(db)
        return self

    def scale_expert_weights(self, phys_layer: int, expert_idx: int, scale: float):
        """Scale (or zero if scale=0.0) an entire MoE expert's down_proj scales statically."""
        exps = self.lm.layers[phys_layer].mlp.experts
        orig_s = exps.dn_s.data[expert_idx].clone()
        def _restore(m=exps, e=expert_idx, s=orig_s):
            m.dn_s.data[e].copy_(s)
        self._backups.append(_restore)
        exps.dn_s.data[expert_idx].mul_(float(scale))
        return self

    def scale_neuron_weights(self, phys_layer: int, expert_idx: int, neuron_idx: int, scale: float):
        """Scale (or zero if scale=0.0) an individual SwiGLU neuron's up-row statically."""
        exps = self.lm.layers[phys_layer].mlp.experts
        # gate_up_proj has shape [E, 2*FF, H]: rows [0..FF) = gate, rows [FF..2*FF) = up!
        up_row = exps.intermediate_dim + neuron_idx
        orig_s = exps.gu_s.data[expert_idx, up_row].clone()
        def _restore(m=exps, e=expert_idx, r=up_row, s=orig_s):
            m.gu_s.data[e, r].copy_(s)
        self._backups.append(_restore)
        exps.gu_s.data[expert_idx, up_row].mul_(float(scale))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        # Restore in reverse order!
        for fn in reversed(self._backups):
            fn()
        self._backups.clear()
