"""Straight-through weight fake-quant used while learning R1.

Without quantization noise, CE is invariant to orthogonal R1, so gradients
w.r.t. R1 vanish. SpinQuant therefore optimizes under fake W-quant (and
optionally A/KV quant). Here we keep a minimal symmetric group-wise basic-quantization with
STE, matching the W4 + high-bit activation setting used for Qwen3.5.
"""

from __future__ import annotations

import torch


class _STEGroupQuant(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        bits: int,
        groupsize: int,
        sym: bool,
    ) -> torch.Tensor:
        if bits >= 16:
            return weight
        if groupsize <= 0:
            raise ValueError(f"groupsize must be positive, got {groupsize}")

        orig_shape = weight.shape
        w = weight.reshape(-1, orig_shape[-1])
        out_features, in_features = w.shape
        if in_features % groupsize != 0:
            # Fall back to per-row absmax when in_features is not divisible.
            groupsize = in_features

        w_g = w.reshape(out_features, in_features // groupsize, groupsize)
        if sym:
            maxq = (1 << (bits - 1)) - 1
            scale = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / maxq
            q = torch.clamp(torch.round(w_g / scale), -maxq - 1, maxq)
            deq = q * scale
        else:
            maxq = (1 << bits) - 1
            w_min = w_g.amin(dim=-1, keepdim=True)
            w_max = w_g.amax(dim=-1, keepdim=True)
            scale = (w_max - w_min).clamp(min=1e-8) / maxq
            zero = torch.round(-w_min / scale).clamp(0, maxq)
            q = torch.clamp(torch.round(w_g / scale) + zero, 0, maxq)
            deq = (q - zero) * scale
        return deq.reshape(orig_shape).to(dtype=weight.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None


def fake_quantize_weight(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    groupsize: int = 64,
    sym: bool = True,
) -> torch.Tensor:
    """Apply STE group-wise basic-quantization fake-quant on the last dimension."""

    return _STEGroupQuant.apply(weight, int(bits), int(groupsize), bool(sym))
