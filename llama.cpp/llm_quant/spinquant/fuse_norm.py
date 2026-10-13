"""Fuse residual-stream RMSNorm scales into downstream weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from llm_quant.gptq.adapters import QwenGPTQAdapter
from llm_quant.gptq.expert_quant import get_routed_experts


@dataclass(frozen=True)
class FuseNormStats:
    fused_linears: int
    fused_expert_tensors: int
    fused_norms: int
    zero_centered: bool


def _is_zero_centered_rmsnorm(module: nn.Module) -> bool:
    # Qwen3.5 RMSNorms apply (1 + weight) but the class name differs between
    # the dense (Qwen3_5RMSNorm) and MoE (Qwen3_5MoeRMSNorm) towers, while
    # Llama/Qwen2/3 use plain weight.  Probe numerically instead of matching
    # class names: feed all-ones input; the normalized output is ~1 per
    # channel, so the result reveals the effective scale directly.
    with torch.no_grad():
        weight = module.weight.detach()
        probe = torch.ones((1, weight.numel()), dtype=torch.float32, device=weight.device)
        out = module(probe).float().squeeze(0)
        w = weight.float()
        err_plain = (out - w).abs().max()
        err_zero_centered = (out - (1.0 + w)).abs().max()
        return bool(err_zero_centered < err_plain)


def _norm_scale(norm: nn.Module) -> torch.Tensor:
    weight = norm.weight.detach()
    if _is_zero_centered_rmsnorm(norm):
        return (1.0 + weight.float()).to(dtype=torch.float64)
    return weight.float().to(dtype=torch.float64)


def _neutralize_norm(norm: nn.Module) -> None:
    if _is_zero_centered_rmsnorm(norm):
        # Effective scale becomes 1.0 + 0.
        norm.weight.data.zero_()
    else:
        # Llama / Qwen2 / Qwen3 style: scale is the weight itself.
        norm.weight.data.fill_(1.0)


def _fuse_linear_input(linear: nn.Linear, scale: torch.Tensor) -> None:
    # W: [out, in]; scale broadcasts over in-features.
    scale = scale.to(device=linear.weight.device, dtype=torch.float64)
    with torch.no_grad():
        w = linear.weight.data.to(torch.float64)
        linear.weight.data.copy_((w * scale.unsqueeze(0)).to(linear.weight.dtype))


def _fuse_param_last_dim(param: nn.Parameter, scale: torch.Tensor) -> None:
    scale = scale.to(device=param.device, dtype=torch.float64)
    with torch.no_grad():
        w = param.data.to(torch.float64)
        view = (1,) * (w.ndim - 1) + (-1,)
        param.data.copy_((w * scale.view(*view)).to(param.dtype))


def _layer_attn_inputs(layer: nn.Module) -> list[nn.Linear]:
    names: list[str] = []
    if hasattr(layer, "self_attn"):
        names.extend(
            [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
            ]
        )
    if hasattr(layer, "linear_attn"):
        names.extend(
            [
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_a",
                "linear_attn.in_proj_b",
            ]
        )
    out: list[nn.Linear] = []
    for name in names:
        module = layer.get_submodule(name)
        if not isinstance(module, nn.Linear):
            raise TypeError(f"{name} must be nn.Linear, got {type(module)}")
        out.append(module)
    return out


def _layer_mlp_inputs(layer: nn.Module) -> tuple[list[nn.Linear], list[nn.Parameter]]:
    linears: list[nn.Linear] = []
    params: list[nn.Parameter] = []
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return linears, params

    # Dense MLP
    for name in ("gate_proj", "up_proj"):
        module = getattr(mlp, name, None)
        if isinstance(module, nn.Linear):
            linears.append(module)

    # Qwen3.5 shared expert + router
    shared = getattr(mlp, "shared_expert", None)
    if shared is not None:
        for name in ("gate_proj", "up_proj"):
            module = getattr(shared, name, None)
            if isinstance(module, nn.Linear):
                linears.append(module)
    gate = getattr(mlp, "gate", None)
    if isinstance(gate, nn.Linear):
        linears.append(gate)
    elif gate is not None:
        weight = getattr(gate, "weight", None)
        if isinstance(weight, nn.Parameter) and weight.ndim == 2:
            params.append(weight)
    shared_gate = getattr(mlp, "shared_expert_gate", None)
    if isinstance(shared_gate, nn.Linear):
        linears.append(shared_gate)

    for experts in get_routed_experts(layer).values():
        params.append(experts.gate_up_proj)

    return linears, params


def _untie_output_embeddings(adapter: QwenGPTQAdapter) -> None:
    """Keep head-only fusion/rotation from changing the input embedding too."""
    head = getattr(adapter.model, "lm_head", None)
    getter = getattr(adapter.model, "get_input_embeddings", None)
    embedding = getter() if callable(getter) else getattr(adapter.text_model, "embed_tokens", None)
    if not isinstance(head, nn.Linear) or embedding is None:
        return
    if head.weight.data_ptr() != embedding.weight.data_ptr():
        return
    head.weight = nn.Parameter(head.weight.detach().clone(), requires_grad=head.weight.requires_grad)
    # save_pretrained/from_pretrained must preserve the now distinct tensors.
    root_config = getattr(adapter.model, "config", None)
    for config in (root_config, adapter.text_config, getattr(root_config, "text_config", None)):
        if config is not None:
            config.tie_word_embeddings = False


@torch.no_grad()
def fuse_residual_norms(adapter: QwenGPTQAdapter) -> FuseNormStats:
    """Fuse residual RMSNorm into all residual-stream consumers in-place."""

    _untie_output_embeddings(adapter)
    text = adapter.text_model
    layers = adapter.layers
    fused_linears = 0
    fused_expert_tensors = 0
    fused_norms = 0
    zero_centered = False

    for layer in layers:
        input_norm = layer.input_layernorm
        post_norm = layer.post_attention_layernorm
        zero_centered = zero_centered or _is_zero_centered_rmsnorm(input_norm)

        in_scale = _norm_scale(input_norm)
        for linear in _layer_attn_inputs(layer):
            _fuse_linear_input(linear, in_scale)
            fused_linears += 1
        _neutralize_norm(input_norm)
        fused_norms += 1

        post_scale = _norm_scale(post_norm)
        mlp_linears, mlp_params = _layer_mlp_inputs(layer)
        for linear in mlp_linears:
            _fuse_linear_input(linear, post_scale)
            fused_linears += 1
        for param in mlp_params:
            _fuse_param_last_dim(param, post_scale)
            fused_expert_tensors += 1
        _neutralize_norm(post_norm)
        fused_norms += 1

    # Final norm → lm_head
    final_norm = getattr(text, "norm", None)
    lm_head = getattr(adapter.model, "lm_head", None)
    if final_norm is not None and isinstance(lm_head, nn.Linear):
        zero_centered = zero_centered or _is_zero_centered_rmsnorm(final_norm)
        _fuse_linear_input(lm_head, _norm_scale(final_norm))
        fused_linears += 1
        _neutralize_norm(final_norm)
        fused_norms += 1

    return FuseNormStats(
        fused_linears=fused_linears,
        fused_expert_tensors=fused_expert_tensors,
        fused_norms=fused_norms,
        zero_centered=zero_centered,
    )
