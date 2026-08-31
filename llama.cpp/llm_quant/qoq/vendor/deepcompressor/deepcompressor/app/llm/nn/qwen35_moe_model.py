# -*- coding: utf-8 -*-
"""Register Qwen3.5-MoE model factory for DeepCompressor PTQ."""

from __future__ import annotations

import os
import typing as tp

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from deepcompressor.app.llm.nn.patch import patch_attention

__all__ = ["register_qwen35_moe_model_factory"]


def _patch_gdn_device_dispatch(model: PreTrainedModel) -> None:
    """Keep fused GDN kernels on CUDA while supporting DC's CPU cache forward."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeGatedDeltaNet,
        torch_chunk_gated_delta_rule,
        torch_causal_conv1d_update,
        torch_recurrent_gated_delta_rule,
    )

    for gdn in (module for module in model.modules() if isinstance(module, Qwen3_5MoeGatedDeltaNet)):
        fast_conv = gdn.causal_conv1d_fn
        fast_conv_update = gdn.causal_conv1d_update
        fast_chunk = gdn.chunk_gated_delta_rule
        fast_recurrent = gdn.recurrent_gated_delta_rule

        def causal_conv(x, weight, bias=None, activation=None, seq_idx=None, _fast=fast_conv):
            if x.is_cuda and _fast is not None:
                return _fast(x=x, weight=weight, bias=bias, activation=activation, seq_idx=seq_idx)
            out = F.conv1d(
                x.to(weight.dtype),
                weight.unsqueeze(1),
                bias,
                padding=weight.shape[-1] - 1,
                groups=x.shape[1],
            )
            return F.silu(out[:, :, : x.shape[-1]]).to(x.dtype)

        def causal_conv_update(*args, _fast=fast_conv_update, **kwargs):
            if args[0].is_cuda and _fast is not None:
                return _fast(*args, **kwargs)
            return torch_causal_conv1d_update(*args, **kwargs)

        def chunk_delta_rule(*args, _fast=fast_chunk, **kwargs):
            if args[0].is_cuda and _fast is not None:
                return _fast(*args, **kwargs)
            return torch_chunk_gated_delta_rule(*args, **kwargs)

        def recurrent_delta_rule(*args, _fast=fast_recurrent, **kwargs):
            if args[0].is_cuda and _fast is not None:
                return _fast(*args, **kwargs)
            return torch_recurrent_gated_delta_rule(*args, **kwargs)

        gdn.causal_conv1d_fn = causal_conv
        gdn.causal_conv1d_update = causal_conv_update
        gdn.chunk_gated_delta_rule = chunk_delta_rule
        gdn.recurrent_gated_delta_rule = recurrent_delta_rule

        fast_norm_forward = gdn.norm.forward
        norm_weight = gdn.norm.weight
        norm_eps = getattr(gdn.norm, "eps", getattr(gdn.norm, "variance_epsilon", 1e-6))

        def norm_forward(hidden_states, gate=None, _fast=fast_norm_forward, _weight=norm_weight, _eps=norm_eps):
            if hidden_states.is_cuda:
                return _fast(hidden_states, gate)
            input_dtype = hidden_states.dtype
            normalized = hidden_states.float()
            variance = normalized.pow(2).mean(-1, keepdim=True)
            normalized = normalized * torch.rsqrt(variance + _eps)
            normalized = _weight * normalized.to(input_dtype)
            return (normalized * F.silu(gate.float())).to(input_dtype)

        gdn.norm.forward = norm_forward


def _build_qwen35_causal(
    path: str,
    *,
    torch_dtype: torch.dtype | None = None,
    use_fast: bool = True,
    use_flash_attn: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load multimodal checkpoint as text-only CausalLM on CPU (DC moves layers)."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    root = AutoConfig.from_pretrained(path, trust_remote_code=True)
    text_cfg = getattr(root, "text_config", root)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=use_fast)

    dtype = torch_dtype or torch.bfloat16
    target_device = os.environ.get("DEEPCOMPRESSOR_QWEN35_DEVICE", "cpu")
    if target_device == "cuda":
        target_device = "cuda:0"
    kwargs: dict[str, tp.Any] = {
        "dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        # A single explicit device materializes every tensor and avoids the meta
        # tensors produced by Accelerate's balanced sharding path.
        "device_map": {"": target_device},
    }
    if use_flash_attn:
        kwargs["attn_implementation"] = "flash_attention_2"
    else:
        # === REEX_QOQ BEGIN: torch 2.10 + cuDNN SDPA fails on H200 (no valid execution plans) ===
        kwargs["attn_implementation"] = os.environ.get("DEEPCOMPRESSOR_ATTN_IMPLEMENTATION", "eager")
        # === REEX_QOQ END ===

    model = Qwen3_5MoeForCausalLM.from_pretrained(path, config=text_cfg, **kwargs)
    _patch_gdn_device_dispatch(model)
    # Do NOT call patch_attention: Qwen3.5 uses partial RoPE (head_dim=256, rotary≪256)
    # and DC's RotaryEmbedding patch assumes full head_dim, breaking forward.
    model.eval()
    return model, tokenizer


def register_qwen35_moe_model_factory() -> None:
    from deepcompressor.app.llm.model.config import LlmModelConfig

    names = (
        "qwen3.5-35b-a3b",
        "qwen3.5-35b",
        "qwen35-35b-a3b",
    )
    LlmModelConfig.register_model_factory(names, _build_qwen35_causal, overwrite=True)
