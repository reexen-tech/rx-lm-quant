"""PTQ4ViT-inspired, deployment-aligned weight calibration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..config import PTQ4ViTWeightConfig
from ..q4_0_64 import fake_quantize_q4_0_64, search_q4_0_64_scales
from ..q8_0 import Q8_0_BLOCK_SIZE, Q8SearchResult, fake_quantize_q8_0, search_q8_0_scales
from ..q8_0_64 import Q8_0_64_BLOCK_SIZE, fake_quantize_q8_0_64

_ATTENTION_WEIGHT = re.compile(
    r"(?:^|\.)blocks\.\d+\.attn\.(?:qkv|proj)\.weight$"
)
_FFN_UP_WEIGHT = re.compile(r"(?:^|\.)blocks\.\d+\.mlp\.linear_fc1\.weight$")
_MERGER_WEIGHT = re.compile(r"(?:^|\.)merger\.linear_fc[12]\.weight$")


def pad_vision_linear_weight(
    weight: torch.Tensor, *, block_size: int = Q8_0_64_BLOCK_SIZE
) -> torch.Tensor:
    """Zero-pad a Linear weight's input dimension to the quant block size."""
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D Linear weight, got {tuple(weight.shape)}")
    padding = (-weight.shape[-1]) % block_size
    return torch.nn.functional.pad(weight, (0, padding)) if padding else weight


@dataclass(frozen=True)
class TensorDecision:
    quantize: bool
    target_dtype: str
    reason: str
    role: str = "other"


def classify_qwen_weight(
    name: str,
    tensor: torch.Tensor,
    *,
    block_size: int = Q8_0_BLOCK_SIZE,
    mode: str = "w8a8",
    fallback_dtype: str = "bf16",
    pad: bool = False,
) -> TensorDecision:
    """Classify a Qwen vision tensor for a description-driven precision plan."""

    fallback_storage = fallback_dtype.upper()
    if mode not in {"w8a8", "w8w4a8"}:
        raise ValueError(f"unsupported vision quant mode: {mode}")
    if tensor.ndim <= 1 or name.endswith(".bias"):
        return TensorDecision(False, fallback_storage, "bias_or_vector")
    if any(part in name for part in (".norm", "pos_embed", "patch_embed")):
        return TensorDecision(False, fallback_storage, "protected_visual_tensor")
    if tensor.ndim != 2 or not name.endswith(".weight"):
        return TensorDecision(False, fallback_storage, "not_linear_weight")
    is_attention = _ATTENTION_WEIGHT.search(name) is not None
    is_deepstack = ".deepstack_merger_list." in name
    is_ffn_up = _FFN_UP_WEIGHT.search(name) is not None or (
        is_deepstack and name.endswith(".linear_fc1.weight")
    )
    is_ffn_down = name.endswith(".mlp.linear_fc2.weight") or (
        is_deepstack and name.endswith(".linear_fc2.weight")
    )
    is_merger = _MERGER_WEIGHT.search(name) is not None
    role = (
        "attention"
        if is_attention
        else "mlp_expand"
        if is_ffn_up
        else "mlp_reduce"
        if is_ffn_down
        else "projection"
        if is_merger
        else "linear"
    )
    if tensor.shape[-1] % block_size and not pad:
        return TensorDecision(
            False,
            fallback_storage,
            "input_width_not_block_aligned",
            role,
        )
    if mode == "w8w4a8" and role == "mlp_expand":
        target_dtype = "Q4_0_64"
    else:
        target_dtype = "Q8_0_64" if block_size == Q8_0_64_BLOCK_SIZE else "Q8_0"
    return TensorDecision(True, target_dtype, "ptq4vit_weight_target", role)


class PTQ4ViTWeightMethod:
    """Search Q8/Q4 scales with activation and feature-gradient moments."""

    def __init__(self, config: PTQ4ViTWeightConfig) -> None:
        self.config = config

    @property
    def name(self) -> str:
        return f"ptq4vit-{self.config.mode}-weight-only"

    def _classify(self, name: str, tensor: torch.Tensor) -> TensorDecision:
        return classify_qwen_weight(
            name,
            tensor,
            block_size=self.config.block_size,
            mode=self.config.mode,
            fallback_dtype=self.config.fallback_dtype,
            pad=self.config.pad,
        )

    def _should_pad_weight(self, name: str, weight: torch.Tensor) -> bool:
        return (
            self._classify(name, weight).quantize
            and self.config.pad
            and weight.shape[-1] % self.config.block_size != 0
        )

    def _deployment_weight(
        self, name: str, weight: torch.Tensor
    ) -> torch.Tensor:
        if self._should_pad_weight(name, weight):
            return pad_vision_linear_weight(
                weight, block_size=self.config.block_size
            )
        return weight

    def fake_quantize(self, weight: torch.Tensor, *, format_name: str | None = None) -> torch.Tensor:
        if format_name == "Q4_0_64":
            return fake_quantize_q4_0_64(
                weight, scale_dtype=self.config.scale_dtype
            )
        if self.config.block_size == Q8_0_64_BLOCK_SIZE:
            return fake_quantize_q8_0_64(
                weight, scale_dtype=self.config.scale_dtype
            )
        return fake_quantize_q8_0(weight, scale_dtype=self.config.scale_dtype)

    def target_modules(self, model: nn.Module) -> dict[str, nn.Linear]:
        targets: dict[str, nn.Linear] = {}
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            weight_name = f"{name}.weight"
            decision = self._classify(weight_name, module.weight)
            if decision.quantize:
                targets[name] = module
        return targets

    def quantize(
        self,
        name: str,
        module: nn.Linear,
        *,
        input_second_moment: torch.Tensor,
        output_grad_second_moment: torch.Tensor | None,
        weight_hessian: torch.Tensor | None = None,
        sampled_inputs: torch.Tensor | None = None,
    ) -> tuple[Q8SearchResult, dict[str, Any]]:
        weight_name = f"{name}.weight"
        decision = self._classify(weight_name, module.weight)
        if not decision.quantize:
            raise ValueError(f"{name} is not a PTQ target: {decision.reason}")
        weight = self._deployment_weight(weight_name, module.weight)
        if weight.shape[-1] != input_second_moment.numel():
            input_second_moment = torch.nn.functional.pad(
                input_second_moment,
                (0, weight.shape[-1] - input_second_moment.numel()),
            )
        if weight.shape != module.weight.shape and weight_hessian is not None:
            weight_hessian = torch.nn.functional.pad(
                weight_hessian,
                (0, weight.shape[-1] - weight_hessian.shape[-1]),
            )
        if sampled_inputs is not None and weight.shape[-1] != sampled_inputs.shape[-1]:
            sampled_inputs = torch.nn.functional.pad(
                sampled_inputs,
                (0, weight.shape[-1] - sampled_inputs.shape[-1]),
            )
        search = (
            search_q4_0_64_scales
            if decision.target_dtype == "Q4_0_64"
            else search_q8_0_scales
        )
        result = search(
            weight,
            input_second_moment=input_second_moment,
            output_grad_second_moment=output_grad_second_moment,
            weight_hessian=weight_hessian,
            sampled_inputs=sampled_inputs,
            **{
                key: value
                for key, value in self.config.to_dict().items()
                if key not in {"mode", "fallback_dtype", "pad"}
            },
        )
        ratio = (
            result.optimized_error / result.baseline_error
            if result.baseline_error > 0
            else 0.0
        )
        stats = {
            "name": name,
            "shape": list(module.weight.shape),
            "target_dtype": decision.target_dtype,
            "role": decision.role,
            "baseline_error": result.baseline_error,
            "optimized_error": result.optimized_error,
            "error_ratio": ratio,
        }
        return result, stats
