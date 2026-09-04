"""PTQ4ViT-inspired, deployment-aligned weight calibration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..config import PTQ4ViTWeightConfig
from ..q8_0 import Q8_0_BLOCK_SIZE, Q8SearchResult, fake_quantize_q8_0, search_q8_0_scales
from ..q8_0_64 import Q8_0_64_BLOCK_SIZE, fake_quantize_q8_0_64

_BLOCK_WEIGHT = re.compile(
    r"(?:^|\.)blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])\.weight$"
)
_MERGER_WEIGHT = re.compile(r"(?:^|\.)merger\.linear_fc[12]\.weight$")


@dataclass(frozen=True)
class TensorDecision:
    quantize: bool
    target_dtype: str
    reason: str


def classify_qwen_weight(
    name: str,
    tensor: torch.Tensor,
    *,
    block_size: int = Q8_0_BLOCK_SIZE,
) -> TensorDecision:
    """Classify a Qwen3.5 vision tensor using the mmproj dtype contract."""

    if tensor.ndim <= 1 or name.endswith(".bias"):
        return TensorDecision(False, "F32", "bias_or_vector")
    if any(part in name for part in (".norm", "pos_embed", "patch_embed")):
        return TensorDecision(False, "F32", "protected_visual_tensor")
    if name.endswith(".mlp.linear_fc2.weight"):
        return TensorDecision(False, "F16", "input_width_not_q8_0_aligned")
    if not (_BLOCK_WEIGHT.search(name) or _MERGER_WEIGHT.search(name)):
        return TensorDecision(False, "preserve", "not_in_weight_only_scope")
    if tensor.ndim != 2:
        return TensorDecision(False, "preserve", "expected_linear_matrix")
    if tensor.shape[-1] % block_size:
        return TensorDecision(False, "F16", "input_width_not_q8_0_aligned")
    target_dtype = "Q8_0_64" if block_size == Q8_0_64_BLOCK_SIZE else "Q8_0"
    return TensorDecision(True, target_dtype, "ptq4vit_weight_target")


class PTQ4ViTWeightMethod:
    """Search Q8 scales with activation and feature-gradient moments."""

    def __init__(self, config: PTQ4ViTWeightConfig) -> None:
        self.config = config

    @property
    def name(self) -> str:
        if self.config.block_size == Q8_0_64_BLOCK_SIZE:
            if self.config.scale_dtype == "bf16":
                return "ptq4vit-q8_0_64-bf16-weight-only"
            return "ptq4vit-q8_0_64-weight-only"
        return "ptq4vit-q8_0-weight-only"

    def _classify(self, name: str, tensor: torch.Tensor) -> TensorDecision:
        return classify_qwen_weight(
            name, tensor, block_size=self.config.block_size
        )

    def fake_quantize(self, weight: torch.Tensor) -> torch.Tensor:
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
            decision = self._classify(f"{name}.weight", module.weight)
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
    ) -> tuple[Q8SearchResult, dict[str, Any]]:
        decision = self._classify(f"{name}.weight", module.weight)
        if not decision.quantize:
            raise ValueError(f"{name} is not a Q8 PTQ target: {decision.reason}")
        result = search_q8_0_scales(
            module.weight,
            input_second_moment=input_second_moment,
            output_grad_second_moment=output_grad_second_moment,
            weight_hessian=weight_hessian,
            **self.config.to_dict(),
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
            "baseline_error": result.baseline_error,
            "optimized_error": result.optimized_error,
            "error_ratio": ratio,
        }
        return result, stats
