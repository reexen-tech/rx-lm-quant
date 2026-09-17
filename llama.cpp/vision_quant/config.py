"""Configuration objects for the vision quantization pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class PTQ4ViTWeightConfig:
    """PTQSL search settings for deployment-compatible vision weights."""

    metric: Literal["hessian", "mse", "joint"] = "hessian"
    eq_alpha: float = 0.01
    eq_beta: float = 1.2
    eq_n: int = 100
    candidate_chunk_size: int = 10
    row_chunk_size: int = 128
    block_size: Literal[64] = 64
    scale_dtype: Literal["fp16", "bf16"] = "fp16"
    mode: Literal["w8a8", "w8w4a8"] = "w8a8"
    fallback_dtype: Literal["f16", "bf16", "f32"] = "bf16"
    pad: bool = False

    def __post_init__(self) -> None:
        if self.eq_alpha <= 0 or self.eq_beta < self.eq_alpha:
            raise ValueError("expected 0 < eq_alpha <= eq_beta")
        if self.eq_n < 1:
            raise ValueError("eq_n must be positive")
        if self.candidate_chunk_size < 1 or self.row_chunk_size < 1:
            raise ValueError("search chunk sizes must be positive")
        if self.block_size != 64:
            raise ValueError("vision quant block_size must be 64")
        if self.scale_dtype not in {"fp16", "bf16"}:
            raise ValueError("scale_dtype must be fp16 or bf16")
        if self.mode not in {"w8a8", "w8w4a8"}:
            raise ValueError("unsupported vision quant mode")
        if self.fallback_dtype not in {"f16", "bf16", "f32"}:
            raise ValueError("fallback_dtype must be f16, bf16 or f32")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationConfig:
    """Input sampling and feature-objective settings."""

    max_samples: int = 32
    max_tokens_per_module: int = 131_072
    sampled_tokens_for_search: int = 2048
    cosine_weight: float = 1.0
    relative_mse_weight: float = 1.0
    seed: int = 0
    simulate_dynamic_act: bool = False
    use_sage_attn: bool = False
    sequential: bool = False

    def __post_init__(self) -> None:
        if self.max_samples < 1 or self.max_tokens_per_module < 1:
            raise ValueError("calibration sample and token limits must be positive")
        if self.cosine_weight < 0 or self.relative_mse_weight < 0:
            raise ValueError("objective weights must be non-negative")
        if self.cosine_weight == 0 and self.relative_mse_weight == 0:
            raise ValueError("at least one objective weight must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
