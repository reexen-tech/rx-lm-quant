"""Configuration objects for the vision quantization pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class PTQ4ViTWeightConfig:
    """PTQSL search settings for GGUF-compatible weight-only Q8."""

    metric: Literal["hessian", "mse"] = "hessian"
    eq_alpha: float = 0.01
    eq_beta: float = 1.2
    eq_n: int = 100
    candidate_chunk_size: int = 10
    row_chunk_size: int = 128
    block_size: Literal[32, 64] = 32
    scale_dtype: Literal["fp16", "bf16"] = "fp16"

    def __post_init__(self) -> None:
        if self.eq_alpha <= 0 or self.eq_beta < self.eq_alpha:
            raise ValueError("expected 0 < eq_alpha <= eq_beta")
        if self.eq_n < 1:
            raise ValueError("eq_n must be positive")
        if self.candidate_chunk_size < 1 or self.row_chunk_size < 1:
            raise ValueError("search chunk sizes must be positive")
        if self.block_size not in (32, 64):
            raise ValueError("block_size must be 32 or 64")
        if self.scale_dtype not in {"fp16", "bf16"}:
            raise ValueError("scale_dtype must be fp16 or bf16")
        if self.scale_dtype == "bf16" and self.block_size != 64:
            raise ValueError("BF16 scale storage is only supported for block_size=64")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationConfig:
    """Input sampling and feature-objective settings."""

    max_samples: int = 32
    max_tokens_per_module: int = 131_072
    cosine_weight: float = 1.0
    relative_mse_weight: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_samples < 1 or self.max_tokens_per_module < 1:
            raise ValueError("calibration sample and token limits must be positive")
        if self.cosine_weight < 0 or self.relative_mse_weight < 0:
            raise ValueError("objective weights must be non-negative")
        if self.cosine_weight == 0 and self.relative_mse_weight == 0:
            raise ValueError("at least one objective weight must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
