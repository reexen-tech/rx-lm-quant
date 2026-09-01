"""Scale storage precision for physical REEX Q64 blocks."""

from __future__ import annotations

from typing import Literal

import torch


ScaleDTypeName = Literal["bf16", "fp16"]
ScaleDType = ScaleDTypeName | torch.dtype
DEFAULT_SCALE_DTYPE: ScaleDTypeName = "bf16"


def resolve_scale_dtype(value: ScaleDType = DEFAULT_SCALE_DTYPE) -> torch.dtype:
    if value in {"bf16", torch.bfloat16}:
        return torch.bfloat16
    if value in {"fp16", torch.float16}:
        return torch.float16
    raise ValueError(f"unsupported GPTQ scale dtype: {value!r}")


def scale_dtype_name(value: ScaleDType = DEFAULT_SCALE_DTYPE) -> ScaleDTypeName:
    return "bf16" if resolve_scale_dtype(value) == torch.bfloat16 else "fp16"
