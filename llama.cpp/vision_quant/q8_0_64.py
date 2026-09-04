"""GGUF Q8_0_64-compatible fake quantization and PTQSL scale search."""

from __future__ import annotations

import torch

from llm_quant.gptq.q8_0_64 import (
    pack_q8_0_64 as pack_q8_0_64_blocks,
    quantize_q8_0_64 as quantize_q8_0_64_blocks,
)
from llm_quant.gptq.scale import DEFAULT_SCALE_DTYPE, ScaleDType

from .q8_0 import (
    Q8SearchResult,
    fake_quantize_q8_0,
    minmax_q8_0_scales,
    search_q8_0_scales,
)

Q8_0_64_BLOCK_SIZE = 64


def minmax_q8_0_64_scales(value: torch.Tensor) -> torch.Tensor:
    return minmax_q8_0_scales(value, block_size=Q8_0_64_BLOCK_SIZE)


def fake_quantize_q8_0_64(
    value: torch.Tensor,
    scales: torch.Tensor | None = None,
    *,
    return_codes: bool = False,
    scale_dtype: ScaleDType = "fp16",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and dequantize using Q8_0_64 codes and 16-bit scales."""

    return fake_quantize_q8_0(
        value,
        scales,
        return_codes=return_codes,
        block_size=Q8_0_64_BLOCK_SIZE,
        scale_dtype=scale_dtype,
    )


def pack_q8_0_64(
    value: torch.Tensor,
    scales: torch.Tensor | None = None,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> torch.Tensor:
    """Pack a tensor into GGUF Q8_0_64's ``16-bit scale + 64 int8`` layout."""

    if scales is None:
        return quantize_q8_0_64_blocks(
            value, scale_dtype=scale_dtype
        ).packed
    _, codes, stored_scales = fake_quantize_q8_0_64(
        value, scales, return_codes=True, scale_dtype=scale_dtype
    )
    return pack_q8_0_64_blocks(
        codes.reshape(value.shape), stored_scales, scale_dtype=scale_dtype
    )


def search_q8_0_64_scales(weight: torch.Tensor, **kwargs) -> Q8SearchResult:
    """Search independent clipping scales for each deployable Q8_0_64 block."""

    kwargs.pop("block_size", None)
    return search_q8_0_scales(weight, block_size=Q8_0_64_BLOCK_SIZE, **kwargs)
