"""GGUF Q8_0_64-compatible fake quantization and PTQSL scale search."""

from __future__ import annotations

import torch

from llm_quant.gptq.q8_0_64 import pack_q8_0_64 as pack_q8_0_64_blocks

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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and dequantize using Q8_0_64 signed codes and FP16 scales."""

    return fake_quantize_q8_0(
        value, scales, return_codes=return_codes, block_size=Q8_0_64_BLOCK_SIZE
    )


def pack_q8_0_64(
    value: torch.Tensor, scales: torch.Tensor | None = None
) -> torch.Tensor:
    """Pack a tensor into GGUF Q8_0_64's ``fp16 scale + 64 int8`` byte layout."""

    _, codes, stored_scales = fake_quantize_q8_0_64(
        value, scales, return_codes=True
    )
    return pack_q8_0_64_blocks(codes.reshape(value.shape), stored_scales)


def search_q8_0_64_scales(weight: torch.Tensor, **kwargs) -> Q8SearchResult:
    """Search independent clipping scales for each deployable Q8_0_64 block."""

    kwargs.pop("block_size", None)
    return search_q8_0_scales(weight, block_size=Q8_0_64_BLOCK_SIZE, **kwargs)
