"""Physical Q64 block-format backends shared by GPTQ and sidecars."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

from . import q4_0_64, q4_1_64, q8_0_64
from .scale import DEFAULT_SCALE_DTYPE, ScaleDType, ScaleDTypeName, scale_dtype_name


@dataclass(frozen=True)
class Q64Format:
    name: str
    bits: int
    group_size: int
    type_size: int
    parameter_count: int
    scale_dtype: ScaleDTypeName
    find_scales: Callable[..., Any]
    quantize_with_scales: Callable[..., Any]
    dequantize_with_scales: Callable[..., Any]
    quantize: Callable[..., Any]
    pack: Callable[..., Any]
    unpack: Callable[..., Any]
    dequantize: Callable[..., Any]
    fixed_point_mask: Callable[..., Any]

    @property
    def basename(self) -> str:
        return f"gptq_{self.name.lower()}"


def _format(name: str, scale_dtype: ScaleDType) -> Q64Format:
    storage = scale_dtype_name(scale_dtype)
    if name == "Q4_0_64":
        module = q4_0_64
        bits = 4
        parameter_count = 1
    elif name == "Q4_1_64":
        module = q4_1_64
        bits = 4
        parameter_count = q4_1_64.PARAMETER_COUNT
    elif name == "Q8_0_64":
        module = q8_0_64
        bits = 8
        parameter_count = 1
    else:
        raise ValueError(f"unsupported GPTQ format: {name!r}")
    return Q64Format(
        name=name,
        bits=bits,
        group_size=module.GROUP_SIZE,
        type_size=module.TYPE_SIZE,
        parameter_count=parameter_count,
        scale_dtype=storage,
        find_scales=partial(module.find_scales, scale_dtype=storage),
        quantize_with_scales=partial(module.quantize_with_scales, scale_dtype=storage),
        dequantize_with_scales=partial(module.dequantize_with_scales, scale_dtype=storage),
        quantize=partial(module.quantize, scale_dtype=storage),
        pack=partial(module.pack, scale_dtype=storage),
        unpack=partial(module.unpack, scale_dtype=storage),
        dequantize=partial(module.dequantize, scale_dtype=storage),
        fixed_point_mask=partial(module.fixed_point_mask, scale_dtype=storage),
    )


Q4_0_64 = _format("Q4_0_64", DEFAULT_SCALE_DTYPE)
Q4_1_64 = _format("Q4_1_64", DEFAULT_SCALE_DTYPE)
Q8_0_64 = _format("Q8_0_64", DEFAULT_SCALE_DTYPE)

_BY_BITS = {item.bits: item.name for item in (Q4_0_64, Q8_0_64)}
_BY_NAME = {item.name for item in (Q4_0_64, Q4_1_64, Q8_0_64)}


def format_for_bits(
    bits: int,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> Q64Format:
    try:
        name = _BY_BITS[bits]
    except KeyError as exc:
        raise ValueError(f"unsupported GPTQ weight bits: {bits}") from exc
    return _format(name, scale_dtype)


def format_for_name(
    name: str,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> Q64Format:
    if name not in _BY_NAME:
        raise ValueError(f"unsupported GPTQ format: {name!r}")
    return _format(name, scale_dtype)
