"""Q8_0_64 quantization primitives matching ggml's REEX reference layout."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .scale import DEFAULT_SCALE_DTYPE, ScaleDType, resolve_scale_dtype


GROUP_SIZE = 64
TYPE_SIZE = 66
QMIN = -127
QMAX = 127
_FLOAT32_RECIPROCAL_LIMIT = 1.0 / torch.finfo(torch.float32).max


@dataclass(frozen=True)
class Q8064Result:
    dequant: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    packed: torch.Tensor


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf")


def round_away_from_zero(values: torch.Tensor) -> torch.Tensor:
    """Match C ``roundf``: round half-way cases away from zero."""

    values = values.to(torch.float32)
    _require_finite(values, "round input")
    if torch.any(values.abs() > 2_147_483_519):
        raise ValueError("round input exceeds int32 range")
    rounded = torch.copysign(torch.floor(values.abs() + 0.5), values)
    return rounded.to(torch.int32)


def _project_to_quant_grid(
    values_f32: torch.Tensor,
    scales_f32: torch.Tensor,
) -> torch.Tensor:
    """Project values without overflowing an otherwise valid FP32 scale."""

    nonzero = scales_f32 != 0
    # Preserve the reference multiply-by-reciprocal path whenever the
    # reciprocal is representable; direct division is only for tiny scales.
    use_division = nonzero & (
        scales_f32.abs() <= _FLOAT32_RECIPROCAL_LIMIT
    )
    use_reciprocal = nonzero & ~use_division
    reciprocal_scales = torch.where(
        use_reciprocal, scales_f32, torch.ones_like(scales_f32)
    )
    inv = torch.where(
        use_reciprocal,
        reciprocal_scales.reciprocal(),
        torch.zeros_like(scales_f32),
    )
    division_scales = torch.where(
        use_division, scales_f32, torch.ones_like(scales_f32)
    )
    return torch.where(
        use_division,
        values_f32 / division_scales,
        values_f32 * inv,
    )


def find_scales(
    groups: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the C reference FP32 scale and stored 16-bit representation."""

    if groups.ndim < 2 or groups.shape[-1] != GROUP_SIZE:
        raise ValueError(f"expected groups with last dimension {GROUP_SIZE}")
    groups_f32 = groups.to(torch.float32)
    _require_finite(groups_f32, "weights")
    scale_f32 = groups_f32.abs().amax(dim=-1, keepdim=True) / float(QMAX)
    return scale_f32, scale_f32.to(resolve_scale_dtype(scale_dtype))


def quantize_with_scales(
    values: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> torch.Tensor:
    """Quantize values to the grid represented by stored 16-bit scales."""

    values_f32 = values.to(torch.float32)
    scales_f32 = scales.to(resolve_scale_dtype(scale_dtype)).to(torch.float32)
    _require_finite(values_f32, "weights")
    _require_finite(scales_f32, "scales")
    projected = _project_to_quant_grid(values_f32, scales_f32)
    return round_away_from_zero(projected).clamp(QMIN, QMAX).to(torch.int8)


def dequantize_with_scales(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> torch.Tensor:
    stored = scales.to(resolve_scale_dtype(scale_dtype)).to(torch.float32)
    return codes.to(torch.float32) * stored


def pack_q8_0_64(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> torch.Tensor:
    """Pack signed codes and 16-bit scales into 66-byte Q8_0_64 blocks."""

    if codes.ndim < 2 or not codes.shape[-1] or codes.shape[-1] % GROUP_SIZE:
        raise ValueError("codes last dimension must be a non-zero multiple of 64")
    if codes.numel() and (torch.any(codes < QMIN) or torch.any(codes > QMAX)):
        raise ValueError("codes must be in [-127, 127]")

    n_groups = codes.shape[-1] // GROUP_SIZE
    expected_scale_shape = (*codes.shape[:-1], n_groups)
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            f"expected scales shape {expected_scale_shape}, got {tuple(scales.shape)}"
        )

    scale_bytes = (
        scales.detach()
        .to(device="cpu", dtype=resolve_scale_dtype(scale_dtype))
        .contiguous()
        .view(torch.uint8)
        .reshape(*scales.shape, 2)
    )
    quant_bytes = (
        codes.detach()
        .to(device="cpu", dtype=torch.int8)
        .contiguous()
        .reshape(*codes.shape[:-1], n_groups, GROUP_SIZE)
        .view(torch.uint8)
    )
    blocks = torch.cat((scale_bytes, quant_bytes), dim=-1).to(codes.device)
    return blocks.reshape(*codes.shape[:-1], n_groups * TYPE_SIZE)


def unpack_q8_0_64(
    packed: torch.Tensor,
    *,
    logical_size: int | None = None,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack Q8_0_64 bytes into signed codes and 16-bit scales."""

    if packed.ndim < 1 or not packed.shape[-1] or packed.shape[-1] % TYPE_SIZE:
        raise ValueError("packed last dimension must be a non-zero multiple of 66")
    packed_cpu = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    n_groups = packed_cpu.shape[-1] // TYPE_SIZE
    blocks = packed_cpu.reshape(*packed_cpu.shape[:-1], n_groups, TYPE_SIZE)
    scales = (
        blocks[..., :2]
        .contiguous()
        .view(resolve_scale_dtype(scale_dtype))
        .reshape(*packed_cpu.shape[:-1], n_groups)
    )
    codes = (
        blocks[..., 2:]
        .contiguous()
        .view(torch.int8)
        .reshape(*packed_cpu.shape[:-1], n_groups * GROUP_SIZE)
    )
    if logical_size is not None and logical_size != codes.shape[-1]:
        raise ValueError(
            f"logical size {logical_size} does not match packed size {codes.shape[-1]}"
        )
    return codes.to(packed.device), scales.to(packed.device)


def dequantize_q8_0_64(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> torch.Tensor:
    if codes.shape[-1] % GROUP_SIZE:
        raise ValueError("codes last dimension must be a multiple of 64")
    n_groups = codes.shape[-1] // GROUP_SIZE
    if tuple(scales.shape) != (*codes.shape[:-1], n_groups):
        raise ValueError("scales shape does not match codes")
    grouped = codes.to(torch.float32).reshape(
        *codes.shape[:-1], n_groups, GROUP_SIZE
    )
    stored = scales.to(resolve_scale_dtype(scale_dtype)).to(torch.float32)
    return (grouped * stored.unsqueeze(-1)).reshape(codes.shape)


def quantize_q8_0_64(
    weights: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> Q8064Result:
    """Quantize rows like ``quantize_row_q8_0_64_ref`` for the scale dtype."""

    if weights.ndim < 1 or not weights.shape[-1] or weights.shape[-1] % GROUP_SIZE:
        raise ValueError("weights last dimension must be a non-zero multiple of 64")

    original_shape = weights.shape
    n_groups = original_shape[-1] // GROUP_SIZE
    groups = weights.to(torch.float32).reshape(
        *original_shape[:-1], n_groups, GROUP_SIZE
    )
    scale_f32, stored_scales = find_scales(groups, scale_dtype=scale_dtype)
    codes = (
        round_away_from_zero(_project_to_quant_grid(groups, scale_f32))
        .clamp(QMIN, QMAX)
        .to(torch.int8)
        .reshape(original_shape)
    )
    scales = stored_scales.squeeze(-1)
    dequant = dequantize_q8_0_64(
        codes, scales, scale_dtype=scale_dtype
    ).to(weights.dtype)
    packed = pack_q8_0_64(codes, scales, scale_dtype=scale_dtype)
    return Q8064Result(dequant=dequant, codes=codes, scales=scales, packed=packed)


def fixed_point_mask(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> torch.Tensor:
    """Return one boolean per block indicating fake-FP16 basic-quantization byte stability."""

    dequant = dequantize_q8_0_64(
        codes, scales, scale_dtype=scale_dtype
    ).to(torch.float16)
    requant = quantize_q8_0_64(dequant, scale_dtype=scale_dtype)
    expected = pack_q8_0_64(
        codes, scales, scale_dtype=scale_dtype
    ).reshape(-1, TYPE_SIZE)
    actual = requant.packed.reshape(-1, TYPE_SIZE)
    return (expected == actual).all(dim=-1).reshape(*scales.shape)


pack = pack_q8_0_64
unpack = unpack_q8_0_64
dequantize = dequantize_q8_0_64
quantize = quantize_q8_0_64
