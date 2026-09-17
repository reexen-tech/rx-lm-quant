"""GGUF Q8_0-compatible fake quantization and PTQSL scale search."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from llm_quant.gptq.scale import ScaleDType, resolve_scale_dtype

Q8_0_BLOCK_SIZE = 32
Q8_0_QMAX = 127


def _require_q8_shape(
    value: torch.Tensor, block_size: int = Q8_0_BLOCK_SIZE
) -> None:
    if value.ndim < 1 or value.shape[-1] % block_size:
        raise ValueError(
            f"Q8_0 requires the last dimension to be divisible by {block_size}, "
            f"got {tuple(value.shape)}"
        )


def _round_away_from_zero(value: torch.Tensor) -> torch.Tensor:
    """Match C ``roundf`` used by ggml's reference Q8_0 quantizer."""

    return torch.where(value >= 0, torch.floor(value + 0.5), torch.ceil(value - 0.5))


def minmax_q8_0_scales(
    value: torch.Tensor, *, block_size: int = Q8_0_BLOCK_SIZE
) -> torch.Tensor:
    """Return one scale for every contiguous Q8 block."""

    _require_q8_shape(value, block_size)
    blocks = value.float().reshape(*value.shape[:-1], -1, block_size)
    return blocks.abs().amax(dim=-1) / Q8_0_QMAX


def fake_quantize_q8_0(
    value: torch.Tensor,
    scales: torch.Tensor | None = None,
    *,
    return_codes: bool = False,
    block_size: int = Q8_0_BLOCK_SIZE,
    scale_dtype: ScaleDType = "fp16",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and dequantize using Q8 signed codes and 16-bit scales."""

    _require_q8_shape(value, block_size)
    original_shape = value.shape
    blocks = value.float().reshape(*value.shape[:-1], -1, block_size)
    raw_scales = (
        minmax_q8_0_scales(value, block_size=block_size)
        if scales is None
        else scales.float()
    )
    if raw_scales.shape != blocks.shape[:-1]:
        raise ValueError(
            f"Q8 scale shape mismatch: {tuple(raw_scales.shape)} != {tuple(blocks.shape[:-1])}"
        )

    divisor = raw_scales.unsqueeze(-1)
    safe_divisor = torch.where(divisor == 0, torch.ones_like(divisor), divisor)
    codes = _round_away_from_zero(blocks / safe_divisor).clamp(
        -Q8_0_QMAX, Q8_0_QMAX
    )
    codes = torch.where(divisor == 0, torch.zeros_like(codes), codes).to(torch.int8)
    stored_scales = raw_scales.to(resolve_scale_dtype(scale_dtype))
    dequantized = (
        codes.float() * stored_scales.float().unsqueeze(-1)
    ).reshape(original_shape).to(value.dtype)
    if return_codes:
        return dequantized, codes, stored_scales
    return dequantized


def fake_quantize_dynamic_a8(
    value: torch.Tensor,
    *,
    dim: int = -1,
    scale_dtype: ScaleDType = "fp16",
) -> torch.Tensor:
    """Dynamically fake-quantize activations to INT8 along the given dimension (per-token)."""

    original_dtype = value.dtype
    val_float = value.float()
    abs_max = val_float.abs().amax(dim=dim, keepdim=True)
    raw_scale = abs_max / Q8_0_QMAX
    stored_scale = raw_scale.to(resolve_scale_dtype(scale_dtype)).float()
    safe_scale = torch.where(
        stored_scale == 0, torch.ones_like(stored_scale), stored_scale
    )
    codes = _round_away_from_zero(val_float / safe_scale).clamp(-128, 127)
    codes = torch.where(stored_scale == 0, torch.zeros_like(codes), codes)
    dequantized = codes * stored_scale
    return dequantized.to(original_dtype)


def pack_q8_0(
    value: torch.Tensor,
    scales: torch.Tensor | None = None,
    *,
    scale_dtype: ScaleDType = "fp16",
) -> torch.Tensor:
    """Pack a tensor into GGUF Q8_0's ``16-bit scale + 32 int8`` layout."""

    _, codes, stored_scales = fake_quantize_q8_0(
        value, scales, return_codes=True, scale_dtype=scale_dtype
    )
    scale_bytes = stored_scales.contiguous().view(torch.uint8).reshape(
        *stored_scales.shape, 2
    )
    code_bytes = codes.contiguous().view(torch.uint8)
    packed_blocks = torch.cat((scale_bytes, code_bytes), dim=-1)
    return packed_blocks.reshape(*value.shape[:-1], -1)


@dataclass(frozen=True)
class Q8SearchResult:
    weight: torch.Tensor
    scales: torch.Tensor
    baseline_error: float
    optimized_error: float


def _weighted_error(
    reference_blocks: torch.Tensor,
    quantized_blocks: torch.Tensor,
    element_weight: torch.Tensor,
) -> torch.Tensor:
    error = (quantized_blocks.float() - reference_blocks.float()).square()
    return (error * element_weight).sum(dim=-1)


@torch.no_grad()
def search_q8_0_scales(
    weight: torch.Tensor,
    *,
    input_second_moment: torch.Tensor | None = None,
    output_grad_second_moment: torch.Tensor | None = None,
    weight_hessian: torch.Tensor | None = None,
    sampled_inputs: torch.Tensor | None = None,
    metric: str = "hessian",
    eq_alpha: float = 0.01,
    eq_beta: float = 1.2,
    eq_n: int = 100,
    candidate_chunk_size: int = 10,
    row_chunk_size: int = 128,
    block_size: int = Q8_0_BLOCK_SIZE,
    scale_dtype: ScaleDType = "fp16",
) -> Q8SearchResult:
    """Search independent clipping scales for each deployable Q8 block.

    ``hessian`` uses a diagonal Gauss-Newton proxy,
    ``E[x²] * E[(dL/dy)²] * (w_q - w)²``. ``joint`` uses block-wise covariance
    ``(w_q - w) @ (X_b^T X_b / T) @ (w_q - w)^T * E[(dL/dy)²]``.
    ``mse`` uses uniform weights.
    """

    if weight.ndim != 2:
        raise ValueError(f"Q8 linear search expects a matrix, got {tuple(weight.shape)}")
    _require_q8_shape(weight, block_size)
    if metric not in {"hessian", "mse", "joint"}:
        raise ValueError(f"unsupported Q8 search metric: {metric}")
    if eq_alpha <= 0 or eq_beta < eq_alpha or eq_n < 1:
        raise ValueError("invalid PTQSL candidate range")
    if block_size < 1:
        raise ValueError("block_size must be positive")

    rows, columns = weight.shape
    stored_scale_dtype = resolve_scale_dtype(scale_dtype)
    n_blocks = columns // block_size
    reference = weight.detach().float().reshape(rows, n_blocks, block_size)
    baseline_scales = reference.abs().amax(dim=-1) / Q8_0_QMAX

    block_covariance: torch.Tensor | None = None
    if metric == "joint" and sampled_inputs is not None:
        flat_x = sampled_inputs.detach().float().reshape(-1, columns).to(weight.device)
        t_tokens = flat_x.shape[0]
        if t_tokens > 0:
            x_blocks = flat_x.reshape(t_tokens, n_blocks, block_size)
            block_covariance = torch.einsum("tbi,tbj->bij", x_blocks, x_blocks) / max(t_tokens, 1)

    if metric == "hessian" or (metric == "joint" and block_covariance is None):
        if input_second_moment is None:
            raise ValueError("hessian search requires input_second_moment")
        if input_second_moment.numel() != columns:
            raise ValueError(
                f"input moment shape mismatch: {tuple(input_second_moment.shape)} "
                f"for {columns} input features"
            )
        input_weight = input_second_moment.detach().float().reshape(
            1, n_blocks, block_size
        )
    else:
        input_weight = torch.ones(
            1, n_blocks, block_size, device=weight.device
        )

    if output_grad_second_moment is not None:
        if output_grad_second_moment.numel() != rows:
            raise ValueError(
                f"output gradient moment shape mismatch: "
                f"{tuple(output_grad_second_moment.shape)} for {rows} rows"
            )
        output_weight = output_grad_second_moment.detach().float().reshape(rows, 1)
        output_weight = output_weight.clamp_min(torch.finfo(torch.float32).eps)
    else:
        output_weight = torch.ones(rows, 1, device=weight.device)

    input_weight = input_weight.to(weight.device)
    output_weight = output_weight.to(weight.device)
    factorized_weight = input_weight * output_weight.unsqueeze(-1)
    if weight_hessian is not None:
        if tuple(weight_hessian.shape) != tuple(weight.shape):
            raise ValueError(
                f"weight Hessian shape mismatch: {tuple(weight_hessian.shape)} "
                f"!= {tuple(weight.shape)}"
            )
        measured_weight = weight_hessian.detach().float().to(weight.device).reshape(
            rows, n_blocks, block_size
        )
        measured_weight = measured_weight.clamp_min(0)
        nonzero_blocks = measured_weight.sum(dim=-1, keepdim=True) > 0
        element_weight = torch.where(
            nonzero_blocks, measured_weight, factorized_weight
        )
    else:
        element_weight = factorized_weight
    multipliers = torch.unique(
        torch.cat(
            (
                torch.linspace(
                    eq_alpha,
                    eq_beta,
                    eq_n + 1,
                    device=weight.device,
                    dtype=torch.float32,
                ),
                torch.ones(1, device=weight.device, dtype=torch.float32),
            )
        ),
        sorted=True,
    )
    best_scales = baseline_scales.clone()
    best_scores = torch.full_like(baseline_scales, torch.inf)

    for row_start in range(0, rows, row_chunk_size):
        row_stop = min(rows, row_start + row_chunk_size)
        reference_chunk = reference[row_start:row_stop]
        weight_chunk = element_weight[row_start:row_stop]
        base_chunk = baseline_scales[row_start:row_stop]
        score_chunk = best_scores[row_start:row_stop]
        scale_chunk = best_scales[row_start:row_stop]
        grad_chunk = (
            output_weight[row_start:row_stop].reshape(1, -1, 1)
            if block_covariance is not None
            else None
        )

        for candidate_start in range(0, multipliers.numel(), candidate_chunk_size):
            candidate_stop = min(
                multipliers.numel(), candidate_start + candidate_chunk_size
            )
            candidate_scales = (
                multipliers[candidate_start:candidate_stop, None, None] * base_chunk
            )
            code_scales = (
                candidate_scales.to(stored_scale_dtype).float()
                if stored_scale_dtype == torch.bfloat16
                else candidate_scales
            )
            divisor = code_scales[..., None]
            safe_divisor = torch.where(
                divisor == 0, torch.ones_like(divisor), divisor
            )
            codes = _round_away_from_zero(
                reference_chunk.unsqueeze(0) / safe_divisor
            ).clamp(-Q8_0_QMAX, Q8_0_QMAX)
            codes = torch.where(divisor == 0, torch.zeros_like(codes), codes)
            dequantized = (
                codes * candidate_scales.to(stored_scale_dtype).float()[..., None]
            )
            if block_covariance is not None and grad_chunk is not None:
                diff = dequantized - reference_chunk.unsqueeze(0)
                diff_cov = torch.einsum("crbi,bij->crbj", diff, block_covariance)
                scores = (diff_cov * diff).sum(dim=-1) * grad_chunk
            else:
                scores = _weighted_error(
                    reference_chunk.unsqueeze(0),
                    dequantized,
                    weight_chunk.unsqueeze(0),
                )
            local_scores, local_indices = scores.min(dim=0)
            improved = local_scores < score_chunk
            selected = torch.gather(
                candidate_scales,
                0,
                local_indices.unsqueeze(0),
            ).squeeze(0)
            score_chunk = torch.where(improved, local_scores, score_chunk)
            scale_chunk = torch.where(improved, selected, scale_chunk)

        best_scores[row_start:row_stop] = score_chunk
        best_scales[row_start:row_stop] = scale_chunk

    baseline_weight = fake_quantize_q8_0(
        weight.float(), baseline_scales, block_size=block_size,
        scale_dtype=scale_dtype,
    ).reshape_as(reference)
    stored_best_scales = best_scales.to(stored_scale_dtype)
    # Codes are rounded against the full-precision scale so the generation
    # arithmetic matches the C converter path (roundf(w * (1/d_fp32)));
    # rounding against the stored-dtype-cast divisor instead measurably
    # hurts end-to-end tail KL under bf16 scales (armF3 0.295 vs armF4p 0.156
    # on MMStar500).  The stored scale itself stays bf16 per the deployment
    # contract; only the intermediate division keeps full precision.
    optimized_weight = fake_quantize_q8_0(
        weight.float(), best_scales, block_size=block_size,
        scale_dtype=scale_dtype,
    )
    optimized_blocks = optimized_weight.float().reshape_as(reference)
    baseline_error = _weighted_error(
        reference, baseline_weight, element_weight
    ).sum()
    optimized_error = _weighted_error(
        reference, optimized_blocks, element_weight
    ).sum()
    return Q8SearchResult(
        weight=optimized_weight,
        scales=stored_best_scales,
        baseline_error=float(baseline_error),
        optimized_error=float(optimized_error),
    )
