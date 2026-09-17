"""GGUF Q4_0_64-compatible fake quantization and PTQSL scale search."""

from __future__ import annotations

import torch

from llm_quant.gptq.q4_0_64 import (
    GROUP_SIZE,
    dequantize_q4_0_64,
    find_scales,
    pack_q4_0_64 as pack_q4_0_64_codes,
    quantize_q4_0_64,
    quantize_with_scales,
)
from llm_quant.gptq.scale import ScaleDType, resolve_scale_dtype

from .q8_0 import Q8SearchResult


def _require_q4_shape(value: torch.Tensor) -> None:
    if value.ndim < 1 or not value.shape[-1] or value.shape[-1] % GROUP_SIZE:
        raise ValueError(
            "Q4_0_64 requires a non-zero last dimension divisible by 64, "
            f"got {tuple(value.shape)}"
        )


def fake_quantize_q4_0_64(
    value: torch.Tensor,
    scales: torch.Tensor | None = None,
    *,
    return_codes: bool = False,
    scale_dtype: ScaleDType = "bf16",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_q4_shape(value)
    original_shape = value.shape
    groups = value.float().reshape(*value.shape[:-1], -1, GROUP_SIZE)
    if scales is None:
        _scale_f32, stored_scales = find_scales(groups, scale_dtype=scale_dtype)
        stored_scales = stored_scales.squeeze(-1)
    else:
        stored_scales = scales.to(resolve_scale_dtype(scale_dtype))
    if tuple(stored_scales.shape) != tuple(groups.shape[:-1]):
        raise ValueError(
            f"Q4 scale shape mismatch: {tuple(stored_scales.shape)} != "
            f"{tuple(groups.shape[:-1])}"
        )
    codes = quantize_with_scales(
        groups, stored_scales.unsqueeze(-1), scale_dtype=scale_dtype
    ).reshape(original_shape)
    dequantized = dequantize_q4_0_64(
        codes, stored_scales, scale_dtype=scale_dtype
    ).to(value.dtype)
    if return_codes:
        return dequantized, codes, stored_scales
    return dequantized


def pack_q4_0_64(
    value: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_dtype: ScaleDType = "bf16",
) -> torch.Tensor:
    _dequantized, codes, stored_scales = fake_quantize_q4_0_64(
        value, scales, return_codes=True, scale_dtype=scale_dtype
    )
    return pack_q4_0_64_codes(codes, stored_scales, scale_dtype=scale_dtype)


def _weighted_error(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    element_weight: torch.Tensor,
) -> torch.Tensor:
    return ((quantized.float() - reference.float()).square() * element_weight).sum(-1)


@torch.no_grad()
def search_q4_0_64_scales(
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
    block_size: int = GROUP_SIZE,
    scale_dtype: ScaleDType = "bf16",
) -> Q8SearchResult:
    """Search the signed Q4_0_64 scale grid actually stored in the GGUF block."""

    if weight.ndim != 2:
        raise ValueError(f"Q4 linear search expects a matrix, got {tuple(weight.shape)}")
    _require_q4_shape(weight)
    if block_size != GROUP_SIZE:
        raise ValueError("Q4_0_64 search requires block_size=64")
    if metric not in {"hessian", "mse", "joint"}:
        raise ValueError(f"unsupported Q4 search metric: {metric}")
    if eq_alpha <= 0 or eq_beta < eq_alpha or eq_n < 1:
        raise ValueError("invalid PTQSL candidate range")

    rows, columns = weight.shape
    n_groups = columns // GROUP_SIZE
    reference = weight.detach().float().reshape(rows, n_groups, GROUP_SIZE)
    baseline = quantize_q4_0_64(weight.float(), scale_dtype=scale_dtype)
    baseline_scales = baseline.scales

    block_covariance: torch.Tensor | None = None
    if metric == "joint" and sampled_inputs is not None:
        flat_x = sampled_inputs.detach().float().reshape(-1, columns).to(weight.device)
        t_tokens = flat_x.shape[0]
        if t_tokens > 0:
            x_blocks = flat_x.reshape(t_tokens, n_groups, GROUP_SIZE)
            block_covariance = torch.einsum("tbi,tbj->bij", x_blocks, x_blocks) / max(t_tokens, 1)

    if metric == "hessian" or (metric == "joint" and block_covariance is None):
        if input_second_moment is None:
            raise ValueError("hessian search requires input_second_moment")
        if input_second_moment.numel() != columns:
            raise ValueError("input moment shape mismatch")
        input_weight = input_second_moment.detach().float().reshape(
            1, n_groups, GROUP_SIZE
        )
    else:
        input_weight = torch.ones(
            1, n_groups, GROUP_SIZE, device=weight.device
        )
    if output_grad_second_moment is not None:
        if output_grad_second_moment.numel() != rows:
            raise ValueError("output gradient moment shape mismatch")
        output_weight = output_grad_second_moment.detach().float().reshape(rows, 1)
        output_weight = output_weight.clamp_min(torch.finfo(torch.float32).eps)
    else:
        output_weight = torch.ones(rows, 1, device=weight.device)
    factorized_weight = input_weight.to(weight.device) * output_weight.to(
        weight.device
    ).unsqueeze(-1)
    if weight_hessian is not None:
        if tuple(weight_hessian.shape) != tuple(weight.shape):
            raise ValueError("weight Hessian shape mismatch")
        measured = weight_hessian.detach().float().to(weight.device).reshape_as(reference)
        measured = measured.clamp_min(0)
        element_weight = torch.where(
            measured.sum(-1, keepdim=True) > 0, measured, factorized_weight
        )
    else:
        element_weight = factorized_weight

    multipliers = torch.unique(
        torch.cat(
            (
                torch.linspace(
                    eq_alpha, eq_beta, eq_n + 1, device=weight.device
                ),
                torch.ones(1, device=weight.device),
            )
        ),
        sorted=True,
    )
    stored_dtype = resolve_scale_dtype(scale_dtype)
    best_scales = baseline_scales.clone()
    best_scores = torch.full_like(baseline_scales.float(), torch.inf)

    for row_start in range(0, rows, row_chunk_size):
        row_stop = min(rows, row_start + row_chunk_size)
        reference_chunk = reference[row_start:row_stop]
        weight_chunk = element_weight[row_start:row_stop]
        base_chunk = baseline_scales[row_start:row_stop].float()
        score_chunk = best_scores[row_start:row_stop]
        scale_chunk = best_scales[row_start:row_stop]
        grad_chunk = (
            output_weight[row_start:row_stop].reshape(1, -1, 1)
            if block_covariance is not None
            else None
        )
        for start in range(0, multipliers.numel(), candidate_chunk_size):
            candidates = (
                multipliers[start : start + candidate_chunk_size, None, None]
                * base_chunk
            ).to(stored_dtype)
            codes = quantize_with_scales(
                reference_chunk.unsqueeze(0),
                candidates[..., None],
                scale_dtype=scale_dtype,
            )
            dequantized = codes.float() * candidates.float()[..., None]
            if block_covariance is not None and grad_chunk is not None:
                diff = dequantized - reference_chunk.unsqueeze(0)
                diff_cov = torch.einsum("crbi,bij->crbj", diff, block_covariance)
                scores = (diff_cov * diff).sum(dim=-1) * grad_chunk
            else:
                scores = _weighted_error(
                    reference_chunk.unsqueeze(0), dequantized, weight_chunk.unsqueeze(0)
                )
            local_scores, local_indices = scores.min(dim=0)
            improved = local_scores < score_chunk
            selected = torch.gather(
                candidates, 0, local_indices.unsqueeze(0)
            ).squeeze(0)
            score_chunk = torch.where(improved, local_scores, score_chunk)
            scale_chunk = torch.where(improved, selected, scale_chunk)
        best_scores[row_start:row_stop] = score_chunk
        best_scales[row_start:row_stop] = scale_chunk

    baseline_weight = baseline.dequant.reshape_as(reference)
    optimized_weight = fake_quantize_q4_0_64(
        weight.float(), best_scales, scale_dtype=scale_dtype
    )
    optimized_blocks = optimized_weight.float().reshape_as(reference)
    baseline_error = _weighted_error(
        reference, baseline_weight, element_weight
    ).sum()
    optimized_error = _weighted_error(
        reference, optimized_blocks, element_weight
    ).sum()
    if optimized_error > baseline_error:
        return Q8SearchResult(
            weight=baseline.dequant,
            scales=baseline.scales,
            baseline_error=float(baseline_error),
            optimized_error=float(baseline_error),
        )
    return Q8SearchResult(
        weight=optimized_weight,
        scales=best_scales.to(stored_dtype),
        baseline_error=float(baseline_error),
        optimized_error=float(optimized_error),
    )
