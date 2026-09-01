"""MoE-aware AWQ calibration: routing-aware per-expert token selection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ExpertCalibrationBatch:
    hidden_states: torch.Tensor
    top_k_index: torch.Tensor
    top_k_weights: torch.Tensor


def is_routed_experts(module: nn.Module) -> bool:
    gate_up = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    return (
        isinstance(gate_up, nn.Parameter)
        and isinstance(down, nn.Parameter)
        and gate_up.ndim == 3
        and down.ndim == 3
        and callable(getattr(module, "act_fn", None))
    )


def get_routed_experts(module: nn.Module) -> dict[str, nn.Module]:
    return {
        name: child
        for name, child in module.named_modules()
        if name and is_routed_experts(child)
    }


def capture_expert_batch(inputs: tuple[Any, ...]) -> ExpertCalibrationBatch:
    if len(inputs) < 3:
        raise TypeError("routed experts forward did not receive routing inputs")
    hidden_states, top_k_index, top_k_weights = inputs[:3]
    if not isinstance(hidden_states, torch.Tensor) or not isinstance(
        top_k_index, torch.Tensor
    ) or not isinstance(top_k_weights, torch.Tensor):
        raise TypeError("routed expert inputs must be tensors")
    hidden_states = hidden_states.detach().reshape(-1, hidden_states.shape[-1]).cpu()
    top_k_index = top_k_index.detach().reshape(hidden_states.shape[0], -1).cpu()
    top_k_weights = top_k_weights.detach().reshape(hidden_states.shape[0], -1).cpu()
    return ExpertCalibrationBatch(hidden_states, top_k_index, top_k_weights)


def merge_expert_batches(batches: list[ExpertCalibrationBatch]) -> ExpertCalibrationBatch:
    if not batches:
        raise ValueError("no expert calibration batches to merge")
    if len(batches) == 1:
        return batches[0]
    return ExpertCalibrationBatch(
        torch.cat([batch.hidden_states for batch in batches], dim=0),
        torch.cat([batch.top_k_index for batch in batches], dim=0),
        torch.cat([batch.top_k_weights for batch in batches], dim=0),
    )


def subsample_expert_batches(
    batches: list[ExpertCalibrationBatch],
    indices: torch.Tensor,
    *,
    batch_size: int | None = None,
    calib_batch_size: int = 1,
) -> ExpertCalibrationBatch:
    if batch_size is not None and calib_batch_size > 1:
        selected_seqs = {int(i) for i in indices.tolist()}
        selected = []
        for chunk_i, batch in enumerate(batches):
            start = chunk_i * calib_batch_size
            end = min(start + calib_batch_size, batch_size)
            if any(seq in selected_seqs for seq in range(start, end)):
                selected.append(batch)
        if not selected:
            raise ValueError("expert batch subsample produced no chunks")
        return merge_expert_batches(selected)
    selected = [batches[int(i)] for i in indices if int(i) < len(batches)]
    if not selected:
        raise ValueError("expert batch subsample produced no chunks")
    return merge_expert_batches(selected)


def route_weighted_act_input(batch: ExpertCalibrationBatch | None) -> torch.Tensor | None:
    """Route-weighted expert token activations (AWQ act-scale stats only)."""
    if batch is None:
        return None
    weights = batch.top_k_weights.sum(dim=-1, keepdim=True)
    return batch.hidden_states * weights.to(batch.hidden_states.dtype)


def _act_scale(x: torch.Tensor) -> torch.Tensor:
    return x.abs().view(-1, x.shape[-1]).mean(0)


def blended_act_scale(full_inp: torch.Tensor, routed_inp: torch.Tensor | None) -> torch.Tensor:
    """Merge dense + routed activation stats for MoE AWQ scale search."""
    x_max = _act_scale(full_inp)
    if routed_inp is None or routed_inp.numel() == 0:
        return x_max
    routed_max = _act_scale(routed_inp)
    if routed_max.shape != x_max.shape:
        return x_max
    return torch.maximum(x_max, routed_max)


def make_expert_capture_hook(chunks: list[ExpertCalibrationBatch]):
    def hook(_module, inputs, _output):
        chunks.append(capture_expert_batch(inputs))

    return hook


def select_expert_hidden(
    batch: ExpertCalibrationBatch,
    expert_index: int,
    *,
    route_squared: bool = True,
) -> torch.Tensor | None:
    matches = batch.top_k_index == expert_index
    token_mask = matches.any(dim=-1)
    if not token_mask.any():
        return None
    hidden = batch.hidden_states[token_mask]
    if route_squared:
        weights = (batch.top_k_weights * matches).sum(dim=-1)[token_mask]
        hidden = hidden * weights.unsqueeze(-1).to(hidden.dtype)
    return hidden


def expert_down_inputs(
    expert_gate_up_weight: torch.Tensor,
    hidden: torch.Tensor,
    act_fn,
) -> torch.Tensor:
    gate, up = F.linear(hidden.to(expert_gate_up_weight.device), expert_gate_up_weight).chunk(
        2, dim=-1
    )
    return act_fn(gate) * up


def select_expert_down_input(
    batch: ExpertCalibrationBatch,
    expert_index: int,
    expert_gate_up_weight: torch.Tensor,
    act_fn,
    *,
    route_squared: bool = True,
) -> torch.Tensor | None:
    hidden = select_expert_hidden(
        batch, expert_index, route_squared=False
    )
    if hidden is None:
        return None
    middle = expert_down_inputs(expert_gate_up_weight, hidden, act_fn)
    if route_squared:
        matches = batch.top_k_index == expert_index
        token_mask = matches.any(dim=-1)
        weights = (batch.top_k_weights * matches).sum(dim=-1)[token_mask]
        middle = middle * weights.unsqueeze(-1).to(device=middle.device, dtype=middle.dtype)
    return middle.cpu()


def expert_coverage(batch: ExpertCalibrationBatch, num_experts: int) -> dict[int, int]:
    counts: dict[int, int] = {}
    for expert_index in range(num_experts):
        matches = batch.top_k_index == expert_index
        counts[expert_index] = int(matches.any(dim=-1).sum().item())
    hit = sum(1 for count in counts.values() if count > 0)
    return {"per_expert": counts, "experts_hit": hit, "num_experts": num_experts}


def log_expert_coverage(batch: ExpertCalibrationBatch, num_experts: int, *, prefix: str = "") -> None:
    stats = expert_coverage(batch, num_experts)
    print(
        f" * {prefix}MoE calib: {stats['experts_hit']}/{num_experts} experts with tokens "
        f"({batch.hidden_states.shape[0]} routed tokens)"
    )


def resolve_awq_moe_max_experts(num_experts: int) -> int | None:
    env = os.environ.get("AWQ_MOE_MAX_EXPERTS")
    if env:
        return min(num_experts, max(1, int(env)))
    return None


def experts_for_scale_search(
    batch: ExpertCalibrationBatch, num_experts: int, max_experts: int | None = None
) -> list[int]:
    stats = expert_coverage(batch, num_experts)["per_expert"]
    ranked = sorted(
        ((idx, count) for idx, count in stats.items() if count > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    if max_experts is not None:
        ranked = ranked[:max_experts]
    return [idx for idx, _count in ranked]
