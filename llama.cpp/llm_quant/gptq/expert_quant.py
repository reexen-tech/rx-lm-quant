"""Serial GPTQ for routed expert weights stored as 3D parameters."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .formats import format_for_bits, format_for_name
from .hessian import GPTQCholeskyFailed, GPTQResult, quantizer_class_for_format
from .scale import DEFAULT_SCALE_DTYPE, ScaleDType

ExpertHessianWeighting = Literal["none", "route_squared"]


@dataclass(frozen=True)
class ExpertCalibrationBatch:
    hidden_states: torch.Tensor
    top_k_index: torch.Tensor
    top_k_weights: torch.Tensor


@dataclass(frozen=True)
class ExpertQuantResult:
    tensor_data: dict[str, dict[str, Any]]
    stats: dict[str, Any]
    fixed_point_ok: bool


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


def is_kimi_modulelist_experts(module: nn.Module) -> bool:
    if not isinstance(module, nn.ModuleList) or not module:
        return False
    first = module[0]
    return all(
        isinstance(getattr(first, name, None), nn.Linear)
        for name in ("w1", "w2", "w3")
    )


def get_routed_experts(module: nn.Module) -> dict[str, nn.Module]:
    fused = {
        name: child
        for name, child in module.named_modules()
        if name and is_routed_experts(child)
    }
    if fused:
        return fused
    for name, child in module.named_modules():
        if name.endswith(".experts") and is_kimi_modulelist_experts(child):
            return {name: child}
    return {}


def get_moe_routing_parent(layer: nn.Module, expert_path: str) -> nn.Module | None:
    parent_path = expert_path.rsplit(".experts", 1)[0]
    if not parent_path:
        return None
    parent = layer
    for part in parent_path.split("."):
        parent = getattr(parent, part)
    if hasattr(parent, "gate"):
        return parent
    return None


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


def register_kimi_moe_hooks(
    moe_block: nn.Module,
    captured: list[ExpertCalibrationBatch],
) -> list[Any]:
    pending_hidden: list[torch.Tensor] = []

    def pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
        hidden_states = inputs[0]
        if isinstance(hidden_states, torch.Tensor):
            pending_hidden.append(hidden_states.detach())

    def gate_hook(
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        if not pending_hidden:
            raise RuntimeError("Kimi MoE gate hook fired without hidden states")
        hidden_states = pending_hidden.pop()
        top_k_index, top_k_weights = output
        captured.append(
            capture_expert_batch((hidden_states, top_k_index, top_k_weights))
        )

    return [
        moe_block.register_forward_pre_hook(pre_hook),
        moe_block.gate.register_forward_hook(gate_hook),
    ]


def _selected_inputs(
    batches: list[ExpertCalibrationBatch],
    expert_index: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    selected: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch in batches:
        matches = batch.top_k_index == expert_index
        token_mask = matches.any(dim=-1)
        if token_mask.any():
            weights = (batch.top_k_weights * matches).sum(dim=-1)
            selected.append(
                (
                    batch.hidden_states[token_mask].to(device),
                    weights[token_mask].to(device),
                )
            )
    return selected


def _temporary_linear(weight: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=False,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


def _result_stats(result: GPTQResult) -> dict[str, Any]:
    passed = int(result.fixed_point.sum().item())
    total = result.fixed_point.numel()
    return {
        "shape": list(result.codes.shape),
        "loss": result.loss,
        "dead_columns": result.dead_columns,
        "damp": result.damp,
        "method": result.method,
        "fallback_reason": result.fallback_reason,
        "fixed_point_blocks": passed,
        "total_blocks": total,
    }


@torch.no_grad()
def quantize_routed_experts(
    module: nn.Module,
    batches: list[ExpertCalibrationBatch],
    *,
    tensor_prefix: str,
    lazy_block_size: int = 128,
    damp_percent: float = 0.01,
    packed_only: bool = False,
    hessian_weighting: ExpertHessianWeighting = "route_squared",
    bits: int = 4,
    format_name: str | None = None,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> ExpertQuantResult:
    """Quantize one 3D expert collection with one live Hessian at a time."""

    if not is_routed_experts(module):
        raise TypeError("module does not expose supported 3D routed expert weights")
    if hessian_weighting not in {"none", "route_squared"}:
        raise ValueError(
            f"unsupported expert Hessian weighting: {hessian_weighting}"
        )
    block_format = (
        format_for_name(format_name, scale_dtype=scale_dtype)
        if format_name
        else format_for_bits(bits, scale_dtype=scale_dtype)
    )
    quantizer_class = quantizer_class_for_format(block_format)
    gate_up = module.gate_up_proj
    down = module.down_proj
    if gate_up.shape[0] != down.shape[0]:
        raise ValueError("gate_up_proj and down_proj expert counts differ")
    if gate_up.shape[1] != 2 * down.shape[2]:
        raise ValueError("gate_up_proj is not a fused gate/up tensor")
    if gate_up.shape[2] != down.shape[1]:
        raise ValueError("expert hidden dimensions do not match")

    gate_entries: dict[str, list[torch.Tensor]] = {
        "codes": [],
        "scales": [],
        "packed": [],
    }
    down_entries: dict[str, list[torch.Tensor]] = {
        "codes": [],
        "scales": [],
        "packed": [],
    }
    expert_stats: list[dict[str, Any]] = []
    fixed_point_ok = True
    device = gate_up.device

    for expert_index in range(gate_up.shape[0]):
        inputs = _selected_inputs(batches, expert_index, device)
        selected_tokens = sum(selected.shape[0] for selected, _ in inputs)
        original_gate_up = gate_up[expert_index].detach().clone()

        gate_layer = _temporary_linear(original_gate_up)
        gate_quantizer = quantizer_class(
            gate_layer,
            name=f"{tensor_prefix}.{expert_index}.gate_up_proj",
            scale_dtype=block_format.scale_dtype,
        )
        if selected_tokens == 0:
            gate_result = gate_quantizer.basic_quantization_fallback(
                reason="zero_calibration_samples"
            )
        else:
            for selected, routing_weight in inputs:
                weighted = selected
                if hessian_weighting == "route_squared":
                    weighted = selected * routing_weight.unsqueeze(-1).to(
                        selected.dtype
                    )
                gate_quantizer.add_batch(weighted)
            try:
                gate_result = gate_quantizer.fasterquant(
                    lazy_block_size=lazy_block_size, damp_percent=damp_percent
                )
            except GPTQCholeskyFailed as exc:
                print(f"* WARNING: {exc}; falling back to basic-quantization for this tensor")
                gate_result = gate_quantizer.basic_quantization_fallback(reason="cholesky_failed")
        gate_up[expert_index].copy_(gate_result.dequant.to(gate_up.dtype))
        gate_quantizer.free()
        del gate_quantizer, gate_layer

        down_layer = _temporary_linear(down[expert_index].detach())
        down_quantizer = quantizer_class(
            down_layer,
            name=f"{tensor_prefix}.{expert_index}.down_proj",
            scale_dtype=block_format.scale_dtype,
        )
        if selected_tokens == 0:
            down_result = down_quantizer.basic_quantization_fallback(
                reason="zero_calibration_samples"
            )
        else:
            for selected, routing_weight in inputs:
                # true_sequential=false: down calibration always uses the original
                # gate/up weight, not the just-quantized gate_up_proj slice.
                gate, up = F.linear(
                    selected.to(torch.float32), original_gate_up.to(torch.float32)
                ).chunk(2, dim=-1)
                middle = module.act_fn(gate) * up
                # SpinQuant R4: down weights absorbed H; calib inputs must match
                # the online Hadamard applied in the experts forward wrap.
                r4 = getattr(module, "_spinquant_r4", None)
                if r4 is not None:
                    from llm_quant.spinquant.hadamard import apply_hadamard_last_dim

                    middle = apply_hadamard_last_dim(middle, r4)
                if hessian_weighting == "route_squared":
                    middle = middle * routing_weight.unsqueeze(-1).to(middle.dtype)
                down_quantizer.add_batch(middle)
            try:
                down_result = down_quantizer.fasterquant(
                    lazy_block_size=lazy_block_size, damp_percent=damp_percent
                )
            except GPTQCholeskyFailed as exc:
                print(f"* WARNING: {exc}; falling back to basic-quantization for this tensor")
                down_result = down_quantizer.basic_quantization_fallback(reason="cholesky_failed")
        down[expert_index].copy_(down_result.dequant.to(down.dtype))
        down_quantizer.free()
        del down_quantizer, down_layer, original_gate_up, inputs

        for result in (gate_result, down_result):
            fixed_point_ok = fixed_point_ok and bool(result.fixed_point.all().item())
        expert_stats.append(
            {
                "expert": expert_index,
                "selected_tokens": selected_tokens,
                "gate_up_proj": _result_stats(gate_result),
                "down_proj": _result_stats(down_result),
            }
        )
        for destination, result in (
            (gate_entries, gate_result),
            (down_entries, down_result),
        ):
            destination["packed"].append(result.packed.cpu())
            if not packed_only:
                destination["codes"].append(result.codes.cpu())
                destination["scales"].append(result.scales.cpu())
        del gate_result, down_result
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tensor_data: dict[str, dict[str, Any]] = {}
    for suffix, entries, shape in (
        ("gate_up_proj", gate_entries, gate_up.shape),
        ("down_proj", down_entries, down.shape),
    ):
        output: dict[str, Any] = {
            "packed": torch.stack(entries["packed"]),
            "shape": list(shape),
            "method": "gptq",
        }
        if not packed_only:
            output["codes"] = torch.stack(entries["codes"])
            output["scales"] = torch.stack(entries["scales"])
        tensor_data[f"{tensor_prefix}.{suffix}"] = output
    return ExpertQuantResult(
        tensor_data=tensor_data,
        stats={"experts": expert_stats},
        fixed_point_ok=fixed_point_ok,
    )


@torch.no_grad()
def quantize_kimi_modulelist_experts(
    experts: nn.ModuleList,
    batches: list[ExpertCalibrationBatch],
    *,
    tensor_prefix: str,
    act_fn: Any,
    lazy_block_size: int = 128,
    damp_percent: float = 0.01,
    packed_only: bool = False,
    hessian_weighting: ExpertHessianWeighting = "route_squared",
    bits: int = 4,
    format_name: str | None = None,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
) -> ExpertQuantResult:
    """Quantize Kimi ModuleList experts (w1 gate, w3 up, w2 down)."""

    if not is_kimi_modulelist_experts(experts):
        raise TypeError("module is not a Kimi ModuleList expert collection")
    if hessian_weighting not in {"none", "route_squared"}:
        raise ValueError(
            f"unsupported expert Hessian weighting: {hessian_weighting}"
        )
    block_format = (
        format_for_name(format_name, scale_dtype=scale_dtype)
        if format_name
        else format_for_bits(bits, scale_dtype=scale_dtype)
    )
    quantizer_class = quantizer_class_for_format(block_format)

    tensor_data: dict[str, dict[str, Any]] = {}
    expert_stats: list[dict[str, Any]] = []
    fixed_point_ok = True

    for expert_index, expert in enumerate(experts):
        device = expert.w1.weight.device
        inputs = _selected_inputs(batches, expert_index, device)
        selected_tokens = sum(selected.shape[0] for selected, _ in inputs)
        original_w1 = expert.w1.weight.detach().clone()
        original_w3 = expert.w3.weight.detach().clone()
        expert_result: dict[str, Any] = {
            "expert": expert_index,
            "selected_tokens": selected_tokens,
        }

        for weight_name, linear, calibrate in (
            (
                "w1",
                expert.w1,
                lambda selected, _routing: selected,
            ),
            (
                "w3",
                expert.w3,
                lambda selected, _routing: selected,
            ),
        ):
            quantizer = quantizer_class(
                linear,
                name=f"{tensor_prefix}.{expert_index}.{weight_name}.weight",
                scale_dtype=block_format.scale_dtype,
            )
            if selected_tokens == 0:
                result = quantizer.basic_quantization_fallback(reason="zero_calibration_samples")
            else:
                for selected, routing_weight in inputs:
                    weighted = calibrate(selected, routing_weight)
                    if hessian_weighting == "route_squared":
                        weighted = weighted * routing_weight.unsqueeze(-1).to(
                            weighted.dtype
                        )
                    quantizer.add_batch(weighted)
                try:
                    result = quantizer.fasterquant(
                        lazy_block_size=lazy_block_size,
                        damp_percent=damp_percent,
                    )
                except GPTQCholeskyFailed as exc:
                    print(f"* WARNING: {exc}; falling back to basic-quantization for this tensor")
                    result = quantizer.basic_quantization_fallback(reason="cholesky_failed")
            linear.weight.copy_(result.dequant.to(linear.weight.dtype))
            quantizer.free()
            fixed_point_ok = fixed_point_ok and bool(result.fixed_point.all().item())
            expert_result[weight_name] = _result_stats(result)
            entry: dict[str, Any] = {
                "packed": result.packed.cpu(),
                "shape": list(result.codes.shape),
                "method": result.method,
            }
            if not packed_only:
                entry["codes"] = result.codes.cpu()
                entry["scales"] = result.scales.cpu()
            tensor_data[
                f"{tensor_prefix}.{expert_index}.{weight_name}.weight"
            ] = entry
            del quantizer, result

        down_quantizer = quantizer_class(
            expert.w2,
            name=f"{tensor_prefix}.{expert_index}.w2.weight",
            scale_dtype=block_format.scale_dtype,
        )
        if selected_tokens == 0:
            down_result = down_quantizer.basic_quantization_fallback(
                reason="zero_calibration_samples"
            )
        else:
            for selected, routing_weight in inputs:
                gate = F.linear(
                    selected.to(torch.float32), original_w1.to(torch.float32)
                )
                up = F.linear(
                    selected.to(torch.float32), original_w3.to(torch.float32)
                )
                middle = act_fn(gate) * up
                if hessian_weighting == "route_squared":
                    middle = middle * routing_weight.unsqueeze(-1).to(middle.dtype)
                down_quantizer.add_batch(middle)
            try:
                down_result = down_quantizer.fasterquant(
                    lazy_block_size=lazy_block_size,
                    damp_percent=damp_percent,
                )
            except GPTQCholeskyFailed as exc:
                print(f"* WARNING: {exc}; falling back to basic-quantization for this tensor")
                down_result = down_quantizer.basic_quantization_fallback(reason="cholesky_failed")
        expert.w2.weight.copy_(down_result.dequant.to(expert.w2.weight.dtype))
        down_quantizer.free()
        fixed_point_ok = fixed_point_ok and bool(down_result.fixed_point.all().item())
        expert_result["w2"] = _result_stats(down_result)
        down_entry: dict[str, Any] = {
            "packed": down_result.packed.cpu(),
            "shape": list(down_result.codes.shape),
            "method": down_result.method,
        }
        if not packed_only:
            down_entry["codes"] = down_result.codes.cpu()
            down_entry["scales"] = down_result.scales.cpu()
        tensor_data[f"{tensor_prefix}.{expert_index}.w2.weight"] = down_entry
        expert_stats.append(expert_result)
        del original_w1, original_w3, inputs, down_result
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return ExpertQuantResult(
        tensor_data=tensor_data,
        stats={"experts": expert_stats},
        fixed_point_ok=fixed_point_ok,
    )
