"""Layer-sequential GPTQ runner for supported Qwen text towers."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
from tqdm import tqdm

from llm_quant.awq.utils.calib_data import get_calib_dataset
from llm_quant.targets import (
    ModelTargetPolicy,
    TargetPolicy,
    get_model_target_policy,
    select_layer_linears,
    validate_layer_routed_experts,
)

from .adapters import GPTQAdapter, QwenGPTQAdapter, get_model_adapter
from .expert_quant import (
    ExpertHessianWeighting,
    ExpertCalibrationBatch,
    capture_expert_batch,
    get_moe_routing_parent,
    get_routed_experts,
    is_kimi_modulelist_experts,
    is_routed_experts,
    quantize_kimi_modulelist_experts,
    quantize_routed_experts,
    register_kimi_moe_hooks,
)
from .formats import format_for_bits, format_for_name
from .scale import DEFAULT_SCALE_DTYPE, ScaleDType
from .hessian import GPTQCholeskyFailed, GPTQQuantizer, quantizer_class_for_format
from .sidecar import (
    SidecarShardWriter,
    restore_layer_tensors,
    target_descriptors,
)

CALIBRATION_SAMPLES = 128
CALIBRATION_SEQUENCE_LENGTH = 512


@dataclass
class _CalibrationBatch:
    hidden_states: torch.Tensor
    kwargs: dict[str, Any]


@dataclass(frozen=True)
class GPTQRunResult:
    tensor_data: dict[str, dict[str, Any]]
    layer_stats: list[dict[str, Any]]
    calibration_sequences: int
    fixed_point_ok: bool


class _StopForward(Exception):
    pass


def _move_tree(value: Any, device: torch.device | str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_tree(item, device) for item in value)
    if isinstance(value, list):
        return [_move_tree(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_tree(item, device) for key, item in value.items()}
    return value


def _move_layer(layer: nn.Module, device: torch.device | str) -> nn.Module:
    """Move a decoder layer while keeping Qwen4Exp's large PLE table on CPU."""

    ple = getattr(layer, "ple", None)
    ngram = getattr(ple, "ple_embedding", None)
    table = getattr(ngram, "ngram_embedding", None)
    if table is None:
        return layer.to(device)

    # The HF PLE forward gathers on the table's device and returns the small
    # result to the token device. Moving the full table with its layer can OOM.
    ngram.ngram_embedding = None
    try:
        layer.to(device)
    finally:
        ngram.ngram_embedding = table
    return layer


def _hidden_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"unsupported transformer layer output: {type(output).__name__}")


def _layer_destinations(
    adapter: GPTQAdapter,
    layer_index: int,
    named_linears: dict[str, nn.Linear],
    routed_experts: dict[str, nn.Module],
) -> dict[str, torch.Tensor]:
    prefix = f"{adapter.tensor_prefix}.{layer_index}"
    destinations = {
        f"{prefix}.{name}.weight": linear.weight
        for name, linear in named_linears.items()
    }
    for name, experts in routed_experts.items():
        if is_routed_experts(experts):
            destinations[f"{prefix}.{name}.gate_up_proj"] = experts.gate_up_proj
            destinations[f"{prefix}.{name}.down_proj"] = experts.down_proj
        elif is_kimi_modulelist_experts(experts):
            expert_prefix = f"{prefix}.{name}"
            for expert_index, expert in enumerate(experts):
                for weight_name in ("w1", "w2", "w3"):
                    linear = getattr(expert, weight_name)
                    destinations[
                        f"{expert_prefix}.{expert_index}.{weight_name}.weight"
                    ] = linear.weight
        else:
            raise TypeError(
                f"unsupported routed expert module at {prefix}.{name}"
            )
    return destinations


@torch.no_grad()
def _propagate_layer(
    layer: nn.Module,
    batches: list[_CalibrationBatch],
    target_device: torch.device,
) -> list[_CalibrationBatch]:
    next_batches: list[_CalibrationBatch] = []
    for batch in batches:
        output = _hidden_output(
            layer(
                batch.hidden_states.to(target_device),
                **_move_tree(batch.kwargs, target_device),
            )
        )
        next_batches.append(
            _CalibrationBatch(
                hidden_states=output.detach().cpu(),
                kwargs=batch.kwargs,
            )
        )
    return next_batches


def _stats_fixed_point_ok(stats: dict[str, Any]) -> bool:
    groups = list(stats.get("linears", {}).values())
    for routed in stats.get("routed_experts", {}).values():
        for expert in routed.get("experts", []):
            groups.extend(
                value for key, value in expert.items() if key != "expert"
            )
    return all(
        item.get("fixed_point_blocks") == item.get("total_blocks")
        for item in groups
    )


@torch.no_grad()
def _capture_first_layer_inputs(
    adapter: GPTQAdapter,
    tokenizer: Any,
    *,
    device: torch.device,
    calib_data: str = "pileval",
    n_samples: int = CALIBRATION_SAMPLES,
    block_size: int = CALIBRATION_SEQUENCE_LENGTH,
    capture_only: bool = False,
) -> list[_CalibrationBatch]:
    layers = adapter.layers
    samples = get_calib_dataset(
        data=calib_data,
        tokenizer=tokenizer,
        n_samples=n_samples,
        block_size=block_size,
        exact_blocks=True,
    )
    if len(samples) != n_samples:
        raise RuntimeError(
            f"calibration loader returned {len(samples)} sequences, "
            f"expected {n_samples}"
        )

    captured: list[_CalibrationBatch] = []
    original = layers[0]

    class Catcher(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.module = module

        def forward(self, inp: torch.Tensor, **kwargs: Any) -> None:
            captured.append(
                _CalibrationBatch(
                    hidden_states=inp.detach().cpu(),
                    kwargs=_move_tree(kwargs, "cpu"),
                )
            )
            raise _StopForward

    if not capture_only:
        layers[0] = _move_layer(original, device)
    adapter.move_text_inputs(device)
    layers[0] = Catcher(layers[0] if not capture_only else nn.Identity())
    try:
        for sample in samples:
            try:
                adapter.forward_text(sample.to(device))
            except _StopForward:
                pass
    finally:
        layers[0] = original if capture_only else _move_layer(layers[0].module, "cpu")
        adapter.move_text_inputs("cpu")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return captured


@torch.no_grad()
def run_gptq(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: str | torch.device = "cuda",
    packed_only: bool = False,
    sidecar_writer: SidecarShardWriter | None = None,
    keep_tensor_data: bool = True,
    max_layers: int | None = None,
    target_policy: TargetPolicy | None = None,
    expert_hessian_weighting: ExpertHessianWeighting = "route_squared",
    bits: int = 4,
    format_name: str | None = None,
    scale_dtype: ScaleDType = DEFAULT_SCALE_DTYPE,
    calib_data: str = "pileval",
    n_samples: int = CALIBRATION_SAMPLES,
    seq_len: int = CALIBRATION_SEQUENCE_LENGTH,
    layer_loader: Callable[[int], nn.Module] | None = None,
) -> GPTQRunResult:
    """Quantize supported Qwen text towers in place with W4A8 or W8A8/G64."""

    if expert_hessian_weighting not in {"none", "route_squared"}:
        raise ValueError(
            f"unsupported expert Hessian weighting: "
            f"{expert_hessian_weighting}"
        )
    block_format = (
        format_for_name(format_name, scale_dtype=scale_dtype)
        if format_name
        else format_for_bits(bits, scale_dtype=scale_dtype)
    )
    quantizer_class = quantizer_class_for_format(block_format)
    bits = block_format.bits
    if (
        sidecar_writer is not None
        and sidecar_writer.format_name != block_format.name
    ):
        raise ValueError(
            f"GPTQ format {block_format.name} requires a matching sidecar, "
            f"got {sidecar_writer.format_name}"
        )
    if (
        sidecar_writer is not None
        and sidecar_writer.scale_dtype != block_format.scale_dtype
    ):
        raise ValueError(
            "GPTQ sidecar scale dtype mismatch: "
            f"expected {block_format.scale_dtype}, "
            f"got {sidecar_writer.scale_dtype}"
        )
    adapter = get_model_adapter(model)
    indexer_format = format_for_name("Q8_0_64", scale_dtype=scale_dtype)
    policy = target_policy or get_model_target_policy(
        adapter.model_family,
        adapter.text_config,
    )
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    cache_configs = adapter.set_use_cache(False)

    batches = _capture_first_layer_inputs(
        adapter,
        tokenizer,
        device=target_device,
        calib_data=calib_data,
        n_samples=n_samples,
        block_size=seq_len,
        capture_only=layer_loader is not None,
    )
    layers = adapter.layers
    tensor_data: dict[str, dict[str, Any]] = {}
    layer_stats: list[dict[str, Any]] = []
    fixed_point_ok = True

    try:
        selected_layers = layers if max_layers is None else layers[:max_layers]
        pbar = tqdm(
            enumerate(selected_layers),
            total=len(selected_layers),
            desc="GPTQ",
            unit="layer",
        )
        for layer_index, layer in pbar:
            unloaded_layer = layer
            if layer_loader is not None:
                layer = layer_loader(layer_index)
                layers[layer_index] = layer
            layer = _move_layer(layer, target_device)
            named_linears = select_layer_linears(policy, layer, layer_index)
            routed_experts = get_routed_experts(layer)
            validate_layer_routed_experts(
                policy, layer_index, set(routed_experts)
            )
            destinations = _layer_destinations(
                adapter, layer_index, named_linears, routed_experts
            )

            if sidecar_writer is not None and sidecar_writer.has_layer(layer_index):
                entries, current_stats = sidecar_writer.load_layer(
                    layer_index,
                    target_descriptors(destinations, block_format),
                )
                restore_layer_tensors(entries, destinations, block_format)
                batches = _propagate_layer(layer, batches, target_device)
                layer_stats.append(current_stats)
                fixed_point_ok = (
                    fixed_point_ok and _stats_fixed_point_ok(current_stats)
                )
                layers[layer_index] = (unloaded_layer if layer_loader is not None
                                       else _move_layer(layer, "cpu"))
                del layer, destinations, entries, named_linears, routed_experts
                gc.collect()
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()
                continue

            quantizers = {}
            for name, linear in named_linears.items():
                selected_format = (
                    indexer_format if name.endswith("self_attn.indexer.index_qk_proj")
                    else block_format
                )
                selected_quantizer = (
                    quantizer_class_for_format(selected_format)
                    if selected_format != block_format else quantizer_class
                )
                quantizers[name] = selected_quantizer(
                    linear,
                    name=f"{adapter.tensor_prefix}.{layer_index}.{name}.weight",
                    scale_dtype=selected_format.scale_dtype,
                )
            expert_batches: dict[str, list[ExpertCalibrationBatch]] = {
                name: [] for name in routed_experts
            }
            handles = []
            for name, linear in named_linears.items():
                quantizer = quantizers[name]

                def add_batch(
                    _module: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    _output: torch.Tensor,
                    *,
                    target: GPTQQuantizer = quantizer,
                ) -> None:
                    target.add_batch(inputs[0])

                handles.append(linear.register_forward_hook(add_batch))

            for name, experts in routed_experts.items():
                captured = expert_batches[name]
                if is_routed_experts(experts):

                    def add_expert_batch(
                        _module: nn.Module,
                        inputs: tuple[Any, ...],
                        _output: torch.Tensor,
                        *,
                        target: list[ExpertCalibrationBatch] = captured,
                    ) -> None:
                        target.append(capture_expert_batch(inputs))

                    handles.append(experts.register_forward_hook(add_expert_batch))
                elif is_kimi_modulelist_experts(experts):
                    moe_block = get_moe_routing_parent(layer, name)
                    if moe_block is None:
                        raise RuntimeError(
                            f"could not locate Kimi MoE routing parent for {name}"
                        )
                    handles.extend(
                        register_kimi_moe_hooks(moe_block, captured)
                    )
                else:
                    raise TypeError(
                        f"unsupported routed expert module at layer {layer_index}.{name}"
                    )

            try:
                for batch in batches:
                    layer(
                        batch.hidden_states.to(target_device),
                        **_move_tree(batch.kwargs, target_device),
                    )
            finally:
                for handle in handles:
                    handle.remove()

            current_stats: dict[str, Any] = {
                "layer": layer_index,
                "linears": {},
            }
            layer_tensor_data: dict[str, dict[str, Any]] = {}
            for name, quantizer in quantizers.items():
                try:
                    result = quantizer.fasterquant(
                        lazy_block_size=128, damp_percent=0.01
                    )
                except GPTQCholeskyFailed as exc:
                    print(
                        f"* WARNING: {exc}; falling back to basic-quantization for this tensor"
                    )
                    result = quantizer.basic_quantization_fallback(reason="cholesky_failed")
                full_name = (
                    f"{adapter.tensor_prefix}.{layer_index}.{name}.weight"
                )
                entry: dict[str, Any] = {
                    "packed": result.packed.cpu(),
                    "shape": list(result.codes.shape),
                    "method": result.method,
                }
                if name.endswith("self_attn.indexer.index_qk_proj") and indexer_format != block_format:
                    entry["format"] = indexer_format.name
                if not packed_only:
                    entry["codes"] = result.codes.cpu()
                    entry["scales"] = result.scales.cpu()
                layer_tensor_data[full_name] = entry
                passed = int(result.fixed_point.sum().item())
                total = result.fixed_point.numel()
                fixed_point_ok = fixed_point_ok and passed == total
                current_stats["linears"][name] = {
                    "shape": list(result.codes.shape),
                    "loss": result.loss,
                    "dead_columns": result.dead_columns,
                    "damp": result.damp,
                    "method": result.method,
                    "fallback_reason": result.fallback_reason,
                    "fixed_point_blocks": passed,
                    "total_blocks": total,
                }
                quantizer.free()

            current_stats["routed_experts"] = {}
            for name, experts in routed_experts.items():
                tensor_prefix = f"{adapter.tensor_prefix}.{layer_index}.{name}"
                if is_routed_experts(experts):
                    result = quantize_routed_experts(
                        experts,
                        expert_batches[name],
                        tensor_prefix=tensor_prefix,
                        lazy_block_size=128,
                        damp_percent=0.01,
                        packed_only=packed_only,
                        hessian_weighting=expert_hessian_weighting,
                        format_name=block_format.name,
                        scale_dtype=block_format.scale_dtype,
                    )
                elif is_kimi_modulelist_experts(experts):
                    moe_block = get_moe_routing_parent(layer, name)
                    if moe_block is None:
                        raise RuntimeError(
                            f"could not locate Kimi MoE routing parent for {name}"
                        )
                    act_fn = getattr(
                        experts[0],
                        "act_fn",
                        getattr(moe_block, "act_fn", None),
                    )
                    if act_fn is None:
                        from transformers.activations import ACT2FN

                        act_fn = ACT2FN[
                            str(getattr(adapter.text_config, "hidden_act", "silu"))
                        ]
                    result = quantize_kimi_modulelist_experts(
                        experts,
                        expert_batches[name],
                        tensor_prefix=tensor_prefix,
                        act_fn=act_fn,
                        lazy_block_size=128,
                        damp_percent=0.01,
                        packed_only=packed_only,
                        hessian_weighting=expert_hessian_weighting,
                        format_name=block_format.name,
                        scale_dtype=block_format.scale_dtype,
                    )
                else:
                    raise TypeError(
                        f"unsupported routed expert module at layer {layer_index}.{name}"
                    )
                layer_tensor_data.update(result.tensor_data)
                fixed_point_ok = fixed_point_ok and result.fixed_point_ok
                current_stats["routed_experts"][name] = result.stats

            batches = _propagate_layer(layer, batches, target_device)
            layer_stats.append(current_stats)
            linear_stats = current_stats.get("linears", {})
            if linear_stats:
                passed = sum(s["fixed_point_blocks"] for s in linear_stats.values())
                total = sum(s["total_blocks"] for s in linear_stats.values())
                pbar.set_postfix(fixed_point=f"{passed}/{total}")
            if sidecar_writer is not None:
                sidecar_writer.write_layer(
                    layer_index, layer_tensor_data, current_stats
                )
            if keep_tensor_data:
                tensor_data.update(layer_tensor_data)
            layers[layer_index] = (unloaded_layer if layer_loader is not None
                                   else _move_layer(layer, "cpu"))
            del quantizers, layer, layer_tensor_data, named_linears, routed_experts
            del destinations, expert_batches, handles
            gc.collect()
            if target_device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        for config, original_value in cache_configs:
            config.use_cache = original_value

    return GPTQRunResult(
        tensor_data=tensor_data,
        layer_stats=layer_stats,
        calibration_sequences=len(batches),
        fixed_point_ok=fixed_point_ok,
    )
