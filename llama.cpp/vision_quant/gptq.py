"""Block-sequential GPTQ for Qwen3.5 vision Linear weights."""

from __future__ import annotations

import gc
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn

from llm_quant.gptq.formats import format_for_name
from llm_quant.gptq.hessian import GPTQCholeskyFailed, GPTQQuantizer
from llm_quant.gptq.q8_0_64 import (
    dequantize_with_scales,
    find_scales,
    quantize_with_scales,
)

from .calibration import (
    CalibrationResult,
    extract_vision_features,
    move_batch,
)
from .config import PTQ4ViTWeightConfig
from .methods.ptq4vit import (
    PTQ4ViTWeightMethod,
    classify_qwen_weight,
    pad_vision_linear_weight,
)
from .objectives import FeatureReconstructionObjective


@dataclass(frozen=True)
class VisionGPTQConfig:
    """Calibration and solver settings for the strict Vision W8A8 format."""

    format_name: str = "Q8_0_64"
    lazy_block_size: int = 128
    damp_percent: float = 0.01
    max_tokens_per_image: int = 4096
    hessian_input: str = "a8"
    normalize_per_image: bool = True
    scale_dtype: str = "fp16"
    fallback_dtype: str = "bf16"
    pad: bool = False

    def __post_init__(self) -> None:
        if self.format_name not in {"Q4_0_64", "Q8_0_64"}:
            raise ValueError("format_name must be Q4_0_64 or Q8_0_64")
        if self.lazy_block_size <= 0 or self.lazy_block_size % 64:
            raise ValueError("lazy_block_size must be a positive multiple of 64")
        if self.damp_percent < 0:
            raise ValueError("damp_percent must be non-negative")
        if self.max_tokens_per_image <= 0:
            raise ValueError("max_tokens_per_image must be positive")
        if self.hessian_input not in {"bf16", "a8"}:
            raise ValueError("hessian_input must be bf16 or a8")
        if self.scale_dtype not in {"fp16", "bf16"}:
            raise ValueError("scale_dtype must be fp16 or bf16")
        if self.format_name == "Q4_0_64" and self.scale_dtype != "bf16":
            raise ValueError("analysis-only Q4_0_64 GPTQ requires bf16 scales")
        if self.fallback_dtype not in {"f16", "bf16", "f32"}:
            raise ValueError("fallback_dtype must be f16, bf16 or f32")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _StopGroupForward(Exception):
    pass


class VisionGPTQRunner:
    """Quantize deployable Vision Linear modules block by block.

    Only the Hessians for one Transformer block are resident at a time. Each
    later block observes already-quantized upstream blocks. A stop hook avoids
    evaluating layers after the group currently being calibrated.
    """

    def __init__(
        self,
        model: nn.Module,
        config: VisionGPTQConfig,
        *,
        source_prefix: str = "model.visual.",
        forward_fn: Callable[[nn.Module, dict[str, torch.Tensor]], Any] | None = None,
        output_extractor: Callable[[Any], torch.Tensor] = extract_vision_features,
    ) -> None:
        self.model = model
        self.config = config
        self.source_prefix = source_prefix
        self.forward_fn = forward_fn or self._default_forward
        self.output_extractor = output_extractor
        self.objective = FeatureReconstructionObjective()
        self.target_method = PTQ4ViTWeightMethod(
            PTQ4ViTWeightConfig(
                metric="mse",
                block_size=64,
                scale_dtype=self.config.scale_dtype,
                fallback_dtype=self.config.fallback_dtype,
                pad=self.config.pad,
            )
        )
        self.block_format = format_for_name(
            self.config.format_name, scale_dtype=self.config.scale_dtype
        )

    @staticmethod
    def _default_forward(
        model: nn.Module, batch: dict[str, torch.Tensor]
    ) -> Any:
        return model(
            hidden_states=batch["pixel_values"],
            grid_thw=batch["image_grid_thw"],
        )

    def _device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @torch.no_grad()
    def _collect_teachers(
        self, batches: Sequence[dict[str, torch.Tensor]]
    ) -> list[torch.Tensor]:
        device = self._device()
        self.model.eval()
        return [
            self.output_extractor(
                self.forward_fn(self.model, move_batch(batch, device))
            )
            .detach()
            .cpu()
            for batch in batches
        ]

    def _hessian_rows(self, value: torch.Tensor) -> torch.Tensor:
        rows = value.detach().reshape(-1, value.shape[-1]).to(torch.float32)
        limit = self.config.max_tokens_per_image
        if rows.shape[0] > limit:
            indices = torch.linspace(
                0,
                rows.shape[0] - 1,
                steps=limit,
                device=rows.device,
            ).round().to(torch.long)
            rows = rows.index_select(0, indices)
        if self.config.hessian_input == "a8":
            grouped = rows.reshape(rows.shape[0], -1, 64)
            _scale_f32, scales = find_scales(
                grouped, scale_dtype=self.config.scale_dtype
            )
            codes = quantize_with_scales(
                grouped, scales, scale_dtype=self.config.scale_dtype
            )
            rows = dequantize_with_scales(
                codes, scales, scale_dtype=self.config.scale_dtype
            ).reshape_as(rows)
        if self.config.normalize_per_image:
            rows = rows / math.sqrt(rows.shape[0])
        return rows

    @torch.no_grad()
    def _evaluate(
        self,
        batches: Sequence[dict[str, torch.Tensor]],
        teachers: Sequence[torch.Tensor],
    ):
        device = self._device()
        predictions = []
        references = []
        for batch, teacher in zip(batches, teachers):
            prediction = self.output_extractor(
                self.forward_fn(self.model, move_batch(batch, device))
            )
            predictions.append(
                prediction.detach().cpu().reshape(-1, prediction.shape[-1])
            )
            references.append(teacher.reshape(-1, teacher.shape[-1]))
        return self.objective.metrics(
            torch.cat(predictions, dim=0),
            torch.cat(references, dim=0),
        )

    def _skipped_tensors(self) -> list[dict[str, Any]]:
        skipped = []
        for name, tensor in self.model.state_dict().items():
            decision = classify_qwen_weight(
                name,
                tensor,
                block_size=64,
                fallback_dtype=self.config.fallback_dtype,
                pad=self.config.pad,
            )
            if name.endswith(("weight", "bias")) and not decision.quantize:
                skipped.append(
                    {
                        "source_name": f"{self.source_prefix}{name}",
                        "shape": list(tensor.shape),
                        "target_dtype": decision.target_dtype,
                        "reason": decision.reason,
                        "role": decision.role,
                    }
                )
        return skipped

    def _target_groups(
        self, targets: dict[str, nn.Linear]
    ) -> list[tuple[str, nn.Module, list[tuple[str, nn.Linear]]]]:
        modules = dict(self.model.named_modules())
        grouped: dict[str, list[tuple[str, nn.Linear]]] = {}
        for name, module in targets.items():
            parts = name.split(".")
            if len(parts) >= 3 and parts[0] == "blocks" and parts[1].isdigit():
                group_name = ".".join(parts[:2])
            elif parts and parts[0] == "merger":
                group_name = "merger"
            else:
                group_name = name
            grouped.setdefault(group_name, []).append((name, module))
        return [
            (group_name, modules[group_name], entries)
            for group_name, entries in grouped.items()
        ]

    def _temporarily_pad_targets(
        self, targets: dict[str, nn.Linear]
    ) -> tuple[dict[str, tuple[nn.Parameter, int]], list[Any]]:
        """Install padded weights and input hooks for unaligned GPTQ targets."""
        originals: dict[str, tuple[nn.Parameter, int]] = {}
        hooks: list[Any] = []
        if not self.config.pad:
            return originals, hooks
        try:
            for name, module in targets.items():
                width = module.in_features
                if width % self.block_format.group_size == 0:
                    continue
                original_parameter = module.weight
                padded_weight = pad_vision_linear_weight(
                    original_parameter,
                    block_size=self.block_format.group_size,
                )
                originals[name] = (original_parameter, width)
                module.weight = nn.Parameter(
                    padded_weight, requires_grad=original_parameter.requires_grad
                )
                module.in_features = padded_weight.shape[-1]
                padding = padded_weight.shape[-1] - width

                def pad_input(
                    _module: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    *,
                    target_name: str = name,
                    original_width: int = width,
                    padded_width: int = padded_weight.shape[-1],
                    pad_width: int = padding,
                ) -> tuple[torch.Tensor, ...]:
                    if not inputs or not isinstance(inputs[0], torch.Tensor):
                        raise TypeError(
                            f"{target_name} did not receive a tensor input"
                        )
                    value = inputs[0]
                    if value.shape[-1] == original_width:
                        value = torch.nn.functional.pad(value, (0, pad_width))
                    elif value.shape[-1] != padded_width:
                        raise ValueError(
                            f"{target_name} received input width {value.shape[-1]}, "
                            f"expected {original_width} or {padded_width}"
                        )
                    return (value, *inputs[1:])

                hooks.append(module.register_forward_pre_hook(pad_input))
        except Exception:
            for hook in hooks:
                hook.remove()
            self._restore_padded_targets(targets, originals)
            raise
        return originals, hooks

    @staticmethod
    def _restore_padded_targets(
        targets: dict[str, nn.Linear],
        originals: dict[str, tuple[nn.Parameter, int]],
    ) -> None:
        for name, (parameter, in_features) in originals.items():
            module = targets[name]
            module.weight = parameter
            module.in_features = in_features

    def calibrate(
        self, batches: Iterable[dict[str, torch.Tensor]]
    ) -> CalibrationResult:
        materialized = list(batches)
        if not materialized:
            raise ValueError("GPTQ calibration requires at least one image")
        teachers = self._collect_teachers(materialized)
        targets = self.target_method.target_modules(self.model)
        if not targets:
            raise ValueError("no Qwen vision group-64 GPTQ targets found")

        originals = {
            name: module.weight.detach().clone()
            for name, module in targets.items()
        }
        logical_shapes = {
            name: list(module.weight.shape) for name, module in targets.items()
        }
        quantized_weights: dict[str, torch.Tensor] = {}
        scales: dict[str, torch.Tensor] = {}
        tensor_stats: list[dict[str, Any]] = []
        device = self._device()
        padded_originals: dict[str, tuple[nn.Parameter, int]] = {}
        padding_hooks: list[Any] = []

        try:
            padded_originals, padding_hooks = self._temporarily_pad_targets(targets)
            groups = self._target_groups(targets)
            for group_index, (group_name, owner, entries) in enumerate(
                groups, start=1
            ):
                print(
                    f"GPTQ group {group_index}/{len(groups)} {group_name}",
                    flush=True,
                )
                quantizers = {
                    name: GPTQQuantizer(
                        module,
                        block_format=self.block_format,
                        name=name,
                    )
                    for name, module in entries
                }
                observed_images = {name: 0 for name, _module in entries}
                hooks = []

                def make_capture(
                    target_name: str,
                    quantizer: GPTQQuantizer,
                ):
                    def capture_input(
                        _module: nn.Module,
                        inputs: tuple[torch.Tensor, ...],
                    ) -> None:
                        if not inputs or not isinstance(inputs[0], torch.Tensor):
                            raise TypeError(
                                f"{target_name} did not receive a tensor input"
                            )
                        quantizer.add_batch(self._hessian_rows(inputs[0]))
                        observed_images[target_name] += 1

                    return capture_input

                for name, module in entries:
                    hooks.append(
                        module.register_forward_pre_hook(
                            make_capture(name, quantizers[name])
                        )
                    )

                def stop_after_group(
                    _module: nn.Module,
                    _inputs: tuple[torch.Tensor, ...],
                    _output: Any,
                ) -> None:
                    raise _StopGroupForward

                hooks.append(owner.register_forward_hook(stop_after_group))
                try:
                    with torch.no_grad():
                        for batch in materialized:
                            try:
                                self.forward_fn(
                                    self.model, move_batch(batch, device)
                                )
                            except _StopGroupForward:
                                pass
                finally:
                    for hook in hooks:
                        hook.remove()

                for name, module in entries:
                    quantizer = quantizers[name]
                    try:
                        result = quantizer.fasterquant(
                            lazy_block_size=self.config.lazy_block_size,
                            damp_percent=self.config.damp_percent,
                        )
                    except GPTQCholeskyFailed as error:
                        result = quantizer.basic_quantization_fallback(reason=str(error))

                    source_name = f"{self.source_prefix}{name}.weight"
                    decision = classify_qwen_weight(
                        f"{name}.weight",
                        originals[name],
                        block_size=64,
                        fallback_dtype=self.config.fallback_dtype,
                        pad=self.config.pad,
                    )
                    quantized_weights[source_name] = result.dequant.detach().cpu()
                    scales[source_name] = result.scales.detach().cpu()
                    fixed_blocks = int(result.fixed_point.sum().item())
                    total_blocks = result.fixed_point.numel()
                    tensor_stats.append(
                        {
                            "name": name,
                            "group": group_name,
                            "source_name": source_name,
                            "shape": logical_shapes[name],
                            "target_dtype": self.config.format_name,
                            "role": decision.role,
                            "method": result.method,
                            "fallback_reason": result.fallback_reason,
                            "loss": result.loss,
                            "dead_columns": result.dead_columns,
                            "damp": result.damp,
                            "observed_images": observed_images[name],
                            "observed_rows": quantizer.n_tokens,
                            "fixed_point_blocks": fixed_blocks,
                            "total_blocks": total_blocks,
                        }
                    )
                del quantizers
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            objective_metrics = self._evaluate(materialized, teachers)
        finally:
            for hook in padding_hooks:
                hook.remove()
            self._restore_padded_targets(targets, padded_originals)
            with torch.no_grad():
                for name, original in originals.items():
                    if name not in padded_originals:
                        targets[name].weight.copy_(original)

        return CalibrationResult(
            weights=quantized_weights,
            scales=scales,
            formats={name: self.config.format_name for name in quantized_weights},
            tensor_stats=tensor_stats,
            skipped_tensors=self._skipped_tensors(),
            objective_metrics=objective_metrics,
        )
