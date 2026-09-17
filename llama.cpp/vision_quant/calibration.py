"""Streaming calibration for variable-resolution Qwen vision inputs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn

from .config import CalibrationConfig
from .methods.ptq4vit import (
    PTQ4ViTWeightMethod,
)
from .objectives import (
    DecoderKLObjective,
    DecoderMetrics,
    FeatureMetrics,
    FeatureReconstructionObjective,
)
from .q8_0 import fake_quantize_dynamic_a8


def _as_token_matrix(value: torch.Tensor) -> torch.Tensor:
    if value.ndim < 2:
        raise ValueError(f"expected token matrix, got shape {tuple(value.shape)}")
    return value.reshape(-1, value.shape[-1])


@dataclass(frozen=True)
class CalibrationRecord:
    sample_id: str
    image: Path
    sha256: str | None = None
    prompt: str | None = None


@dataclass
class CalibrationResult:
    weights: dict[str, torch.Tensor]
    scales: dict[str, torch.Tensor]
    formats: dict[str, str]
    tensor_stats: list[dict[str, Any]]
    skipped_tensors: list[dict[str, Any]]
    objective_metrics: FeatureMetrics | DecoderMetrics

    @property
    def feature_metrics(self) -> FeatureMetrics:
        if not isinstance(self.objective_metrics, FeatureMetrics):
            raise TypeError("calibration result contains decoder metrics")
        return self.objective_metrics


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_calibration_manifest(
    path: str | Path,
    *,
    max_samples: int | None = None,
    verify_hashes: bool = True,
) -> list[CalibrationRecord]:
    """Load a deterministic JSONL image manifest."""

    manifest_path = Path(path).expanduser().resolve()
    records: list[CalibrationRecord] = []
    seen_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            sample_id = str(payload.get("id", "")).strip()
            image_value = payload.get("image")
            if not sample_id or not isinstance(image_value, str):
                raise ValueError(
                    f"invalid calibration record at {manifest_path}:{line_number}"
                )
            if sample_id in seen_ids:
                raise ValueError(f"duplicate calibration sample id: {sample_id}")
            image = Path(image_value).expanduser()
            if not image.is_absolute():
                image = manifest_path.parent / image
            image = image.resolve()
            if not image.is_file():
                raise FileNotFoundError(f"calibration image does not exist: {image}")
            expected_hash = payload.get("sha256")
            if expected_hash is not None and not isinstance(expected_hash, str):
                raise ValueError(f"invalid sha256 for calibration sample {sample_id}")
            if verify_hashes and expected_hash is not None:
                actual_hash = _sha256(image)
                if actual_hash != expected_hash:
                    raise ValueError(
                        f"calibration image hash mismatch for {sample_id}: "
                        f"{actual_hash} != {expected_hash}"
                    )
            prompt = payload.get("prompt")
            if prompt is not None and not isinstance(prompt, str):
                raise ValueError(f"invalid prompt for calibration sample {sample_id}")
            records.append(
                CalibrationRecord(
                    sample_id=sample_id,
                    image=image,
                    sha256=expected_hash,
                    prompt=prompt,
                )
            )
            seen_ids.add(sample_id)
            if max_samples is not None and len(records) >= max_samples:
                break
    if not records:
        raise ValueError(f"calibration manifest is empty: {manifest_path}")
    return records


def extract_vision_features(output: Any) -> torch.Tensor:
    """Extract the post-merger token features from a HF vision output."""

    if isinstance(output, torch.Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    if isinstance(output, (tuple, list)) and len(output) > 1:
        if isinstance(output[1], torch.Tensor):
            return output[1]
    raise TypeError("vision model output does not expose pooler_output")


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


class FeatureCalibrationRunner:
    """Calibrate each target independently while all other layers stay floating point."""

    def __init__(
        self,
        model: nn.Module,
        method: PTQ4ViTWeightMethod,
        config: CalibrationConfig,
        *,
        source_prefix: str = "model.visual.",
        forward_fn: Callable[[nn.Module, dict[str, torch.Tensor]], Any] | None = None,
        output_extractor: Callable[[Any], torch.Tensor] = extract_vision_features,
        objective: Any | None = None,
    ) -> None:
        self.model = model
        self.method = method
        self.config = config
        self.source_prefix = source_prefix
        self.forward_fn = forward_fn or self._default_forward
        self.output_extractor = output_extractor
        self.objective = objective or FeatureReconstructionObjective(
            cosine_weight=config.cosine_weight,
            relative_mse_weight=config.relative_mse_weight,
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
    def collect_teachers(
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

    def _collect_moments(
        self,
        name: str,
        module: nn.Linear,
        batches: Sequence[dict[str, torch.Tensor]],
        teachers: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = module.weight.device
        weight_name = f"{name}.weight"
        deployment_weight = self.method._deployment_weight(
            weight_name, module.weight
        )
        input_dim = deployment_weight.shape[-1]
        input_sum = torch.zeros(input_dim, dtype=torch.float64, device=device)
        grad_sum = torch.zeros(
            module.out_features, dtype=torch.float64, device=device
        )
        hessian_sum = torch.zeros((module.out_features, input_dim), dtype=torch.float32, device=device)
        token_count = 0
        captured_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        sampled_inputs_list: list[torch.Tensor] = []
        sampled_tokens = 0

        def capture_output(
            _module: nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            output.retain_grad()
            in_tensor = inputs[0].detach()
            if self.config.simulate_dynamic_act:
                in_tensor = fake_quantize_dynamic_a8(
                    in_tensor, scale_dtype=self.method.config.scale_dtype
                )
            captured_pairs.append((in_tensor, output))

        def pre_hook(
            _module: nn.Module,
            inputs: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, ...] | None:
            if self.config.simulate_dynamic_act and len(inputs) > 0 and isinstance(inputs[0], torch.Tensor):
                quant_in = fake_quantize_dynamic_a8(
                    inputs[0], scale_dtype=self.method.config.scale_dtype
                )
                return (quant_in,) + inputs[1:]
            return None

        forward_hook = module.register_forward_hook(capture_output)
        pre_forward_hook = module.register_forward_pre_hook(pre_hook)
        original_weight = module.weight.detach().clone()
        search_weight = self.method._deployment_weight(weight_name, original_weight)
        format_name = self.method._classify(weight_name, original_weight).target_dtype
        baseline_weight = self.method.fake_quantize(
            search_weight, format_name=format_name
        )
        try:
            with torch.no_grad():
                module.weight.copy_(baseline_weight[..., :module.in_features])
            for batch, teacher in zip(batches, teachers):
                self.model.zero_grad(set_to_none=True)
                captured_pairs.clear()
                prediction = self.output_extractor(
                    self.forward_fn(self.model, move_batch(batch, self._device()))
                )
                loss = self.objective(prediction, teacher)
                loss.backward()
                for captured_input, output in captured_pairs:
                    if (
                        output.grad is None
                        or token_count >= self.config.max_tokens_per_module
                    ):
                        continue
                    flat_input = captured_input.reshape(
                        -1, module.in_features
                    ).float()
                    flat_grad = output.grad.detach().reshape(
                        -1, module.out_features
                    ).float()
                    count = min(
                        flat_input.shape[0],
                        flat_grad.shape[0],
                        self.config.max_tokens_per_module - token_count,
                    )
                    flat_input = flat_input[:count]
                    flat_grad = flat_grad[:count]
                    if input_dim > module.in_features:
                        flat_input = torch.nn.functional.pad(
                            flat_input,
                            (0, input_dim - module.in_features),
                        )
                    input_sum.add_(flat_input.square().sum(dim=0, dtype=torch.float64))
                    grad_sum.add_(flat_grad.square().sum(dim=0, dtype=torch.float64))
                    hessian_sum.add_(
                        flat_grad.square().transpose(0, 1)
                        @ flat_input.square()
                    )
                    if (
                        self.method.config.metric == "joint"
                        and sampled_tokens < getattr(self.config, "sampled_tokens_for_search", 2048)
                    ):
                        needed = getattr(self.config, "sampled_tokens_for_search", 2048) - sampled_tokens
                        sampled_inputs_list.append(flat_input[:needed].detach().cpu())
                        sampled_tokens += min(flat_input.shape[0], needed)
                    token_count += count
        finally:
            forward_hook.remove()
            pre_forward_hook.remove()
            with torch.no_grad():
                module.weight.copy_(original_weight)
            self.model.zero_grad(set_to_none=True)

        if token_count == 0:
            raise RuntimeError("calibration hooks did not observe inputs and gradients")
        sampled_inputs_tensor = (
            torch.cat(sampled_inputs_list, dim=0).to(device)
            if sampled_inputs_list
            else None
        )
        return (
            (input_sum / token_count).float(),
            (grad_sum / token_count).float(),
            hessian_sum / token_count,
            sampled_inputs_tensor,
        )

    @torch.no_grad()
    def _evaluate(
        self,
        batches: Sequence[dict[str, torch.Tensor]],
        teachers: Sequence[torch.Tensor],
    ) -> FeatureMetrics:
        predictions = []
        references = []
        for batch, teacher in zip(batches, teachers):
            predictions.append(
                _as_token_matrix(
                    self.output_extractor(
                        self.forward_fn(
                            self.model, move_batch(batch, self._device())
                        )
                    )
                    .detach()
                    .cpu()
                )
            )
            references.append(_as_token_matrix(teacher.detach().cpu()))
        return self.objective.metrics(
            torch.cat(predictions, dim=0), torch.cat(references, dim=0)
        )

    def calibrate(
        self, batches: Iterable[dict[str, torch.Tensor]]
    ) -> CalibrationResult:
        materialized = list(batches)
        if not materialized:
            raise ValueError("calibration requires at least one batch")
        teachers = self.collect_teachers(materialized)
        targets = self.method.target_modules(self.model)
        if not targets:
            raise ValueError("no Qwen vision Q8 targets found")

        quantized_weights: dict[str, torch.Tensor] = {}
        scales: dict[str, torch.Tensor] = {}
        formats: dict[str, str] = {}
        tensor_stats: list[dict[str, Any]] = []
        originals: dict[str, torch.Tensor] = {
            name: module.weight.detach().clone()
            for name, module in targets.items()
        }
        try:
            for index, (name, module) in enumerate(targets.items(), start=1):
                print(f"calibrating {index}/{len(targets)} {name}", flush=True)
                input_moment, grad_moment, weight_hessian, sampled_inputs = self._collect_moments(
                    name, module, materialized, teachers
                )
                result, stats = self.method.quantize(
                    name,
                    module,
                    input_second_moment=input_moment,
                    output_grad_second_moment=grad_moment,
                    weight_hessian=weight_hessian,
                    sampled_inputs=sampled_inputs,
                )
                source_name = f"{self.source_prefix}{name}.weight"
                quantized_weights[source_name] = result.weight.detach().cpu()
                scales[source_name] = result.scales.detach().cpu()
                formats[source_name] = stats["target_dtype"]
                tensor_stats.append({**stats, "source_name": source_name})
                print(
                    f"  weighted_error_ratio={stats['error_ratio']:.6f}",
                    flush=True,
                )
                if getattr(self.config, "sequential", False):
                    with torch.no_grad():
                        quantized_slice = result.weight
                        if quantized_slice.shape[-1] != module.in_features:
                            quantized_slice = quantized_slice[..., : module.in_features]
                        module.weight.copy_(quantized_slice.to(module.weight))

            with torch.no_grad():
                for name, module in targets.items():
                    source_name = f"{self.source_prefix}{name}.weight"
                    quantized = quantized_weights[source_name]
                    if quantized.shape[-1] != module.in_features:
                        quantized = quantized[..., : module.in_features]
                    module.weight.copy_(quantized.to(module.weight))
            objective_metrics = self._evaluate(materialized, teachers)
        finally:
            with torch.no_grad():
                for name, original in originals.items():
                    targets[name].weight.copy_(original)

        skipped = []
        target_weight_names = {f"{name}.weight" for name in targets}
        for name, tensor in self.model.state_dict().items():
            if not name.endswith(("weight", "bias")) or name in target_weight_names:
                continue
            decision = self.method._classify(name, tensor)
            if name not in target_weight_names:
                skipped.append(
                    {
                        "source_name": f"{self.source_prefix}{name}",
                        "shape": list(tensor.shape),
                        "target_dtype": self.method.config.fallback_dtype.upper(),
                        "reason": (
                            decision.reason
                            if not decision.quantize
                            else "not_linear_module"
                        ),
                        "role": decision.role,
                    }
                )
        return CalibrationResult(
            weights=quantized_weights,
            scales=scales,
            formats=formats,
            tensor_stats=tensor_stats,
            skipped_tensors=skipped,
            objective_metrics=objective_metrics,
        )


class DecoderCalibrationRunner(FeatureCalibrationRunner):
    """Stage-2 calibration using a frozen decoder's token logits."""

    def __init__(
        self,
        model: nn.Module,
        method: PTQ4ViTWeightMethod,
        config: CalibrationConfig,
        *,
        decoder_forward: Callable[
            [torch.Tensor, dict[str, torch.Tensor]], torch.Tensor
        ],
        temperature: float = 1.0,
        source_prefix: str = "model.visual.",
    ) -> None:
        def forward_with_decoder(
            vision_model: nn.Module, batch: dict[str, torch.Tensor]
        ) -> torch.Tensor:
            vision_output = self._default_forward(vision_model, batch)
            features = extract_vision_features(vision_output)
            return decoder_forward(features, batch)

        super().__init__(
            model,
            method,
            config,
            source_prefix=source_prefix,
            forward_fn=forward_with_decoder,
            output_extractor=lambda value: value,
            objective=DecoderKLObjective(temperature=temperature),
        )
