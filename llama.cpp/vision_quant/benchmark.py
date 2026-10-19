"""Feature-level comparison for FP, basic-quantization Q8_0 and calibrated Q8_0 weights."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict
from typing import Iterator, Sequence

import torch
import torch.nn as nn

from .calibration import extract_vision_features, move_batch
from .methods.ptq4vit import PTQ4ViTWeightMethod
from .objectives import FeatureReconstructionObjective


@contextmanager
def temporary_weights(
    model: nn.Module,
    replacements: dict[str, torch.Tensor],
) -> Iterator[None]:
    modules = dict(model.named_modules())
    originals: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, replacement in replacements.items():
                module = modules.get(name)
                if not isinstance(module, nn.Linear):
                    raise ValueError(f"unknown linear module for benchmark: {name}")
                if tuple(module.weight.shape) != tuple(replacement.shape):
                    raise ValueError(f"benchmark weight shape mismatch: {name}")
                originals[name] = module.weight.detach().clone()
                module.weight.copy_(replacement.to(module.weight))
        yield
    finally:
        with torch.no_grad():
            for name, original in originals.items():
                module = modules[name]
                assert isinstance(module, nn.Linear)
                module.weight.copy_(original)


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _fit_model_weight(
    method: PTQ4ViTWeightMethod,
    name: str,
    module: nn.Linear,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Crop deployment-only input padding before temporary injection."""
    if tuple(weight.shape) == tuple(module.weight.shape):
        return weight
    weight_name = f"{name}.weight"
    padded = method._deployment_weight(weight_name, module.weight)
    if (
        tuple(weight.shape[:-1]) == tuple(module.weight.shape[:-1])
        and tuple(weight.shape[-1:]) == tuple(padded.shape[-1:])
        and tuple(module.weight.shape[-1:]) != tuple(padded.shape[-1:])
    ):
        return weight[..., : module.weight.shape[-1]]
    raise ValueError(f"benchmark weight shape mismatch: {name}")


@torch.no_grad()
def collect_features(
    model: nn.Module,
    batches: Sequence[dict[str, torch.Tensor]],
) -> list[torch.Tensor]:
    device = _device(model)
    return [
        extract_vision_features(
            model(
                hidden_states=moved["pixel_values"],
                grid_thw=moved["image_grid_thw"],
            )
        )
        .detach()
        .cpu()
        for batch in batches
        for moved in (move_batch(batch, device),)
    ]


@torch.no_grad()
def measure_latency_ms(
    model: nn.Module,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    repeats: int = 3,
) -> float:
    device = _device(model)
    moved_batches = [move_batch(batch, device) for batch in batches]
    for batch in moved_batches:
        model(
            hidden_states=batch["pixel_values"],
            grid_thw=batch["image_grid_thw"],
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        for batch in moved_batches:
            model(
                hidden_states=batch["pixel_values"],
                grid_thw=batch["image_grid_thw"],
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000 / (repeats * len(batches))


def compare_weight_sets(
    model: nn.Module,
    method: PTQ4ViTWeightMethod,
    batches: Sequence[dict[str, torch.Tensor]],
    sidecar_weights: dict[str, torch.Tensor],
    *,
    source_prefix: str = "model.visual.",
    latency_repeats: int = 3,
    calibrated_label: str = "ptq",
) -> dict[str, object]:
    objective = FeatureReconstructionObjective()
    teachers = collect_features(model, batches)
    teacher = torch.cat(teachers, dim=0)
    targets = method.target_modules(model)
    suffix = "q8_0_64" if method.config.block_size == 64 else "q8_0"
    basic_quantization = {}
    for name, module in targets.items():
        weight_name = f"{name}.weight"
        deployment_weight = method._deployment_weight(
            weight_name, module.weight.float()
        )
        basic_quantization[name] = _fit_model_weight(
            method,
            name,
            module,
            method.fake_quantize(deployment_weight).cpu(),
        )
    ptq = {}
    for source_name, weight in sidecar_weights.items():
        if not source_name.startswith(source_prefix) or not source_name.endswith(
            ".weight"
        ):
            raise ValueError(f"unexpected vision sidecar source name: {source_name}")
        module_name = source_name[len(source_prefix) : -len(".weight")]
        module = targets.get(module_name)
        ptq[module_name] = (
            _fit_model_weight(method, module_name, module, weight)
            if module is not None
            else weight
        )
    if set(ptq) != set(targets):
        raise ValueError("sidecar target set does not match model target set")

    results: dict[str, object] = {
        "fp": {
            "cosine": 1.0,
            "relative_l2": 0.0,
            "mse": 0.0,
            "latency_ms_per_image": measure_latency_ms(
                model, batches, repeats=latency_repeats
            ),
        }
    }
    for label, replacements in (
        (f"basic_quantization_{suffix}", basic_quantization),
        (f"{calibrated_label}_{suffix}", ptq),
    ):
        with temporary_weights(model, replacements):
            prediction = torch.cat(collect_features(model, batches), dim=0)
            metrics = asdict(objective.metrics(prediction, teacher))
            metrics["latency_ms_per_image"] = measure_latency_ms(
                model, batches, repeats=latency_repeats
            )
            results[label] = metrics
    return results
