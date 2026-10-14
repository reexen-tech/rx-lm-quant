"""Compare basic-quantization Q8_0 and Q8_0_64 fake-quant features without PTQ sidecar."""

from __future__ import annotations

from dataclasses import asdict
from typing import Sequence

import torch
import torch.nn as nn

from .benchmark import collect_features, measure_latency_ms, temporary_weights
from .methods.ptq4vit import PTQ4ViTWeightMethod
from .objectives import FeatureReconstructionObjective
from .q8_0 import fake_quantize_q8_0
from .q8_0_64 import fake_quantize_q8_0_64


def compare_basic_quantization_q8_blocks(
    model: nn.Module,
    method: PTQ4ViTWeightMethod,
    batches: Sequence[dict[str, torch.Tensor]],
    *,
    latency_repeats: int = 1,
) -> dict[str, object]:
    """Compare FP, basic-quantization Q8_0, and basic-quantization Q8_0_64 on the same Q8-aligned Linear set."""

    objective = FeatureReconstructionObjective()
    teacher = torch.cat(collect_features(model, batches), dim=0)
    targets = method.target_modules(model)
    if not targets:
        raise ValueError("no Qwen vision Q8 targets found")
    for name, module in targets.items():
        if module.weight.shape[-1] % 64:
            raise ValueError(
                f"{name} is Q8_0-aligned but not Q8_0_64-aligned: "
                f"{tuple(module.weight.shape)}"
            )

    replacements = {
        "basic_quantization_q8_0": {
            name: fake_quantize_q8_0(module.weight.float()).cpu()
            for name, module in targets.items()
        },
        "basic_quantization_q8_0_64": {
            name: fake_quantize_q8_0_64(module.weight.float()).cpu()
            for name, module in targets.items()
        },
    }
    results: dict[str, object] = {
        "fp": {
            "cosine": 1.0,
            "relative_l2": 0.0,
            "mse": 0.0,
            "latency_ms_per_image": measure_latency_ms(
                model, batches, repeats=latency_repeats
            ),
        },
        "target_count": len(targets),
        "target_names": sorted(targets),
    }
    for label, weights in replacements.items():
        with temporary_weights(model, weights):
            prediction = torch.cat(collect_features(model, batches), dim=0)
            metrics = asdict(objective.metrics(prediction, teacher))
            metrics["latency_ms_per_image"] = measure_latency_ms(
                model, batches, repeats=latency_repeats
            )
            results[label] = metrics
    return results
