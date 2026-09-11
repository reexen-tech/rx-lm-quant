"""Versioned sidecar artifacts for calibrated vision weights."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from llm_quant.artifacts import canonical_digest
from llm_quant.gptq.scale import resolve_scale_dtype
from .plan import VisionQuantPolicy

FORMAT_GPTQ_Q4_0_64_BF16 = "vision-gptq-q4_0_64-bf16"
FORMAT_VISION_QUANT_PLAN = "vision-quant-plan"
SUPPORTED_FORMATS = {
    FORMAT_GPTQ_Q4_0_64_BF16,
    FORMAT_VISION_QUANT_PLAN,
}
FORMAT_METHODS = {
    FORMAT_GPTQ_Q4_0_64_BF16: "gptq-q4_0_64-bf16-weight-only",
}
FORMAT_SCALE_DTYPES = {
    FORMAT_GPTQ_Q4_0_64_BF16: "bf16",
}
VERSION = 1
MANIFEST_NAME = "vision_quant_manifest.json"
WEIGHTS_NAME = "vision_weights.safetensors"
SCALES_NAME = "vision_scales.safetensors"


def _validate_source_tensor_plan(
    policy: VisionQuantPolicy,
    source_tensor_plan: object,
    *,
    quantized_names: set[str],
    fallback_names: set[str],
) -> None:
    if not isinstance(source_tensor_plan, dict):
        raise ValueError("vision source tensor plan must be an object")
    if set(source_tensor_plan) != quantized_names | fallback_names:
        raise ValueError("vision source tensor plan coverage mismatch")
    fallback_type = policy.fallback_dtype.upper()
    expected_fields = {"role", "storage_type", "logical_shape", "stored_shape"}
    for name, entry in source_tensor_plan.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise ValueError("invalid vision source tensor plan entry")
        if set(entry) != expected_fields:
            raise ValueError(f"vision source tensor plan fields mismatch: {name}")
        role = entry["role"]
        storage_type = entry["storage_type"]
        logical_shape = entry["logical_shape"]
        stored_shape = entry["stored_shape"]
        if not isinstance(role, str) or not role:
            raise ValueError(f"vision source tensor plan role mismatch: {name}")
        if (
            not isinstance(logical_shape, list)
            or not isinstance(stored_shape, list)
            or not logical_shape
            or len(logical_shape) != len(stored_shape)
            or any(type(dim) is not int or dim <= 0 for dim in logical_shape)
            or any(type(dim) is not int or dim <= 0 for dim in stored_shape)
            or stored_shape[:-1] != logical_shape[:-1]
            or stored_shape[-1] < logical_shape[-1]
        ):
            raise ValueError(f"vision source tensor plan shape mismatch: {name}")
        if name in quantized_names:
            if storage_type not in {"Q8_0_64", "Q4_0_64"}:
                raise ValueError(f"vision source tensor plan type mismatch: {name}")
            if storage_type == "Q4_0_64" and policy.mode == "w8a8":
                raise ValueError(f"Q4 tensor is not allowed in w8a8 mode: {name}")
            if len(stored_shape) != 2 or stored_shape[-1] % policy.block_size:
                raise ValueError(f"vision source tensor is not block aligned: {name}")
            if stored_shape[-1] > logical_shape[-1] and not policy.pad:
                raise ValueError(f"vision source tensor padding is disabled: {name}")
        elif storage_type != fallback_type or stored_shape != logical_shape:
            raise ValueError(f"vision source tensor fallback mismatch: {name}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class VisionSidecar:
    path: Path
    manifest: dict[str, Any]
    weights: dict[str, torch.Tensor]
    scales: dict[str, torch.Tensor]


def write_vision_sidecar(
    directory: str | Path,
    *,
    weights: dict[str, torch.Tensor],
    scales: dict[str, torch.Tensor],
    source_signature: dict[str, Any],
    quantization_config: dict[str, Any],
    calibration_samples: list[dict[str, Any]],
    tensor_stats: list[dict[str, Any]],
    skipped_tensors: list[dict[str, Any]],
    feature_metrics: dict[str, float],
    format: str = FORMAT_VISION_QUANT_PLAN,
    tensor_formats: dict[str, str] | None = None,
) -> Path:
    """Write calibrated vision tensors without copying the text checkpoint."""

    if format not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported vision sidecar format: {format}")
    if not weights or set(weights) != set(scales):
        raise ValueError("vision sidecar weights and scales must have identical keys")
    plan_format = format == FORMAT_VISION_QUANT_PLAN
    policy = (
        VisionQuantPolicy.from_dict(quantization_config.get("vision_policy", {}))
        if plan_format
        else None
    )
    scale_dtype = policy.scale_dtype if policy is not None else FORMAT_SCALE_DTYPES[format]
    if plan_format:
        if tensor_formats is None or set(tensor_formats) != set(weights):
            raise ValueError("vision plan sidecar requires a format for every tensor")
        invalid = set(tensor_formats.values()) - {"Q8_0_64", "Q4_0_64"}
        if invalid:
            raise ValueError(f"unsupported vision tensor formats: {sorted(invalid)}")
    elif tensor_formats is not None:
        raise ValueError("per-tensor formats are only valid for plan sidecars")
    stored_scale_dtype = resolve_scale_dtype(scale_dtype)
    root = Path(directory).expanduser().resolve()
    manifest_path = root / MANIFEST_NAME
    weight_path = root / WEIGHTS_NAME
    scale_path = root / SCALES_NAME
    existing = [path for path in (manifest_path, weight_path, scale_path) if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite vision sidecar: {existing[0]}")

    cpu_weights = {
        name: tensor.detach().to(device="cpu").contiguous()
        for name, tensor in sorted(weights.items())
    }
    cpu_scales = {
        name: tensor.detach().to(device="cpu", dtype=stored_scale_dtype).contiguous()
        for name, tensor in sorted(scales.items())
    }
    source_digest = canonical_digest(source_signature)
    calibration_digest = canonical_digest(calibration_samples)
    source_tensor_plan = None
    source_plan_digest = None
    if policy is not None:
        assert tensor_formats is not None
        stats_by_name = {entry["source_name"]: entry for entry in tensor_stats}
        quantized_plan = {
            name: {
                "role": stats_by_name.get(name, {}).get("role", "quantized_linear"),
                "storage_type": tensor_formats[name],
                "logical_shape": stats_by_name.get(name, {}).get(
                    "shape", list(cpu_weights[name].shape)
                ),
                "stored_shape": list(cpu_weights[name].shape),
            }
            for name in cpu_weights
        }
        skipped_plan = {
            entry["source_name"]: {
                "role": entry.get("role", "other"),
                "storage_type": entry["target_dtype"],
                "logical_shape": entry["shape"],
                "stored_shape": entry["shape"],
            }
            for entry in skipped_tensors
        }
        if set(quantized_plan) & set(skipped_plan):
            raise ValueError("vision quantized and fallback tensor plans overlap")
        source_tensor_plan = dict(sorted((quantized_plan | skipped_plan).items()))
        _validate_source_tensor_plan(
            policy,
            source_tensor_plan,
            quantized_names=set(cpu_weights),
            fallback_names=set(skipped_plan),
        )
        source_plan_digest = canonical_digest(source_tensor_plan)

    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    temporary_weights = weight_path.with_suffix(weight_path.suffix + ".tmp")
    temporary_scales = scale_path.with_suffix(scale_path.suffix + ".tmp")
    save_file(cpu_weights, temporary_weights, metadata={"format": format})
    save_file(cpu_scales, temporary_scales, metadata={"format": format})
    temporary_weights.replace(weight_path)
    temporary_scales.replace(scale_path)

    manifest = {
        "format": format,
        "version": VERSION,
        "method": (
            f"{policy.weight_quantization}-{policy.mode}-weight-only"
            if policy is not None
            else FORMAT_METHODS[format]
        ),
        "scale_dtype": scale_dtype,
        "source_signature": source_signature,
        "source_digest": source_digest,
        "quantization_config": quantization_config,
        "calibration_samples": calibration_samples,
        "calibration_digest": calibration_digest,
        "tensor_stats": tensor_stats,
        "skipped_tensors": skipped_tensors,
        "feature_metrics": feature_metrics,
        "vision_policy": policy.to_dict() if policy is not None else None,
        "source_tensor_plan": source_tensor_plan,
        "source_plan_sha256": source_plan_digest,
        "weights_file": WEIGHTS_NAME,
        "weights_sha256": _file_sha256(weight_path),
        "scales_file": SCALES_NAME,
        "scales_sha256": _file_sha256(scale_path),
        "tensors": {
            name: {
                "shape": list(cpu_weights[name].shape),
                "dtype": str(cpu_weights[name].dtype).removeprefix("torch."),
                "scale_shape": list(cpu_scales[name].shape),
                "scale_dtype": scale_dtype,
                **({"format": tensor_formats[name]} if plan_format else {}),
            }
            for name in cpu_weights
        },
    }
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest_path


def load_vision_sidecar(path: str | Path) -> VisionSidecar:
    manifest_path = Path(path).expanduser().resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    format = manifest.get("format")
    plan_format = format == FORMAT_VISION_QUANT_PLAN
    if format not in SUPPORTED_FORMATS or manifest.get("version") != VERSION:
        raise ValueError(f"unsupported vision sidecar: {manifest_path}")
    policy = (
        VisionQuantPolicy.from_dict(manifest.get("vision_policy", {}))
        if plan_format
        else None
    )
    if policy is not None:
        config_policy = manifest.get("quantization_config", {}).get(
            "vision_policy"
        )
        if config_policy != policy.to_dict() or manifest.get("method") != (
            f"{policy.weight_quantization}-{policy.mode}-weight-only"
        ):
            raise ValueError(f"vision sidecar policy metadata mismatch: {manifest_path}")
    expected_scale_dtype = (
        policy.scale_dtype if policy is not None else FORMAT_SCALE_DTYPES[manifest["format"]]
    )
    if manifest.get("scale_dtype", expected_scale_dtype) != expected_scale_dtype:
        raise ValueError(f"vision sidecar scale dtype mismatch: {manifest_path}")
    source_signature = manifest.get("source_signature")
    calibration_samples = manifest.get("calibration_samples")
    if (
        not isinstance(source_signature, dict)
        or canonical_digest(source_signature) != manifest.get("source_digest")
        or not isinstance(calibration_samples, list)
        or canonical_digest(calibration_samples) != manifest.get("calibration_digest")
    ):
        raise ValueError(f"invalid vision sidecar identity: {manifest_path}")

    weight_path = manifest_path.parent / manifest["weights_file"]
    scale_path = manifest_path.parent / manifest["scales_file"]
    if _file_sha256(weight_path) != manifest.get("weights_sha256"):
        raise ValueError(f"vision sidecar weight hash mismatch: {weight_path}")
    if _file_sha256(scale_path) != manifest.get("scales_sha256"):
        raise ValueError(f"vision sidecar scale hash mismatch: {scale_path}")

    from safetensors.torch import load_file

    weights = load_file(weight_path, device="cpu")
    scales = load_file(scale_path, device="cpu")
    descriptors = manifest.get("tensors")
    if (
        not isinstance(descriptors, dict)
        or set(weights) != set(descriptors)
        or set(scales) != set(descriptors)
    ):
        raise ValueError(f"vision sidecar tensor index mismatch: {manifest_path}")
    for name, descriptor in descriptors.items():
        if (
            list(weights[name].shape) != descriptor.get("shape")
            or list(scales[name].shape) != descriptor.get("scale_shape")
        ):
            raise ValueError(f"vision sidecar tensor shape mismatch: {name}")
        weight_dtype = str(weights[name].dtype).removeprefix("torch.")
        if weight_dtype != descriptor.get("dtype"):
            raise ValueError(f"vision sidecar tensor dtype mismatch: {name}")
        if scales[name].dtype != resolve_scale_dtype(expected_scale_dtype):
            raise ValueError(f"vision sidecar tensor scale dtype mismatch: {name}")
    if plan_format:
        source_tensor_plan = manifest.get("source_tensor_plan")
        if (
            not isinstance(source_tensor_plan, dict)
            or canonical_digest(source_tensor_plan) != manifest.get("source_plan_sha256")
        ):
            raise ValueError(f"invalid vision source tensor plan: {manifest_path}")
        skipped_tensors = manifest.get("skipped_tensors")
        if not isinstance(skipped_tensors, list) or any(
            not isinstance(entry, dict)
            or not isinstance(entry.get("source_name"), str)
            for entry in skipped_tensors
        ):
            raise ValueError(f"invalid vision skipped tensor list: {manifest_path}")
        try:
            _validate_source_tensor_plan(
                policy,
                source_tensor_plan,
                quantized_names=set(descriptors),
                fallback_names={entry["source_name"] for entry in skipped_tensors},
            )
        except ValueError as error:
            raise ValueError(f"{error}: {manifest_path}") from error
        for name, descriptor in descriptors.items():
            tensor_format = descriptor.get("format")
            if tensor_format not in {"Q8_0_64", "Q4_0_64"}:
                raise ValueError(f"vision sidecar tensor format mismatch: {name}")
            if weights[name].ndim != 2 or weights[name].shape[-1] % 64:
                raise ValueError(f"vision sidecar tensor shape mismatch: {name}")
            expected_scale_shape = [weights[name].shape[0], weights[name].shape[1] // 64]
            if descriptor.get("scale_shape") != expected_scale_shape:
                raise ValueError(f"vision sidecar scale shape mismatch: {name}")
            plan_entry = source_tensor_plan[name]
            if (
                plan_entry.get("storage_type") != tensor_format
                or plan_entry.get("stored_shape") != descriptor.get("shape")
            ):
                raise ValueError(f"vision sidecar plan descriptor mismatch: {name}")
    elif format == FORMAT_GPTQ_Q4_0_64_BF16:
        for name, descriptor in descriptors.items():
            if weights[name].ndim != 2 or weights[name].shape[-1] % 64:
                raise ValueError(f"vision GPTQ Q4 tensor shape mismatch: {name}")
            expected_scale_shape = [weights[name].shape[0], weights[name].shape[1] // 64]
            if descriptor.get("scale_shape") != expected_scale_shape:
                raise ValueError(f"vision GPTQ Q4 scale shape mismatch: {name}")
    return VisionSidecar(
        path=manifest_path,
        manifest=manifest,
        weights=weights,
        scales=scales,
    )
