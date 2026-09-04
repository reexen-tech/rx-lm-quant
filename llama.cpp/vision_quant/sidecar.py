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

FORMAT = "vision-ptq4vit-q8_0"
FORMAT_Q8_0 = FORMAT
FORMAT_Q8_0_64 = "vision-ptq4vit-q8_0_64"
FORMAT_Q8_0_64_BF16 = "vision-ptq4vit-q8_0_64-bf16"
FORMAT_GPTQ_Q8_0_64_BF16 = "vision-gptq-q8_0_64-bf16"
FORMAT_GPTQ_Q4_0_64_BF16 = "vision-gptq-q4_0_64-bf16"
SUPPORTED_FORMATS = {
    FORMAT_Q8_0,
    FORMAT_Q8_0_64,
    FORMAT_Q8_0_64_BF16,
    FORMAT_GPTQ_Q8_0_64_BF16,
    FORMAT_GPTQ_Q4_0_64_BF16,
}
FORMAT_METHODS = {
    FORMAT_Q8_0: "ptq4vit-q8_0-weight-only",
    FORMAT_Q8_0_64: "ptq4vit-q8_0_64-weight-only",
    FORMAT_Q8_0_64_BF16: "ptq4vit-q8_0_64-bf16-weight-only",
    FORMAT_GPTQ_Q8_0_64_BF16: "gptq-q8_0_64-bf16-weight-only",
    FORMAT_GPTQ_Q4_0_64_BF16: "gptq-q4_0_64-bf16-weight-only",
}
FORMAT_SCALE_DTYPES = {
    FORMAT_Q8_0: "fp16",
    FORMAT_Q8_0_64: "fp16",
    FORMAT_Q8_0_64_BF16: "bf16",
    FORMAT_GPTQ_Q8_0_64_BF16: "bf16",
    FORMAT_GPTQ_Q4_0_64_BF16: "bf16",
}
VERSION = 1
MANIFEST_NAME = "vision_quant_manifest.json"
WEIGHTS_NAME = "vision_weights.safetensors"
SCALES_NAME = "vision_scales.safetensors"


def sidecar_format(block_size: int, scale_dtype: str = "fp16") -> str:
    if block_size == 64:
        if scale_dtype == "bf16":
            return FORMAT_Q8_0_64_BF16
        if scale_dtype != "fp16":
            raise ValueError(f"unsupported vision scale_dtype: {scale_dtype}")
        return FORMAT_Q8_0_64
    if block_size == 32 and scale_dtype == "fp16":
        return FORMAT_Q8_0
    raise ValueError(
        f"unsupported vision sidecar block_size/scale_dtype: {block_size}/{scale_dtype}"
    )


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
    format: str = FORMAT_Q8_0,
) -> Path:
    """Write calibrated vision tensors without copying the text checkpoint."""

    if format not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported vision sidecar format: {format}")
    if not weights or set(weights) != set(scales):
        raise ValueError("vision sidecar weights and scales must have identical keys")
    scale_dtype = FORMAT_SCALE_DTYPES[format]
    stored_scale_dtype = resolve_scale_dtype(scale_dtype)
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / MANIFEST_NAME
    weight_path = root / WEIGHTS_NAME
    scale_path = root / SCALES_NAME
    existing = [path for path in (manifest_path, weight_path, scale_path) if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite vision sidecar: {existing[0]}")

    from safetensors.torch import save_file

    cpu_weights = {
        name: tensor.detach().to(device="cpu").contiguous()
        for name, tensor in sorted(weights.items())
    }
    cpu_scales = {
        name: tensor.detach().to(device="cpu", dtype=stored_scale_dtype).contiguous()
        for name, tensor in sorted(scales.items())
    }
    temporary_weights = weight_path.with_suffix(weight_path.suffix + ".tmp")
    temporary_scales = scale_path.with_suffix(scale_path.suffix + ".tmp")
    save_file(cpu_weights, temporary_weights, metadata={"format": format})
    save_file(cpu_scales, temporary_scales, metadata={"format": format})
    temporary_weights.replace(weight_path)
    temporary_scales.replace(scale_path)

    source_digest = canonical_digest(source_signature)
    calibration_digest = canonical_digest(calibration_samples)
    manifest = {
        "format": format,
        "version": VERSION,
        "method": FORMAT_METHODS[format],
        "scale_dtype": scale_dtype,
        "source_signature": source_signature,
        "source_digest": source_digest,
        "quantization_config": quantization_config,
        "calibration_samples": calibration_samples,
        "calibration_digest": calibration_digest,
        "tensor_stats": tensor_stats,
        "skipped_tensors": skipped_tensors,
        "feature_metrics": feature_metrics,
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
    if (
        manifest.get("format") not in SUPPORTED_FORMATS
        or manifest.get("version") != VERSION
    ):
        raise ValueError(f"unsupported vision sidecar: {manifest_path}")
    expected_scale_dtype = FORMAT_SCALE_DTYPES[manifest["format"]]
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
        if scales[name].dtype != resolve_scale_dtype(expected_scale_dtype):
            raise ValueError(f"vision sidecar tensor scale dtype mismatch: {name}")
    return VisionSidecar(
        path=manifest_path,
        manifest=manifest,
        weights=weights,
        scales=scales,
    )
