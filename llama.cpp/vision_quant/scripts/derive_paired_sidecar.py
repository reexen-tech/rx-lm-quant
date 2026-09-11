#!/usr/bin/env python3
"""Derive a paired sidecar by moving one semantic role to fallback storage."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

from vision_quant.plan import VisionQuantPolicy
from vision_quant.sidecar import (
    FORMAT_VISION_QUANT_PLAN,
    MANIFEST_NAME,
    SCALES_NAME,
    WEIGHTS_NAME,
    load_vision_sidecar,
    write_vision_sidecar,
)

def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_drop_keys(sidecar, drop_role: str) -> list[str]:
    source_plan = sidecar.manifest["source_tensor_plan"]
    return sorted(
        name
        for name in sidecar.weights
        if source_plan[name]["role"] == drop_role
    )


def _verify_source(source: Path, drop_role: str, expected_drop: int) -> list[str]:
    sidecar = load_vision_sidecar(source)
    manifest = sidecar.manifest
    if manifest["format"] != FORMAT_VISION_QUANT_PLAN:
        raise ValueError(
            f"source sidecar format is not {FORMAT_VISION_QUANT_PLAN}: "
            f"{manifest['format']}"
        )
    drop_keys = _select_drop_keys(sidecar, drop_role)
    if len(drop_keys) != expected_drop:
        raise ValueError(
            f"expected exactly {expected_drop} {drop_role} tensors to drop, "
            f"found {len(drop_keys)}"
        )
    return drop_keys


def derive_paired_sidecar(
    source: Path,
    output: Path,
    drop_role: str,
    expected_drop: int,
) -> dict:
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    drop_keys = _verify_source(source, drop_role, expected_drop)
    drop_set = set(drop_keys)

    sidecar = load_vision_sidecar(source)
    manifest = sidecar.manifest

    kept_weights = {name: tensor for name, tensor in sidecar.weights.items() if name not in drop_set}
    kept_scales = {name: tensor for name, tensor in sidecar.scales.items() if name not in drop_set}
    kept_tensor_formats = {
        name: manifest["tensors"][name]["format"] for name in kept_weights
    }
    kept_tensor_stats = [
        entry for entry in manifest["tensor_stats"]
        if entry.get("source_name") not in drop_set
    ]
    source_policy = VisionQuantPolicy.from_dict(manifest["vision_policy"])
    dropped_fallback = [
        {
            "source_name": name,
            "shape": manifest["source_tensor_plan"][name]["logical_shape"],
            "target_dtype": source_policy.fallback_dtype.upper(),
            "reason": f"paired_ablation_role_{drop_role}",
            "role": drop_role,
        }
        for name in drop_keys
    ]
    remaining_plan = {
        name: entry
        for name, entry in manifest["source_tensor_plan"].items()
        if name not in drop_set
    }
    still_padded = any(
        entry["stored_shape"] != entry["logical_shape"]
        for entry in remaining_plan.values()
    )
    target_policy = replace(source_policy, pad=still_padded)
    quantization_config = {
        **manifest["quantization_config"],
        "vision_policy": target_policy.to_dict(),
    }
    write_vision_sidecar(
        output,
        weights=kept_weights,
        scales=kept_scales,
        source_signature=manifest["source_signature"],
        quantization_config=quantization_config,
        calibration_samples=manifest["calibration_samples"],
        tensor_stats=kept_tensor_stats,
        skipped_tensors=[*manifest["skipped_tensors"], *dropped_fallback],
        feature_metrics=manifest["feature_metrics"],
        format=FORMAT_VISION_QUANT_PLAN,
        tensor_formats=kept_tensor_formats,
    )

    del sidecar
    reloaded = load_vision_sidecar(output)
    del reloaded

    source_manifest_path = source / MANIFEST_NAME
    return {
        "source": {
            "path": str(source),
            "manifest_sha256": _file_sha256(source_manifest_path),
            "weights_sha256": _file_sha256(source / WEIGHTS_NAME),
            "scales_sha256": _file_sha256(source / SCALES_NAME),
            "format": manifest["format"],
            "version": manifest["version"],
            "tensor_count": len(manifest["tensors"]),
            "policy": source_policy.to_dict(),
        },
        "drop_role": drop_role,
        "dropped_keys": drop_keys,
        "dropped_count": len(drop_keys),
        "kept_count": len(kept_weights),
        "output": {
            "path": str(output),
            "manifest_sha256": _file_sha256(output / MANIFEST_NAME),
            "weights_sha256": _file_sha256(output / WEIGHTS_NAME),
            "scales_sha256": _file_sha256(output / SCALES_NAME),
            "policy": target_policy.to_dict(),
        },
        "reloaded_validation": "ok",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Derive a paired vision quant sidecar by moving one plan role from "
            "Q4/Q8 storage to the policy fallback dtype."
        )
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drop-role", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--expected-drop", type=int, required=True,
        help="exact number of tensors the drop role must match",
    )
    parser.add_argument(
        "--dry-run-verify",
        action="store_true",
        help="only verify the source sidecar; write nothing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {args.output}")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report file: {args.report}")

    if args.dry_run_verify:
        drop_keys = _verify_source(args.source, args.drop_role, args.expected_drop)
        sys.stdout.write(
            f"dry-run ok: source has {len(drop_keys)} {args.drop_role} tensors "
            f"to drop\n"
        )
        return

    report = derive_paired_sidecar(
        args.source, args.output, args.drop_role, args.expected_drop,
    )
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    sys.stdout.write(
        f"derived {report['kept_count']} tensors at {report['output']['path']} "
        f"(dropped {report['dropped_count']})\n"
    )


if __name__ == "__main__":
    main()
