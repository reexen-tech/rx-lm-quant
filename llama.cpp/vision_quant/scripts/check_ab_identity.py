#!/usr/bin/env python3
"""Strict A/B identity checker for paired sidecars and their GGUF exports."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, BinaryIO

from vision_quant.plan import PLAN_METADATA_PREFIX, ResolvedVisionQuantPlan
from vision_quant.sidecar import (
    SCALES_NAME,
    WEIGHTS_NAME,
    load_vision_sidecar,
)

SIDECAR_TO_GGUF_RULES = (
    (".attn.qkv.weight", "attn_qkv"),
    (".attn.proj.weight", "attn_out"),
    (".mlp.linear_fc1.weight", "ffn_up"),
    (".mlp.linear_fc2.weight", "ffn_down"),
)

GGUF_MAGIC = b"GGUF"
GGUF_TENSOR_ALIGN = 32
GGUF_TYPE_LABELS = {
    0: "F32",
    1: "F16",
    30: "BF16",
    516: "Q4_0_64",
    517: "Q8_0_64",
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safetensors_ranges(path: Path) -> dict[str, tuple[int, int]]:
    """Parse a safetensors header into {key: (start, end)} file byte ranges."""

    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated safetensors header length: {path}")
        header_size = struct.unpack("<Q", prefix)[0]
        raw = handle.read(header_size)
        if len(raw) != header_size:
            raise ValueError(f"truncated safetensors header: {path}")
    metadata = json.loads(raw)
    data_start = 8 + header_size
    ranges = {}
    for key, value in metadata.items():
        if key == "__metadata__":
            continue
        start, end = value["data_offsets"]
        ranges[key] = (data_start + start, data_start + end)
    return ranges


def tensor_payload_sha256(path: Path, key: str) -> str:
    """sha256 of one tensor's raw payload bytes inside a safetensors file."""

    start, end = safetensors_ranges(path)[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        handle.seek(start)
        remaining = end - start
        while remaining > 0:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError(f"truncated safetensors payload: {path}:{key}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


# --- minimal GGUF v3 reader ---------------------------------------------------


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    dims: tuple[int, ...]
    type_code: int
    offset: int


@dataclass
class GGUFFile:
    path: Path
    version: int
    tensor_count: int
    data_start: int
    metadata: dict[str, str] = field(default_factory=dict)
    tensors: dict[str, GGUFTensor] = field(default_factory=dict)


def _gguf_read(handle: BinaryIO, size: int, context: str) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"truncated GGUF while reading {context}")
    return data


def _gguf_value(
    handle: BinaryIO,
    value_type: int,
    endianness: str,
    context: str,
) -> Any:
    if value_type == 4:
        return struct.unpack(f"{endianness}I", _gguf_read(handle, 4, context))[0]
    if value_type == 5:
        return struct.unpack(f"{endianness}i", _gguf_read(handle, 4, context))[0]
    if value_type == 6:
        return struct.unpack(f"{endianness}f", _gguf_read(handle, 4, context))[0]
    if value_type == 7:
        return bool(_gguf_read(handle, 1, context)[0])
    if value_type == 8:
        size = struct.unpack(f"{endianness}Q", _gguf_read(handle, 8, context))[0]
        return _gguf_read(handle, size, context).decode("utf-8", errors="replace")
    if value_type == 10:
        return struct.unpack(f"{endianness}Q", _gguf_read(handle, 8, context))[0]
    if value_type == 11:
        return struct.unpack(f"{endianness}q", _gguf_read(handle, 8, context))[0]
    if value_type == 12:
        return struct.unpack(f"{endianness}d", _gguf_read(handle, 8, context))[0]
    if value_type == 9:
        element_type = struct.unpack(
            f"{endianness}I", _gguf_read(handle, 4, context)
        )[0]
        count = struct.unpack(f"{endianness}Q", _gguf_read(handle, 8, context))[0]
        return [
            _gguf_value(handle, element_type, endianness, f"{context}[{index}]")
            for index in range(count)
        ]
    raise NotImplementedError(
        f"unsupported GGUF metadata value type {value_type} in {context}"
    )


def read_gguf(path: Path) -> GGUFFile:
    """Read GGUF v2 (big endian) / v3 (little endian) headers, metadata KV
    entries, and tensor infos.

    Metadata layout (per KV): u64 key length + key bytes + u32 value type +
    value. Tensor data starts at the tensor-info end aligned to
    ``general.alignment`` (default 32); tensor offsets are relative to that
    data start.
    """

    path = Path(path)
    with path.open("rb") as handle:
        if _gguf_read(handle, 4, "magic") != GGUF_MAGIC:
            raise ValueError(f"invalid GGUF magic: {path}")
        raw_version = _gguf_read(handle, 4, "version")
        version_le = struct.unpack("<I", raw_version)[0]
        version_be = struct.unpack(">I", raw_version)[0]
        # GGUF v2 is big endian; v3 switched to little endian.
        if version_le in (2, 3):
            version, endianness = version_le, "<"
        elif version_be in (2, 3):
            version, endianness = version_be, ">"
        else:
            raise ValueError(
                f"unsupported GGUF version {version_le}/{version_be}: {path}"
            )
        tensor_count = struct.unpack(
            f"{endianness}Q", _gguf_read(handle, 8, "tensor count")
        )[0]
        metadata_count = struct.unpack(
            f"{endianness}Q", _gguf_read(handle, 8, "metadata count")
        )[0]
        if tensor_count >= (1 << 32) or metadata_count >= (1 << 32):
            raise ValueError(f"implausible GGUF counts: {path}")

        metadata: dict[str, str] = {}
        for _ in range(metadata_count):
            key_size = struct.unpack(
                f"{endianness}Q", _gguf_read(handle, 8, "key length")
            )[0]
            key = _gguf_read(handle, key_size, "key").decode("utf-8", errors="replace")
            value_type = struct.unpack(
                f"{endianness}I", _gguf_read(handle, 4, "value type")
            )[0]
            value = _gguf_value(handle, value_type, endianness, f"metadata {key!r}")
            metadata[key] = (
                json.dumps(value) if isinstance(value, list) else str(value)
            )

        tensors: dict[str, GGUFTensor] = {}
        for _ in range(tensor_count):
            name_size = struct.unpack(
                f"{endianness}Q", _gguf_read(handle, 8, "tensor name length")
            )[0]
            name = _gguf_read(handle, name_size, "tensor name").decode(
                "utf-8", errors="replace"
            )
            n_dims = struct.unpack(
                f"{endianness}I", _gguf_read(handle, 4, "dimension count")
            )[0]
            dims = tuple(
                struct.unpack(
                    f"{endianness}Q",
                    _gguf_read(handle, 8, f"dimension {index} of {name}"),
                )[0]
                for index in range(n_dims)
            )
            type_code = struct.unpack(
                f"{endianness}I", _gguf_read(handle, 4, f"type of {name}")
            )[0]
            offset = struct.unpack(
                f"{endianness}Q", _gguf_read(handle, 8, f"offset of {name}")
            )[0]
            tensors[name] = GGUFTensor(
                name=name, dims=dims, type_code=type_code, offset=offset
            )
        infos_end = handle.tell()

    try:
        alignment = int(metadata["general.alignment"])
    except (KeyError, ValueError):
        alignment = GGUF_TENSOR_ALIGN
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"invalid GGUF alignment {alignment}: {path}")
    data_start = (infos_end + alignment - 1) // alignment * alignment
    return GGUFFile(
        path=path, version=version, tensor_count=tensor_count,
        data_start=data_start, metadata=metadata, tensors=tensors,
    )


def gguf_tensor_nbytes(tensor: GGUFTensor) -> int:
    elements = 1
    for dim in tensor.dims:
        elements *= dim
    label = GGUF_TYPE_LABELS.get(tensor.type_code)
    if label in {"F16", "BF16"}:
        return elements * 2
    if label == "F32":
        return elements * 4
    if label == "Q8_0_64":
        block, block_bytes = 64, 66
    elif label == "Q4_0_64":
        block, block_bytes = 64, 34
    else:
        raise NotImplementedError(
            f"unsupported GGUF tensor type {tensor.type_code}: {tensor.name}"
        )
    if elements % block:
        raise ValueError(
            f"GGUF tensor {tensor.name} element count {elements} is not "
            f"divisible by block size {block}"
        )
    return elements // block * block_bytes


def gguf_tensor_sha256(gguf: GGUFFile, name: str) -> str:
    tensor = gguf.tensors[name]
    nbytes = gguf_tensor_nbytes(tensor)
    digest = hashlib.sha256()
    with gguf.path.open("rb") as handle:
        handle.seek(gguf.data_start + tensor.offset)
        remaining = nbytes
        while remaining > 0:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError(f"truncated GGUF tensor payload: {tensor.name}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def sidecar_to_gguf_name(sidecar_name: str, gguf_tensors: dict[str, GGUFTensor]) -> str:
    """Map a vision sidecar tensor name to its GGUF tensor name."""

    prefix = "model.visual."
    if not sidecar_name.startswith(prefix):
        raise ValueError(f"unexpected sidecar tensor name: {sidecar_name}")
    remainder = sidecar_name.removeprefix(prefix)
    for suffix, gguf_suffix in SIDECAR_TO_GGUF_RULES:
        if remainder.endswith(suffix):
            head = remainder[: -len(suffix)].replace("blocks.", "blk.")
            candidate = f"v.{head}.{gguf_suffix}.weight"
            if candidate in gguf_tensors:
                return candidate
            raise ValueError(
                f"mapped GGUF tensor {candidate!r} for {sidecar_name!r} not found"
            )
    if remainder.startswith("merger.linear_fc"):
        tail = remainder.removeprefix("merger.")
        if tail == "linear_fc1.weight":
            candidate = "mm.0.weight"
        elif tail == "linear_fc2.weight":
            candidate = "mm.2.weight"
        else:
            raise ValueError(f"unexpected merger tensor name: {sidecar_name}")
        if candidate in gguf_tensors:
            return candidate
        raise ValueError(
            f"mapped GGUF tensor {candidate!r} for {sidecar_name!r} not found"
        )
    raise ValueError(f"cannot map sidecar tensor {sidecar_name!r} to a GGUF name")


# --- sidecar layer ------------------------------------------------------------


def check_sidecars(
    sidecar_a: Path,
    sidecar_b: Path,
    drop_role: str,
    expected_drop: int,
) -> tuple[bool, dict]:
    loaded_a = load_vision_sidecar(sidecar_a)
    loaded_b = load_vision_sidecar(sidecar_b)
    manifest_a = loaded_a.manifest
    manifest_b = loaded_b.manifest

    names_a = set(loaded_a.weights)
    names_b = set(loaded_b.weights)
    only_in_a = sorted(names_a - names_b)
    only_in_b = sorted(names_b - names_a)
    common = sorted(names_a & names_b)
    plan_a = manifest_a["source_tensor_plan"]
    plan_b = manifest_b["source_tensor_plan"]
    policy_a = manifest_a["vision_policy"]
    policy_b = manifest_b["vision_policy"]

    checks: dict[str, bool] = {}
    details: list[dict[str, Any]] = []

    checks["only_in_b_matches_drop_role"] = (
        not only_in_a
        and len(only_in_b) == expected_drop
        and all(plan_b[name]["role"] == drop_role for name in only_in_b)
    )
    checks["source_plan_tensor_sets_equal"] = set(plan_a) == set(plan_b)
    checks["common_plan_entries_equal"] = all(
        plan_a[name] == plan_b[name] for name in common
    )
    checks["dropped_entries_move_to_fallback"] = all(
        plan_a[name]["role"] == drop_role
        and plan_b[name]["role"] == drop_role
        and plan_a[name]["storage_type"] == policy_a["fallback_dtype"].upper()
        and plan_b[name]["storage_type"] in {"Q8_0_64", "Q4_0_64"}
        and plan_a[name]["logical_shape"] == plan_b[name]["logical_shape"]
        and plan_a[name]["stored_shape"] == plan_a[name]["logical_shape"]
        for name in only_in_b
    )
    comparable_policy_a = {key: value for key, value in policy_a.items() if key != "pad"}
    comparable_policy_b = {key: value for key, value in policy_b.items() if key != "pad"}
    checks["policies_equal_except_padding"] = comparable_policy_a == comparable_policy_b

    weights_a = sidecar_a / WEIGHTS_NAME
    scales_a = sidecar_a / SCALES_NAME
    weights_b = sidecar_b / WEIGHTS_NAME
    scales_b = sidecar_b / SCALES_NAME

    mismatched: list[dict[str, Any]] = []
    for name in common:
        weight_match = (
            tensor_payload_sha256(weights_a, name) == tensor_payload_sha256(weights_b, name)
        )
        scale_match = (
            tensor_payload_sha256(scales_a, name) == tensor_payload_sha256(scales_b, name)
        )
        if weight_match and scale_match:
            details.append(
                {
                    "name": name,
                    "weights_sha256": tensor_payload_sha256(weights_a, name),
                    "scales_sha256": tensor_payload_sha256(scales_a, name),
                }
            )
        else:
            mismatched.append(
                {
                    "name": name,
                    "weights_sha256_a": tensor_payload_sha256(weights_a, name),
                    "weights_sha256_b": tensor_payload_sha256(weights_b, name),
                    "scales_sha256_a": tensor_payload_sha256(scales_a, name),
                    "scales_sha256_b": tensor_payload_sha256(scales_b, name),
                    "weights_match": weight_match,
                    "scales_match": scale_match,
                }
            )
    checks["common_tensor_payloads_identical"] = not mismatched

    checks["source_signature_equal"] = (
        manifest_a.get("source_signature") == manifest_b.get("source_signature")
    )
    checks["calibration_digest_equal"] = (
        manifest_a.get("calibration_digest") == manifest_b.get("calibration_digest")
    )
    checks["calibration_samples_equal"] = (
        manifest_a.get("calibration_samples") == manifest_b.get("calibration_samples")
    )
    checks["a_manifest_weights_sha256_matches_file"] = (
        manifest_a.get("weights_sha256") == _file_sha256(weights_a)
    )
    checks["a_manifest_scales_sha256_matches_file"] = (
        manifest_a.get("scales_sha256") == _file_sha256(scales_a)
    )

    report = {
        "sidecar_a": str(sidecar_a),
        "sidecar_b": str(sidecar_b),
        "tensor_names": {
            "only_in_a": only_in_a,
            "only_in_b": only_in_b,
            "common_count": len(common),
        },
        "drop_role": drop_role,
        "manifest_consistency_note": (
            "load_vision_sidecar verified manifest sha256 fields for both A and B"
        ),
        "checks": checks,
        "mismatched_payload_tensors": mismatched,
        "details": details,
    }
    passed = all(bool(value) for value in checks.values())
    report["summary"] = "pass" if passed else "fail"
    return passed, report


# --- GGUF layer ---------------------------------------------------------------


def read_gguf_quant_plan(gguf: GGUFFile) -> ResolvedVisionQuantPlan:
    prefix = PLAN_METADATA_PREFIX

    def scalar(suffix: str) -> str:
        key = f"{prefix}.{suffix}"
        if key not in gguf.metadata:
            raise ValueError(f"missing GGUF vision quant plan metadata: {key}")
        return gguf.metadata[key]

    pad_value = scalar("pad")
    if pad_value not in {"True", "False"}:
        raise ValueError(f"invalid GGUF vision quant pad value: {pad_value}")
    metadata: dict[str, Any] = {
        f"{prefix}.schema_version": int(scalar("schema_version")),
        f"{prefix}.mode": scalar("mode"),
        f"{prefix}.block_size": int(scalar("block_size")),
        f"{prefix}.scale_dtype": scalar("scale_dtype"),
        f"{prefix}.fallback_dtype": scalar("fallback_dtype"),
        f"{prefix}.pad": pad_value == "True",
        f"{prefix}.weight_quantization": scalar("weight_quantization"),
        f"{prefix}.tensor_names": json.loads(scalar("tensor_names")),
        f"{prefix}.tensor_roles": json.loads(scalar("tensor_roles")),
        f"{prefix}.tensor_types": json.loads(scalar("tensor_types")),
        f"{prefix}.logical_input_dims": json.loads(scalar("logical_input_dims")),
        f"{prefix}.stored_input_dims": json.loads(scalar("stored_input_dims")),
        f"{prefix}.plan_sha256": scalar("plan_sha256"),
    }
    return ResolvedVisionQuantPlan.from_metadata(metadata)


def check_ggufs(
    gguf_a: Path,
    gguf_b: Path,
    sidecar_a: Path,
    drop_role: str,
    expected_drop: int,
    expected_tensors: int | None,
) -> tuple[bool, dict]:
    loaded_a = load_vision_sidecar(sidecar_a)
    quant_sidecar = sorted(loaded_a.weights)

    file_a = read_gguf(gguf_a)
    file_b = read_gguf(gguf_b)
    resolved_a = read_gguf_quant_plan(file_a)
    resolved_b = read_gguf_quant_plan(file_b)
    plan_a = {entry.name: entry for entry in resolved_a.tensors}
    plan_b = {entry.name: entry for entry in resolved_b.tensors}

    checks: dict[str, bool] = {}
    failures: dict[str, list[dict[str, Any]]] = {
        "quant_blob": [],
        "non_drop": [],
        "drop_role": [],
        "metadata": [],
    }
    details: list[dict[str, Any]] = []

    checks["tensor_count_matches"] = (
        file_a.tensor_count == file_b.tensor_count
        and (expected_tensors is None or file_a.tensor_count == expected_tensors)
    )
    checks["plan_covers_tensor_sets"] = (
        set(plan_a) == set(file_a.tensors)
        and set(plan_b) == set(file_b.tensors)
    )

    def dtype_counts(gguf: GGUFFile) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tensor in gguf.tensors.values():
            label = GGUF_TYPE_LABELS.get(tensor.type_code, str(tensor.type_code))
            counts[label] = counts.get(label, 0) + 1
        return counts

    counts_a = dtype_counts(file_a)
    counts_b = dtype_counts(file_b)
    def plan_dtype_counts(plan: dict) -> dict[str, int]:
        result: dict[str, int] = {}
        for entry in plan.values():
            result[entry.storage_type] = result.get(entry.storage_type, 0) + 1
        return result

    checks["dtype_counts_match_plans"] = (
        counts_a == plan_dtype_counts(plan_a)
        and counts_b == plan_dtype_counts(plan_b)
    )
    checks["plan_types_and_dims_match_tensors"] = all(
        GGUF_TYPE_LABELS.get(file.tensors[name].type_code) == entry.storage_type
        and (
            entry.stored_input_dim == 0
            or file.tensors[name].dims[0] == entry.stored_input_dim
        )
        for file, plan in ((file_a, plan_a), (file_b, plan_b))
        for name, entry in plan.items()
    )

    mapping: dict[str, str] = {}
    for name in quant_sidecar:
        mapping[name] = sidecar_to_gguf_name(name, file_b.tensors)
    checks["sidecar_quant_tensors_mapped"] = len(mapping) == len(quant_sidecar) and all(
        gguf_name in file_a.tensors for gguf_name in mapping.values()
    )

    for sidecar_name, gguf_name in sorted(mapping.items()):
        tensor_a = file_a.tensors.get(gguf_name)
        tensor_b = file_b.tensors.get(gguf_name)
        if tensor_a is None or tensor_b is None:
            failures["quant_blob"].append(
                {"gguf_name": gguf_name, "reason": "missing"}
            )
            continue
        sha_a = gguf_tensor_sha256(file_a, gguf_name)
        sha_b = gguf_tensor_sha256(file_b, gguf_name)
        if sha_a == sha_b:
            details.append(
                {"sidecar_name": sidecar_name, "gguf_name": gguf_name, "sha256": sha_a}
            )
        else:
            failures["quant_blob"].append(
                {
                    "gguf_name": gguf_name,
                    "sha256_a": sha_a,
                    "sha256_b": sha_b,
                }
            )
    checks["quantized_tensor_payloads_identical"] = (
        not failures["quant_blob"] and len(mapping) == len(quant_sidecar)
    )

    drop_gguf = sorted(
        name
        for name, entry in plan_b.items()
        if entry.role == drop_role and plan_a.get(name) != entry
    )
    non_drop_gguf = sorted(
        name for name in file_b.tensors if name not in set(drop_gguf)
    )
    checks["drop_role_gguf_count"] = len(drop_gguf) == expected_drop
    checks["non_drop_tensor_sets"] = (
        set(file_a.tensors) == set(file_b.tensors)
        and set(non_drop_gguf) == set(file_b.tensors) - set(drop_gguf)
    )

    for name in non_drop_gguf:
        tensor_a = file_a.tensors.get(name)
        tensor_b = file_b.tensors[name]
        if tensor_a is None:
            failures["non_drop"].append({"name": name, "reason": "missing in A"})
            continue
        if tensor_a.dims != tensor_b.dims or tensor_a.type_code != tensor_b.type_code:
            failures["non_drop"].append(
                {
                    "name": name,
                    "reason": "shape_or_type",
                    "a": {"dims": tensor_a.dims, "type": tensor_a.type_code},
                    "b": {"dims": tensor_b.dims, "type": tensor_b.type_code},
                }
            )
            continue
        if gguf_tensor_sha256(file_a, name) != gguf_tensor_sha256(file_b, name):
            failures["non_drop"].append(
                {
                    "name": name,
                    "reason": "payload",
                    "sha256_a": gguf_tensor_sha256(file_a, name),
                    "sha256_b": gguf_tensor_sha256(file_b, name),
                }
            )
    checks["non_drop_tensors_identical"] = not failures["non_drop"]

    fallback_a = resolved_a.policy.fallback_dtype.upper()
    for name in drop_gguf:
        tensor_a = file_a.tensors.get(name)
        tensor_b = file_b.tensors.get(name)
        entry_a = plan_a.get(name)
        entry_b = plan_b.get(name)
        a_ok = (
            tensor_a is not None
            and entry_a is not None
            and entry_a.storage_type == fallback_a
            and entry_a.stored_input_dim == entry_a.logical_input_dim
            and tensor_a.dims[0] == entry_a.stored_input_dim
        )
        b_ok = (
            tensor_b is not None
            and entry_a is not None
            and entry_b is not None
            and entry_b.storage_type in {"Q8_0_64", "Q4_0_64"}
            and entry_b.logical_input_dim == entry_a.logical_input_dim
            and tensor_b.dims[0] == entry_b.stored_input_dim
        )
        if not (a_ok and b_ok):
            failures["drop_role"].append(
                {
                    "name": name,
                    "a": None if tensor_a is None else {
                        "type": tensor_a.type_code, "dims": tensor_a.dims,
                    },
                    "b": None if tensor_b is None else {
                        "type": tensor_b.type_code, "dims": tensor_b.dims,
                    },
                }
            )
    checks["drop_role_restricted_differences"] = not failures["drop_role"]

    metadata_diffs: list[dict[str, Any]] = []
    for key in sorted(set(file_a.metadata) | set(file_b.metadata)):
        value_a = file_a.metadata.get(key, "<absent>")
        value_b = file_b.metadata.get(key, "<absent>")
        if value_a == value_b:
            continue
        entry = {"key": key, "a": value_a, "b": value_b}
        if key.startswith(f"{PLAN_METADATA_PREFIX}."):
            entry["whitelisted"] = True
        else:
            entry["whitelisted"] = False
            failures["metadata"].append(entry)
        metadata_diffs.append(entry)
    checks["metadata_diffs_only_whitelisted"] = not failures["metadata"]

    report = {
        "gguf_a": str(gguf_a),
        "gguf_b": str(gguf_b),
        "tensor_counts": {"a": file_a.tensor_count, "b": file_b.tensor_count},
        "dtype_counts": {"a": counts_a, "b": counts_b},
        "quant_tensor_mapping": mapping,
        "drop_role": drop_role,
        "drop_role_gguf_count": len(drop_gguf),
        "checks": checks,
        "failures": failures,
        "metadata_diffs": metadata_diffs,
        "details": details,
    }
    gate_checks = [
        "tensor_count_matches",
        "plan_covers_tensor_sets",
        "dtype_counts_match_plans",
        "plan_types_and_dims_match_tensors",
        "sidecar_quant_tensors_mapped",
        "quantized_tensor_payloads_identical",
        "drop_role_gguf_count",
        "non_drop_tensor_sets",
        "non_drop_tensors_identical",
        "drop_role_restricted_differences",
        "metadata_diffs_only_whitelisted",
    ]
    passed = all(checks[key] for key in gate_checks)
    report["summary"] = "pass" if passed else "fail"
    return passed, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Strict A/B identity check over paired sidecar directories and "
            "optional GGUF exports."
        )
    )
    parser.add_argument("--sidecar-a", type=Path, required=True)
    parser.add_argument("--sidecar-b", type=Path, required=True)
    parser.add_argument("--gguf-a", type=Path)
    parser.add_argument("--gguf-b", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drop-role", required=True)
    parser.add_argument("--expected-drop", type=int, required=True)
    parser.add_argument("--gguf-expected-tensors", type=int)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output file: {args.output}")

    sidecar_passed, sidecar_report = check_sidecars(
        args.sidecar_a, args.sidecar_b, args.drop_role, args.expected_drop
    )
    overall = sidecar_passed
    if args.gguf_a is not None or args.gguf_b is not None:
        if args.gguf_a is None or args.gguf_b is None:
            raise SystemExit("--gguf-a and --gguf-b must be provided together")
        gguf_passed, gguf_report = check_ggufs(
            args.gguf_a, args.gguf_b, args.sidecar_a, args.drop_role,
            args.expected_drop,
            args.gguf_expected_tensors,
        )
        overall = overall and gguf_passed
        gguf_scope = "checked"
    else:
        gguf_report = "skipped"
        gguf_scope = "skipped"

    report = {
        "sidecar_check": sidecar_report,
        "gguf_check": gguf_report,
        "gguf_scope": gguf_scope,
        "summary": "pass" if overall else "fail",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if overall:
        print(f"A/B identity check: PASS ({args.output})")
    else:
        sidecar_failed = [
            key for key, value in sidecar_report["checks"].items() if not value
        ]
        message = f"A/B identity check: FAIL (sidecar: {sidecar_failed}"
        if isinstance(gguf_report, dict):
            gguf_failed = [
                key for key, value in gguf_report["checks"].items() if not value
            ]
            message += f", gguf: {gguf_failed}"
        message += ")"
        print(message)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
