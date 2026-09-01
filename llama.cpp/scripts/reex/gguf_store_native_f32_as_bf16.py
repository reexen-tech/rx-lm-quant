#!/usr/bin/env python3
"""Rewrite only Hugging Face native-F32 tensors (ssm_a, ssm_norm) to BF16.

Copies every other tensor byte-for-byte from an existing BF16 GGUF so the
experiment is isolated from the 241 HF-BF16 tensors that convert_hf_to_gguf
already forced to F32.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / "gguf-py").exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "gguf-py"))

import gguf

logger = logging.getLogger("gguf-native-f32-bf16")

NATIVE_F32_RE = re.compile(r"^blk\.\d+\.(ssm_a|ssm_norm\.weight)$")
EXPECTED_COUNT = 60


def is_native_hf_f32(name: str) -> bool:
    return NATIVE_F32_RE.fullmatch(name) is not None


def get_field_data(reader: gguf.GGUFReader, key: str) -> Any:
    field = reader.get_field(key)
    return field.contents() if field else None


def roundtrip_stats(src_f32: np.ndarray, recon_f32: np.ndarray) -> dict[str, float]:
    src = src_f32.reshape(-1).astype(np.float32, copy=False)
    recon = recon_f32.reshape(-1).astype(np.float32, copy=False)
    abs_err = np.abs(recon - src)
    denom = np.maximum(np.abs(src), np.float32(1e-12))
    rel_err = abs_err / denom
    return {
        "n": int(src.size),
        "min": float(src.min()) if src.size else 0.0,
        "max": float(src.max()) if src.size else 0.0,
        "max_abs": float(abs_err.max()) if src.size else 0.0,
        "mean_abs": float(abs_err.mean()) if src.size else 0.0,
        "max_rel": float(rel_err.max()) if src.size else 0.0,
        "mean_rel": float(rel_err.mean()) if src.size else 0.0,
        "n_changed": int(np.count_nonzero(abs_err)),
    }


def to_bf16(tensor: gguf.ReaderTensor) -> tuple[np.ndarray, dict[str, float]]:
    if tensor.tensor_type != gguf.GGMLQuantizationType.F32:
        raise ValueError(f"{tensor.name}: expected F32, got {tensor.tensor_type.name}")
    src = np.array(tensor.data, dtype=np.float32, copy=True)
    quant = gguf.quantize(src, gguf.GGMLQuantizationType.BF16)
    recon = gguf.dequantize(quant, gguf.GGMLQuantizationType.BF16)
    stats = roundtrip_stats(src, recon)
    stats["name"] = tensor.name
    stats["kind"] = "ssm_a" if tensor.name.endswith(".ssm_a") else "ssm_norm"
    return quant, stats


def copy_metadata(reader: gguf.GGUFReader, writer: gguf.GGUFWriter) -> None:
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if value is not None:
            writer.add_key_value(field.name, value, val_type, sub_type=sub_type)


def convert(reader: gguf.GGUFReader, output: Path, dry_run: bool) -> list[dict[str, float]]:
    converted: dict[str, np.ndarray] = {}
    stats_list: list[dict[str, float]] = []

    for tensor in reader.tensors:
        if not is_native_hf_f32(tensor.name):
            continue
        quant, stats = to_bf16(tensor)
        converted[tensor.name] = quant
        stats_list.append(stats)
        logger.info(
            "%s  F32 -> BF16  n=%d  range=[%.6g, %.6g]  max_abs=%.6g  max_rel=%.6g%%  changed=%d",
            tensor.name, stats["n"], stats["min"], stats["max"],
            stats["max_abs"], 100.0 * stats["max_rel"], stats["n_changed"],
        )

    if len(stats_list) != EXPECTED_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_COUNT} native-F32 tensors, found {len(stats_list)}"
        )

    if dry_run:
        logger.info("dry-run: not writing %s", output)
        return stats_list

    arch = get_field_data(reader, gguf.Keys.General.ARCHITECTURE)
    writer = gguf.GGUFWriter(output, arch=arch, endianess=reader.endianess)
    alignment = get_field_data(reader, gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment

    copy_metadata(reader, writer)

    payloads: list[np.ndarray] = []
    total_bytes = 0
    for tensor in reader.tensors:
        if tensor.name in converted:
            data = converted[tensor.name]
            writer.add_tensor_info(
                tensor.name, data.shape, data.dtype, data.nbytes,
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
        else:
            data = tensor.data
            writer.add_tensor_info(
                tensor.name, data.shape, data.dtype, data.nbytes,
                raw_dtype=tensor.tensor_type,
            )
        payloads.append(data)
        total_bytes += int(data.nbytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    bar = tqdm(desc="Writing", total=total_bytes, unit="byte", unit_scale=True)
    for data in payloads:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        bar.update(int(data.nbytes))
    bar.close()
    writer.close()
    logger.info("wrote %s", output)
    return stats_list


def summarize(stats_list: list[dict[str, float]]) -> dict[str, Any]:
    by_kind: dict[str, list[dict[str, float]]] = {"ssm_a": [], "ssm_norm": []}
    for row in stats_list:
        by_kind[str(row["kind"])].append(row)

    def kind_summary(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            "count": len(rows),
            "n": int(sum(r["n"] for r in rows)),
            "min": min(r["min"] for r in rows),
            "max": max(r["max"] for r in rows),
            "max_abs": max(r["max_abs"] for r in rows),
            "max_rel": max(r["max_rel"] for r in rows),
            "mean_rel": float(np.mean([r["mean_rel"] for r in rows])),
            "n_changed": int(sum(r["n_changed"] for r in rows)),
        }

    return {
        "tensors": len(stats_list),
        "ssm_a": kind_summary(by_kind["ssm_a"]),
        "ssm_norm": kind_summary(by_kind["ssm_norm"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Store Hugging Face native-F32 GGUF tensors as BF16, copy the rest.",
    )
    parser.add_argument("input", type=Path, help="source BF16 GGUF (e.g. Qwen3.5-35B-A3B-bf16.gguf)")
    parser.add_argument("output", type=Path, nargs="?", help="destination GGUF")
    parser.add_argument("--dry-run", action="store_true", help="report round-trip stats only")
    parser.add_argument("--stats-json", type=Path, help="write per-tensor round-trip stats")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if not args.dry_run and args.output is None:
        parser.error("output path is required unless --dry-run")
    if not args.dry_run and args.output.exists():
        parser.error(f"{args.output} already exists; refuse to overwrite")

    logger.info("loading %s", args.input)
    reader = gguf.GGUFReader(args.input, "r")
    stats_list = convert(reader, args.output, dry_run=args.dry_run)
    summary = summarize(stats_list)
    logger.info("summary: %s", json.dumps(summary, ensure_ascii=False))

    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(
            json.dumps({"summary": summary, "tensors": stats_list}, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("wrote %s", args.stats_json)


if __name__ == "__main__":
    main()
