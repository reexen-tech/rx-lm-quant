"""Dump and compare mmproj tensor dtype contracts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import gguf


def dump_gguf_tensors(path: str | Path) -> list[dict[str, Any]]:
    reader = gguf.GGUFReader(str(path))
    rows = []
    for tensor in reader.tensors:
        rows.append(
            {
                "name": tensor.name,
                "shape": [int(dim) for dim in tensor.shape],
                "n_elements": int(tensor.n_elements),
                "dtype": tensor.tensor_type.name,
            }
        )
    return rows


def write_dtype_manifest(path: str | Path, output: str | Path) -> Path:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = dump_gguf_tensors(path)
    payload = {
        "gguf": str(Path(path).resolve()),
        "tensor_count": len(rows),
        "dtype_counts": dict(Counter(row["dtype"] for row in rows)),
        "tensors": rows,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output_path


def compare_q8_block_contracts(
    block32: list[dict[str, Any]],
    block64: list[dict[str, Any]],
) -> dict[str, Any]:
    """Require identical names/shapes; Q8_0 may only become Q8_0_64."""

    by32 = {row["name"]: row for row in block32}
    by64 = {row["name"]: row for row in block64}
    missing_in_64 = sorted(set(by32) - set(by64))
    extra_in_64 = sorted(set(by64) - set(by32))
    mismatches: list[dict[str, Any]] = []
    quant_pair = 0
    for name, left in by32.items():
        right = by64.get(name)
        if right is None:
            continue
        if left["shape"] != right["shape"]:
            mismatches.append(
                {
                    "name": name,
                    "reason": "shape",
                    "q8_0": left,
                    "q8_0_64": right,
                }
            )
            continue
        if left["dtype"] == "Q8_0" and right["dtype"] == "Q8_0_64":
            quant_pair += 1
            continue
        if left["dtype"] != right["dtype"]:
            mismatches.append(
                {
                    "name": name,
                    "reason": "dtype",
                    "q8_0": left,
                    "q8_0_64": right,
                }
            )
    return {
        "ok": not missing_in_64 and not extra_in_64 and not mismatches,
        "quant_pair_count": quant_pair,
        "missing_in_64": missing_in_64,
        "extra_in_64": extra_in_64,
        "mismatches": mismatches,
    }
