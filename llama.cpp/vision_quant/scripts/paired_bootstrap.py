#!/usr/bin/env python3
"""Paired bootstrap delta analysis for two matching VLPPL002 files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from vision_quant.scripts.compare_vlppl import (
    SCOPES,
    _display_string,
    _read_header,
    _read_logits_row,
    _read_record_descriptor,
    _row_log_probabilities,
    _verify_descriptor,
)


def paired_bootstrap(
    a_path: Path,
    b_path: Path,
    scope: str,
    iterations: int,
    seed: int,
) -> dict:
    """Stream A and B and bootstrap the per-item NLL delta (B - A)."""

    if scope not in SCOPES:
        raise ValueError(f"unsupported scope: {scope}")
    a_path = Path(a_path)
    b_path = Path(b_path)

    item_deltas: list[float] = []
    a_nll_items: list[float] = []
    b_nll_items: list[float] = []
    a_nll_rows: list[float] = []
    b_nll_rows: list[float] = []
    non_finite = 0

    with a_path.open("rb") as a_handle, b_path.open("rb") as b_handle:
        a_vocab, a_items = _read_header(a_handle, "A")
        b_vocab, b_items = _read_header(b_handle, "B")
        if a_vocab != b_vocab:
            raise ValueError(f"vocabulary mismatch: {a_vocab} != {b_vocab}")
        if a_items != b_items:
            raise ValueError(f"item count mismatch: {a_items} != {b_items}")

        for record_index in range(a_items):
            a_descriptor = _read_record_descriptor(a_handle, record_index, "A")
            b_descriptor = _read_record_descriptor(b_handle, record_index, "B")
            _verify_descriptor(a_descriptor, b_descriptor, record_index)

            a_rows: list[float] = []
            b_rows: list[float] = []
            for row_index, row in enumerate(a_descriptor.rows):
                context = (
                    f"record {record_index} score row {row_index} for sample "
                    f"{_display_string(a_descriptor.sample_id)!r}"
                )
                a_logits = _read_logits_row(
                    a_handle, a_vocab, "A", record_index, row_index
                )
                b_logits = _read_logits_row(
                    b_handle, b_vocab, "B", record_index, row_index
                )
                target_token = row[4]
                _a_log_p, a_nll, _a_top = _row_log_probabilities(
                    a_logits, target_token, context
                )
                _b_log_p, b_nll, _b_top = _row_log_probabilities(
                    b_logits, target_token, context
                )

                row_scopes = ["T_post"]
                if row[3] >= 0:
                    row_scopes.append("T_ans")
                if row[3] == 0:
                    row_scopes.append("T_first")
                if scope in row_scopes:
                    a_rows.append(a_nll)
                    b_rows.append(b_nll)
                    a_nll_rows.append(a_nll)
                    b_nll_rows.append(b_nll)

            if not a_rows:
                raise ValueError(
                    f"sample {_display_string(a_descriptor.sample_id)!r} has no "
                    f"rows in scope {scope}"
                )
            # item_macro definition: per-item NLL is the fsum/mean over the
            # scope rows of that item (compare_vlppl ScopeTotals.add_item).
            item_a = math.fsum(a_rows) / len(a_rows)
            item_b = math.fsum(b_rows) / len(b_rows)
            a_nll_items.append(item_a)
            b_nll_items.append(item_b)
            item_deltas.append(item_b - item_a)

        if a_handle.read(1) or b_handle.read(1):
            raise ValueError("VLPPL002 files contain trailing data")

    non_finite += sum(
        1 for value in a_nll_rows + b_nll_rows if not math.isfinite(value)
    )
    non_finite += sum(
        1 for value in item_deltas if not math.isfinite(value)
    )
    if non_finite:
        raise ValueError(f"non-finite NLL values encountered: {non_finite}")

    deltas = np.asarray(item_deltas, dtype=np.float64)
    n_items = deltas.size
    mean_delta = float(deltas.mean()) if n_items else 0.0
    rng = np.random.default_rng(seed)
    boot_means = (
        deltas[rng.integers(0, n_items, size=(iterations, n_items))].mean(axis=1)
        if n_items
        else np.zeros(iterations)
    )
    ci_low, ci_high = (
        (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))
        if n_items
        else (0.0, 0.0)
    )
    token_micro_a = math.fsum(a_nll_rows) / len(a_nll_rows)
    token_micro_b = math.fsum(b_nll_rows) / len(b_nll_rows)

    return {
        "inputs": {
            "a": str(a_path),
            "b": str(b_path),
        },
        "format": "VLPPL002",
        "vocab": a_vocab,
        "scope": scope,
        "iterations": iterations,
        "seed": seed,
        "items": n_items,
        "tokens_total": len(a_nll_rows),
        "a_item_macro_nll": (math.fsum(a_nll_items) / n_items) if n_items else 0.0,
        "b_item_macro_nll": (math.fsum(b_nll_items) / n_items) if n_items else 0.0,
        "mean_delta_nll": mean_delta,
        "delta_ci95": [ci_low, ci_high],
        "token_micro_delta_nll": token_micro_b - token_micro_a,
        "per_item_delta_nll": item_deltas,
        "non_finite_count": non_finite,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream two matching VLPPL002 files and bootstrap the per-item "
            "NLL delta (B - A) for one scope."
        )
    )
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", default="T_ans", choices=list(SCOPES))
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite output file: {args.output}")
    if args.iterations <= 0:
        raise ValueError(f"iterations must be positive: {args.iterations}")

    result = paired_bootstrap(
        args.a, args.b, args.scope, args.iterations, args.seed
    )
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    sys.stdout.write(
        f"scope={result['scope']} items={result['items']} "
        f"mean_delta={result['mean_delta_nll']:.6g} "
        f"ci95=[{result['delta_ci95'][0]:.6g}, {result['delta_ci95'][1]:.6g}]\n"
    )


if __name__ == "__main__":
    main()
