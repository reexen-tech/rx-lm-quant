#!/usr/bin/env python3
"""Compare two VLPPL002 full-logit files without loading them into memory."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import sys
from typing import BinaryIO

import numpy as np


MAGIC = b"VLPPL002"
SCOPES = ("T_ans", "T_first", "T_post")
F32_DTYPE = np.dtype("=f4")


def _read_exact(handle: BinaryIO, size: int, context: str) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"truncated VLPPL002 file while reading {context}")
    return data


def _read_u32(handle: BinaryIO, context: str) -> int:
    return struct.unpack("=I", _read_exact(handle, 4, context))[0]


def _read_i32(handle: BinaryIO, context: str) -> int:
    return struct.unpack("=i", _read_exact(handle, 4, context))[0]


def _read_u64(handle: BinaryIO, context: str) -> int:
    return struct.unpack("=Q", _read_exact(handle, 8, context))[0]


def _read_string(handle: BinaryIO, context: str) -> bytes:
    size = _read_u32(handle, f"{context} length")
    return _read_exact(handle, size, context)


def _display_string(value: bytes) -> str:
    return value.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class RecordDescriptor:
    sample_id: bytes
    layout_hash: int
    prefix_tokens: int
    prefix_positions: int
    chunks: tuple[tuple[int, int, int, bytes], ...]
    answer_tokens: bytes
    rows: tuple[tuple[int, int, int, int, int], ...]


def _read_record_descriptor(
    handle: BinaryIO,
    record_index: int,
    label: str,
) -> RecordDescriptor:
    context = f"{label} record {record_index}"
    sample_id = _read_string(handle, f"{context} sample id")
    layout_hash = _read_u64(handle, f"{context} layout hash")
    prefix_tokens = _read_u64(handle, f"{context} prefix tokens")
    prefix_positions = _read_i32(handle, f"{context} prefix positions")

    chunks = []
    for chunk_index in range(_read_u32(handle, f"{context} chunk count")):
        chunk_context = f"{context} chunk {chunk_index}"
        chunks.append(
            (
                _read_u32(handle, f"{chunk_context} type"),
                _read_u64(handle, f"{chunk_context} token count"),
                _read_i32(handle, f"{chunk_context} position count"),
                _read_string(handle, f"{chunk_context} id"),
            )
        )

    answer_count = _read_u32(handle, f"{context} answer token count")
    if answer_count == 0:
        raise ValueError(f"{context} has no answer tokens")
    answer_tokens = _read_exact(
        handle,
        answer_count * 4,
        f"{context} answer tokens",
    )

    row_count = _read_u32(handle, f"{context} score row count")
    if row_count == 0:
        raise ValueError(f"{context} has no score rows")
    rows = []
    for row_index in range(row_count):
        row_context = f"{context} score row {row_index}"
        rows.append(
            (
                _read_u64(handle, f"{row_context} token position"),
                _read_i32(handle, f"{row_context} decoder position"),
                _read_i32(handle, f"{row_context} source chunk index"),
                _read_i32(handle, f"{row_context} answer token index"),
                _read_i32(handle, f"{row_context} target token"),
            )
        )

    answer_rows = sum(row[3] >= 0 for row in rows)
    if answer_rows != answer_count:
        raise ValueError(
            f"{context} answer score-row count {answer_rows} does not match "
            f"answer token count {answer_count}"
        )

    return RecordDescriptor(
        sample_id=sample_id,
        layout_hash=layout_hash,
        prefix_tokens=prefix_tokens,
        prefix_positions=prefix_positions,
        chunks=tuple(chunks),
        answer_tokens=answer_tokens,
        rows=tuple(rows),
    )


def _read_logits_row(
    handle: BinaryIO,
    vocab: int,
    label: str,
    record_index: int,
    row_index: int,
) -> np.ndarray:
    context = f"{label} record {record_index} logits row {row_index}"
    data = _read_exact(handle, vocab * F32_DTYPE.itemsize, context)
    logits = np.frombuffer(data, dtype=F32_DTYPE, count=vocab)
    if not np.isfinite(logits).all():
        raise ValueError(f"non-finite logits in {context}")
    return logits


def _row_log_probabilities(
    logits: np.ndarray,
    target_token: int,
    context: str,
) -> tuple[np.ndarray, float, int]:
    if target_token < 0 or target_token >= logits.size:
        raise ValueError(
            f"target token {target_token} is outside vocabulary in {context}"
        )
    top_token = int(np.argmax(logits))
    max_logit = logits[top_token]
    shifted = (logits - max_logit).astype(np.float64)
    log_z = float(max_logit) + math.log(float(np.exp(shifted).sum()))
    log_probabilities = logits.astype(np.float64) - log_z
    return log_probabilities, -float(log_probabilities[target_token]), top_token


@dataclass
class ScopeTotals:
    reference_item_nll: list[float] = field(default_factory=list)
    candidate_item_nll: list[float] = field(default_factory=list)
    item_kl: list[float] = field(default_factory=list)
    item_same_top: list[float] = field(default_factory=list)
    reference_nll_sum: float = 0.0
    candidate_nll_sum: float = 0.0
    kl_sum: float = 0.0
    same_top_count: int = 0
    token_count: int = 0

    def add_item(
        self,
        reference_nll: list[float],
        candidate_nll: list[float],
        kl: list[float],
        same_top: list[bool],
        scope: str,
        sample_id: bytes,
    ) -> None:
        if not reference_nll:
            raise ValueError(
                f"sample {_display_string(sample_id)!r} has no rows in scope {scope}"
            )
        count = len(reference_nll)
        self.reference_item_nll.append(math.fsum(reference_nll) / count)
        self.candidate_item_nll.append(math.fsum(candidate_nll) / count)
        self.item_kl.append(math.fsum(kl) / count)
        self.item_same_top.append(sum(same_top) / count)
        self.reference_nll_sum += math.fsum(reference_nll)
        self.candidate_nll_sum += math.fsum(candidate_nll)
        self.kl_sum += math.fsum(kl)
        self.same_top_count += sum(same_top)
        self.token_count += count


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    remainder = position - lower
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] * (1.0 - remainder) + ordered[upper] * remainder


def _model_metrics(item_nll: list[float], nll_sum: float, count: int) -> dict:
    item_macro_nll = _mean(item_nll)
    token_micro_nll = nll_sum / count
    return {
        "item_macro_nll": item_macro_nll,
        "item_macro_ppl": math.exp(item_macro_nll),
        "token_micro_nll": token_micro_nll,
        "token_micro_ppl": math.exp(token_micro_nll),
    }


def _scope_result(totals: ScopeTotals) -> dict:
    return {
        "items": len(totals.item_kl),
        "score_positions": totals.token_count,
        "reference": _model_metrics(
            totals.reference_item_nll,
            totals.reference_nll_sum,
            totals.token_count,
        ),
        "candidate": _model_metrics(
            totals.candidate_item_nll,
            totals.candidate_nll_sum,
            totals.token_count,
        ),
        "kl_reference_candidate": {
            "item_macro": _mean(totals.item_kl),
            "token_micro": totals.kl_sum / totals.token_count,
            "item_p95": _percentile(totals.item_kl, 0.95),
            "item_max": max(totals.item_kl),
        },
        "same_top": {
            "item_macro": _mean(totals.item_same_top),
            "token_micro": totals.same_top_count / totals.token_count,
        },
    }


def _read_header(handle: BinaryIO, label: str) -> tuple[int, int]:
    if _read_exact(handle, len(MAGIC), f"{label} magic") != MAGIC:
        raise ValueError(f"invalid {label} VLPPL002 magic")
    vocab = _read_i32(handle, f"{label} vocabulary size")
    items = _read_u64(handle, f"{label} item count")
    if vocab <= 0:
        raise ValueError(f"invalid {label} vocabulary size: {vocab}")
    if items == 0:
        raise ValueError(f"{label} VLPPL002 file contains no items")
    return vocab, items


def _verify_descriptor(
    reference: RecordDescriptor,
    candidate: RecordDescriptor,
    record_index: int,
) -> None:
    if reference.sample_id != candidate.sample_id:
        raise ValueError(
            f"record {record_index} sample id mismatch: "
            f"{_display_string(reference.sample_id)!r} != "
            f"{_display_string(candidate.sample_id)!r}"
        )
    if reference != candidate:
        raise ValueError(
            f"record {record_index} descriptor mismatch for sample "
            f"{_display_string(reference.sample_id)!r}"
        )


def compare_vlppl(reference_path: Path, candidate_path: Path) -> dict:
    """Stream and compare two matching VLPPL002 files."""
    reference_path = Path(reference_path)
    candidate_path = Path(candidate_path)
    totals = {scope: ScopeTotals() for scope in SCOPES}

    with reference_path.open("rb") as reference, candidate_path.open("rb") as candidate:
        reference_vocab, reference_items = _read_header(reference, "reference")
        candidate_vocab, candidate_items = _read_header(candidate, "candidate")
        if reference_vocab != candidate_vocab:
            raise ValueError(
                f"vocabulary mismatch: {reference_vocab} != {candidate_vocab}"
            )
        if reference_items != candidate_items:
            raise ValueError(
                f"item count mismatch: {reference_items} != {candidate_items}"
            )

        for record_index in range(reference_items):
            reference_descriptor = _read_record_descriptor(
                reference, record_index, "reference"
            )
            candidate_descriptor = _read_record_descriptor(
                candidate, record_index, "candidate"
            )
            _verify_descriptor(
                reference_descriptor,
                candidate_descriptor,
                record_index,
            )

            item_metrics = {
                scope: {"reference": [], "candidate": [], "kl": [], "same": []}
                for scope in SCOPES
            }
            for row_index, row in enumerate(reference_descriptor.rows):
                reference_logits = _read_logits_row(
                    reference,
                    reference_vocab,
                    "reference",
                    record_index,
                    row_index,
                )
                candidate_logits = _read_logits_row(
                    candidate,
                    reference_vocab,
                    "candidate",
                    record_index,
                    row_index,
                )
                target_token = row[4]
                context = (
                    f"record {record_index} score row {row_index} "
                    f"for sample {_display_string(reference_descriptor.sample_id)!r}"
                )
                reference_log_p, reference_nll, reference_top = (
                    _row_log_probabilities(reference_logits, target_token, context)
                )
                candidate_log_p, candidate_nll, candidate_top = (
                    _row_log_probabilities(candidate_logits, target_token, context)
                )
                kl = float(
                    np.sum(
                        np.exp(reference_log_p)
                        * (reference_log_p - candidate_log_p),
                        dtype=np.float64,
                    )
                )
                same_top = reference_top == candidate_top

                row_scopes = ["T_post"]
                if row[3] >= 0:
                    row_scopes.append("T_ans")
                if row[3] == 0:
                    row_scopes.append("T_first")
                for scope in row_scopes:
                    item_metrics[scope]["reference"].append(reference_nll)
                    item_metrics[scope]["candidate"].append(candidate_nll)
                    item_metrics[scope]["kl"].append(kl)
                    item_metrics[scope]["same"].append(same_top)

            for scope in SCOPES:
                metrics = item_metrics[scope]
                totals[scope].add_item(
                    metrics["reference"],
                    metrics["candidate"],
                    metrics["kl"],
                    metrics["same"],
                    scope,
                    reference_descriptor.sample_id,
                )

        if reference.read(1):
            raise ValueError("reference VLPPL002 file contains trailing data")
        if candidate.read(1):
            raise ValueError("candidate VLPPL002 file contains trailing data")

    return {
        "inputs": {
            "reference": str(reference_path),
            "candidate": str(candidate_path),
        },
        "format": "VLPPL002",
        "vocab": reference_vocab,
        "items": reference_items,
        "scopes": {scope: _scope_result(totals[scope]) for scope in SCOPES},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream two VLPPL002 files and report PPL, KL(reference||candidate), "
            "and top-token agreement."
        )
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write JSON to a new file instead of stdout; existing files are rejected",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"refusing to overwrite output file: {args.output}")

    result = compare_vlppl(args.reference, args.candidate)
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(serialized)
    else:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(serialized)


if __name__ == "__main__":
    main()
