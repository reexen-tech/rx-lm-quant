#!/usr/bin/env python3
"""Generate the production ADA300 FP32-coefficient LUT header from abc_lut JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path


TABLES = {
    "exponential": ("exponential_exp2_fp32_lut.json", "exp2", "[0,1) exp2 core"),
    "sin": ("sin_halfpi_fp32_lut.json", "sin", "[0,pi/2] shared sin core"),
    "reciprocal": ("reciprocal_normalized_fp32_lut.json", "reciprocal", "[1,2) normalized core"),
    "rsqrt": ("rsqrt_normalized_fp32_lut.json", "rsqrt", "[1,2) normalized core"),
    "sqrt": ("sqrt_normalized_fp32_lut.json", "sqrt", "[1,2) normalized core"),
    "log": ("log_normalized_fp32_lut.json", "log", "[1,2) normalized core"),
}

SEGMENT_LAYOUTS = {
    16: {
        "output_dir": "ada300_bxc_16segments",
        "runner": "lut_fp/test_ada300_bxc_16seg.py",
    },
    31: {
        "output_dir": "ada300_bxc_31segments",
        "runner": "lut_fp/test_ada300_bxc_31seg.py",
    },
    63: {
        "output_dir": "ada300_bxc_63segments",
        "runner": "lut_fp/test_ada300_bxc_63seg.py",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_hex(value: float) -> str:
    return f"{f32(value).hex()}f"


def effective_f32_range_max(value: float) -> float:
    """Largest FP32 value accepted by the runner's range_float upper bound."""
    candidate = f32(value)
    if candidate <= value:
        return candidate
    bits = struct.unpack("<I", struct.pack("<f", candidate))[0]
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]


def git_value(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def load_table(path: Path, json_key: str, *, num_segments: int) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    payload = json.loads(path.read_text())[json_key]
    if payload["num_segments"] != num_segments or len(payload["segments"]) != num_segments:
        raise ValueError(f"{path}: expected exactly {num_segments} segments")

    thresholds = []
    compare_max = []
    quadratic = []
    slopes = []
    offsets = []
    for index, segment in enumerate(payload["segments"]):
        if segment["segment_id"] != index:
            raise ValueError(f"{path}: non-contiguous segment id at {index}")
        thresholds.append(f32(segment["threshold_quantized"][1]))
        compare_max.append(effective_f32_range_max(segment["range_float"][1]))
        coefficients = segment.get("coefficients_fp32")
        if coefficients is None:
            coefficients = segment["coefficients_float"]
        quadratic.append(f32(coefficients.get("a", 0.0)))
        slopes.append(f32(coefficients["b"]))
        offsets.append(f32(coefficients["c"]))
    return thresholds, compare_max, quadratic, slopes, offsets


def load_layout(abc_root: Path, num_segments: int, fit_scheme: str) -> tuple[dict, dict]:
    layout = SEGMENT_LAYOUTS[num_segments]
    if fit_scheme == "quadratic":
        output_dir = layout["output_dir"].replace("ada300_bxc", "ada300_abc")
        json_root = abc_root / "lut_fp_abc/output" / output_dir
        runner = abc_root / layout["runner"].replace("lut_fp/", "lut_fp_abc/").replace("bxc_", "abc_")
    else:
        output_dir = layout["output_dir"]
        json_root = abc_root / "lut_fp/output" / output_dir
        runner = abc_root / layout["runner"]
    tables = {}
    sources = {}
    for name, (filename, json_key, semantics) in TABLES.items():
        path = json_root / filename
        tables[name] = load_table(path, json_key, num_segments=num_segments)
        sources[name] = {
            "path": str(path.relative_to(abc_root)),
            "sha256": sha256(path),
            "segments": num_segments,
            "semantics": semantics,
        }
    return tables, {
        "output_dir": output_dir,
        "runner": {"path": str(runner.relative_to(abc_root)), "sha256": sha256(runner)},
        "tables": sources,
    }


def render_array(symbol: str, values: list[float]) -> str:
    body = "\n".join(f"    {f32_hex(value)}," for value in values)
    return f"static const float {symbol}[GGML_REEX_LUT_SEGMENTS] = {{\n{body}\n}};\n"


def render_table_block(tables: dict, sources: dict, fit_scheme: str) -> list[str]:
    lines: list[str] = []
    for name, (_, _, semantics) in TABLES.items():
        thresholds, compare_max, quadratic, slopes, offsets = tables[name]
        lines.append(f"/* {name}: {semantics}; fit={fit_scheme}; JSON sha256={sources[name]['sha256']} */")
        lines.append(render_array(f"ggml_reex_{name}_fp32_threshold", thresholds).rstrip())
        lines.append(render_array(f"ggml_reex_{name}_fp32_compare_max", compare_max).rstrip())
        lines.append(render_array(f"ggml_reex_{name}_fp32_a", quadratic).rstrip())
        lines.append(render_array(f"ggml_reex_{name}_fp32_b", slopes).rstrip())
        lines.append(render_array(f"ggml_reex_{name}_fp32_c", offsets).rstrip())
        lines.append("")
    return lines


def render_table_header(layout_tables: dict[int, dict], layout_sources: dict[int, dict], fit_scheme: str) -> str:
    lines = [
        "/* Auto-generated by tests/reex/scripts/generate_ada300_lut_header.py. Do not edit. */",
        f"/* {fit_scheme} ADA300 FP32-coefficient tables; GGML_REEX_LUT_SEGMENTS selects branch. */",
        f"#ifndef GGML_REEX_LUT_DATA_{fit_scheme.upper()}_H",
        f"#define GGML_REEX_LUT_DATA_{fit_scheme.upper()}_H",
        "",
        "#ifdef GGML_REEX_LUT",
        '#include "ggml-reex-lut-config.h"',
        "",
    ]
    segment_values = sorted(SEGMENT_LAYOUTS)
    for index, num_segments in enumerate(segment_values):
        if index == 0:
            lines.append(f"#if GGML_REEX_LUT_SEGMENTS == {num_segments}")
        else:
            lines.append(f"#elif GGML_REEX_LUT_SEGMENTS == {num_segments}")
        source_prefix = "lut_fp_abc" if fit_scheme == "quadratic" else "lut_fp"
        lines.append(f"/* Source: abc_lut/{source_prefix}/output/... */")
        lines.extend(render_table_block(layout_tables[num_segments], layout_sources[num_segments]["tables"], fit_scheme))
    lines.extend(
        [
            "#else",
            '#error "GGML_REEX_LUT_SEGMENTS must be 16, 31, or 63"',
            "#endif",
            "",
            "#endif /* GGML_REEX_LUT */",
            "",
            f"#endif /* GGML_REEX_LUT_DATA_{fit_scheme.upper()}_H */",
            "",
        ]
    )
    return "\n".join(lines)


def build_manifest(
    abc_root: Path,
    repo: Path,
    header_path: Path,
    header_hash: str,
    layouts: dict[str, dict[int, dict]],
) -> dict:
    return {
        "schema": "ada300-pwnl-lut-data-v1",
        "abc_lut": {
            "commit": git_value(abc_root, "rev-parse", "HEAD"),
            "dirty": bool(git_value(abc_root, "status", "--porcelain")),
        },
        "fit_schemes": ["linear", "quadratic"],
        "default_segments": 16,
        "supported_segments": sorted(SEGMENT_LAYOUTS),
        "coefficient_precision": "fp32",
        "optimized_output_precision": "fp32",
        "supported_output_precisions": ["mixed_fp16", "fp32"],
        "segment_compare": "effective FP32 upper bound derived from range_float",
        "layouts": {
            fit: {str(num_segments): metadata[num_segments] for num_segments in sorted(SEGMENT_LAYOUTS)}
            for fit, metadata in layouts.items()
        },
        "header": {"path": str(header_path.resolve().relative_to(repo)), "sha256": header_hash},
    }


def main() -> None:
    script = Path(__file__).resolve()
    repo = script.parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--abc-lut-root", type=Path, default=script.parents[5] / "abc_lut")
    parser.add_argument("--header", type=Path, default=repo / "ggml/include/reex/ggml-reex-lut-data.h")
    parser.add_argument("--linear-header", type=Path, default=repo / "ggml/include/reex/ggml-reex-lut-data-linear.h")
    parser.add_argument("--quadratic-header", type=Path, default=repo / "ggml/include/reex/ggml-reex-lut-data-quadratic.h")
    parser.add_argument("--manifest", type=Path, default=repo / "ggml/include/reex/ggml-reex-lut-data.manifest.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    abc_root = args.abc_lut_root.resolve()
    rendered: dict[str, tuple[Path, str, dict[int, dict]]] = {}
    for fit_scheme, output_path in (("linear", args.linear_header), ("quadratic", args.quadratic_header)):
        layout_tables: dict[int, dict] = {}
        layout_meta: dict[int, dict] = {}
        for num_segments in sorted(SEGMENT_LAYOUTS):
            tables, meta = load_layout(abc_root, num_segments, fit_scheme)
            layout_tables[num_segments] = tables
            layout_meta[num_segments] = meta
        header_text = render_table_header(layout_tables, layout_meta, fit_scheme)
        rendered[fit_scheme] = (output_path, header_text, layout_meta)
    dispatch_text = """/* Auto-generated by tests/reex/scripts/generate_ada300_lut_header.py. Do not edit. */
#ifndef GGML_REEX_LUT_DATA_H
#define GGML_REEX_LUT_DATA_H

#ifdef GGML_REEX_LUT
#ifdef GGML_REEX_LUT_QUADRATIC_FIT
#include "ggml-reex-lut-data-quadratic.h"
#else
#include "ggml-reex-lut-data-linear.h"
#endif
#endif /* GGML_REEX_LUT */

#endif /* GGML_REEX_LUT_DATA_H */
"""
    header_hash = hashlib.sha256(dispatch_text.encode()).hexdigest()
    manifest = build_manifest(
        abc_root, repo, args.header, header_hash,
        {fit: metadata for fit, (_, _, metadata) in rendered.items()})
    manifest["headers"] = {
        fit: {
            "path": str(path.resolve().relative_to(repo)),
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
        }
        for fit, (path, content, _) in rendered.items()
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    if args.check:
        checks = [(args.header, dispatch_text)] + [(path, content) for path, content, _ in rendered.values()]
        for path, content in checks:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"generated header differs: {path}")
        if not args.manifest.exists() or args.manifest.read_text() != manifest_text:
            raise SystemExit(f"generated manifest differs: {args.manifest}")
        print(f"PASS header={header_hash}")
        return

    args.header.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    for path, content, _ in rendered.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    args.header.write_text(dispatch_text)
    args.manifest.write_text(manifest_text)
    print(f"wrote {args.header} sha256={header_hash}")
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
