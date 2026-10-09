#!/usr/bin/env python3
"""Build and validate the six-field MoE expert-reorder reference product.

The CUDA capture records the live router, stable expert-major dispatch
permutation, counts/offsets, and both input and sorted input hidden states.
This script combines that capture with the final router weights dumped by the
graph callback and publishes, per layer:

  expert_counts.npy          [E]       int32
  expert_offsets.npy         [E + 1]   int32
  sorted_expert_ids.npy      [T * K]   int32
  dispatch_indices.npy       [T * K]   int32
  sorted_gate_weights.npy    [T * K]   runtime floating dtype
  sorted_hidden_states.npy   [T * K,H] runtime floating dtype

The same six arrays are stored in expert_reorder.npz. The JSON manifest stores
shape, dtype, checksum, and semantics instead of duplicating large arrays as
text.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/mnt/data8t/zcx/rx-lm-quant/llama.cpp/output/case_00"
)
MMID_DIR = ROOT / "mmid_raw"
FINAL_FIELDS = (
    "expert_counts",
    "expert_offsets",
    "sorted_expert_ids",
    "dispatch_indices",
    "sorted_gate_weights",
    "sorted_hidden_states",
)
WEIGHT_BASES = (
    "ffn_moe_weights_scaled",
    "ffn_moe_weights_norm",
    "ffn_moe_weights_softmax",
    "ffn_moe_weights",
)
FLOAT_DTYPES = {
    "f32": np.float32,
    "f16": np.float16,
}


class ValidationError(RuntimeError):
    pass


def read_exact(path, dtype, count, label):
    path = Path(path)
    if not path.exists():
        raise ValidationError("missing %s: %s" % (label, path))
    values = np.fromfile(path, dtype=dtype)
    if values.size != count:
        raise ValidationError(
            "%s has %d elements, expected %d: %s"
            % (label, values.size, count, path)
        )
    return values


def read_float(path, ggml_type, count, label):
    if ggml_type == "bf16":
        bits = read_exact(path, np.uint16, count, label)
        return (bits.astype(np.uint32) << 16).view(np.float32)
    dtype = FLOAT_DTYPES.get(ggml_type)
    if dtype is None:
        raise ValidationError("unsupported %s dtype: %s" % (label, ggml_type))
    return read_exact(path, dtype, count, label)


def discover_captures():
    captures = {}
    for meta_path in sorted(MMID_DIR.glob("*.mmid.json")):
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        name = str(meta.get("name") or meta_path.name[:-len(".mmid.json")])
        layer = meta.get("layer")
        if layer is None:
            try:
                layer = int(name.rsplit("-", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValidationError("cannot determine layer for %s" % meta_path) from exc
        captures.setdefault(int(layer), []).append((name, meta_path, meta))
    return captures


def capture_prefix(meta_path):
    return Path(str(meta_path)[:-len(".mmid.json")])


def load_capture(name, meta_path, meta):
    prefix = capture_prefix(meta_path)
    try:
        n_experts = int(meta["n_experts"])
        n_tokens = int(meta["n_tokens"])
        topk = int(meta["n_expert_used"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError("invalid dimensions in %s" % meta_path) from exc
    if min(n_experts, n_tokens, topk) <= 0:
        raise ValidationError("non-positive dimensions in %s" % meta_path)

    n_rows = n_tokens * topk
    router = read_exact(
        str(prefix) + ".router.bin", np.int32, n_rows, "router"
    ).reshape(n_tokens, topk)

    dispatch_path = Path(str(prefix) + ".dispatch_indices.bin")
    if not dispatch_path.exists():
        dispatch_path = Path(str(prefix) + ".ids_dst.bin")
    dispatch = read_exact(dispatch_path, np.int32, n_rows, "dispatch_indices")

    offsets_path = Path(str(prefix) + ".expert_offsets.bin")
    if not offsets_path.exists():
        offsets_path = Path(str(prefix) + ".expert_bounds.bin")
    offsets = read_exact(offsets_path, np.int32, n_experts + 1, "expert_offsets")

    counts_path = Path(str(prefix) + ".expert_counts.bin")
    if counts_path.exists():
        counts = read_exact(counts_path, np.int32, n_experts, "expert_counts")
    else:
        counts = np.diff(offsets).astype(np.int32)

    result = {
        "name": name,
        "meta": meta,
        "n_experts": n_experts,
        "n_tokens": n_tokens,
        "topk": topk,
        "router": router,
        "dispatch_indices": dispatch,
        "expert_counts": counts,
        "expert_offsets": offsets,
    }

    hidden_size = int(meta.get("hidden_size", 0))
    sorted_path = Path(str(prefix) + ".sorted_hidden_states.bin")
    source_path = Path(str(prefix) + ".hidden_states.bin")
    if hidden_size > 0 and sorted_path.exists() and source_path.exists():
        hidden_type = str(meta.get("hidden_type", "f32"))
        result["hidden_type"] = hidden_type
        result["hidden_states"] = read_float(
            source_path, hidden_type, n_tokens * hidden_size, "hidden_states"
        ).reshape(n_tokens, hidden_size)
        result["sorted_hidden_states"] = read_float(
            sorted_path, hidden_type, n_rows * hidden_size, "sorted_hidden_states"
        ).reshape(n_rows, hidden_size)
    return result


def load_gate_weights(layer, n_tokens, topk):
    raw_dir = ROOT / "raw"
    for base in WEIGHT_BASES:
        stem = raw_dir / ("%s-%d" % (base, layer))
        meta_path = Path(str(stem) + ".json")
        bin_path = Path(str(stem) + ".bin")
        if not meta_path.exists() or not bin_path.exists():
            continue
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        weights = read_float(
            bin_path,
            str(meta.get("ggml_type")),
            n_tokens * topk,
            base,
        ).reshape(n_tokens, topk)
        return weights, base

    processed = ROOT / ("layer_%02d" % layer) / "router_expert_weights.npy"
    if processed.exists():
        weights = np.load(processed)
        if weights.shape != (n_tokens, topk):
            raise ValidationError(
                "router weights shape %s != (%d, %d)"
                % (weights.shape, n_tokens, topk)
            )
        return np.ascontiguousarray(weights), "router_expert_weights.npy"
    raise ValidationError("missing final router weights for layer %d" % layer)


def discover_graph_captures():
    meta_path = ROOT.parent / "run_metadata.json"
    if not meta_path.exists():
        raise ValidationError("missing run_metadata.json for graph-only reorder")
    with meta_path.open(encoding="utf-8") as f:
        run_meta = json.load(f)
    n_experts = int(run_meta.get("n_expert", 0))
    if n_experts <= 0:
        raise ValidationError("invalid n_expert in %s" % meta_path)

    captures = {}
    for layer_dir in sorted(ROOT.glob("layer_*")):
        if not layer_dir.is_dir():
            continue
        try:
            layer = int(layer_dir.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        router_path = layer_dir / "router_expert_ids.npy"
        hidden_path = layer_dir / "moe_hidden_states.npy"
        if not router_path.exists() or not hidden_path.exists():
            continue
        router = np.load(router_path, allow_pickle=False)
        hidden = np.load(hidden_path, allow_pickle=False)
        if router.ndim != 2:
            raise ValidationError("%s must have shape [T,K]" % router_path)
        n_tokens, topk = router.shape
        if hidden.ndim != 2 or hidden.shape[0] != n_tokens:
            raise ValidationError(
                "%s shape %s does not match router token count %d"
                % (hidden_path, hidden.shape, n_tokens)
            )
        dispatch = np.argsort(router.reshape(-1), kind="stable").astype(np.int32)
        counts = np.bincount(router.reshape(-1), minlength=n_experts).astype(np.int32)
        offsets = np.concatenate(
            (np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32))
        )
        capture = {
            "name": "ffn_moe_graph-%d" % layer,
            "meta": {"source": "graph_callback"},
            "n_experts": n_experts,
            "n_tokens": int(n_tokens),
            "topk": int(topk),
            "router": np.ascontiguousarray(router, dtype=np.int32),
            "dispatch_indices": dispatch,
            "expert_counts": counts,
            "expert_offsets": offsets,
            "hidden_type": str(hidden.dtype),
            "hidden_states": np.ascontiguousarray(hidden),
            "sorted_hidden_states": np.ascontiguousarray(hidden[dispatch // topk]),
        }
        captures[layer] = [capture]
    return captures


def validate_capture(capture):
    router = capture["router"]
    dispatch = capture["dispatch_indices"]
    counts = capture["expert_counts"]
    offsets = capture["expert_offsets"]
    n_experts = capture["n_experts"]
    n_rows = router.size

    if router.min() < 0 or router.max() >= n_experts:
        raise ValidationError("expert id outside [0, %d)" % n_experts)
    if any(np.unique(row).size != row.size for row in router):
        raise ValidationError("router contains a duplicate expert within a token")
    if not np.array_equal(np.sort(dispatch), np.arange(n_rows, dtype=np.int32)):
        raise ValidationError("dispatch_indices is not a permutation of [0, T*K)")
    if offsets[0] != 0 or offsets[-1] != n_rows or np.any(np.diff(offsets) < 0):
        raise ValidationError("expert_offsets is not a monotonic [0, T*K] boundary array")
    if not np.array_equal(counts, np.diff(offsets)):
        raise ValidationError("expert_counts != diff(expert_offsets)")

    flat_router = router.reshape(-1)
    histogram = np.bincount(flat_router, minlength=n_experts).astype(np.int32)
    if not np.array_equal(counts, histogram):
        raise ValidationError("expert_counts != router histogram")

    sorted_ids = flat_router[dispatch].astype(np.int32)
    expected_ids = np.repeat(np.arange(n_experts, dtype=np.int32), counts)
    if not np.array_equal(sorted_ids, expected_ids):
        raise ValidationError("dispatch order is not expert-major")
    for expert in range(n_experts):
        start, end = int(offsets[expert]), int(offsets[expert + 1])
        if np.any(np.diff(dispatch[start:end]) < 0):
            raise ValidationError("dispatch order is not stable for expert %d" % expert)

    if "sorted_hidden_states" in capture:
        expected_hidden = capture["hidden_states"][dispatch // router.shape[1]]
        if not np.array_equal(capture["sorted_hidden_states"], expected_hidden):
            raise ValidationError("captured sorted_hidden_states does not match dispatch_indices")
    return sorted_ids


def ensure_captures_agree(captures):
    reference = captures[0]
    fields = (
        "n_experts",
        "n_tokens",
        "topk",
        "router",
        "dispatch_indices",
        "expert_counts",
        "expert_offsets",
    )
    for capture in captures[1:]:
        for field in fields:
            lhs, rhs = reference[field], capture[field]
            equal = lhs == rhs if np.isscalar(lhs) else np.array_equal(lhs, rhs)
            if not equal:
                raise ValidationError(
                    "%s capture disagrees with %s on %s"
                    % (capture["name"], reference["name"], field)
                )


def hidden_capture_rank(capture):
    name = capture["name"]
    priorities = ("ffn_moe_gate_up-", "ffn_moe_up-", "ffn_moe_gate-")
    for rank, prefix in enumerate(priorities):
        if name.startswith(prefix):
            return rank
    return len(priorities)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_expert_map(router, dispatch, offsets, n_experts):
    topk = router.shape[1]
    result = {}
    for expert in range(n_experts):
        start, end = int(offsets[expert]), int(offsets[expert + 1])
        slots = dispatch[start:end]
        result[str(expert)] = [
            {"token_id": int(value // topk), "topk_slot": int(value % topk)}
            for value in slots
        ]
    return result


def publish_layer(layer, captures):
    for capture in captures:
        validate_capture(capture)
    ensure_captures_agree(captures)
    reference = captures[0]

    hidden_sources = [c for c in captures if "sorted_hidden_states" in c]
    if not hidden_sources:
        raise ValidationError("no dispatch-input op contains a sorted hidden-state capture")
    hidden_source = sorted(hidden_sources, key=hidden_capture_rank)[0]

    router = reference["router"]
    dispatch = reference["dispatch_indices"]
    weights, weight_source = load_gate_weights(layer, *router.shape)
    product = {
        "expert_counts": np.ascontiguousarray(reference["expert_counts"], dtype=np.int32),
        "expert_offsets": np.ascontiguousarray(reference["expert_offsets"], dtype=np.int32),
        "sorted_expert_ids": np.ascontiguousarray(router.reshape(-1)[dispatch], dtype=np.int32),
        "dispatch_indices": np.ascontiguousarray(dispatch, dtype=np.int32),
        "sorted_gate_weights": np.ascontiguousarray(weights.reshape(-1)[dispatch]),
        "sorted_hidden_states": np.ascontiguousarray(hidden_source["sorted_hidden_states"]),
    }

    layer_dir = ROOT / ("layer_%02d" % layer)
    layer_dir.mkdir(parents=True, exist_ok=True)
    input_dir = layer_dir / "inputs"
    output_dir = layer_dir / "outputs"
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    for name, values in product.items():
        np.save(output_dir / (name + ".npy"), values)
        # Keep root-level files as compatibility aliases for existing tooling.
        np.save(layer_dir / (name + ".npy"), values)
    np.savez(layer_dir / "expert_reorder.npz", **product)

    # Backward-compatible routing views used by the existing analysis scripts.
    inverse = np.empty(dispatch.size, dtype=np.int32)
    inverse[dispatch] = np.arange(dispatch.size, dtype=np.int32)
    np.save(layer_dir / "router_expert_ids.npy", router.astype(np.int32))
    np.save(layer_dir / "router_expert_weights.npy", weights)
    np.save(layer_dir / "moe_hidden_states.npy", hidden_source["hidden_states"])
    np.save(layer_dir / "expert_row_to_token_slot.npy", dispatch.astype(np.int32))
    np.save(layer_dir / "expert_bounds.npy", reference["expert_offsets"].astype(np.int32))
    np.save(layer_dir / "token_slot_to_row.npy", inverse.reshape(router.shape))

    expert_map = build_expert_map(
        router, dispatch, reference["expert_offsets"], reference["n_experts"]
    )
    with (layer_dir / "expert_token_map.json").open("w", encoding="utf-8") as f:
        json.dump(expert_map, f, ensure_ascii=False, indent=2)
    total = int(dispatch.size)
    load = {
        str(expert): {
            "count": int(product["expert_counts"][expert]),
            "ratio": float(product["expert_counts"][expert]) / total,
        }
        for expert in range(reference["n_experts"])
    }
    with (layer_dir / "expert_load_ratio.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_expert": reference["n_experts"],
                "n_tokens": reference["n_tokens"],
                "topk": reference["topk"],
                "total_assignments": total,
                "experts": load,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    semantics = {
        "expert_counts": "number of routed token slots assigned to each expert",
        "expert_offsets": "exclusive expert segment boundaries; expert e owns [offset[e], offset[e+1])",
        "sorted_expert_ids": "expert id for each expert-major row",
        "dispatch_indices": "expert-major row -> flattened token*K+topk_slot",
        "sorted_gate_weights": "final router weights gathered by dispatch_indices",
        "sorted_hidden_states": "expert input rows gathered in dispatch order",
    }
    descriptions_zh = {
        "expert_counts": "每个 expert 接收的 token-slot 数量",
        "expert_offsets": "每个 expert 在排序结果中的 exclusive segment 边界",
        "sorted_expert_ids": "每个 expert-major row 对应的 expert ID",
        "dispatch_indices": "从 sorted row 指向原始 token-major flat index",
        "sorted_gate_weights": "按 dispatch_indices 重排后的 gate weight",
        "sorted_hidden_states": "按 dispatch_indices 复制并重排后的 expert 输入数据",
    }
    tensor_meta = {}
    n_tokens, topk = router.shape
    hidden_size = int(product["sorted_hidden_states"].shape[1])
    n_experts = int(reference["n_experts"])
    output_shapes = {
        "expert_counts": ("[E]", "[E] = [%d]" % n_experts),
        "expert_offsets": ("[E + 1]", "[E + 1] = [%d + 1] = [%d]" % (n_experts, n_experts + 1)),
        "sorted_expert_ids": ("[T * K]", "[T * K] = [%d * %d] = [%d]" % (n_tokens, topk, n_tokens * topk)),
        "dispatch_indices": ("[T * K]", "[T * K] = [%d * %d] = [%d]" % (n_tokens, topk, n_tokens * topk)),
        "sorted_gate_weights": ("[T * K]", "[T * K] = [%d * %d] = [%d]" % (n_tokens, topk, n_tokens * topk)),
        "sorted_hidden_states": (
            "[T * K, D]",
            "[T * K, D] = [%d * %d, %d] = [%d, %d]"
            % (n_tokens, topk, hidden_size, n_tokens * topk, hidden_size),
        ),
    }
    for name in FINAL_FIELDS:
        path = output_dir / (name + ".npy")
        tensor_meta[name] = {
            "file": str(path.relative_to(layer_dir)),
            "dtype": str(product[name].dtype),
            "shape": list(product[name].shape),
            "symbolic_shape": output_shapes[name][0],
            "shape_expression": output_shapes[name][1],
            "sha256": sha256(path),
            "semantics": semantics[name],
            "description_zh": descriptions_zh[name],
        }
    input_values = {
        "expert_ids": np.ascontiguousarray(router, dtype=np.int32),
        "gate_weights": np.ascontiguousarray(weights),
        "hidden_states": np.ascontiguousarray(hidden_source["hidden_states"]),
    }
    input_semantics = {
        "expert_ids": "selected zero-based expert id for each token and top-k slot",
        "gate_weights": "final gate weight paired with each expert id before reordering",
        "hidden_states": "initial [T,D] expert-input data before top-k duplication and reordering",
    }
    input_descriptions_zh = {
        "expert_ids": "每个 token、每个 top-k slot 对应的原始 expert ID",
        "gate_weights": "重排前与 expert ID 一一对应的最终 gate weight",
        "hidden_states": "top-k 复制和专家重排之前的初始 [T,D] 数据",
    }
    input_shapes = {
        "expert_ids": ("[T, K]", "[T, K] = [%d, %d]" % (n_tokens, topk)),
        "gate_weights": ("[T, K]", "[T, K] = [%d, %d]" % (n_tokens, topk)),
        "hidden_states": ("[T, D]", "[T, D] = [%d, %d]" % (n_tokens, hidden_size)),
    }
    input_meta = {}
    for name, values in input_values.items():
        path = input_dir / (name + ".npy")
        np.save(path, values)
        input_meta[name] = {
            "file": str(path.relative_to(layer_dir)),
            "dtype": str(values.dtype),
            "shape": list(values.shape),
            "symbolic_shape": input_shapes[name][0],
            "shape_expression": input_shapes[name][1],
            "sha256": sha256(path),
            "semantics": input_semantics[name],
            "description_zh": input_descriptions_zh[name],
        }

    weight_dtype = str(product["sorted_gate_weights"].dtype)
    interface_contract = {
        "byte_order": "little_endian",
        "index_base": {
            "token_id": 0,
            "topk_slot": 0,
            "expert_id": 0,
            "sorted_row": 0,
        },
        "source_layout": {
            "order": "token_major",
            "minor_dimension": "topk_slot",
            "ids_shape": ["n_tokens", "topk"],
            "weights_shape": ["n_tokens", "topk"],
            "flat_index": "token_id * topk + topk_slot",
        },
        "sorting": {
            "key": "expert_id",
            "order": "ascending",
            "stable": True,
            "tie_break": "source_flat_index_ascending",
            "within_expert_order": "token_id_then_topk_slot",
        },
        "dispatch_indices": {
            "dtype": "int32",
            "shape": "n_tokens * topk",
            "direction": "sorted_row_to_source_flat_index",
            "inverse_file": "token_slot_to_row.npy",
        },
        "expert_offsets": {
            "dtype": "int32",
            "kind": "exclusive_prefix_sum",
            "shape": "n_experts + 1",
            "includes_initial_zero": True,
            "includes_terminal_total": True,
            "terminal_value": "n_tokens * topk",
            "segment": "expert e owns sorted rows [offset[e], offset[e + 1])",
        },
        "gate_weights": {
            "source": "inputs/gate_weights.npy",
            "source_dtype": str(weights.dtype),
            "output": "sorted_gate_weights.npy",
            "output_dtype": weight_dtype,
            "operation": "gather_only",
            "arithmetic": "none",
            "comparison": "bit_exact",
            "bf16": {
                "applicable": weight_dtype in ("bfloat16", "uint16"),
                "rounding": "round_to_nearest_even" if weight_dtype in ("bfloat16", "uint16") else "not_applicable",
                "comparison": "raw_16_bit" if weight_dtype in ("bfloat16", "uint16") else "not_applicable",
            },
        },
        "hidden_states": {
            "source_shape": ["n_tokens", "hidden_size"],
            "output_shape": ["n_tokens * topk", "hidden_size"],
            "source_token": "dispatch_indices[sorted_row] // topk",
            "operation": "gather_only",
        },
    }
    manifest = {
        "format": "reex.moe_expert_reorder",
        "format_version": 1,
        "dimensions": {
            "T": int(n_tokens),
            "D": hidden_size,
            "K": int(topk),
            "E": n_experts,
            "T_times_K": int(n_tokens * topk),
        },
        "layer": layer,
        "n_experts": reference["n_experts"],
        "n_tokens": reference["n_tokens"],
        "topk": reference["topk"],
        "hidden_size": int(product["sorted_hidden_states"].shape[1]),
        "ordering": "stable expert-major; token-major then topk-slot within each expert",
        "capture_ops": [capture["name"] for capture in captures],
        "hidden_source": hidden_source["name"],
        "gate_weight_source": weight_source,
        "interface_contract": interface_contract,
        "operators": {
            "operator_1_expert_sort": {
                "inputs": ["expert_ids"],
                "outputs": [
                    "expert_counts",
                    "expert_offsets",
                    "sorted_expert_ids",
                    "dispatch_indices",
                ],
            },
            "operator_2_payload_gather": {
                "inputs": ["dispatch_indices", "gate_weights", "hidden_states"],
                "outputs": ["sorted_gate_weights", "sorted_hidden_states"],
            },
        },
        "inputs": input_meta,
        "tensors": tensor_meta,
        "validation": {
            "status": "passed",
            "checks": [
                "dispatch permutation",
                "expert id range and per-token uniqueness",
                "counts/offsets/router histogram agreement",
                "stable expert-major ordering",
                "cross-op capture equality",
                "sorted hidden-state gather equality",
                "gate-weight gather",
            ],
        },
    }
    with (layer_dir / "expert_reorder_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return reference, hidden_source, weight_source


def main():
    try:
        by_layer = discover_captures() if MMID_DIR.is_dir() else {}
        captures_by_layer = {
            layer: [load_capture(*entry) for entry in entries]
            for layer, entries in by_layer.items()
        }
        needs_graph = not captures_by_layer or any(
            not any("sorted_hidden_states" in capture for capture in captures)
            for captures in captures_by_layer.values()
        )
        if needs_graph:
            graph_captures = discover_graph_captures()
            for layer, captures in graph_captures.items():
                if layer not in captures_by_layer:
                    captures_by_layer[layer] = captures
                elif not any(
                    "sorted_hidden_states" in capture
                    for capture in captures_by_layer[layer]
                ):
                    captures_by_layer[layer].extend(captures)
    except (OSError, ValueError, ValidationError) as exc:
        print("VALIDATION FAILED: %s" % exc, file=sys.stderr)
        return 1
    if not captures_by_layer:
        print(
            "ERROR: no backend MMID or graph hidden-state captures under %s"
            % ROOT,
            file=sys.stderr,
        )
        return 1

    failures = 0
    for layer, captures in sorted(captures_by_layer.items()):
        try:
            reference, hidden_source, weight_source = publish_layer(layer, captures)
            print(
                "L%02d PASS ops=%d T=%d K=%d E=%d rows=%d hidden=%s weights=%s"
                % (
                    layer,
                    len(captures),
                    reference["n_tokens"],
                    reference["topk"],
                    reference["n_experts"],
                    reference["router"].size,
                    hidden_source["name"],
                    weight_source,
                )
            )
        except (OSError, ValueError, ValidationError) as exc:
            failures += 1
            print("L%02d VALIDATION FAILED: %s" % (layer, exc), file=sys.stderr)

    if failures:
        print("VALIDATION FAILED - %d layer(s) rejected" % failures, file=sys.stderr)
        return 1
    print("VALIDATION PASSED - %d layer(s) published" % len(captures_by_layer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
