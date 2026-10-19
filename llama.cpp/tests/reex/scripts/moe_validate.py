#!/usr/bin/env python3
"""MoE 采数严格校验脚本.

针对每个 case/layer 校验:
  1. 每个 token 恰好 topk (默认 8) 个 expert, 且 top-k 内 expert 互不相同.
  2. 每层 expert_token_map 总项数 == n_tokens * topk (如 8192*8 = 65536).
  3. 重放 expert_token_map 能完整还原 router_expert_ids 的每个 (token, topk_slot).
  4. expert_outputs_unweighted / expert_outputs_weighted 的 token/topk 维度与
     router_expert_ids 一致.
  5. sum(expert_outputs_weighted over topk) 与 moe_out 在按 dtype 自动选择的容差内一致,
     报告 max/mean error, 并把阈值写入 validation_report.json.

非零退出码表示存在校验失败.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

# 按 dtype 自动选择的绝对容差 (weighted-sum vs moe_out).
DTYPE_ATOL = {
    np.dtype(np.float32): 1e-2,
    np.dtype(np.float16): 2e-1,
}


def fail(errors, msg):
    errors.append(msg)
    print("    FAIL: %s" % msg, file=sys.stderr)


def bf16_round_to_f32(values):
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def is_bf16_exact_f32(values):
    return values.dtype == np.float32 and bool(
        np.all((np.ascontiguousarray(values).view(np.uint32) & np.uint32(0xFFFF)) == 0)
    )


REORDER_FIELDS = (
    "expert_counts",
    "expert_offsets",
    "sorted_expert_ids",
    "dispatch_indices",
    "sorted_gate_weights",
    "sorted_hidden_states",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arrays_bit_equal(lhs, rhs):
    return (lhs.shape == rhs.shape and lhs.dtype == rhs.dtype
            and np.array_equal(np.ascontiguousarray(lhs).view(np.uint8),
                               np.ascontiguousarray(rhs).view(np.uint8)))


def validate_reorder(layer_dir, ids, n_expert, errors, report, required):
    manifest_path = os.path.join(layer_dir, "expert_reorder_manifest.json")
    if not os.path.exists(manifest_path):
        if required:
            fail(errors, "missing expert_reorder_manifest.json")
        return

    with open(manifest_path) as f:
        manifest = json.load(f)
    contract = manifest.get("interface_contract", {})
    if contract.get("index_base", {}).get("expert_id") != 0:
        fail(errors, "interface contract must declare zero-based expert ids")
    if contract.get("source_layout", {}).get("order") != "token_major":
        fail(errors, "interface contract must declare token-major source layout")
    if contract.get("source_layout", {}).get("flat_index") != "token_id * topk + topk_slot":
        fail(errors, "interface contract has an unexpected source flatten formula")
    if contract.get("sorting", {}).get("stable") is not True:
        fail(errors, "interface contract must require stable sorting")
    if contract.get("dispatch_indices", {}).get("direction") != "sorted_row_to_source_flat_index":
        fail(errors, "interface contract has an unexpected dispatch direction")
    if contract.get("expert_offsets", {}).get("shape") != "n_experts + 1":
        fail(errors, "interface contract must declare E+1 expert offsets")
    if contract.get("gate_weights", {}).get("operation") != "gather_only":
        fail(errors, "interface contract must declare gather-only gate weights")

    input_arrays = {}
    for name in ("expert_ids", "gate_weights", "hidden_states"):
        metadata = manifest.get("inputs", {}).get(name, {})
        path = os.path.join(layer_dir, metadata.get("file", ""))
        if not metadata or not os.path.isfile(path):
            fail(errors, "missing declared input %s" % name)
            continue
        input_arrays[name] = np.load(path)
        if list(input_arrays[name].shape) != metadata.get("shape"):
            fail(errors, "%s input shape disagrees with manifest" % name)
        if str(input_arrays[name].dtype) != metadata.get("dtype"):
            fail(errors, "%s input dtype disagrees with manifest" % name)
        if file_sha256(path) != metadata.get("sha256"):
            fail(errors, "%s input checksum disagrees with manifest" % name)
    if "expert_ids" in input_arrays and not np.array_equal(
        input_arrays["expert_ids"], ids
    ):
        fail(errors, "declared expert_ids input differs from validation input")

    tensors = manifest.get("tensors", {})
    arrays = {}
    for name in REORDER_FIELDS:
        metadata = tensors.get(name, {})
        path = os.path.join(layer_dir, metadata.get("file", ""))
        if not metadata or not os.path.isfile(path):
            fail(errors, "missing declared output %s" % name)
            continue
        arrays[name] = np.load(path, allow_pickle=False)
        if list(arrays[name].shape) != metadata.get("shape"):
            fail(errors, "%s shape disagrees with manifest" % name)
        if str(arrays[name].dtype) != metadata.get("dtype"):
            fail(errors, "%s dtype disagrees with manifest" % name)
        if file_sha256(path) != metadata.get("sha256"):
            fail(errors, "%s checksum disagrees with manifest" % name)
        alias_path = os.path.join(layer_dir, "%s.npy" % name)
        if not os.path.isfile(alias_path):
            fail(errors, "missing compatibility file %s.npy" % name)
        elif not arrays_bit_equal(np.load(alias_path, allow_pickle=False), arrays[name]):
            fail(errors, "%s compatibility file differs from declared output" % name)

    if len(arrays) != len(REORDER_FIELDS):
        return
    n_rows = ids.size
    counts = arrays["expert_counts"]
    offsets = arrays["expert_offsets"]
    sorted_ids = arrays["sorted_expert_ids"]
    dispatch = arrays["dispatch_indices"]
    if counts.shape != (n_expert,):
        fail(errors, "expert_counts shape %s != (%d,)" % (counts.shape, n_expert))
    if offsets.shape != (n_expert + 1,):
        fail(errors, "expert_offsets shape %s != (%d,)" % (offsets.shape, n_expert + 1))
    if sorted_ids.shape != (n_rows,) or dispatch.shape != (n_rows,):
        fail(errors, "sorted ids/dispatch length must equal T*K=%d" % n_rows)
    if arrays["sorted_gate_weights"].shape != (n_rows,):
        fail(errors, "sorted_gate_weights shape must be (%d,)" % n_rows)
    if arrays["sorted_hidden_states"].ndim != 2 or arrays["sorted_hidden_states"].shape[0] != n_rows:
        fail(errors, "sorted_hidden_states first dimension must equal T*K=%d" % n_rows)

    for name in ("expert_counts", "expert_offsets", "sorted_expert_ids", "dispatch_indices"):
        if arrays[name].dtype != np.dtype(np.int32):
            fail(errors, "%s must have dtype int32" % name)
    permutation_ok = dispatch.dtype == np.dtype(np.int32) and dispatch.shape == (n_rows,) and np.array_equal(
        np.sort(dispatch), np.arange(n_rows, dtype=dispatch.dtype)
    )
    if not permutation_ok:
        fail(errors, "dispatch_indices is not a permutation")
    else:
        if not np.array_equal(ids.reshape(-1)[dispatch], sorted_ids):
            fail(errors, "sorted_expert_ids != router_expert_ids[dispatch_indices]")
        if not np.array_equal(dispatch, np.argsort(ids.reshape(-1), kind="stable")):
            fail(errors, "dispatch_indices is not in stable expert-major order")
    if offsets.shape == (n_expert + 1,) and counts.shape == (n_expert,):
        if offsets[0] != 0 or offsets[-1] != n_rows or np.any(np.diff(offsets) < 0):
            fail(errors, "expert_offsets boundaries are invalid")
        if not np.array_equal(np.diff(offsets), counts):
            fail(errors, "diff(expert_offsets) != expert_counts")
        if not np.array_equal(counts, np.bincount(ids.reshape(-1), minlength=n_expert)):
            fail(errors, "expert_counts != router histogram")

    weights = input_arrays.get("gate_weights")
    if weights is not None:
        if weights.shape != ids.shape:
            fail(errors, "gate_weights input shape must match router [T,K]")
        elif permutation_ok and not arrays_bit_equal(
            weights.reshape(-1)[dispatch], arrays["sorted_gate_weights"]
        ):
            fail(errors, "sorted_gate_weights does not match dispatch gather")
        weights_path = os.path.join(layer_dir, "router_expert_weights.npy")
        if os.path.exists(weights_path) and not arrays_bit_equal(np.load(weights_path), weights):
            fail(errors, "declared gate_weights input differs from compatibility file")

    hidden = input_arrays.get("hidden_states")
    if hidden is not None:
        if hidden.ndim != 2 or hidden.shape[0] != ids.shape[0]:
            fail(errors, "hidden_states input must have shape [T,H]")
        elif permutation_ok and not arrays_bit_equal(
            hidden[dispatch // ids.shape[1]], arrays["sorted_hidden_states"]
        ):
            fail(errors, "sorted_hidden_states does not match dispatch gather")

    bundle_path = os.path.join(layer_dir, "expert_reorder.npz")
    if not os.path.exists(bundle_path):
        fail(errors, "missing expert_reorder.npz")
    else:
        with np.load(bundle_path) as bundle:
            if set(bundle.files) != set(REORDER_FIELDS):
                fail(errors, "expert_reorder.npz fields do not match the six-field contract")
            else:
                for name in REORDER_FIELDS:
                    if not arrays_bit_equal(bundle[name], arrays[name]):
                        fail(errors, "expert_reorder.npz %s differs from .npy" % name)
    report["expert_reorder"] = {
        "manifest": manifest_path,
        "rows": int(n_rows),
        "passed": not errors,
    }


def validate_layer(layer_dir, n_expert, require_reorder=False, expected_tokens=None, expected_topk=None):
    errors = []
    report = {"layer_dir": layer_dir}

    ids_path = os.path.join(layer_dir, "router_expert_ids.npy")
    if not os.path.exists(ids_path):
        fail(errors, "missing router_expert_ids.npy")
        return errors, report
    ids = np.load(ids_path)
    n_tokens, topk = ids.shape
    report["n_tokens"] = int(n_tokens)
    report["topk"] = int(topk)

    if expected_tokens is not None and n_tokens != expected_tokens:
        fail(errors, "n_tokens %d != run metadata %d" % (n_tokens, expected_tokens))
    if expected_topk is not None and topk != expected_topk:
        fail(errors, "topk %d != run metadata %d" % (topk, expected_topk))

    # 1. 每个 token 恰好 topk 个 expert, top-k 内不重复.
    if ids.shape[1] != topk:
        fail(errors, "router_expert_ids second dim != topk")
    dup_tokens = 0
    for t in range(n_tokens):
        if len(np.unique(ids[t])) != topk:
            dup_tokens += 1
    if dup_tokens:
        fail(errors, "%d tokens have duplicate experts in top-k" % dup_tokens)
    if ids.min() < 0 or ids.max() >= n_expert:
        fail(errors, "expert id out of range [0, %d)" % n_expert)

    # 2 + 3. expert_token_map 计数 + 重放.
    map_path = os.path.join(layer_dir, "expert_token_map.json")
    if not os.path.exists(map_path):
        fail(errors, "missing expert_token_map.json")
    else:
        with open(map_path) as f:
            token_map = json.load(f)
        total = sum(len(v) for v in token_map.values())
        report["expert_map_total"] = total
        report["expert_map_expected"] = int(n_tokens * topk)
        if total != n_tokens * topk:
            fail(errors, "expert_token_map total %d != %d" % (total, n_tokens * topk))
        # replay
        recon = np.full((n_tokens, topk), -1, dtype=np.int64)
        for e_str, entries in token_map.items():
            e = int(e_str)
            for ent in entries:
                recon[ent["token_id"], ent["topk_slot"]] = e
        if not np.array_equal(recon, ids.astype(np.int64)):
            mismatches = int(np.sum(recon != ids.astype(np.int64)))
            fail(errors, "expert_token_map replay mismatch in %d slots" % mismatches)

    # 4. expert_outputs_* 维度一致.
    unw_path = os.path.join(layer_dir, "expert_outputs_unweighted.npy")
    w_path = os.path.join(layer_dir, "expert_outputs_weighted.npy")
    out_path = os.path.join(layer_dir, "moe_out.npy")
    weighted = None
    for nm, p in (("unweighted", unw_path), ("weighted", w_path)):
        if not os.path.exists(p):
            fail(errors, "missing expert_outputs_%s.npy" % nm)
            continue
        a = np.load(p)
        if a.shape[0] != n_tokens or a.shape[1] != topk:
            fail(errors, "expert_outputs_%s token/topk dims %s != (%d,%d)"
                 % (nm, a.shape[:2], n_tokens, topk))
        if nm == "weighted":
            weighted = a

    # 5. sum(weighted over topk) vs moe_out.
    if weighted is not None and os.path.exists(out_path):
        moe_out = np.load(out_path)
        use_bf16_reduction = (
            weighted.ndim >= 2
            and weighted.shape[1] > 0
            and is_bf16_exact_f32(weighted)
            and is_bf16_exact_f32(moe_out)
        )
        if use_bf16_reduction:
            wsum = weighted[:, 0].astype(np.float32, copy=True)
            for slot in range(1, weighted.shape[1]):
                wsum = bf16_round_to_f32(wsum + weighted[:, slot])
            mode = "sequential_bf16"
            atol = 0.0
        else:
            wsum = weighted.astype(np.float64).sum(axis=1)  # [token, hidden]
            mode = "direct"
            atol = DTYPE_ATOL.get(np.dtype(moe_out.dtype), 1e-2)
        if wsum.shape != moe_out.shape:
            fail(errors, "weighted-sum shape %s != moe_out %s" % (wsum.shape, moe_out.shape))
        else:
            diff = np.abs(wsum - moe_out.astype(np.float64))
            max_err = float(diff.max())
            mean_err = float(diff.mean())
            report["weighted_sum_vs_moe_out"] = {
                "mode": mode,
                "dtype": str(moe_out.dtype),
                "atol": atol,
                "max_abs_err": max_err,
                "mean_abs_err": mean_err,
                "passed": bool(max_err <= atol),
            }
            print("    weighted-sum vs moe_out: mode=%s max=%.3e mean=%.3e (atol=%.1e, dtype=%s)"
                  % (mode, max_err, mean_err, atol, moe_out.dtype))
            if max_err > atol:
                fail(errors, "weighted-sum vs moe_out max_err %.3e > atol %.1e" % (max_err, atol))
    elif weighted is not None:
        report["weighted_sum_vs_moe_out"] = {"skipped": "moe_out.npy missing"}

    validate_reorder(layer_dir, ids, n_expert, errors, report, require_reorder)

    report["errors"] = errors
    return errors, report


def main():
    ap = argparse.ArgumentParser(description="MoE dump strict validation")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3] / "output"))
    ap.add_argument("--n-expert", type=int, default=None)
    ap.add_argument("--require-reorder", action="store_true",
                    help="fail when the six-field expert-reorder product is missing")
    args = ap.parse_args()

    n_expert = args.n_expert
    meta_path = os.path.join(args.root, "run_metadata.json")
    run_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            run_meta = json.load(f)
        if n_expert is None:
            n_expert = int(run_meta.get("n_expert", 0))
    if not n_expert or n_expert <= 0:
        print("ERROR: n_expert unknown; pass --n-expert", file=sys.stderr)
        return 2

    cases = sorted(d for d in os.listdir(args.root) if d.startswith("case_"))
    if not cases:
        print("ERROR: no case_* directories under %s" % args.root, file=sys.stderr)
        return 2
    all_errors = 0
    full_report = {"n_expert": n_expert, "cases": {}}
    for c in cases:
        case_dir = os.path.join(args.root, c)
        layers = sorted(d for d in os.listdir(case_dir) if d.startswith("layer_"))
        print("[%s] validating %d layers" % (c, len(layers)))
        case_report = {}
        if not layers:
            all_errors += 1
            print("  FAIL: no layer_* products", file=sys.stderr)
        for ld in layers:
            layer_dir = os.path.join(case_dir, ld)
            print("  %s" % ld)
            errors, report = validate_layer(
                layer_dir,
                n_expert,
                require_reorder=args.require_reorder,
                expected_tokens=int(run_meta["n_tokens"]) if "n_tokens" in run_meta else None,
                expected_topk=int(run_meta["n_expert_used"]) if "n_expert_used" in run_meta else None,
            )
            case_report[ld] = report
            all_errors += len(errors)
        full_report["cases"][c] = case_report

    report_path = os.path.join(args.root, "validation_report.json")
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print("validation report -> %s" % report_path)

    if all_errors:
        print("VALIDATION FAILED: %d errors" % all_errors, file=sys.stderr)
        return 1
    print("VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
