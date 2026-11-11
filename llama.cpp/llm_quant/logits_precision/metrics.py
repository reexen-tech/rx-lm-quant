"""Compare frozen, same-prefix F32 logits without probability-tail truncation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
from .profiles import (is_bf16_graph_profile, is_product_profile,
                       native_product_build_fields, reference_execution_fields,
                       validate_product_profile, validate_reference_execution,
                       validate_sage_graph_observations, validate_text_bf16_graph_observations)


INPUT_SCHEMA = "reex.text-logits.input.v1"
OUTPUT_SCHEMA = "reex.text-logits-f32-output.v1"
METRICS_SCHEMA = "reex.text-logits.full-vocabulary-metrics.v1"


class ContractError(ValueError):
    """The actual input, output or distribution violates the frozen contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ContractError(f"nonfinite JSON value: {value}")


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"expected a JSON object: {path}")
    return value


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _same(left: Any, right: Any, name: str) -> None:
    if _json(left) != _json(right):
        raise ContractError(f"frozen identity mismatch: {name}")


def _positive(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ContractError(f"positive integer required: {name}")
    return value


def _integer(value: Any, name: str, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ContractError(f"integer in [{lower},{upper}] required: {name}")
    return value


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ContractError(f"lowercase SHA256 required: {name}")
    return value


def _ids(values: Any, count: int, vocabulary: int, name: str) -> list[int]:
    if not isinstance(values, list) or len(values) != count or any(type(value) is not int or not 0 <= value < vocabulary for value in values):
        raise ContractError(f"invalid token IDs/count: {name}")
    return values


def validate_dataset(document: dict[str, Any]) -> dict[str, Any]:
    if document.get("schema") != INPUT_SCHEMA or document.get("mode") not in ("formal_text32", "protocol_test"):
        raise ContractError("unsupported input schema/mode")
    vocabulary = document.get("vocabulary")
    if not isinstance(vocabulary, dict):
        raise ContractError("missing vocabulary identity")
    size = _integer(vocabulary.get("size"), "vocabulary.size", 2, 1 << 24)
    _digest(vocabulary.get("sha256"), "vocabulary.sha256")
    if vocabulary.get("algorithm") != "sha256-json-utf8-token-id-order-v1":
        raise ContractError("unsupported actual vocabulary digest algorithm")
    profile = document.get("comparison_profile")
    if not isinstance(profile, dict) or not isinstance(profile.get("profile_id"), str) or not profile["profile_id"]:
        raise ContractError("missing explicit comparison profile")
    if profile.get("execution") != "bulk":
        raise ContractError("this metrics contract requires an explicitly named bulk profile")
    context = _integer(profile.get("context_length"), "context_length", 2, 65536)
    count = _integer(profile.get("chunk_count"), "chunk_count", 1, 4096)
    start, end = profile.get("score_start"), profile.get("score_end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end < context:
        raise ContractError("invalid exclusive score interval")
    batch = _integer(profile.get("n_batch"), "n_batch", context, 65536)
    _integer(profile.get("n_ubatch"), "n_ubatch", 1, batch)
    _integer(profile.get("threads"), "threads", 1, 1024)
    if profile.get("kv_type") not in ("bf16", "f16", "f32") or type(profile.get("flash_attention")) is not bool or profile["flash_attention"]:
        raise ContractError("unsupported explicit KV/FlashAttention profile")
    for key in ("lut", "bf16_pipeline", "sage"):
        if type(profile.get(key)) is not bool:
            raise ContractError(f"explicit boolean profile field required: {key}")
    if is_product_profile(profile):
        if not is_product_profile(profile, "text"):
            raise ContractError("text input requires the text-domain product profile")
        validate_product_profile(profile, "text", ContractError)
        validate_reference_execution(document, profile, ContractError)
    elif profile["sage"]:
        raise ContractError("this explicit profile requires Sage OFF")
    if document["mode"] == "formal_text32" and (context, count, start, end) != (4096, 32, 2048, 4095):
        raise ContractError("INCOMPLETE: formal protocol requires exactly 32x4096 and 2047 scored positions per chunk")
    bos = document.get("bos")
    if not isinstance(bos, dict) or bos.get("policy") not in ("replace_first", "preserve"):
        raise ContractError("missing explicit BOS policy")
    bos_id = _integer(bos.get("token_id"), "BOS token ID", -1, size - 1)
    if type(bos.get("add_bos")) is not bool:
        raise ContractError("BOS add_bos must be boolean")
    if bos["policy"] == "replace_first" and (bos_id < 0 or not bos["add_bos"]):
        raise ContractError("replace_first requires actual add_bos and a valid BOS ID")
    chunks = document.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != count:
        raise ContractError("INCOMPLETE: actual chunk count differs from the frozen protocol")
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or type(chunk.get("index")) is not int or chunk["index"] != index:
            raise ContractError("invalid chunk order or duplicate chunk index")
        raw = _ids(chunk.get("raw_input_ids"), context, size, f"chunk {index} raw_input_ids")
        actual = _ids(chunk.get("input_ids"), context, size, f"chunk {index} input_ids")
        expected = list(raw)
        if bos["policy"] == "replace_first":
            expected[0] = bos_id
        _same(actual, expected, f"chunk {index} BOS/input IDs")
        positions = chunk.get("score_positions")
        _same(positions, list(range(start, end)), f"chunk {index} score mask")
        targets = _ids(chunk.get("target_ids"), end - start, size, f"chunk {index} target_ids")
        _same(targets, [actual[position + 1] for position in positions], f"chunk {index} next-token targets")
        actual_ids_sha = hashlib.sha256(np.asarray(actual, dtype="<i4").tobytes()).hexdigest()
        actual_score_sha = hashlib.sha256(_json({key: chunk[key] for key in ("input_ids", "score_positions", "target_ids")}).encode("utf-8")).hexdigest()
        if _digest(chunk.get("input_ids_sha256"), "input_ids_sha256") != actual_ids_sha:
            raise ContractError(f"actual chunk {index} input IDs SHA mismatch")
        if _digest(chunk.get("score_identity_sha256"), "score_identity_sha256") != actual_score_sha:
            raise ContractError(f"actual chunk {index} score identity SHA mismatch")
        if "token_offset_begin" in chunk or "token_offset_end" in chunk:
            _same(chunk.get("token_offset_begin"), index * context, f"chunk {index} token_offset_begin")
            _same(chunk.get("token_offset_end"), (index + 1) * context, f"chunk {index} token_offset_end")
        if "attention_mask" in chunk:
            _same(chunk["attention_mask"], [1] * context, f"chunk {index} full input attention mask")
    return document


def _input_path(manifest: dict[str, Any], manifest_path: Path, override: Path | None) -> Path:
    source = manifest.get("dataset")
    if not isinstance(source, dict):
        raise ContractError("missing actual dataset manifest identity")
    expected = _digest(source.get("sha256"), "dataset.sha256")
    if override is None:
        if not isinstance(source.get("path"), str) or not source["path"]:
            raise ContractError("missing dataset manifest path")
        path = Path(source["path"])
        if not path.is_absolute():
            path = manifest_path.parent / path
    else:
        path = override
    if not path.is_file() or sha256_file(path) != expected:
        raise ContractError("actual frozen dataset manifest SHA mismatch or missing file")
    return path.resolve()


def _validate_output(manifest: dict[str, Any], path: Path, dataset: dict[str, Any]) -> list[Path]:
    if manifest.get("schema") != OUTPUT_SCHEMA:
        raise ContractError("unsupported F32 output schema")
    for key in ("vocabulary", "bos", "comparison_profile"):
        _same(manifest.get(key), dataset[key], key)
    validate_reference_execution(manifest, dataset["comparison_profile"], ContractError)
    for key in ("producer", "model"):
        if not isinstance(manifest.get(key), dict) or not manifest[key]:
            raise ContractError(f"missing separate {key} identity")
    product = is_product_profile(dataset["comparison_profile"])
    hf = manifest["producer"].get("kind") == "transformers-native-bf16-text-decoder"
    if product:
        if hf:
            runtime, producer = manifest.get("effective_runtime", {}), manifest["producer"]
            if (producer.get("weight_dtype") != "torch.bfloat16" or producer.get("float32_compute_promotion") is not False or
                    manifest["model"].get("parameter_dtypes") != ["torch.bfloat16"] or
                    runtime.get("attention_implementation") != "eager" or runtime.get("tf32_matmul") is not False or
                    runtime.get("tf32_cudnn") is not False):
                raise ContractError("actual HF reference must remain native BF16/eager without product math")
        elif manifest["producer"].get("engine") == "llama.cpp":
            producer, profile = manifest["producer"], dataset["comparison_profile"]
            _same(producer.get("native_build_profile"), native_product_build_fields(profile), "native text product build flags")
            if is_bf16_graph_profile(profile):
                _same(producer.get("text_graph_bf16_policy"), profile["text_graph_bf16_policy"],
                      "native text graph BF16 policy")
            _same(producer.get("expected_kv_types"), profile["expected_kv_types"], "native text expected Sage KV types")
            _same(producer.get("sage_kv_policy"), profile["sage_kv_policy"], "native text Sage KV policy")
            for key in ("kv_type_k_requested", "kv_type_v_requested"):
                _same(producer.get(key), profile["kv_type"], "native text " + key)
        else:
            raise ContractError("unsupported product-profile producer")
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != len(dataset["chunks"]):
        raise ContractError("INCOMPLETE: output is missing or has extra chunks")
    result = []
    for index, (chunk, source) in enumerate(zip(chunks, dataset["chunks"])):
        if not isinstance(chunk, dict):
            raise ContractError("invalid output chunk")
        if product:
            if hf:
                layers = chunk.get("actual_kv")
                if not isinstance(layers, list) or len(layers) != 28:
                    raise ContractError("actual HF BF16 KV layer coverage differs")
                for layer_index, layer in enumerate(layers):
                    _same(layer.get("layer"), layer_index, "HF KV layer order")
                    if layer.get("key_dtype") != "torch.bfloat16" or layer.get("value_dtype") != "torch.bfloat16":
                        raise ContractError("actual HF reference KV must remain BF16")
                    shape = [1, 4, dataset["comparison_profile"]["context_length"], 128]
                    _same(layer.get("key_shape"), shape, "HF KV key positions")
                    _same(layer.get("value_shape"), shape, "HF KV value positions")
            else:
                validate_sage_graph_observations(chunk.get("sage_graph_observations"), dataset["comparison_profile"], ContractError)
                validate_text_bf16_graph_observations(chunk.get("text_bf16_graph_observations"),
                                                     dataset["comparison_profile"], ContractError)
        for key in ("index", "raw_input_ids", "input_ids", "score_positions", "target_ids", "input_ids_sha256", "score_identity_sha256"):
            _same(chunk.get(key), source[key], f"chunk {index} {key}")
        for key in ("token_offset_begin", "token_offset_end"):
            if key in chunk or key in source:
                _same(chunk.get(key), source.get(key), f"chunk {index} {key}")
        if "attention_mask" in source or "attention_mask" in chunk:
            _same(chunk.get("attention_mask"), source.get("attention_mask"), f"chunk {index} attention mask")
        logits = chunk.get("logits")
        expected_shape = [len(source["score_positions"]), dataset["vocabulary"]["size"]]
        if not isinstance(logits, dict) or logits.get("dtype") != "float32-le":
            raise ContractError("raw float32-le logits are required; compressed references are not accepted")
        _same(logits.get("shape"), expected_shape, f"chunk {index} logits shape/vocabulary order")
        _digest(logits.get("sha256"), f"chunk {index} logits.sha256")
        if not isinstance(logits.get("path"), str) or not logits["path"]:
            raise ContractError("missing logits payload path")
        payload = Path(logits["path"])
        if not payload.is_absolute():
            payload = path.parent / payload
        expected_bytes = 4 * math.prod(expected_shape)
        if not payload.is_file() or payload.stat().st_size != expected_bytes:
            raise ContractError(f"truncated or extra logits payload bytes: chunk {index}")
        result.append(payload.resolve())
    if len(set(result)) != len(result):
        raise ContractError("different chunks may not alias one logits payload")
    return result


def distribution_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, np.ndarray]:
    """Compute every vocabulary term in centered F64 log-softmax arithmetic."""
    if reference.dtype != np.dtype("<f4") or candidate.dtype != np.dtype("<f4"):
        raise ContractError("distribution inputs must be original little-endian F32 arrays")
    if reference.ndim != 2 or reference.shape != candidate.shape or reference.shape[1] < 2:
        raise ContractError("invalid distribution shape")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ContractError("NaN or Inf in raw logits")
    ref = reference.astype(np.float64)
    cand = candidate.astype(np.float64)
    ref -= np.max(ref, axis=1, keepdims=True)
    cand -= np.max(cand, axis=1, keepdims=True)
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        logp = ref - np.log(np.sum(np.exp(ref), axis=1, keepdims=True, dtype=np.float64))
        logq = cand - np.log(np.sum(np.exp(cand), axis=1, keepdims=True, dtype=np.float64))
        p = np.exp(logp)
        kl = np.sum(p * (logp - logq), axis=1, dtype=np.float64)
        ref_top1 = np.argmax(reference, axis=1)
        cand_top1 = np.argmax(candidate, axis=1)
        rows = np.arange(reference.shape[0])
        top2 = np.partition(reference.astype(np.float64), -2, axis=1)[:, -2]
        ref_top1_prob = np.exp(logp[rows, ref_top1])
        logit_gap = reference[rows, ref_top1].astype(np.float64) - top2
        result = {"kl_nats": kl, "reference_top1_id": ref_top1, "candidate_top1_id": cand_top1,
            "top1_equal": ref_top1 == cand_top1, "reference_top1_probability": ref_top1_prob,
            "candidate_top1_probability": np.exp(logq[rows, cand_top1]),
            "candidate_probability_at_reference_top1": np.exp(logq[rows, ref_top1]),
            "reference_top1_top2_logit_gap": logit_gap,
            "reference_top1_top2_probability_gap": ref_top1_prob - np.exp(logp[rows, ref_top1] - logit_gap)}
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ContractError("nonfinite full-vocabulary metric")
    return result


def independent_kl(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Independent centered scalar exp/log/fsum recomputation; no clamping."""
    a, b = [float(value) for value in reference], [float(value) for value in candidate]
    am, bm = max(a), max(b)
    az = math.log(math.fsum(math.exp(value - am) for value in a))
    bz = math.log(math.fsum(math.exp(value - bm) for value in b))
    return math.fsum(math.exp(value - am - az) * ((value - am - az) - (other - bm - bz)) for value, other in zip(a, b))


def _statistics(values: list[float], same_top1: int) -> dict[str, Any]:
    if not values:
        raise ContractError("no scored positions; an empty result cannot be completed")
    array = np.asarray(values, dtype=np.float64)
    total = float(np.sum(array, dtype=np.float64))
    return {"scored_positions": len(values), "sum_kl_nats": total, "mean_kl_nats": total / len(values),
        "same_top1": same_top1, "different_top1": len(values) - same_top1,
        "top1_agreement_percent": same_top1 / len(values) * 100.0,
        "kl_quantiles_nats": {str(q): float(np.quantile(array, q, method="linear")) for q in (0, .001, .01, .05, .5, .9, .95, .99, .999, 1)},
        "negative_kl_positions": int(np.count_nonzero(array < 0))}


def _imports() -> list[dict[str, Any]]:
    paths = {Path(module.__file__).resolve() for module in list(sys.modules.values()) if getattr(module, "__file__", None) and Path(module.__file__).is_file()}
    return [file_identity(path) for path in sorted(paths)]


def _write_json(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def compare(reference_path: Path, candidate_path: Path, output: Path, *, dataset_path: Path | None = None, rows_per_batch: int = 64) -> dict[str, Any]:
    _positive(rows_per_batch, "rows_per_batch")
    output.mkdir(parents=True, exist_ok=False)
    try:
        reference_path, candidate_path = reference_path.resolve(), candidate_path.resolve()
        reference, candidate = read_json(reference_path), read_json(candidate_path)
        ref_dataset = _input_path(reference, reference_path, dataset_path)
        cand_dataset = _input_path(candidate, candidate_path, dataset_path)
        if sha256_file(ref_dataset) != sha256_file(cand_dataset):
            raise ContractError("reference and candidate have different actual dataset identities")
        dataset = validate_dataset(read_json(ref_dataset))
        reference_payloads = _validate_output(reference, reference_path, dataset)
        candidate_payloads = _validate_output(candidate, candidate_path, dataset)
        frozen_identities = {str(path): file_identity(path) for path in (reference_path, candidate_path, ref_dataset, cand_dataset)}
        all_kl: list[float] = []
        chunks = []
        same_total = 0
        worst = None
        smallest = None
        with (output / "positions.jsonl").open("x") as positions_stream, (output / "mismatches.jsonl").open("x") as mismatches_stream, (output / "negative-kl.jsonl").open("x") as negatives_stream:
            for index, (source, ref_path, cand_path) in enumerate(zip(dataset["chunks"], reference_payloads, candidate_payloads)):
                ref_entry = reference["chunks"][index]["logits"]
                cand_entry = candidate["chunks"][index]["logits"]
                for path, expected in ((ref_path, ref_entry), (cand_path, cand_entry)):
                    if sha256_file(path) != expected["sha256"]:
                        raise ContractError(f"actual logits payload SHA mismatch: chunk {index}")
                shape = tuple(ref_entry["shape"])
                ref_map = np.memmap(ref_path, dtype="<f4", mode="r", shape=shape)
                cand_map = np.memmap(cand_path, dtype="<f4", mode="r", shape=shape)
                chunk_kl: list[float] = []
                chunk_same = 0
                chunk_worst = None
                chunk_smallest = None
                for begin in range(0, shape[0], rows_per_batch):
                    end = min(begin + rows_per_batch, shape[0])
                    metrics = distribution_metrics(ref_map[begin:end], cand_map[begin:end])
                    for local in range(end - begin):
                        row_index = begin + local
                        position = source["score_positions"][row_index]
                        record = {"chunk_index": index, "row_index": row_index, "logit_position": position,
                            "target_position": position + 1, "target_id": source["target_ids"][row_index]}
                        for key, values in metrics.items():
                            record[key] = values[local].item()
                        positions_stream.write(_json(record) + "\n")
                        kl = record["kl_nats"]
                        chunk_kl.append(kl)
                        chunk_same += int(record["top1_equal"])
                        if not record["top1_equal"]:
                            mismatches_stream.write(_json(record) + "\n")
                        if kl < 0:
                            diagnostic = {**record, "independent_kl_nats": independent_kl(ref_map[row_index], cand_map[row_index]),
                                "independent_method": "python-math-exp-log-fsum-centered-f64",
                                "interpretation": "Both raw reductions are retained; no negative-KL clipping or quality threshold is applied."}
                            negatives_stream.write(_json(diagnostic) + "\n")
                        if chunk_worst is None or kl > chunk_worst["kl_nats"]:
                            chunk_worst = record
                        if chunk_smallest is None or kl < chunk_smallest["kl_nats"]:
                            chunk_smallest = record
                del ref_map, cand_map
                for path, expected in ((ref_path, ref_entry), (cand_path, cand_entry)):
                    if sha256_file(path) != expected["sha256"]:
                        raise ContractError(f"logits payload changed while comparing: chunk {index}")
                chunk_result = {"index": index, **_statistics(chunk_kl, chunk_same), "worst_position": chunk_worst,
                    "minimum_position": chunk_smallest, "reference_payload": {**ref_entry, "resolved_path": str(ref_path)},
                    "candidate_payload": {**cand_entry, "resolved_path": str(cand_path)}}
                chunks.append(chunk_result)
                all_kl.extend(chunk_kl)
                same_total += chunk_same
                if worst is None or chunk_worst["kl_nats"] > worst["kl_nats"]:
                    worst = chunk_worst
                if smallest is None or chunk_smallest["kl_nats"] < smallest["kl_nats"]:
                    smallest = chunk_smallest
        expected_count = len(dataset["chunks"]) * (dataset["comparison_profile"]["score_end"] - dataset["comparison_profile"]["score_start"])
        if len(all_kl) != expected_count or (dataset["mode"] == "formal_text32" and len(all_kl) != 65504):
            raise ContractError("INCOMPLETE: scored position count differs from frozen input")
        for path, expected in frozen_identities.items():
            if sha256_file(Path(path)) != expected["sha256"]:
                raise ContractError("manifest/input changed while comparing")
        _write_json(output / "chunks.json", chunks)
        _write_json(output / "imported-modules.json", _imports())
        summary = {"schema": METRICS_SCHEMA, "status": "MEASUREMENT_COMPLETE_PENDING_INDEPENDENT_REVIEW",
            "mode": dataset["mode"], "formal_text32_complete": dataset["mode"] == "formal_text32",
            "quality_threshold_status": "UNSPECIFIED_NOT_EVALUATED", "direction": "reference||candidate", "log_unit": "natural_nats",
            "logits_dtype": "float32-le", "arithmetic": "centered stable log-softmax, float64 exp/log/sum over every vocabulary entry",
            "tail_filter": None, "epsilon": None, "negative_kl_clipping": False, "temperature": 1,
            "top1_tie_rule": "raw F32 argmax; smallest token ID on exact ties", "top_k": "UNSPECIFIED_NOT_MEASURED",
            "input_window_positions": len(dataset["chunks"]) * dataset["comparison_profile"]["context_length"],
            "chunk_count": len(chunks), "vocabulary": dataset["vocabulary"], "bos": dataset["bos"],
            "comparison_profile": dataset["comparison_profile"], "dataset": file_identity(ref_dataset),
            **reference_execution_fields(dataset["comparison_profile"]),
            "reference_manifest": file_identity(reference_path), "candidate_manifest": file_identity(candidate_path),
            "reference_model": reference["model"], "candidate_model": candidate["model"],
            "reference_producer": reference["producer"], "candidate_producer": candidate["producer"],
            "rows_per_batch": rows_per_batch, **_statistics(all_kl, same_total), "worst_position": worst, "minimum_position": smallest,
            "artifacts": [file_identity(output / name) for name in ("chunks.json", "positions.jsonl", "mismatches.jsonl", "negative-kl.jsonl", "imported-modules.json")],
            "implementation": file_identity(Path(__file__).resolve()), "interpreter": file_identity(Path(sys.executable).resolve()),
            "environment": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "byteorder": sys.byteorder},
            "underflow_note": "All vocabulary terms are evaluated; natural float64 exponential underflow is not a policy tail filter. No clipping or epsilon is used.",
            "scope": "Text same-prefix distribution measurement only; no ASR quality, holdout, audio quantization or release acceptance."}
        _write_json(output / "summary.json", summary)
        return summary
    except Exception as exc:
        _write_json(output / "failure.json", {"status": "FAILED_NOT_COMPLETE", "type": type(exc).__name__, "error": str(exc)})
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, help="actual frozen input file; only relocates path, never overrides expected SHA")
    parser.add_argument("--rows-per-batch", type=int, default=64)
    args = parser.parse_args(argv)
    try:
        summary = compare(args.reference, args.candidate, args.output, dataset_path=args.dataset, rows_per_batch=args.rows_per_batch)
    except (ValueError, OSError, FloatingPointError) as exc:
        print(json.dumps({"status": "FAILED_NOT_COMPLETE", "error": str(exc)}), file=sys.stderr, flush=True)
        return 1
    print(json.dumps({key: summary[key] for key in ("status", "mode", "formal_text32_complete", "scored_positions", "mean_kl_nats", "same_top1", "different_top1", "top1_agreement_percent")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
