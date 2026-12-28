"""Full-vocabulary F64 KL and raw Top1 over complete frozen audio-serving targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from llm_quant.logits_precision.metrics import distribution_metrics, independent_kl, _statistics
from .contract import (OUTPUT_SCHEMA, VOCABULARY, identity, imported_sources, payload_path,
                       read_json, require, same, sha_file, validate_profile,
                       validate_reference, validate_selection, write_json)
from llm_quant.logits_precision.profiles import (is_bf16_graph_profile, is_product_profile,
    native_product_build_fields, reference_execution_fields, validate_reference_execution,
    validate_sage_graph_observations, validate_text_bf16_graph_observations)


def validate_hf_execution(reference: dict, manifest: dict, folder: Path) -> None:
    validate_reference_execution(manifest, reference["comparison_profile"], ValueError)
    runtime, producer = manifest.get("runtime", {}), manifest.get("producer", {})
    require(runtime.get("actual_parameter_dtype") == "torch.bfloat16" and
            runtime.get("attention_audio") == runtime.get("attention_text") == "eager" and
            producer.get("float32_compute_promotion") is False,
            "HF native BF16 parameters/attention/compute evidence differs")
    calls = reference.get("actual_calls", {})
    require(all(type(calls.get(key)) is int and calls[key] > 0 for key in
                ("audio_tower", "multi_modal_projector", "language_model")),
            "actual HF audio encoder/projector/decoder execution evidence absent")
    require(calls["language_model"] == len(reference["target_ids"]), "HF complete serving decoder call count differs")
    require(reference.get("kv_dtype_actual") == "torch.bfloat16", "HF actual KV is not BF16")
    layers = reference.get("kv_layers_actual")
    require(isinstance(layers, list) and len(layers) == 28, "HF actual BF16 KV layer coverage differs")
    shape = [1, 4, reference["prompt_length"] + len(reference["target_ids"]) - 1, 128]
    for index, layer in enumerate(layers):
        same(layer.get("layer"), index, "HF KV layer order")
        require(layer.get("key_dtype") == layer.get("value_dtype") == "torch.bfloat16", "HF actual KV is not BF16")
        same(layer.get("key_shape"), shape, "HF KV effective key positions")
        same(layer.get("value_shape"), shape, "HF KV effective value positions")
    observations = reference.get("stage_dtype_observations", [])
    by_name = {item.get("module"): item for item in observations if isinstance(item, dict)}
    for name in ("audio_tower", "multi_modal_projector"):
        stage = by_name.get(name, {})
        require(bool(stage.get("inputs")) and bool(stage.get("outputs")), "HF actual stage dtype evidence absent: " + name)
        def dtypes(value):
            if isinstance(value, dict):
                return ([value["dtype"]] if "dtype" in value else []) + [t for v in value.values() for t in dtypes(v)]
            return [t for v in value for t in dtypes(v)] if isinstance(value, list) else []
        require(dtypes(stage) and set(dtypes(stage)) == {"torch.bfloat16"}, "HF audio stage dtype is not native BF16: " + name)
    placement = reference.get("embedding_placement", {})
    windows = len(reference["front_end"]["windows"])
    payload_path(folder, placement.get("projector_output"), [windows, 375, 2048], check_finite=True)
    payload_path(folder, placement.get("decoder_input_embeddings"), [1, reference["prompt_length"], 2048], check_finite=True)
    same(placement.get("audio_positions"), reference["audio_positions"], "HF actual embedding placement audio positions")
    same(placement.get("shape"), [1, reference["prompt_length"], 2048], "HF actual embedding placement shape")


def validate_native_audio_execution(evidence: dict, sample: dict, folder: Path, windows: int, phase: str) -> None:
    require(evidence.get("id") == sample["id"] and evidence.get("text_operations_included") is False,
            "actual native audio encoder/projector execution evidence absent")
    same(evidence.get("phase"), phase, "native independent audio phase")
    stages = evidence.get("stages", [])
    require(isinstance(stages, list) and len(stages) == 3 * windows,
            "actual native audio encoder/projector stage coverage differs")
    shapes = {"glmasr_input_mel": [128, 3000], "glmasr_encoder_norm": [1500, 1280], "projected": [375, 2048]}
    names = []
    for stage in stages:
        require(isinstance(stage, dict), "actual native audio stage descriptor absent")
        tensor = stage.get("tensor", {})
        name = tensor.get("name")
        require(name in shapes and tensor.get("dtype") == "f32", "actual native audio stage name/type differs")
        names.append(name)
        payload_path(folder, stage, shapes[name], check_finite=True)
    require(all(names.count(name) == windows for name in shapes), "actual native audio encoder/projector stage coverage differs")
    stats = evidence.get("q64_stats", {})
    require(stats.get("synchronized") is True and type(stats.get("fallbacks")) is int and stats["fallbacks"] == 0,
            "native strict statistics are missing/unsynchronized or have fallbacks")


def validate_native_sage_graph(phase: dict, profile: dict) -> None:
    """Validate graph metadata; real CUDA launches remain a separate trace audit."""
    same(phase.get("expected_kv_types"), profile["expected_kv_types"], "native expected Sage KV types")
    same(phase.get("sage_kv_policy"), profile["sage_kv_policy"], "native expected Sage KV policy")
    validate_sage_graph_observations(phase.get("sage_graph_observations"), profile, ValueError)
    validate_text_bf16_graph_observations(phase.get("text_bf16_graph_observations"), profile, ValueError)


def load_output(directory: Path, selected: dict, hf: Path, references: list[dict]) -> tuple[dict, list[Path], list[dict]]:
    manifest = read_json(directory / "manifest.json")
    kind = manifest.get("kind")
    if kind == "hf":
        header = manifest
        require(directory.resolve() == hf.resolve(), "HF output must be the frozen common-prefix producer")
    else:
        header = manifest.get("audio_logits", {})
        require(header.get("kind") == "native" and manifest.get("backend") == "gpu", "complete GPU audio output required")
        require(header.get("hf_selected_inputs_sha256") == sha_file(hf / "selected-inputs.json"),
                "native frozen HF input selection identity differs")
        require(manifest.get("runtime", {}).get("teacher_only") is False,
                "ordinary encoder/projector/greedy execution is required for the primary matrix")
    require(header.get("schema") == OUTPUT_SCHEMA, "complete F32 audio output schema required")
    same(header.get("comparison_profile"), selected["comparison_profile"], "output audio profile")
    validate_reference_execution(header, selected["comparison_profile"], ValueError)
    if is_product_profile(selected["comparison_profile"]) and kind != "hf":
        same(header.get("expected_kv_types"), selected["comparison_profile"]["expected_kv_types"], "native header expected Sage KV types")
        same(header.get("sage_kv_policy"), selected["comparison_profile"]["sage_kv_policy"], "native header Sage KV policy")
        same(header.get("native_build_profile"), native_product_build_fields(selected["comparison_profile"]),
             "native product build flags")
        if is_bf16_graph_profile(selected["comparison_profile"]):
            same(header.get("text_graph_bf16_policy"), selected["comparison_profile"]["text_graph_bf16_policy"],
                 "native text graph BF16 policy")
    same(header.get("vocabulary"), VOCABULARY, "output audio vocabulary order")
    rows = manifest.get("samples")
    require(isinstance(rows, list) and len(rows) == len(selected["samples"]), "INCOMPLETE: missing/extra audio samples")
    paths, ordinary_issues = [], []
    for row, sample, reference in zip(rows, selected["samples"], references):
        same(row.get("id"), sample["id"], "output sample order")
        require(row.get("status") == "completed", "INCOMPLETE: audio sample execution failed: " + sample["id"])
        if kind == "hf":
            validate_hf_execution(reference, manifest, directory / sample["id"])
            descriptor = reference["cached_logits"]
        else:
            same(row.get("source"), sample, "native input source")
            same(row.get("input_ids"), reference["input_ids"], "native complete prompt/template/audio span")
            same(row.get("pcm_sha256"), sample["pcm_sha256"], "native actual PCM")
            require(row.get("input_truncated") is False, "native input was truncated")
            teacher = row.get("teacher_forced", {})
            for key in ("teacher_prefix", "rows", "target_ids", "score_mask", "target_identity_sha256", "vocabulary", "comparison_profile"):
                same(teacher.get(key), reference[key], "native teacher " + key)
            if is_product_profile(selected["comparison_profile"]):
                same(teacher.get("reference_execution_profile"), reference["reference_execution_profile"],
                     "native teacher HF reference execution profile")
            require(teacher.get("kv_type_requested") == selected["comparison_profile"]["kv_type"] and
                    teacher.get("actual_context") >= selected["comparison_profile"]["context_length"],
                    "native actual teacher context/KV differs")
            generation = row.get("generation", {})
            if generation.get("output_truncated") is not False or generation.get("stop_reason") != "eog":
                ordinary_issues.append({"id": sample["id"], "stop_reason": generation.get("stop_reason"),
                    "output_truncated": generation.get("output_truncated"),
                    "generated_tokens": len(generation.get("generation_ids", [])),
                    "reason": "ordinary generation incomplete; complete frozen teacher rows retained"})
            for phase_name, phase in (("ordinary", generation), ("teacher", teacher)):
                evidence = phase.get("audio_execution", {})
                validate_native_audio_execution(evidence, sample, directory / sample["id"], len(reference["front_end"]["windows"]), phase_name)
                if is_product_profile(selected["comparison_profile"]):
                    validate_native_sage_graph(phase, selected["comparison_profile"])
            placements = row.get("generation", {}).get("embedding_placement", [])
            require(isinstance(placements, list) and bool(placements), "actual ordinary decoder embedding placement evidence absent")
            placement_rows = 0
            for placement in placements:
                shape = placement.get("shape", [])
                require(isinstance(shape, list) and len(shape) == 2 and type(shape[0]) is int and shape[0] > 0 and type(shape[1]) is int and shape[1] == 2048,
                        "actual ordinary decoder embedding placement shape differs")
                payload_path(directory / sample["id"], placement, shape, check_finite=True)
                placement_rows += shape[0]
            require(placement_rows >= reference["prompt_length"], "actual ordinary decoder prompt placement coverage differs")
            descriptor = teacher.get("logits")
        paths.append(payload_path(directory / sample["id"], descriptor, [len(reference["target_ids"]), VOCABULARY["size"]]))
    require(len(set(paths)) == len(paths), "audio samples may not alias one logits payload")
    return manifest, paths, ordinary_issues


def compare(reference_dir: Path, candidate_dir: Path, hf_dir: Path, output: Path, rows_per_batch: int = 32) -> dict:
    require(type(rows_per_batch) is int and rows_per_batch > 0, "rows_per_batch must be a positive integer")
    output.mkdir(parents=True, exist_ok=False)
    selected = None
    try:
        selected_path = hf_dir / "selected-inputs.json"
        selected = read_json(selected_path)
        validate_selection({"mode": selected["mode"], "samples": selected["samples"]})
        validate_profile(selected["comparison_profile"])
        validate_reference_execution(selected, selected["comparison_profile"], ValueError)
        same(selected.get("vocabulary"), VOCABULARY, "frozen audio vocabulary")
        references = []
        identities = {str(selected_path.resolve()): identity(selected_path)}
        for sample in selected["samples"]:
            path = hf_dir / sample["id"] / "reference.json"
            references.append(validate_reference(read_json(path), sample, selected["comparison_profile"], hf_dir / sample["id"]))
            validate_hf_execution(references[-1], read_json(hf_dir / "manifest.json"), hf_dir / sample["id"])
            identities[str(path.resolve())] = identity(path)
        ref_manifest, ref_paths, ref_issues = load_output(reference_dir, selected, hf_dir, references)
        cand_manifest, cand_paths, cand_issues = load_output(candidate_dir, selected, hf_dir, references)
        for directory in (reference_dir, candidate_dir):
            path = directory / "manifest.json"
            identities[str(path.resolve())] = identity(path)
        for path in (*ref_paths, *cand_paths):
            identities[str(path.resolve())] = identity(path)
        groups: dict[str, tuple[list[float], int]] = {}
        all_values = []
        all_same = 0
        samples = []
        blocks = []
        worst = minimum = None
        with (output / "positions.jsonl").open("x") as positions, (output / "mismatches.jsonl").open("x") as mismatches, (output / "negative-kl.jsonl").open("x") as negatives:
            for sample, ref, ref_path, cand_path in zip(selected["samples"], references, ref_paths, cand_paths):
                shape = (len(ref["target_ids"]), VOCABULARY["size"])
                a = np.memmap(ref_path, dtype="<f4", mode="r", shape=shape)
                b = np.memmap(cand_path, dtype="<f4", mode="r", shape=shape)
                values = []
                same_count = 0
                sample_worst = sample_minimum = None
                for begin in range(0, shape[0], rows_per_batch):
                    end = min(shape[0], begin + rows_per_batch)
                    metrics = distribution_metrics(a[begin:end], b[begin:end])
                    block_values = []
                    block_same = 0
                    for offset in range(end - begin):
                        index = begin + offset
                        record = {"id": sample["id"], "language": sample.get("language", "und"),
                                  "row_index": index, **ref["rows"][index]}
                        for key, array in metrics.items():
                            record[key] = array[offset].item()
                        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
                        positions.write(encoded + "\n")
                        if not record["top1_equal"]:
                            mismatches.write(encoded + "\n")
                        value = record["kl_nats"]
                        if value < 0:
                            negative = {**record, "independent_kl_nats": independent_kl(a[index], b[index]),
                                        "independent_scope": "only this negative row; full vocabulary scalar math.exp/log/fsum"}
                            negatives.write(json.dumps(negative, sort_keys=True, allow_nan=False) + "\n")
                        equal = int(record["top1_equal"])
                        values.append(value)
                        block_values.append(value)
                        same_count += equal
                        block_same += equal
                        for group in ("language:" + record["language"], "part:" + record["part"],
                                      "language-part:" + record["language"] + ":" + record["part"]):
                            old_values, old_same = groups.get(group, ([], 0))
                            old_values.append(value)
                            groups[group] = old_values, old_same + equal
                        if sample_worst is None or value > sample_worst["kl_nats"]:
                            sample_worst = record
                        if sample_minimum is None or value < sample_minimum["kl_nats"]:
                            sample_minimum = record
                    blocks.append({"id": sample["id"], "row_begin": begin, "row_end": end,
                                   **_statistics(block_values, block_same)})
                del a, b
                samples.append({"id": sample["id"], "language": sample.get("language", "und"),
                    **_statistics(values, same_count), "worst_position": sample_worst, "minimum_position": sample_minimum,
                    "reference_payload": identity(ref_path), "candidate_payload": identity(cand_path)})
                all_values.extend(values)
                all_same += same_count
                if worst is None or sample_worst["kl_nats"] > worst["kl_nats"]:
                    worst = sample_worst
                if minimum is None or sample_minimum["kl_nats"] < minimum["kl_nats"]:
                    minimum = sample_minimum
        require(len(all_values) == sum(len(r["target_ids"]) for r in references), "INCOMPLETE: audio target denominator differs")
        for path, frozen in identities.items():
            require(sha_file(Path(path)) == frozen["sha256"], "audio manifest/reference/payload changed during comparison")
        write_json(output / "samples.json", samples)
        write_json(output / "blocks.json", blocks)
        write_json(output / "groups.json", {name: _statistics(values, equal) for name, (values, equal) in sorted(groups.items())})
        write_json(output / "actual-imports.json", imported_sources())
        summary = {"schema": "reex.audio-logits-metrics.v1", "status": "MEASUREMENT_COMPLETE_PENDING_INDEPENDENT_REVIEW",
            "sample_count": len(samples), "planned_samples": [s["id"] for s in selected["samples"]],
            "direction": "reference||candidate", "log_unit": "natural_nats", "logits_dtype": "float32-le",
            "arithmetic": "stable centered F64 log-softmax/exp/sum over all59264 vocabulary entries",
            "temperature": 1, "epsilon": None, "tail_filter": None, "negative_kl_clipping": False,
            "top1_tie_rule": "raw F32 argmax; smallest token ID on exact ties", "top_k": "UNSPECIFIED_NOT_MEASURED",
            "mask": "complete HF greedy body plus first natural EOG; engineering dev contract only",
            "quality_thresholds": None, "quality_accepted": None, "vocabulary": VOCABULARY,
            "comparison_profile": selected["comparison_profile"], "rows_per_batch": rows_per_batch,
            **reference_execution_fields(selected["comparison_profile"]),
            "reference_manifest": identity(reference_dir / "manifest.json"),
            "candidate_manifest": identity(candidate_dir / "manifest.json"), "hf_selection": identity(selected_path),
            "reference_kind": ref_manifest.get("kind", "native"), "candidate_kind": cand_manifest.get("kind", "native"),
            **_statistics(all_values, all_same), "worst_position": worst, "minimum_position": minimum,
            "implementation": identity(Path(__file__)), "numeric_core": identity(Path(sys.modules[distribution_metrics.__module__].__file__)),
            "input_and_payload_identities": identities, "numpy": np.__version__, "python": sys.version,
            "scope": "development audio same-prefix distribution facts; no holdout, quality threshold, MER or release acceptance"}
        summary["teacher_distribution_complete"] = True
        summary["ordinary_execution_complete"] = not (ref_issues or cand_issues)
        summary["ordinary_coverage_issues"] = {"reference": ref_issues, "candidate": cand_issues}
        if ref_issues or cand_issues:
            summary["status"] = "TEACHER_DISTRIBUTION_COMPLETE_ORDINARY_INCOMPLETE"
        write_json(output / "summary.json", summary)
        return summary
    except Exception as exc:
        write_json(output / "failure.json", {"status": "FAILED_NOT_COMPLETE", "error_type": type(exc).__name__,
            "error": str(exc), "planned_samples": None if selected is None else [r["id"] for r in selected.get("samples", [])]})
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "hf_reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rows-per-batch", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        result = compare(args.reference, args.candidate, args.hf_reference, args.output, args.rows_per_batch)
    except (ValueError, OSError, KeyError, TypeError, FloatingPointError) as exc:
        print(json.dumps({"status": "FAILED_NOT_COMPLETE", "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({key: result[key] for key in ("status", "sample_count", "scored_positions", "mean_kl_nats", "same_top1", "different_top1")}))
    return 0 if result["ordinary_execution_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
