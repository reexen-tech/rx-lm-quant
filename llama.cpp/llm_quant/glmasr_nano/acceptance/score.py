"""Authorized full-coverage scoring and per-occurrence critical-content consumers."""
import argparse
from decimal import Decimal
import importlib.util
from pathlib import Path
import sys

from .contracts import (ContractError, EOG, checked_file, digest, identity, read, require,
                        scoring_module, strict_equal, validate_authorization, write)
from .host_environment import validate_host_environment


def guard_producer(authorized, group, directory):
    bundle = authorized["bundle"]
    selection = read(bundle["selection"]["path"])
    manifest = read(directory / "manifest.json")
    require(manifest.get("group") == group, "producer runtime group mismatch")
    hf = group == "hf"
    if hf:
        require(manifest.get("schema") == "glmasr-formal-hf-v1", "producer is not a formal HF execution")
        require(strict_equal(manifest["input_manifest"], bundle["selection"]), "HF selection identity mismatch")
        expected = {k: authorized[k] for k in ["bundle_sha256", "decisions_sha256", "confirmation_sha256"]}
        require(strict_equal(manifest["authorization"], expected), "HF producer authorization identity mismatch")
        require(strict_equal(manifest["generation"], bundle["generation"]), "HF generation configuration mismatch")
        for artifact in read(directory / "artifact-manifest.json"):
            target = (directory / artifact["path"]).resolve()
            require(target.is_relative_to(directory.resolve()), "HF artifact escapes producer directory")
            checked_file({"path": str(target), "sha256": artifact["sha256"], "bytes": artifact["bytes"]})
    else:
        require(manifest.get("status") == "formal_holdout_execution_not_acceptance_verdict", "producer is not a formal native execution")
        require(manifest["source_manifest_sha256"] == bundle["selection"]["sha256"]
                and strict_equal(manifest["selection"], selection), "native selection identity mismatch")
        permit_identity = manifest["acceptance_permit"]
        permit = read(checked_file({"path": permit_identity["permit_path"], "sha256": permit_identity["permit_sha256"]}))
        require(permit["bundle"]["sha256"] == authorized["bundle_sha256"]
                and permit["approval_record"]["sha256"] == authorized["decisions_sha256"]
                and permit["confirmation_record"]["sha256"] == authorized["confirmation_sha256"],
                "native producer authorization identity mismatch")
        require(strict_equal({k: permit[k] for k in ["selection", "models", "effective_config", "artifacts", "backend_loading"]},
                             bundle["native_bindings"][group]), "native producer permit binding differs")
        for key, value in bundle["generation"].items():
            require(strict_equal(manifest["generation"].get(key), value), "native generation differs: " + key)
    attempts = manifest.get("samples")
    require(isinstance(attempts, list) and len(attempts) == len(selection["samples"]), "complete producer coverage required")
    require(len({r["id"] for r in attempts}) == len(attempts), "duplicate producer attempt")
    predictions, coverage = [], []
    for order, (attempt, frozen) in enumerate(zip(attempts, selection["samples"])):
        require(attempt["id"] == frozen["id"], "producer sample ordering mismatch")
        actual = read(directory / frozen["id"] / "result.json")
        require(strict_equal(actual, attempt), "producer per-sample file differs from manifest")
        require(strict_equal(attempt["data_record"] if hf else attempt["source"], frozen), "producer data identity mismatch")
        generated = attempt if hf else attempt.get("generation", {})
        status = attempt.get("status")
        problems = []
        if status != "completed":
            problems.append("execution_error")
        if status == "completed":
            require(attempt["pcm"]["sha256"] == frozen["pcm_sha256"] if hf else
                    attempt["pcm_sha256"] == frozen["pcm_sha256"], "actual producer PCM mismatch")
            length = attempt["prompt_length"] if hf else attempt["prompt_positions"]
            context = attempt["context_effective"] if hf else attempt["common_context"]
            budget = attempt["generation_budget"] if hf else attempt["effective_max_new_tokens"]
            require(type(length) is int and type(context) is int and 0 < length < context == 8192,
                    "producer actual prompt/context invalid")
            require(type(budget) is int and budget == min(500, context - length), "producer effective token budget invalid")
            tokens = generated["output_ids"] if hf else generated["generation_ids"]
            stop = generated["stop_id"] if hf else generated["stop_token_id"]
            require(isinstance(tokens, list) and tokens and all(type(t) is int and 0 <= t < 59264 for t in tokens)
                    and len(tokens) <= budget and not any(t in EOG for t in tokens[:-1]), "producer bounded token/EOG evidence invalid")
            if generated.get("output_truncated") is False:
                require(generated["stop_reason"] == "eog" and stop in EOG and tokens[-1] == stop,
                        "producer natural stop evidence differs")
            require(type(attempt.get("input_truncated")) is bool and type(generated.get("output_truncated")) is bool,
                    "producer truncation evidence missing")
            if attempt["input_truncated"]:
                problems.append("input_truncated")
            if generated["output_truncated"]:
                problems.append("output_truncated")
            text = generated["transcription"] if hf else generated["transcript"]
            require(type(text) is str, "producer text is missing")
            if not text.strip():
                problems.append("empty_hypothesis")
            predictions.append({"id": frozen["id"], "hypothesis": text})
        coverage.append({"id": frozen["id"], "order": order, "language": frozen["language"], "split": "holdout",
            "status": status, "problems": problems, "input_truncated": attempt.get("input_truncated"),
            "output_truncated": generated.get("output_truncated"), "stop_reason": generated.get("stop_reason"),
            "error": attempt.get("error"), "complete": not problems})
    return manifest, predictions, coverage


def load_span_core(reference):
    path = checked_file(reference)
    if path.name == "critical_spans_v4.py":
        from .. import critical_spans_v4
        require(path.resolve() == Path(critical_spans_v4.__file__).resolve(), "standard critical core is outside the selected package")
        return critical_spans_v4
    if path.name == "critical_spans_v3.py":
        from .. import critical_spans_v3
        require(path.resolve() == Path(critical_spans_v3.__file__).resolve(), "numeric critical core is outside the selected package")
        return critical_spans_v3
    specification = importlib.util.spec_from_file_location("reviewed_critical_occurrence_core", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def critical_results(annotations, baseline, candidates, span_core):
    """Use reviewed normalization/alignment but an explicit holdout consumer, never relabel dev."""
    result = []
    baseline_rows = {r["id"]: r for r in baseline["records"]}
    for group, candidate in candidates.items():
        candidate_rows = {r["id"]: r for r in candidate["records"]}
        for record in annotations["records"]:
            sample_id = record["sample_id"]
            hf, native = baseline_rows[sample_id], candidate_rows[sample_id]
            require(digest(hf["data_identity"]) == record["data_identity_sha256"] == digest(native["data_identity"]),
                    "critical contract and metric data identity differ")
            language = record["language"]
            reference = span_core.units(hf["reference"], language)
            for annotation in record["annotations"]:
                if annotations.get("evaluation_version") is not None:
                    require(annotations["evaluation_version"] == span_core.metrics.NORMALIZATION_VERSION,
                            "critical consumer evaluation version differs")
                    require(baseline.get("normalization") == candidate.get("normalization") == annotations["evaluation_version"],
                            "critical and metric evaluation versions differ")
                    span_core.validate_annotation(annotation, hf)
                start, end = annotation["reference_span"]
                accepted = [annotation["reference_units"]]
                require(reference[start:end] == accepted[0] and not annotation["allowed_variants"], "critical reference/variant policy differs")
                left = span_core.align_span(reference, span_core.units(hf["hypothesis"], language), start, end, accepted)
                right = span_core.align_span(reference, span_core.units(native["hypothesis"], language), start, end, accepted)
                verdict = ("requires_adjudication" if "requires_adjudication" in (left["status"], right["status"])
                    else "baseline_span_ineligible" if left["status"] != "correct"
                    else "introduced_critical_error" if right["status"] == "incorrect" else "preserved")
                result.append({"group": group, "sample_id": sample_id, "language": language,
                    "annotation": annotation, "annotation_sha256": digest(annotation),
                    "reference_span": annotation["reference_span"], "occurrence_zero_based": annotation["occurrence_zero_based"],
                    "data_identity_sha256": record["data_identity_sha256"], "hf": left, "native": right,
                    "hf_result_sha256": baseline["result_sha256"], "candidate_result_sha256": candidate["result_sha256"],
                    "diagnostic_verdict": verdict, "formal_gate_accepted": None})
    return result


def apply_output_adjudications(critical, document, authorized):
    """Resolve only actual post-output ambiguities under the frozen occurrence identities."""
    import hashlib

    require(document.get("schema") == "glmasr-output-adjudications-v1"
            and document.get("bundle_sha256") == authorized["bundle_sha256"]
            and document.get("test_fixture") is authorized["bundle"]["test_fixture"],
            "output adjudication contract identity mismatch")
    indexed = {(r["group"], r["annotation_sha256"], tuple(r["reference_span"]), r["occurrence_zero_based"]): r for r in critical}
    require(len(indexed) == len(critical), "duplicate critical occurrence identity")
    seen = set()
    for record in document["records"]:
        require(isinstance(record["reference_span"], list) and len(record["reference_span"]) == 2
                and all(type(value) is int for value in record["reference_span"])
                and type(record["occurrence_zero_based"]) is int, "human output span/occurrence types differ")
        key = (record["group"], record["annotation_sha256"], tuple(record["reference_span"]), record["occurrence_zero_based"])
        require(key in indexed and key not in seen, "unknown or duplicate human output occurrence")
        seen.add(key)
        result = indexed[key]
        require(result["diagnostic_verdict"] == "requires_adjudication", "only unresolved output alignments can be adjudicated here")
        for field in ["sample_id", "data_identity_sha256", "hf_result_sha256", "candidate_result_sha256"]:
            require(record[field] == result[field], "human output decision source differs: " + field)
        require(record["bundle_sha256"] == authorized["bundle_sha256"]
                and record["alignment_projections_sha256"] == digest({"hf": result["hf"], "native": result["native"]}),
                "human output alignment or bundle identity mismatch")
        require(record.get("status") == "confirmed" and type(record.get("reviewer")) is str and record["reviewer"].strip()
                and type(record.get("timestamp_utc")) is str and record["timestamp_utc"].strip()
                and type(record.get("reason")) is str and record["reason"].strip(), "real output adjudication is unresolved")
        require(record["decision"] in {"span_correct", "introduced_span_error", "baseline_span_ineligible", "unresolved"},
                "unsupported output decision; new risk exceptions are not part of this gate")
        source = record["confirmation_source"]
        payload_sha = digest({key: value for key, value in record.items() if key != "confirmation_source"})
        require(source["kind"] == "user_message" and type(source["id"]) is str and source["id"]
                and type(source["text"]) is str
                and source["sha256"] == hashlib.sha256(source["text"].encode()).hexdigest()
                and source.get("payload_sha256") == payload_sha
                and authorized["bundle_sha256"] in source["text"] and payload_sha in source["text"],
                "human output confirmation source is missing or changed")
        result["human_adjudication"] = record
        result["resolved_critical_verdict"] = {"span_correct": "preserved", "introduced_span_error": "introduced_critical_error",
            "baseline_span_ineligible": "baseline_span_ineligible", "unresolved": "requires_adjudication"}[record["decision"]]
    return critical


def numeric_consistency(baseline, candidates, producers, metrics):
    """Measure engine fidelity against HF separately from human-reference accuracy."""
    from .. import metrics as literal
    engine = literal._engine()
    hf_rows = {row["id"]: row for row in baseline["records"]}
    attempts = {group: {sample["id"]: sample for sample in manifest["samples"]}
                for group, manifest in producers.items()}
    records, aggregates = [], []
    standard = bool(getattr(metrics, "RESULT_SCHEMA", None))
    exact_field = "normalized_exact" if standard else "v3_exact"
    normalized_prefix = "canonical" if standard else "v3"
    for group, candidate in candidates.items():
        languages = ([language for language in metrics.UNIT_NAMES
                      if any(row["language"] == language for row in candidate["records"])] if standard else ["zh", "en"])
        for language in languages:
            selected = []
            for native in candidate["records"]:
                if native["language"] != language:
                    continue
                hf = hf_rows[native["id"]]
                require(strict_equal(hf["data_identity"], native["data_identity"]), "HF consistency data identity differs")
                reference, hypothesis = hf["hypothesis"], native["hypothesis"]
                left = metrics.normalization_result(reference, language)
                right = metrics.normalization_result(hypothesis, language)
                if left["unit_keys"]:
                    differences = metrics.transcript_metrics(reference, hypothesis, language)
                else:
                    edits = list(engine.editops(left["unit_keys"], right["unit_keys"]))
                    differences = {"reference_units": 0, "hypothesis_units": len(right["unit_keys"]),
                        "errors": len(edits), "substitutions": 0, "deletions": 0, "insertions": len(edits), "rate": None,
                        "edits": [{"tag": edit.tag, "reference_position": edit.src_pos, "hypothesis_position": edit.dest_pos} for edit in edits],
                        "reference_normalization": left, "hypothesis_normalization": right}
                    if standard:
                        differences["rate_percent"] = None
                hf_ids = attempts["hf"][native["id"]]["output_ids"]
                native_ids = attempts[group][native["id"]]["generation"]["generation_ids"]
                common = 0
                while common < min(len(hf_ids), len(native_ids)) and hf_ids[common] == native_ids[common]:
                    common += 1
                character = 0
                while character < min(len(reference), len(hypothesis)) and reference[character] == hypothesis[character]:
                    character += 1
                literal_left, literal_right = ((left["base_v2"], right["base_v2"]) if standard else
                    (literal.normalize(reference, language), literal.normalize(hypothesis, language)))
                exact = left["unit_keys"] == right["unit_keys"]
                record = {"id": native["id"], "language": language, "split": native["split"], "group": group,
                    "data_identity_sha256": digest(hf["data_identity"]), "hf_text": reference, "native_text": hypothesis,
                    "raw_exact": reference == hypothesis, "v2_exact": literal_left == literal_right,
                    exact_field: exact, "hf_v2": literal_left, "native_v2": literal_right,
                    "hf_" + normalized_prefix: left, "native_" + normalized_prefix: right, "hf_reference_differences": differences,
                    "numeric_representation_only": literal_left != literal_right and exact,
                    "hf_generation_ids": hf_ids, "native_generation_ids": native_ids,
                    "first_generation_id_divergence": None if hf_ids == native_ids else {"position": common,
                        "hf_id": hf_ids[common] if common < len(hf_ids) else None,
                        "native_id": native_ids[common] if common < len(native_ids) else None},
                    "first_raw_character_divergence": None if reference == hypothesis else {"code_point_position": character,
                        "hf_character": reference[character] if character < len(reference) else None,
                        "native_character": hypothesis[character] if character < len(hypothesis) else None},
                    "generation_evidence_note": "Stored producer IDs; character and ID positions are distinct. No post-divergence logits compared."}
                selected.append(record)
                records.append(record)
            total = {field: sum(record["hf_reference_differences"][field] for record in selected)
                     for field in ["reference_units", "errors", "substitutions", "deletions", "insertions"]}
            total["rate"] = total["errors"] / total["reference_units"] if total["reference_units"] else None
            if standard:
                total["rate_percent"] = None if total["rate"] is None else 100 * total["rate"]
            aggregates.append({"group": group, "language": language, "samples": len(selected),
                "raw_exact": sum(record["raw_exact"] for record in selected),
                "v2_exact": sum(record["v2_exact"] for record in selected),
                exact_field: sum(record[exact_field] for record in selected),
                "numeric_representation_only_ids": [record["id"] for record in selected if record["numeric_representation_only"]],
                ("normalized_mismatch_ids" if standard else "v3_mismatch_ids"): [record["id"] for record in selected if not record[exact_field]],
                "raw_mismatch_ids": [record["id"] for record in selected if not record["raw_exact"]],
                "hf_reference_differences": total, "reference_unit": metrics.UNIT_NAMES[language]})
    return {"schema": "glmasr-hf-engine-consistency-v4" if standard else "glmasr-hf-engine-consistency-v3", "normalization": metrics.NORMALIZATION_VERSION,
        "groups": aggregates, "records": records,
        "all_raw_mismatches": [record for record in records if not record["raw_exact"]],
        ("all_normalized_mismatches" if standard else "all_v3_mismatches"): [record for record in records if not record[exact_field]],
        "baseline": "HF Transformers output, not human truth", "human_reference_accuracy_reported_separately": True,
        "consistency_threshold_status": "unapproved", "formal_quality_accepted": False}


def run_score(authorized, producers_root, output, adjudications=None):
    from ..data_identity import ManifestSpec

    bundle = authorized["bundle"]
    metrics = scoring_module(bundle)
    require(not output.exists(), "formal score output must be new")
    output.mkdir(parents=True)
    predictions, producers, all_coverage = {}, {}, {}
    for group in ["hf", "structure", "product"]:
        try:
            producers[group], predictions[group], all_coverage[group] = guard_producer(authorized, group, producers_root / group)
        except (ContractError, KeyError, TypeError, ValueError, OSError) as error:
            write(output / "coverage.json", all_coverage)
            write(output / "summary.json", {"status": "producer_rejected", "group": group, "reason": str(error),
                "metrics_computed": False, "partial_subset_scored": False, "formal_quality_accepted": False})
            return 2
    write(output / "coverage.json", all_coverage)
    if any(not row["complete"] for rows in all_coverage.values() for row in rows):
        write(output / "summary.json", {"status": "incomplete_or_truncated_or_empty", "metrics_computed": False,
            "partial_subset_scored": False, "formal_quality_accepted": False})
        return 2
    specs = [ManifestSpec(Path(r["path"]), r["sha256"]) for r in bundle["dataset_manifests"]]
    results = {}
    for group, records in predictions.items():
        results[group] = metrics.score(records, manifests=specs, root=Path(bundle["repository_root"]),
            model_identity={"group": group, "bundle_sha256": authorized["bundle_sha256"],
                "producer_manifest": identity(producers_root / group / "manifest.json"),
                "decision_record_sha256": authorized["decisions_sha256"], "configuration": bundle["generation"],
                "source_inventory": bundle["files"]})
        write(output / (group + ".metrics.json"), results[group])
    numeric = hasattr(metrics, "UNIT_CONTRACT")
    consistency_name = "hf-engine-consistency.v4.json" if getattr(metrics, "RESULT_SCHEMA", None) else "hf-engine-consistency.v3.json"
    if numeric:
        consistency = numeric_consistency(results["hf"], {group: results[group] for group in ["structure", "product"]}, producers, metrics)
        write(output / consistency_name, consistency)
    budget_rows = []
    limits = authorized["decisions"]["decision_payload"]["quality_budget"]["limits"]
    for group in ["structure", "product"]:
        write(output / (group + ".paired.json"), metrics.compare(results["hf"], results[group]))
        for language in ["zh", "en"]:
            hf = next(r for r in results["hf"]["groups"] if r["language"] == language)
            native = next(r for r in results[group]["groups"] if r["language"] == language)
            delta = native["errors"] - hf["errors"]
            target = Decimal(str(limits[group][language]))
            met = Decimal(100) * Decimal(delta) <= target * Decimal(hf["reference_units"])
            budget_rows.append({"group": group, "language": language, "hf": hf, "native": native,
                "delta_errors": delta, "delta_absolute_percentage_points": 100 * delta / hf["reference_units"],
                "budget_absolute_percentage_points": str(target), "budget_met": met})
    annotation_document = read(bundle["assets"]["annotations"]["path"])
    spans = load_span_core(bundle["critical_span_core"])
    critical = critical_results(annotation_document, results["hf"], {g: results[g] for g in ["structure", "product"]}, spans)
    if adjudications is not None:
        critical = apply_output_adjudications(critical, read(adjudications), authorized)
    write(output / "critical-results.json", {"records": critical, "annotations_file": bundle["assets"]["annotations"]})
    pending = [{"status": "pending", "group": r["group"], "sample_id": r["sample_id"],
        "annotation_sha256": r["annotation_sha256"], "reference_span": r["reference_span"],
        "occurrence_zero_based": r["occurrence_zero_based"], "data_identity_sha256": r["data_identity_sha256"],
        "bundle_sha256": authorized["bundle_sha256"], "hf_result_sha256": r["hf_result_sha256"],
        "candidate_result_sha256": r["candidate_result_sha256"], "alignment_projections_sha256": digest({"hf": r["hf"], "native": r["native"]}),
        "reviewer": None, "timestamp_utc": None, "decision": None, "reason": None}
        for r in critical if r.get("resolved_critical_verdict", r["diagnostic_verdict"]) == "requires_adjudication"]
    write(output / "future-output-pending-adjudications.json", {"records": pending, "human_decisions_invented": False})
    introduced = [r for r in critical if r.get("resolved_critical_verdict", r["diagnostic_verdict"]) == "introduced_critical_error"]
    failed = bool(introduced) or any(not row["budget_met"] for row in budget_rows)
    status = "quality_not_met" if failed else "pending_real_human_adjudication" if pending else "measurements_meet_contract_pending_independent_review"
    write(output / "summary.json", {"status": status, "budget_rows": budget_rows,
        "critical_records": len(critical), "introduced_critical_errors": len(introduced), "pending_human_occurrences": len(pending),
        "baseline_ineligible_occurrences": sum(r.get("resolved_critical_verdict", r["diagnostic_verdict"]) == "baseline_span_ineligible" for r in critical),
        "human_output_adjudications": identity(adjudications) if adjudications is not None else None,
        "source_bundle": authorized["bundle_sha256"], "formal_quality_accepted": False,
        **({"evaluation_version": metrics.NORMALIZATION_VERSION, "consistency_threshold_status": "unapproved",
            "hf_consistency_report": identity(output / consistency_name)} if numeric else {}),
        "hf_independent_file_parity": "UNVERIFIED", "no_cross_language_or_group_compensation": True})
    return 2 if failed else 3 if pending else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--confirmation", required=True, type=Path)
    parser.add_argument("--confirmation-sha", required=True)
    parser.add_argument("--producers-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--adjudications", type=Path)
    args = parser.parse_args()
    try:
        authorized = validate_authorization(args.bundle, args.decisions, args.confirmation, args.confirmation_sha)
        validate_host_environment(authorized["bundle"])
        return run_score(authorized, args.producers_root, args.output, args.adjudications)
    except (ContractError, KeyError, TypeError, ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
