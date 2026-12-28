"""Numeric-aware critical spans using the reviewed optimal-projection algorithm."""
import hashlib
import importlib.util
from pathlib import Path
import re

from . import metrics as legacy_metrics
from . import metrics_v3 as metrics
from .data_identity import content_digest

ROOT = Path(__file__).resolve().parents[3]
ALIGNMENT_PATH = ROOT / "runs/glm-asr-nano-m4-dev-rework-20261103/critical_spans.py"
ALIGNMENT_SHA256 = "64e97b175f5dee52664c240f5ad45680ee8c3e7fc859861fe68a58b6af95abe6"
REFERENCE_UNITS = metrics.UNIT_NAMES
_alignment = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def alignment_core_identity():
    require(sha(ALIGNMENT_PATH) == ALIGNMENT_SHA256, "reviewed span alignment source changed")
    return {"path": str(ALIGNMENT_PATH), "sha256": ALIGNMENT_SHA256, "bytes": ALIGNMENT_PATH.stat().st_size}


def units(text, language):
    return metrics.units(text, language)


def occurrences(reference, phrase):
    return [index for index in range(len(reference) - len(phrase) + 1)
            if reference[index:index + len(phrase)] == phrase]


def align_span(reference, hypothesis, start, end, accepted):
    global _alignment
    alignment_core_identity()
    if _alignment is None:
        spec = importlib.util.spec_from_file_location("reviewed_v2_alignment_for_numeric_units", ALIGNMENT_PATH)
        _alignment = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_alignment)
    return _alignment.align_span(reference, hypothesis, start, end, accepted)


def base_unit_spans(text, language):
    base = legacy_metrics.normalize(text, language)
    spans = ([[index, index + 1] for index in range(len(base))] if language == "zh" else
             [[match.start(), match.end()] for match in re.finditer(r"\S+", base)])
    return base, spans


def legacy_bindings(previous_record, source_span):
    """Bind overlap to actual old annotations using v2-base character coordinates."""
    _, spans = base_unit_spans(previous_record["reference"], previous_record["language"])
    left, right = source_span
    result = []
    for annotation in previous_record["annotations"]:
        start, end = annotation["reference_span"]
        source_start, source_end = spans[start][0], spans[end - 1][1]
        if max(left, source_start) < min(right, source_end):
            result.append({"annotation_sha256": content_digest(annotation),
                "reference_span": annotation["reference_span"],
                "occurrence_zero_based": annotation["occurrence_zero_based"],
                "category": annotation["category"], "base_v2_source_span": [source_start, source_end]})
    require(result, "new reference unit has no previous protected source annotation")
    return result


def validate_annotation(annotation, row):
    require(annotation["sample_id"] == row["id"] and annotation["language"] == row["language"],
            "critical sample or language identity differs")
    require(row["split"] in {"development", "holdout"}, "critical split is unsupported")
    require(annotation["category"] in {"proper_name", "number", "sign", "negation", "other"},
            "critical category is unsupported")
    require(annotation["evaluation_version"] == metrics.NORMALIZATION_VERSION, "critical evaluation version differs")
    require(annotation["normalization_policy_sha256"] == metrics.POLICY_SHA256, "critical normalization policy differs")
    require(annotation["normalization_code_sha256"] == sha(metrics.__file__), "critical metric source differs")
    require(annotation["normalization_implementation_sha256"] ==
            metrics.implementation_identity()["normalization_implementation_sha256"], "critical implementation closure differs")
    require(annotation["data_identity_sha256"] == content_digest(row["data_identity"]), "critical data identity differs")
    require(annotation["reference_text_sha256"] == hashlib.sha256(row["reference"].encode()).hexdigest(),
            "critical original reference differs")
    normalized = metrics.normalization_result(row["reference"], row["language"])
    reference = normalized["unit_keys"]
    require(annotation["normalized_reference_sha256"] == content_digest(reference), "critical reference units differ")
    require(annotation["reference_unit"] == REFERENCE_UNITS[row["language"]], "critical reference unit definition differs")
    start, end = annotation["reference_span"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(reference), "critical span is invalid")
    phrase = annotation["reference_units"]
    require(phrase == reference[start:end] and annotation["reference_units_sha256"] == content_digest(phrase),
            "critical phrase identity differs")
    occurrence = annotation["occurrence_zero_based"]
    positions = occurrences(reference, phrase)
    require(type(occurrence) is int and 0 <= occurrence < len(positions) and positions[occurrence] == start,
            "critical occurrence differs")
    require(annotation["reference_semantic_units"] == normalized["units"][start:end], "critical semantic atoms differ")
    require(annotation["base_v2_source_span"] ==
            [normalized["unit_source_spans"][start][0], normalized["unit_source_spans"][end - 1][1]],
            "critical v2 source span differs")
    require(annotation["allowed_variants"] == [], "no spelling or phonetic variants are approved")
    require(annotation["adjudication"]["status"] == "pending" and
            all(annotation["adjudication"][key] is None for key in ["reviewer", "timestamp_utc", "decision", "reason"]),
            "pending critical annotation contains a human decision")
    return reference, start, end, [phrase]


def evaluate(annotation, baseline, candidate):
    reference, start, end, accepted = validate_annotation(annotation, baseline)
    require(content_digest(baseline["data_identity"]) == content_digest(candidate["data_identity"]),
            "critical candidate data identity differs")
    require(all(candidate[key] == baseline[key] for key in ["id", "reference", "language", "split"]),
            "critical candidate sample differs")
    hf = align_span(reference, units(baseline["hypothesis"], baseline["language"]), start, end, accepted)
    native = align_span(reference, units(candidate["hypothesis"], candidate["language"]), start, end, accepted)
    verdict = ("requires_adjudication" if "requires_adjudication" in {hf["status"], native["status"]}
               else "baseline_span_ineligible" if hf["status"] != "correct"
               else "introduced_critical_error" if native["status"] == "incorrect" else "preserved")
    return {"sample_id": baseline["id"], "annotation": annotation, "annotation_sha256": content_digest(annotation),
        "reference_span": [start, end], "occurrence_zero_based": annotation["occurrence_zero_based"],
        "hf": hf, "native": native, "diagnostic_verdict": verdict, "formal_gate_accepted": None,
        "proposal_only": True, "corpus_reference_units": len(reference)}


def make_annotation(row, start, end, category="other"):
    normalized = metrics.normalization_result(row["reference"], row["language"])
    reference = normalized["unit_keys"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(reference), "critical builder span is invalid")
    phrase = reference[start:end]
    return {"sample_id": row["id"], "language": row["language"], "category": category,
        "evaluation_version": metrics.NORMALIZATION_VERSION,
        "normalization_policy_sha256": metrics.POLICY_SHA256, "normalization_code_sha256": sha(metrics.__file__),
        "normalization_implementation_sha256": metrics.implementation_identity()["normalization_implementation_sha256"],
        "data_identity_sha256": content_digest(row["data_identity"]),
        "reference_text_sha256": hashlib.sha256(row["reference"].encode()).hexdigest(),
        "normalized_reference_sha256": content_digest(reference), "reference_unit": REFERENCE_UNITS[row["language"]],
        "reference_span": [start, end], "occurrence_zero_based": occurrences(reference, phrase).index(start),
        "reference_units": phrase, "reference_units_sha256": content_digest(phrase),
        "reference_semantic_units": normalized["units"][start:end],
        "base_v2_source_span": [normalized["unit_source_spans"][start][0], normalized["unit_source_spans"][end - 1][1]],
        "allowed_variants": [], "annotation_status": "proposed_reference_side_numeric_v3",
        "adjudication": {"status": "pending", "reviewer": None, "timestamp_utc": None, "decision": None, "reason": None}}
