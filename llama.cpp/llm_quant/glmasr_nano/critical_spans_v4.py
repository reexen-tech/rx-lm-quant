"""Critical spans over canonical-text CER/WER/MER units, with source identities."""
import hashlib
from pathlib import Path

from . import critical_spans_v3 as reviewed
from . import metrics_v4 as metrics
from .data_identity import content_digest

REFERENCE_UNITS = metrics.UNIT_NAMES
ALIGNMENT_PATH = reviewed.ALIGNMENT_PATH
ALIGNMENT_SHA256 = reviewed.ALIGNMENT_SHA256
sha = reviewed.sha
require = reviewed.require
occurrences = reviewed.occurrences
align_span = reviewed.align_span
base_unit_spans = reviewed.base_unit_spans
legacy_bindings = reviewed.legacy_bindings
alignment_core_identity = reviewed.alignment_core_identity


def support_source_identities():
    path = Path(reviewed.__file__).resolve()
    return [{"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}]


def units(text, language):
    return metrics.units(text, language)


def _normalized_span(normalized, start, end):
    spans = normalized["unit_normalized_spans"]
    return [spans[start][0], spans[end - 1][1]]


def _source_span(normalized, start, end):
    spans = normalized["unit_source_spans"]
    return [min(span[0] for span in spans[start:end]), max(span[1] for span in spans[start:end])]


def validate_annotation(annotation, row):
    require(annotation.get("schema") == "glmasr-critical-annotation-v4", "critical v4 annotation schema differs")
    require(annotation["sample_id"] == row["id"] and annotation["language"] == row["language"],
            "critical sample or language identity differs")
    require(row["split"] in {"development", "holdout"}, "critical split is unsupported")
    require(annotation["category"] in {"proper_name", "number", "sign", "negation", "other"},
            "critical category is unsupported")
    require(annotation["evaluation_version"] == metrics.NORMALIZATION_VERSION, "critical evaluation version differs")
    require(annotation["counting_contract"] == metrics.COUNTING_CONTRACT, "critical counting contract differs")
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
    require(annotation["canonical_reference_text_sha256"] ==
            hashlib.sha256(normalized["canonical_text"].encode()).hexdigest(), "critical canonical reference text differs")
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
    require(content_digest(annotation["canonical_reference_span"]) == content_digest(_normalized_span(normalized, start, end)),
            "critical canonical reference span differs")
    require(content_digest(annotation["base_v2_source_span"]) == content_digest(_source_span(normalized, start, end)),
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
        "canonical_reference_span": annotation["canonical_reference_span"],
        "hf": hf, "native": native, "diagnostic_verdict": verdict, "formal_gate_accepted": None,
        "proposal_only": True, "corpus_reference_units": len(reference), "counting_contract": metrics.COUNTING_CONTRACT}


def make_annotation(row, start, end, category="other"):
    normalized = metrics.normalization_result(row["reference"], row["language"])
    reference = normalized["unit_keys"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(reference), "critical builder span is invalid")
    phrase = reference[start:end]
    return {"schema": "glmasr-critical-annotation-v4", "sample_id": row["id"], "language": row["language"],
        "category": category, "evaluation_version": metrics.NORMALIZATION_VERSION, "counting_contract": metrics.COUNTING_CONTRACT,
        "normalization_policy_sha256": metrics.POLICY_SHA256, "normalization_code_sha256": sha(metrics.__file__),
        "normalization_implementation_sha256": metrics.implementation_identity()["normalization_implementation_sha256"],
        "data_identity_sha256": content_digest(row["data_identity"]),
        "reference_text_sha256": hashlib.sha256(row["reference"].encode()).hexdigest(),
        "canonical_reference_text_sha256": hashlib.sha256(normalized["canonical_text"].encode()).hexdigest(),
        "normalized_reference_sha256": content_digest(reference), "reference_unit": REFERENCE_UNITS[row["language"]],
        "reference_span": [start, end], "occurrence_zero_based": occurrences(reference, phrase).index(start),
        "reference_units": phrase, "reference_units_sha256": content_digest(phrase),
        "canonical_reference_span": _normalized_span(normalized, start, end),
        "base_v2_source_span": _source_span(normalized, start, end),
        "allowed_variants": [], "annotation_status": "proposed_reference_side_standard_v4",
        "adjudication": {"status": "pending", "reviewer": None, "timestamp_utc": None, "decision": None, "reason": None}}
