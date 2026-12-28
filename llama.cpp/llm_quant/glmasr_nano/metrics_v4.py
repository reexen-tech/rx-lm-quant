"""Manifest-bound CER/WER/MER over independently canonicalized real text units."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from . import metrics as literal
from . import numeric_equivalence as numeric
from . import text_normalization_v4 as text
from .data_identity import ManifestSpec, content_digest, load_data_identity, validate_stored_identity

POLICY_PATH = text.POLICY_PATH
POLICY = text.POLICY
POLICY_SHA256 = text.POLICY_SHA256
NORMALIZATION_VERSION = text.NORMALIZATION_VERSION
RAW_NORMALIZATION_VERSION = literal.RAW_NORMALIZATION_VERSION
RAPIDFUZZ_VERSION = literal.RAPIDFUZZ_VERSION
RESULT_SCHEMA = "glmasr-human-asr-metrics-v4"
UNIT_CONTRACT = "canonical-text-zh-code-point-en-whitespace-word-zh-en-script-word-v1"
COUNTING_CONTRACT = UNIT_CONTRACT
UNIT_NAMES = {"zh": "unicode-code-point", "en": "whitespace-word", "zh-en": "han-code-point-or-latin-numeric-word-or-symbol-code-point"}
IMPLEMENTATION_FIELDS = (*literal.IMPLEMENTATION_FIELDS, "normalizer_source_sha256",
    "base_normalization_source_sha256", "base_normalization_policy_sha256", "unit_contract", "counting_contract",
    "canonical_text_source_sha256", "normalization_implementation_sha256")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation_identity():
    paths = [Path(__file__), Path(text.__file__), POLICY_PATH, Path(numeric.__file__), numeric.POLICY_PATH,
             Path(literal.__file__), literal.POLICY_PATH, Path(__file__).with_name("data_identity.py")]
    files = [{"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha(path)}
             for path in sorted(paths, key=lambda path: str(path.resolve()))]
    return {"normalization": NORMALIZATION_VERSION, "raw_normalization": RAW_NORMALIZATION_VERSION,
        "normalization_policy_sha256": POLICY_SHA256, "engine": f"rapidfuzz=={RAPIDFUZZ_VERSION}",
        "unicode_version": unicodedata.unidata_version, "aggregation": "corpus-micro-sum-errors-over-sum-reference-units",
        "source_sha256": _sha(__file__), "identity_source_sha256": _sha(Path(__file__).with_name("data_identity.py")),
        "normalizer_source_sha256": _sha(numeric.__file__), "canonical_text_source_sha256": _sha(text.__file__),
        "base_normalization_source_sha256": _sha(literal.__file__), "base_normalization_policy_sha256": literal.POLICY_SHA256,
        "unit_contract": UNIT_CONTRACT, "counting_contract": COUNTING_CONTRACT,
        "normalization_implementation_files": files, "normalization_implementation_sha256": content_digest(files)}


def normalization_result(value, language):
    result = text.normalize(value, language)
    if result["units"] != result["unit_keys"] or any(not isinstance(unit, str) for unit in result["units"]):
        raise ValueError("v4 counting requires actual text strings, not typed metadata keys")
    if len(result["units"]) != len(result["unit_source_spans"]) or len(result["units"]) != len(result["unit_normalized_spans"]):
        raise ValueError("v4 counting provenance length differs")
    return result


def normalize(value, language):
    return normalization_result(value, language)["canonical_text"]


def units(value, language):
    return normalization_result(value, language)["unit_keys"]


def normalize_raw(value, language):
    if language not in text.LANGUAGES:
        raise ValueError("unsupported v4 evaluation language")
    return literal.normalize_raw(value, "en" if language == "zh-en" else language)


def _edit_metrics(reference_units, hypothesis_units, engine):
    if not reference_units:
        raise ValueError("empty normalized human reference cannot be scored")
    edits = list(engine.editops(reference_units, hypothesis_units))
    distance = engine.distance(reference_units, hypothesis_units)
    if distance != len(edits):
        raise RuntimeError("minimum edit distance and operation count disagree")
    return {"reference_units": len(reference_units), "hypothesis_units": len(hypothesis_units),
        "substitutions": sum(edit.tag == "replace" for edit in edits),
        "deletions": sum(edit.tag == "delete" for edit in edits), "insertions": sum(edit.tag == "insert" for edit in edits),
        "errors": distance, "rate": distance / len(reference_units), "rate_percent": 100 * distance / len(reference_units),
        "edits": [{"tag": edit.tag, "reference_position": edit.src_pos, "hypothesis_position": edit.dest_pos} for edit in edits]}


def _transcript_metrics(reference, hypothesis, language, engine, *, raw=False):
    if raw:
        if language != "zh-en":
            return literal._transcript_metrics(reference, hypothesis, language, engine, raw=True)
        ref, hyp = normalize_raw(reference, language), normalize_raw(hypothesis, language)
        return {"normalized_reference": ref, "normalized_hypothesis": hyp,
            **_edit_metrics([ref[a:b] for a, b in text._mixed_spans(ref)],
                            [hyp[a:b] for a, b in text._mixed_spans(hyp)], engine)}
    ref, hyp = normalization_result(reference, language), normalization_result(hypothesis, language)
    return {"normalized_reference": ref["canonical_text"], "normalized_hypothesis": hyp["canonical_text"],
        "reference_sequence": ref["units"], "hypothesis_sequence": hyp["units"],
        "reference_normalization": ref, "hypothesis_normalization": hyp,
        "reference_unit": UNIT_NAMES[language], "metric": text.LANGUAGES[language],
        **_edit_metrics(ref["units"], hyp["units"], engine)}


def transcript_metrics(reference, hypothesis, language, *, raw=False):
    return _transcript_metrics(reference, hypothesis, language, literal._engine(), raw=raw)


def _groups(rows, *, raw=False):
    groups = literal._aggregate_rows(literal._raw_rows(rows) if raw else rows)
    for group in groups:
        group["metric"] = text.LANGUAGES[group["language"]]
        group["reference_unit"] = UNIT_NAMES[group["language"]]
        group["rate_percent"] = 100 * group["rate"]
    return groups


def aggregate_transcripts(records):
    """Unbound text/synthetic aggregation; never substitutes for manifest-bound score()."""
    if not records:
        raise ValueError("text aggregation requires records")
    rows, seen = [], set()
    engine = literal._engine()
    for index, record in enumerate(records):
        sample_id = record.get("id", str(index))
        if sample_id in seen:
            raise ValueError("duplicate text aggregation id")
        seen.add(sample_id)
        language = record["language"]
        rows.append({**record, "id": sample_id, "split": record.get("split", "synthetic"),
            "source": record.get("source", {"dataset": "synthetic-text-only", "official_split": "synthetic"}),
            **_transcript_metrics(record["reference"], record["hypothesis"], language, engine),
            "raw": _transcript_metrics(record["reference"], record["hypothesis"], language, engine, raw=True)})
    return {"schema": "glmasr-unbound-text-aggregation-v4", "records": rows, "groups": _groups(rows),
        "raw_groups": _groups(rows, raw=True), "manifest_bound": False, "approved": False}


def score(records, *, manifests=None, root=None, model_identity=None):
    if not records:
        raise ValueError("scoring requires at least one labeled record")
    identity = load_data_identity(manifests, root)
    expected = identity["records"]
    if len(records) != len(expected):
        raise ValueError("prediction sample count differs from frozen manifests")
    rows, seen = [], set()
    engine = literal._engine()
    for record, bound in zip(records, expected):
        sample = bound["sample"]
        sample_id = record.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("missing or duplicate sample id")
        seen.add(sample_id)
        if sample_id != sample["id"]:
            raise ValueError("prediction sample order differs from frozen manifests")
        for key, value in record.items():
            if key != "hypothesis" and (key not in sample or content_digest(value) != content_digest(sample[key])):
                raise ValueError(f"{sample_id}: prediction data identity differs from manifest: {key}")
        language = sample["language"]
        rows.append({"id": sample_id, "language": language, "reference": sample["reference"],
            "split": sample["split"], "source": sample["source"], "data_identity": bound, "hypothesis": record["hypothesis"],
            **_transcript_metrics(sample["reference"], record["hypothesis"], language, engine),
            "raw": _transcript_metrics(sample["reference"], record["hypothesis"], language, engine, raw=True)})
    result = {"schema": RESULT_SCHEMA, **implementation_identity(), "approved": False, "threshold_status": "unapproved",
        "data_identity": identity, "data_identity_sha256": content_digest(identity), "model_identity": model_identity or {},
        "groups": _groups(rows), "raw_groups": _groups(rows, raw=True), "records": rows,
        "unit_note": "Canonical text is counted as actual characters/words; numeric and opaque metadata are not counting atoms.",
        "mer_recognition_quality": "UNVERIFIED_no_mixed_audio_corpus"}
    result["result_sha256"] = content_digest(result)
    return result


def _validate_result(result):
    if result.get("schema") != RESULT_SCHEMA:
        raise ValueError("metric result requires canonical-text schema v4")
    if result.get("result_sha256") != content_digest({key: value for key, value in result.items() if key != "result_sha256"}):
        raise ValueError("metric result content digest mismatch")
    implementation = implementation_identity()
    for key in IMPLEMENTATION_FIELDS:
        value = result.get(key)
        if not isinstance(value, str) or not value.strip() or value != implementation[key]:
            raise ValueError("unsupported or missing implementation identity: " + key)
        if key.endswith("_sha256") and re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("invalid implementation SHA: " + key)
    if content_digest(result.get("normalization_implementation_files")) != content_digest(implementation["normalization_implementation_files"]):
        raise ValueError("normalization implementation closure differs")
    identity = result.get("data_identity")
    if not isinstance(identity, dict) or result.get("data_identity_sha256") != content_digest(identity):
        raise ValueError("missing or changed data identity digest")
    validate_stored_identity(identity)
    rows = result.get("records")
    if not isinstance(rows, list) or content_digest([row.get("data_identity") for row in rows]) != content_digest(identity["records"]):
        raise ValueError("metric row data identity or order differs")
    engine = literal._engine()
    for row, bound in zip(rows, identity["records"]):
        sample = bound["sample"]
        for key in ("id", "language", "reference", "split", "source"):
            if content_digest(row.get(key)) != content_digest(sample.get(key)):
                raise ValueError("metric row differs from bound sample: " + key)
        for raw in (False, True):
            expected = _transcript_metrics(sample["reference"], row["hypothesis"], sample["language"], engine, raw=raw)
            actual = row.get("raw") if raw else {key: row.get(key) for key in expected}
            if content_digest(actual) != content_digest(expected):
                raise ValueError("canonical text, actual units, edits or raw metrics disagree")
    for key, expected in [("groups", _groups(rows)), ("raw_groups", _groups(rows, raw=True))]:
        if literal._group_map(result.get(key, [])) != literal._group_map(expected):
            raise ValueError("metric aggregate groups disagree with bound row sums")


def compare(baseline, candidate):
    for result in (baseline, candidate):
        _validate_result(result)
    if content_digest(baseline["data_identity"]) != content_digest(candidate["data_identity"]):
        raise ValueError("paired manifest/audio/PCM/split/order/reference/source identity differs")
    primary = literal._paired_groups(baseline["groups"], candidate["groups"], baseline["records"], candidate["records"])
    raw = literal._paired_groups(baseline["raw_groups"], candidate["raw_groups"], literal._raw_rows(baseline["records"]), literal._raw_rows(candidate["records"]))
    for group in primary:
        group["metric"] = text.LANGUAGES[group["language"]]
        group["reference_unit"] = UNIT_NAMES[group["language"]]
    return {"schema": "glmasr-paired-asr-metrics-v4", **implementation_identity(), "approved": False,
        "threshold_status": "unapproved", "data_identity_sha256": baseline["data_identity_sha256"],
        "baseline_result_sha256": baseline["result_sha256"], "candidate_result_sha256": candidate["result_sha256"],
        "baseline_model_identity": baseline["model_identity"], "candidate_model_identity": candidate["model_identity"],
        "groups": primary, "raw_groups": raw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", action="append", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--model-identity", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    result = score(records, manifests=[ManifestSpec(Path(path), sha) for path, sha in args.manifest], root=args.audio_root,
        model_identity=json.loads(args.model_identity.read_bytes()) if args.model_identity else None)
    result["input_sha256"] = _sha(args.input)
    result["result_sha256"] = content_digest({key: value for key, value in result.items() if key != "result_sha256"})
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
