"""Explicit numeric-aware ASR scoring; the reviewed literal v2 API stays unchanged."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

from . import metrics as literal
from . import numeric_equivalence as numeric
from .data_identity import ManifestSpec, content_digest, load_data_identity, validate_stored_identity

POLICY_PATH = numeric.POLICY_PATH
POLICY = numeric.POLICY
POLICY_SHA256 = numeric.POLICY_SHA256
NORMALIZATION_VERSION = numeric.NORMALIZATION_VERSION
RAW_NORMALIZATION_VERSION = literal.RAW_NORMALIZATION_VERSION
RAPIDFUZZ_VERSION = literal.RAPIDFUZZ_VERSION
UNIT_CONTRACT = "typed-numeric-or-opaque-atom-or-zh-code-point-or-en-whitespace-word-v1"
UNIT_NAMES = {"zh": "unicode-code-point-or-typed-numeric-or-opaque-atom",
              "en": "whitespace-word-or-typed-numeric-or-opaque-atom"}
IMPLEMENTATION_FIELDS = (*literal.IMPLEMENTATION_FIELDS, "normalizer_source_sha256",
    "base_normalization_source_sha256", "base_normalization_policy_sha256", "unit_contract",
    "normalization_implementation_sha256")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_identity() -> dict[str, Any]:
    paths = [Path(__file__), Path(numeric.__file__), POLICY_PATH, Path(literal.__file__), literal.POLICY_PATH,
             Path(__file__).with_name("data_identity.py")]
    files = [{"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha(path)}
             for path in sorted(paths, key=lambda path: str(path.resolve()))]
    return {"normalization": NORMALIZATION_VERSION, "raw_normalization": RAW_NORMALIZATION_VERSION,
        "normalization_policy_sha256": POLICY_SHA256, "engine": f"rapidfuzz=={RAPIDFUZZ_VERSION}",
        "unicode_version": unicodedata.unidata_version,
        "aggregation": "corpus-micro-sum-errors-over-sum-reference-units",
        "source_sha256": _sha(Path(__file__)), "identity_source_sha256": _sha(Path(__file__).with_name("data_identity.py")),
        "normalizer_source_sha256": _sha(Path(numeric.__file__)),
        "base_normalization_source_sha256": _sha(Path(literal.__file__)),
        "base_normalization_policy_sha256": literal.POLICY_SHA256, "unit_contract": UNIT_CONTRACT,
        "normalization_implementation_files": files, "normalization_implementation_sha256": content_digest(files)}


def normalization_result(text: str, language: str) -> dict[str, Any]:
    result = numeric.normalize(text, language)
    keys = result["unit_keys"]
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        raise ValueError("numeric normalization requires a sequence of typed canonical unit keys")
    if len(keys) != len(result["units"]) or len(keys) != len(result["unit_source_spans"]):
        raise ValueError("numeric unit, key and source-span counts differ")
    return result


def normalize(text: str, language: str) -> str:
    """Readable display only; comparisons and alignment must use typed units()."""
    return normalization_result(text, language)["display"]


def units(text: str, language: str) -> list[str]:
    return normalization_result(text, language)["unit_keys"]


normalize_raw = literal.normalize_raw


def _transcript_metrics(reference: str, hypothesis: str, language: str, engine, *, raw: bool = False) -> dict[str, Any]:
    if raw:
        return literal._transcript_metrics(reference, hypothesis, language, engine, raw=True)
    ref = normalization_result(reference, language)
    hyp = normalization_result(hypothesis, language)
    ref_units, hyp_units = ref["unit_keys"], hyp["unit_keys"]
    if not ref_units:
        raise ValueError("empty normalized human reference")
    edits = list(engine.editops(ref_units, hyp_units))
    distance = engine.distance(ref_units, hyp_units)
    if distance != len(edits):
        raise RuntimeError("edit-operation and distance results disagree")
    return {"normalized_reference": ref["display"], "normalized_hypothesis": hyp["display"],
        "reference_sequence": ref_units, "hypothesis_sequence": hyp_units,
        "reference_normalization": ref, "hypothesis_normalization": hyp,
        "reference_unit": UNIT_NAMES[language], "reference_units": len(ref_units), "hypothesis_units": len(hyp_units),
        "substitutions": sum(edit.tag == "replace" for edit in edits),
        "deletions": sum(edit.tag == "delete" for edit in edits),
        "insertions": sum(edit.tag == "insert" for edit in edits),
        "errors": distance, "rate": distance / len(ref_units),
        "edits": [{"tag": edit.tag, "reference_position": edit.src_pos,
                   "hypothesis_position": edit.dest_pos} for edit in edits]}


def transcript_metrics(reference: str, hypothesis: str, language: str, *, raw: bool = False) -> dict[str, Any]:
    """Pairwise editing primitive; the caller must label HF-reference comparisons as such."""
    return _transcript_metrics(reference, hypothesis, language, literal._engine(), raw=raw)


def _groups(rows: list[dict[str, Any]], *, raw: bool = False) -> list[dict[str, Any]]:
    groups = literal._aggregate_rows(literal._raw_rows(rows) if raw else rows)
    for group in groups:
        group["reference_unit"] = ("unicode-code-point" if group["language"] == "zh" else "whitespace-word") if raw else UNIT_NAMES[group["language"]]
    return groups


def score(records: list[dict[str, Any]], *, manifests: list[ManifestSpec] | None = None,
          root: Path | None = None, model_identity: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recompute absolute human-reference metrics from independently normalized transcripts."""
    if not records:
        raise ValueError("scoring requires at least one labeled record")
    identity = load_data_identity(manifests, root)
    expected = identity["records"]
    if len(records) != len(expected):
        raise ValueError("prediction sample count differs from frozen manifests")
    engine = literal._engine()
    rows, seen = [], set()
    for record, bound in zip(records, expected):
        sample = bound["sample"]
        sample_id = record.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"missing or duplicate sample id: {sample_id!r}")
        seen.add(sample_id)
        if sample_id != sample["id"]:
            raise ValueError("prediction sample order differs from frozen manifests")
        for key, value in record.items():
            if key != "hypothesis" and (key not in sample or content_digest(value) != content_digest(sample[key])):
                raise ValueError(f"{sample_id}: prediction data identity differs from manifest: {key}")
        language = sample["language"]
        rows.append({"id": sample_id, "language": language, "reference": sample["reference"],
            "split": sample["split"], "source": sample["source"], "data_identity": bound,
            "hypothesis": record["hypothesis"],
            **_transcript_metrics(sample["reference"], record["hypothesis"], language, engine),
            "raw": _transcript_metrics(sample["reference"], record["hypothesis"], language, engine, raw=True)})
    result = {"schema": "glmasr-human-asr-metrics-v3", **implementation_identity(),
        "approved": False, "threshold_status": "unapproved",
        "data_identity": identity, "data_identity_sha256": content_digest(identity),
        "model_identity": model_identity or {}, "groups": _groups(rows), "raw_groups": _groups(rows, raw=True),
        "records": rows, "numeric_equivalence_status": "implemented_pending_independent_review",
        "unit_note": "V3 supported numbers and retained ambiguous numeric segments are typed atomic units; "
                     "other text is zh code points or en words. V2/v3 denominators are not interchangeable."}
    result["result_sha256"] = content_digest(result)
    return result


def _validate_result(result: dict[str, Any]) -> None:
    if result.get("schema") != "glmasr-human-asr-metrics-v3":
        raise ValueError("metric result requires numeric-aware identity schema v3")
    if result.get("result_sha256") != content_digest({key: value for key, value in result.items() if key != "result_sha256"}):
        raise ValueError("metric result content digest mismatch")
    actual_implementation = implementation_identity()
    for key in IMPLEMENTATION_FIELDS:
        value = result.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or invalid metric implementation identity: {key}")
        if key.endswith("_sha256") and re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"invalid metric implementation digest: {key}")
        if value != actual_implementation[key]:
            raise ValueError(f"unsupported metric implementation identity: {key}")
    if content_digest(result.get("normalization_implementation_files")) != content_digest(actual_implementation["normalization_implementation_files"]):
        raise ValueError("metric normalization implementation closure differs")
    identity = result.get("data_identity")
    if not isinstance(identity, dict) or result.get("data_identity_sha256") != content_digest(identity):
        raise ValueError("missing or changed data identity digest")
    validate_stored_identity(identity)
    rows = result.get("records")
    if not isinstance(rows, list) or content_digest([row.get("data_identity") for row in rows]) != content_digest(identity.get("records")):
        raise ValueError("metric row data identity or sample order mismatch")
    engine = literal._engine()
    for row, bound in zip(rows, identity["records"]):
        sample = bound["sample"]
        for key in ("id", "language", "reference", "split", "source"):
            if content_digest(row.get(key)) != content_digest(sample.get(key)):
                raise ValueError(f"metric row differs from bound data identity: {key}")
        expected = _transcript_metrics(sample["reference"], row["hypothesis"], sample["language"], engine)
        if any(content_digest(row.get(key)) != content_digest(value) for key, value in expected.items()):
            raise ValueError("numeric metric units, traces, S/D/I/N or edits disagree with transcripts")
        raw = _transcript_metrics(sample["reference"], row["hypothesis"], sample["language"], engine, raw=True)
        if content_digest(row.get("raw")) != content_digest(raw):
            raise ValueError("raw metric row disagrees with transcripts")
    for field, expected in [("groups", _groups(rows)), ("raw_groups", _groups(rows, raw=True))]:
        if literal._group_map(result.get(field, [])) != literal._group_map(expected):
            raise ValueError("metric aggregate groups disagree with bound record sums")


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Paired absolute pp deltas to human labels, independent of HF output exactness."""
    for result in [baseline, candidate]:
        _validate_result(result)
    for key in ["schema", *IMPLEMENTATION_FIELDS, "normalization_implementation_files"]:
        if content_digest(baseline.get(key)) != content_digest(candidate.get(key)):
            raise ValueError(f"metric implementation mismatch: {key}")
    if (baseline["data_identity_sha256"] != candidate["data_identity_sha256"]
            or content_digest(baseline["data_identity"]) != content_digest(candidate["data_identity"])):
        raise ValueError("paired frozen data identity differs (manifest/audio/PCM/split/order/reference/source)")
    primary = literal._paired_groups(baseline["groups"], candidate["groups"], baseline["records"], candidate["records"])
    raw = literal._paired_groups(baseline["raw_groups"], candidate["raw_groups"],
                                literal._raw_rows(baseline["records"]), literal._raw_rows(candidate["records"]))
    for group in primary:
        group["reference_unit"] = UNIT_NAMES[group["language"]]
    return {"schema": "glmasr-paired-asr-metrics-v3", "approved": False, "threshold_status": "unapproved",
        **implementation_identity(), "data_identity_sha256": baseline["data_identity_sha256"],
        "baseline_result_sha256": baseline["result_sha256"], "candidate_result_sha256": candidate["result_sha256"],
        "baseline_model_identity": baseline["model_identity"], "candidate_model_identity": candidate["model_identity"],
        "groups": primary, "raw_groups": raw}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", action="append", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--model-identity", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    result = score(records, manifests=[ManifestSpec(Path(path), sha) for path, sha in args.manifest], root=args.audio_root,
                   model_identity=json.loads(args.model_identity.read_text()) if args.model_identity else None)
    result["input_sha256"] = _sha(args.input)
    result["result_sha256"] = content_digest({key: value for key, value in result.items() if key != "result_sha256"})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
