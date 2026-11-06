"""Versioned human-reference ASR scoring for public engineering development data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

from .data_identity import ManifestSpec, content_digest, load_data_identity, validate_stored_identity

POLICY_PATH = Path(__file__).with_name("normalization_v2.json")
POLICY_BYTES = POLICY_PATH.read_bytes()
POLICY = json.loads(POLICY_BYTES)
NORMALIZATION_VERSION = POLICY["normalization"]
RAW_NORMALIZATION_VERSION = POLICY["raw_normalization"]
POLICY_SHA256 = hashlib.sha256(POLICY_BYTES).hexdigest()
RAPIDFUZZ_VERSION = "3.14.3"
IGNORED_PUNCTUATION = frozenset(POLICY["ignored_punctuation"])
IMPLEMENTATION_FIELDS = ("normalization", "raw_normalization", "normalization_policy_sha256",
                         "engine", "unicode_version", "aggregation", "source_sha256", "identity_source_sha256")


def _whitespace(text: str, language: str) -> str:
    if language == "zh":
        return "".join(char for char in text if not char.isspace())
    if language == "en":
        return " ".join(text.split())
    raise ValueError(f"unsupported metric language: {language}")


def normalize_raw(text: str, language: str) -> str:
    """Auxiliary text: only NFC and the language's whitespace handling."""
    if not isinstance(text, str):
        raise TypeError("transcript must be a string")
    return unicodedata.normalize("NFC", _whitespace(unicodedata.normalize("NFC", text), language))


def normalize(text: str, language: str) -> str:
    """Apply the finite v2 policy without number parsing or compatibility folding."""
    if not isinstance(text, str):
        raise TypeError("transcript must be a string")
    if language not in ("zh", "en"):
        raise ValueError(f"unsupported metric language: {language}")
    fullwidth = POLICY["mapping"]["fullwidth_ascii"]
    mapping = POLICY["mapping"]["characters"]
    text = "".join(chr(ord(char) - fullwidth["subtract"])
                   if fullwidth["first"] <= ord(char) <= fullwidth["last"]
                   else mapping.get(char, char) for char in text)
    text = unicodedata.normalize("NFC", text)
    if language == "en":
        text = "".join(chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in text)
    output = []
    for index, char in enumerate(text):
        previous = text[index - 1] if index else ""
        following = text[index + 1] if index + 1 < len(text) else ""
        if ((char == "." and following.isdecimal())
                or (char in (",", ":") and previous.isdecimal() and following.isdecimal())
                or (char == "'" and language == "en" and previous.isalnum() and following.isalnum())):
            output.append(char)
        elif (char == "-" and language == "en" and previous.isascii() and following.isascii()
              and previous.isalpha() and following.isalpha()):
            output.append(" ")
        elif char in IGNORED_PUNCTUATION:
            output.append(" " if language == "en" else "")
        else:
            output.append(char)
    return unicodedata.normalize("NFC", _whitespace("".join(output), language))


def _engine():
    try:
        from rapidfuzz.distance import Levenshtein
        version = importlib.metadata.version("rapidfuzz")
    except ImportError as exc:
        raise RuntimeError(f"install rapidfuzz=={RAPIDFUZZ_VERSION} for reproducible scoring") from exc
    if version != RAPIDFUZZ_VERSION:
        raise RuntimeError(f"expected rapidfuzz=={RAPIDFUZZ_VERSION}; got {version}")
    return Levenshtein


def _group_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (row["split"], row["language"], row["source"]["dataset"], row["source"]["official_split"])


def _group_map(groups: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    mapped = {tuple(group[key] for key in ("split", "language", "dataset", "subset")): group for group in groups}
    if len(mapped) != len(groups):
        raise ValueError("duplicate metric aggregate group")
    return mapped


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    totals = {}
    for row in rows:
        key = _group_key(row)
        total = totals.setdefault(key, dict.fromkeys(("samples", "reference_units", "errors",
                                                      "substitutions", "deletions", "insertions"), 0))
        total["samples"] += 1
        for field in ("reference_units", "errors", "substitutions", "deletions", "insertions"):
            total[field] += row[field]
    return [{"split": key[0], "language": key[1], "dataset": key[2], "subset": key[3],
             **total, "metric": "CER" if key[1] == "zh" else "WER",
             "rate": total["errors"] / total["reference_units"]} for key, total in totals.items()]


def _transcript_metrics(reference: str, hypothesis: str, language: str, engine, *, raw: bool = False) -> dict[str, Any]:
    normalizer = normalize_raw if raw else normalize
    reference = normalizer(reference, language)
    hypothesis = normalizer(hypothesis, language)
    if not reference:
        raise ValueError("empty normalized human reference")
    ref_units = list(reference) if language == "zh" else reference.split()
    hyp_units = list(hypothesis) if language == "zh" else hypothesis.split()
    edits = list(engine.editops(ref_units, hyp_units))
    distance = engine.distance(ref_units, hyp_units)
    if distance != len(edits):
        raise RuntimeError("edit-operation and distance results disagree")
    return {"normalized_reference": reference, "normalized_hypothesis": hypothesis,
            "reference_units": len(ref_units), "hypothesis_units": len(hyp_units),
            "substitutions": sum(edit.tag == "replace" for edit in edits),
            "deletions": sum(edit.tag == "delete" for edit in edits),
            "insertions": sum(edit.tag == "insert" for edit in edits),
            "errors": distance, "rate": distance / len(ref_units),
            "edits": [{"tag": edit.tag, "reference_position": edit.src_pos,
                       "hypothesis_position": edit.dest_pos} for edit in edits]}


def _raw_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**row, **row["raw"]} for row in rows]


def score(records: list[dict[str, Any]], *, manifests: list[ManifestSpec] | None = None,
          root: Path | None = None, model_identity: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute corpus micro CER/WER with per-record edits and normalized text."""
    if not records:
        raise ValueError("scoring requires at least one labeled record")
    data_identity = load_data_identity(manifests, root)
    expected = data_identity["records"]
    if len(records) != len(expected):
        raise ValueError("prediction sample count differs from frozen manifests")
    engine = _engine()
    rows = []
    identities = set()
    for record, bound in zip(records, expected):
        sample = bound["sample"]
        sample_id = record.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in identities:
            raise ValueError(f"missing or duplicate sample id: {sample_id!r}")
        identities.add(sample_id)
        if sample_id != sample["id"]:
            raise ValueError("prediction sample order differs from frozen manifests")
        for key, value in record.items():
            if key != "hypothesis" and (key not in sample or content_digest(value) != content_digest(sample[key])):
                raise ValueError(f"{sample_id}: prediction data identity differs from manifest: {key}")
        language = sample["language"]
        source = sample["source"]
        row = {"id": sample_id, "language": language, "reference": sample["reference"],
               "split": sample["split"], "source": source,
               "data_identity": bound,
               "hypothesis": record["hypothesis"],
               **_transcript_metrics(sample["reference"], record["hypothesis"], language, engine),
               "raw": _transcript_metrics(sample["reference"], record["hypothesis"], language, engine, raw=True)}
        rows.append(row)
    aggregates = _aggregate_rows(rows)
    result = {"schema": "glmasr-human-asr-metrics-v2", "normalization": NORMALIZATION_VERSION,
            "raw_normalization": RAW_NORMALIZATION_VERSION, "normalization_policy_sha256": POLICY_SHA256,
            "approved": False, "threshold_status": "unapproved",
            "engine": f"rapidfuzz=={RAPIDFUZZ_VERSION}", "unicode_version": unicodedata.unidata_version,
            "aggregation": "corpus-micro-sum-errors-over-sum-reference-units",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "identity_source_sha256": hashlib.sha256(Path(__file__).with_name("data_identity.py").read_bytes()).hexdigest(),
            "data_identity": data_identity, "data_identity_sha256": content_digest(data_identity),
            "model_identity": model_identity or {}, "groups": aggregates,
            "raw_groups": _aggregate_rows(_raw_rows(rows)), "records": rows}
    result["result_sha256"] = content_digest(result)
    return result


def _validate_result(result: dict[str, Any]) -> None:
    if result.get("schema") != "glmasr-human-asr-metrics-v2":
        raise ValueError("metric result requires verified data identity schema v2")
    if result.get("result_sha256") != content_digest({key: value for key, value in result.items()
                                                     if key != "result_sha256"}):
        raise ValueError("metric result content digest mismatch")
    for key in IMPLEMENTATION_FIELDS:
        value = result.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or invalid metric implementation identity: {key}")
        if key.endswith("_sha256") and re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"invalid metric implementation digest: {key}")
    supported = {"normalization": NORMALIZATION_VERSION, "raw_normalization": RAW_NORMALIZATION_VERSION,
                 "normalization_policy_sha256": POLICY_SHA256, "engine": f"rapidfuzz=={RAPIDFUZZ_VERSION}",
                 "unicode_version": unicodedata.unidata_version,
                 "aggregation": POLICY["aggregation"]}
    for key, expected_value in supported.items():
        if result[key] != expected_value:
            raise ValueError(f"unsupported metric implementation identity: {key}")
    identity = result.get("data_identity")
    if not isinstance(identity, dict) or result.get("data_identity_sha256") != content_digest(identity):
        raise ValueError("missing or changed data identity digest")
    validate_stored_identity(identity)
    if content_digest([row.get("data_identity") for row in result["records"]]) != content_digest(identity.get("records")):
        raise ValueError("metric row data identity or sample order mismatch")
    engine = _engine()
    for row, bound in zip(result["records"], identity["records"]):
        sample = bound["sample"]
        for key in ("id", "language", "reference", "split", "source"):
            if content_digest(row.get(key)) != content_digest(sample.get(key)):
                raise ValueError(f"metric row differs from bound data identity: {key}")
        expected = _transcript_metrics(sample["reference"], row["hypothesis"], sample["language"], engine)
        if any(content_digest(row.get(key)) != content_digest(value) for key, value in expected.items()):
            raise ValueError("metric row S/D/I/N or edit operations disagree with transcripts")
        raw = _transcript_metrics(sample["reference"], row["hypothesis"], sample["language"], engine, raw=True)
        if content_digest(row.get("raw")) != content_digest(raw):
            raise ValueError("raw metric row disagrees with transcripts")
    if _group_map(result["groups"]) != _group_map(_aggregate_rows(result["records"])):
        raise ValueError("metric aggregate groups disagree with bound record sums")
    if _group_map(result.get("raw_groups", [])) != _group_map(_aggregate_rows(_raw_rows(result["records"]))):
        raise ValueError("raw metric aggregate groups disagree with bound record sums")


def _paired_groups(baseline_groups: list[dict[str, Any]], candidate_groups: list[dict[str, Any]],
                   baseline_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidate_map = _group_map(candidate_groups)
    rows = []
    for baseline in baseline_groups:
        key = tuple(baseline[field] for field in ("split", "language", "dataset", "subset"))
        candidate = candidate_map[key]
        deltas = [right["errors"] - left["errors"] for left, right in zip(baseline_rows, candidate_rows)
                  if _group_key(left) == key]
        rows.append({key: baseline[key] for key in ("split", "language", "dataset", "subset", "metric")} | {
            "baseline_rate": baseline["rate"], "candidate_rate": candidate["rate"],
            "delta_absolute_percentage_points": 100 * (candidate["rate"] - baseline["rate"]),
            "baseline_errors": baseline["errors"], "candidate_errors": candidate["errors"],
            "delta_errors": candidate["errors"] - baseline["errors"],
            "increased_errors": sum(max(delta, 0) for delta in deltas),
            "reduced_errors": sum(max(-delta, 0) for delta in deltas),
            "baseline_substitutions": baseline["substitutions"], "candidate_substitutions": candidate["substitutions"],
            "baseline_deletions": baseline["deletions"], "candidate_deletions": candidate["deletions"],
            "baseline_insertions": baseline["insertions"], "candidate_insertions": candidate["insertions"],
        })
    return rows


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Report paired absolute percentage-point deltas; never infer threshold approval."""
    for result in (baseline, candidate):
        _validate_result(result)
    for key in ("schema", *IMPLEMENTATION_FIELDS):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"metric implementation mismatch: {key}")
    if (baseline["data_identity_sha256"] != candidate["data_identity_sha256"]
            or baseline["data_identity"] != candidate["data_identity"]):
        raise ValueError("paired frozen data identity differs (manifest/audio/PCM/split/order/reference/source)")
    return {"schema": "glmasr-paired-asr-metrics-v2", "approved": False,
            "threshold_status": "unapproved", "normalization": baseline["normalization"],
            "raw_normalization": baseline["raw_normalization"],
            "normalization_policy_sha256": baseline["normalization_policy_sha256"],
            "data_identity_sha256": baseline["data_identity_sha256"],
            "baseline_result_sha256": baseline["result_sha256"], "candidate_result_sha256": candidate["result_sha256"],
            "baseline_model_identity": baseline["model_identity"], "candidate_model_identity": candidate["model_identity"],
            "groups": _paired_groups(baseline["groups"], candidate["groups"], baseline["records"], candidate["records"]),
            "raw_groups": _paired_groups(baseline["raw_groups"], candidate["raw_groups"],
                                         _raw_rows(baseline["records"]), _raw_rows(candidate["records"]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="ordered JSONL with id/hypothesis; identity fields, if present, must match")
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", action="append", nargs=2, required=True, metavar=("PATH", "SHA256"),
                        help="frozen public manifest and expected content SHA256, repeat in frozen order")
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--model-identity", type=Path, help="optional model/producer identity JSON, separate from data")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    result = score(records, manifests=[ManifestSpec(Path(path), sha) for path, sha in args.manifest],
                   root=args.audio_root,
                   model_identity=json.loads(args.model_identity.read_text()) if args.model_identity else None)
    result["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    result["result_sha256"] = content_digest({key: value for key, value in result.items() if key != "result_sha256"})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
