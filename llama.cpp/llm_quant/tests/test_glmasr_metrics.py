from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from llm_quant.glmasr_nano.data_identity import ManifestSpec, content_digest
from llm_quant.glmasr_nano.metrics import (
    IMPLEMENTATION_FIELDS, NORMALIZATION_VERSION, POLICY_SHA256, RAW_NORMALIZATION_VERSION,
    compare, normalize, normalize_raw, score,
)

POLICY_CASES = json.loads(Path(__file__).with_name("glmasr_normalization_v2_cases.json").read_bytes())


@pytest.fixture
def corpus(tmp_path):
    """Generated audio/reference fixtures only; these are not ASR quality evidence."""
    rows = []
    for index, (reference, split) in enumerate([("one two three four", "development"),
                                               ("five", "development"), ("six seven", "holdout")]):
        audio = tmp_path / f"{index}.wav"
        sf.write(audio, np.array([0.1, 0.2, -0.2, index / 20], dtype=np.float32), 16000,
                 subtype="PCM_16")
        pcm, _ = sf.read(audio, dtype="float32", always_2d=True)
        rows.append({"id": str(index), "language": "en", "split": split,
                     "data_role": "public-engineering", "label_source": "human", "reference": reference,
                     "audio": audio.name, "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                     "audio_bytes": audio.stat().st_size,
                     "decoded_pcm_f32le_sha256": hashlib.sha256(pcm.astype("<f4").tobytes()).hexdigest(),
                     "sampling_rate": 16000, "channels": 1, "samples": 4, "order": index,
                     "source": {"dataset": "openslr/librispeech_asr", "revision": "a" * 40,
                                "path": f"{split}/fixture.parquet", "parquet_row": index,
                                "source_lfs_sha256": "b" * 64,
                                "official_split": "dev-clean" if split == "development" else "test-clean"},
                     "derived_from": None, "speaker_id": str(index), "book_id": str(index)})
    return {"root": tmp_path, "rows": rows}


def manifest(corpus, rows=None, suffix="default", language="en"):
    path = corpus["root"] / f"manifest-{suffix}.json"
    data = {"schema": "glmasr-public-engineering-data-v1", "language": language,
            "records": corpus["rows"] if rows is None else rows}
    path.write_text(json.dumps(data))
    return ManifestSpec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def scored(corpus, hypotheses=None, rows=None, suffix="default", model=None):
    rows = corpus["rows"] if rows is None else rows
    hypotheses = [r["reference"] for r in rows] if hypotheses is None else hypotheses
    predictions = [{"id": row["id"], "hypothesis": hyp} for row, hyp in zip(rows, hypotheses)]
    return score(predictions, manifests=[manifest(corpus, rows, suffix)], root=corpus["root"], model_identity=model)


def group(result, split="development", language="en"):
    return next(g for g in result["groups"] if g["split"] == split and g["language"] == language)


@pytest.fixture
def bound_score(corpus):
    """Retain the previous normalization/edit-operation cases with verified data binding."""
    def run(records):
        if not records:
            return score(records)
        rows = []
        specs = []
        for language in dict.fromkeys(r["language"] for r in records):
            selected = [r for r in records if r["language"] == language]
            for order, prediction in enumerate(selected):
                row = deepcopy(corpus["rows"][order % 3])
                row.update({k: v for k, v in prediction.items() if k != "hypothesis"})
                row["order"] = order
                if language == "zh":
                    row["source"] = {"dataset": "shenyunhang/AISHELL-1", "revision": "a" * 40,
                                     "path": "fixture.wav", "official_split": "dev",
                                     "source_lfs_sha256": "b" * 64, "source_git_oid": "c" * 40,
                                     "transcript_dataset": "AISHELL/AISHELL-1", "transcript_revision": "d" * 40,
                                     "transcript_sha256": "e" * 64}
                rows.append(row)
            specs.append(manifest(corpus, rows[-len(selected):], suffix=language, language=language))
        return score(records, manifests=specs, root=corpus["root"])
    return run


def record(sample_id, language, reference, hypothesis):
    return {"id": sample_id, "language": language, "reference": reference,
            "hypothesis": hypothesis, "data_role": "public-engineering", "label_source": "human"}


@pytest.mark.parametrize(("text", "language", "expected"), [
    ("\u4f60\u597d\uff0c\u4e16\u754c\uff01 \uff12\uff11", "zh", "\u4f60\u597d\u4e16\u754c21"),
    ("\u4e8c\u5341\u4e00\u300121", "zh", "\u4e8c\u5341\u4e0021"),
    ("Don\u2019t re-enter TWENTY-ONE, 21.", "en", "don't re enter twenty one 21"),
    ("'Hello'\u2014\"WORLD\"\t 21", "en", "hello \u2014 world 21"),
])
def test_normalization_examples(text, language, expected):
    assert normalize(text, language) == expected
    assert NORMALIZATION_VERSION == "glmasr-engineering-text-v2"


def test_human_corpus_micro_and_empty_hypothesis(bound_score):
    result = bound_score([record("a", "en", "one two three four", "one two three"),
                    record("b", "en", "five", ""),
                    record("c", "zh", "\u4f60\u597d\u4e16\u754c", "\u4f60\u597d\u4e16\u95f4\u554a")])
    assert group(result)["rate"] == 2 / 5
    assert group(result)["deletions"] == 2
    assert group(result, language="zh")["rate"] == 2 / 4
    assert group(result, language="zh")["substitutions"] == 1
    assert group(result, language="zh")["insertions"] == 1
    assert result["approved"] is False


def test_numbers_are_not_silently_equated(bound_score):
    result = bound_score([record("a", "en", "twenty one", "21"),
                    record("b", "zh", "\u4e8c\u5341\u4e00", "21")])
    assert group(result)["rate"] == 1
    assert group(result, language="zh")["rate"] == 1


@pytest.mark.parametrize("change", [
    {"data_role": "development-probe"}, {"label_source": "hf"}, {"reference": "!!!"},
    {"language": "fr"},
])
def test_rejects_unlabeled_or_invalid_reference(change, bound_score):
    candidate = record("a", "en", "hello", "hello")
    candidate.update(change)
    with pytest.raises(ValueError):
        bound_score([candidate])


def test_rejects_duplicate_or_empty_input(bound_score):
    candidate = record("a", "en", "hello", "hello")
    with pytest.raises(ValueError, match="duplicate"):
        bound_score([candidate, candidate])
    with pytest.raises(ValueError, match="at least one"):
        bound_score([])


def test_paired_absolute_percentage_point_delta_and_order_identity(bound_score):
    baseline = bound_score([record("a", "en", "one two", "one two"),
                      record("b", "en", "three four", "three four")])
    candidate = bound_score([record("a", "en", "one two", "one"),
                       record("b", "en", "three four", "three four")])
    assert group(compare(baseline, candidate))["delta_absolute_percentage_points"] == 25
    candidate["records"].reverse()
    with pytest.raises(ValueError, match="digest"):
        compare(baseline, candidate)


def test_paired_rejects_changed_human_reference_or_implementation(bound_score):
    baseline = bound_score([record("a", "en", "one two", "one two")])
    candidate = bound_score([record("a", "en", "one three", "one two")])
    with pytest.raises(ValueError, match="frozen data identity"):
        compare(baseline, candidate)
    candidate = bound_score([record("a", "en", "one two", "one two")])
    candidate["engine"] = "different-engine"
    with pytest.raises(ValueError, match="digest"):
        compare(baseline, candidate)


def test_micro_counts_split_isolation_and_distinct_model_predictions(corpus):
    baseline = scored(corpus, model={"weights_sha256": "1" * 64})
    candidate = scored(corpus, ["one two three", "", "six seven eight"], model={"weights_sha256": "2" * 64})
    assert group(candidate)["rate"] == 2 / 5
    assert group(candidate)["deletions"] == 2
    assert group(candidate, "holdout")["rate"] == 1 / 2
    assert group(candidate, "holdout")["insertions"] == 1
    assert "languages" not in candidate
    paired = compare(baseline, candidate)
    assert group(paired)["delta_absolute_percentage_points"] == 40
    assert group(paired, "holdout")["delta_absolute_percentage_points"] == 50
    assert paired["baseline_model_identity"] != paired["candidate_model_identity"]
    assert baseline["data_identity_sha256"] == candidate["data_identity_sha256"]
    assert candidate["approved"] is False


def test_unbound_scoring_is_rejected():
    with pytest.raises(ValueError, match="frozen manifest"):
        score([{"id": "a", "reference": "hello", "hypothesis": "hello", "label_source": "human"}])


@pytest.mark.parametrize("field", ["id", "language", "split", "order", "data_role", "label_source",
                                    "reference", "audio", "audio_sha256", "audio_bytes",
                                    "decoded_pcm_f32le_sha256", "sampling_rate", "channels", "samples",
                                    "derived_from", "source"])
def test_rejects_missing_manifest_identity(corpus, field):
    rows = deepcopy(corpus["rows"])
    rows[0].pop(field)
    predictions = [{"id": str(i), "hypothesis": ""} for i in range(3)]
    with pytest.raises(ValueError):
        score(predictions, manifests=[manifest(corpus, rows)], root=corpus["root"])


@pytest.mark.parametrize("field", ["dataset", "revision", "path", "source_lfs_sha256", "official_split", "parquet_row"])
def test_rejects_missing_human_source_identity(corpus, field):
    rows = deepcopy(corpus["rows"])
    rows[0]["source"].pop(field)
    with pytest.raises(ValueError):
        scored(corpus, rows=rows)


@pytest.mark.parametrize("change", [
    {"data_role": "development-probe"}, {"label_source": "hf"}, {"reference": "!!!"},
    {"label_source": "pseudo-human"}, {"label_source": ""}, {"language": "fr"},
    {"reference": ""}, {"derived_from": "HF-generated-pseudolabel"},
])
def test_rejects_probes_pseudolabels_or_invalid_reference(corpus, change):
    rows = deepcopy(corpus["rows"])
    rows[0].update(change)
    with pytest.raises(ValueError):
        scored(corpus, rows=rows)


def test_human_string_without_supported_source_is_insufficient(corpus):
    rows = deepcopy(corpus["rows"])
    rows[0]["source"]["dataset"] = "hf-transcriptions"
    with pytest.raises(ValueError, match="human reference source"):
        scored(corpus, rows=rows)


@pytest.mark.parametrize("field,value", [
    ("audio_sha256", "0" * 64), ("decoded_pcm_f32le_sha256", "0" * 64),
    ("audio_bytes", 1), ("sampling_rate", 8000), ("channels", 2), ("samples", 5),
    ("order", 3),
])
def test_rejects_audio_pcm_and_sampling_tampering(corpus, field, value):
    rows = deepcopy(corpus["rows"])
    rows[0][field] = value
    with pytest.raises(ValueError):
        scored(corpus, rows=rows)


def test_rechecks_actual_audio_even_when_manifest_unchanged(corpus):
    selected = manifest(corpus)
    audio = corpus["root"] / corpus["rows"][0]["audio"]
    audio.write_bytes(audio.read_bytes()[:-1] + b"\xff")
    with pytest.raises(ValueError, match="original audio identity"):
        score([{"id": str(i), "hypothesis": ""} for i in range(3)], manifests=[selected], root=corpus["root"])


def test_rejects_manifest_content_change_under_frozen_digest(corpus):
    selected = manifest(corpus)
    selected.path.write_text(selected.path.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest content SHA256"):
        score([{"id": str(i), "hypothesis": ""} for i in range(3)], manifests=[selected], root=corpus["root"])


@pytest.mark.parametrize("field,value", [
    ("reference", "other human text"), ("split", "holdout"),
    ("audio_sha256", "0" * 64), ("decoded_pcm_f32le_sha256", "0" * 64),
    ("sampling_rate", 8000), ("order", 1), ("label_source", "hf"),
])
def test_predictions_cannot_override_manifest_identity(corpus, field, value):
    records = [{"id": str(i), "hypothesis": ""} for i in range(3)]
    records[0][field] = value
    with pytest.raises(ValueError, match="data identity differs"):
        score(records, manifests=[manifest(corpus)], root=corpus["root"])


def test_prediction_order_and_count_are_frozen(corpus):
    records = [{"id": str(i), "hypothesis": ""} for i in range(3)]
    selected = manifest(corpus)
    with pytest.raises(ValueError, match="order"):
        score(records[::-1], manifests=[selected], root=corpus["root"])
    with pytest.raises(ValueError, match="count"):
        score(records[:-1], manifests=[selected], root=corpus["root"])


@pytest.mark.parametrize("field,value", [
    ("split", "holdout"), ("reference", "one two three five"),
    ("speaker_id", "other-speaker"), ("book_id", "other-book"),
])
def test_rejects_different_valid_frozen_data_pair(corpus, field, value):
    baseline = scored(corpus)
    rows = deepcopy(corpus["rows"])
    rows[0][field] = value
    candidate = scored(corpus, rows=rows, suffix="changed")
    with pytest.raises(ValueError, match="frozen data identity"):
        compare(baseline, candidate)


@pytest.mark.parametrize("field", ["revision", "source_lfs_sha256", "official_split", "path", "parquet_row"])
def test_pairing_binds_source_version_and_human_reference_location(corpus, field):
    baseline = scored(corpus)
    rows = deepcopy(corpus["rows"])
    old = rows[0]["source"][field]
    rows[0]["source"][field] = old + 1 if isinstance(old, int) else ("c" * len(old) if field in ("revision", "source_lfs_sha256") else old + "-changed")
    candidate = scored(corpus, rows=rows, suffix="source-change")
    with pytest.raises(ValueError, match="frozen data identity"):
        compare(baseline, candidate)


@pytest.mark.parametrize("mutation", ["delete-data", "delete-sha", "record-order", "audio", "pcm", "split", "group", "prediction"])
def test_pairing_checks_actual_result_contents_not_digest_claim(corpus, mutation):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    if mutation == "delete-data":
        candidate.pop("data_identity")
    elif mutation == "delete-sha":
        candidate.pop("data_identity_sha256")
    elif mutation == "record-order":
        candidate["records"].reverse()
    elif mutation in ("audio", "pcm", "split"):
        key = {"audio": "audio_sha256", "pcm": "decoded_pcm_f32le_sha256", "split": "split"}[mutation]
        candidate["records"][0]["data_identity"]["sample"][key] = "tampered"
    elif mutation == "group":
        candidate["groups"][0]["rate"] = 99
    else:
        candidate["records"][0]["hypothesis"] = "tampered prediction"
    with pytest.raises(ValueError, match="digest"):
        compare(baseline, candidate)


def test_recomputed_result_digest_cannot_hide_row_identity_or_data_identity_change(corpus):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    candidate["records"][0]["reference"] = "changed"
    candidate["result_sha256"] = content_digest({k: v for k, v in candidate.items() if k != "result_sha256"})
    with pytest.raises(ValueError, match="bound data identity"):
        compare(baseline, candidate)
    candidate = deepcopy(baseline)
    candidate["data_identity"]["records"][0]["sample"]["split"] = "holdout"
    candidate["data_identity_sha256"] = content_digest(candidate["data_identity"])
    candidate["result_sha256"] = content_digest({k: v for k, v in candidate.items() if k != "result_sha256"})
    with pytest.raises(ValueError):
        compare(baseline, candidate)


def test_legacy_results_are_rejected(corpus):
    baseline = scored(corpus)
    with pytest.raises(ValueError, match="schema v2"):
        compare(baseline, {"schema": "glmasr-human-asr-metrics-v1"})


def resign(result):
    result["data_identity_sha256"] = content_digest(result["data_identity"])
    result["result_sha256"] = content_digest({k: v for k, v in result.items() if k != "result_sha256"})


@pytest.mark.parametrize("field", ["audio_sha256", "decoded_pcm_f32le_sha256", "split", "order",
                                    "sampling_rate", "source", "human_reference_provenance"])
def test_compare_rejects_missing_identity_even_with_recomputed_digests(corpus, field):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    bound = candidate["data_identity"]["records"][0]
    if field == "human_reference_provenance":
        bound.pop(field)
    else:
        bound["sample"].pop(field)
    resign(candidate)
    with pytest.raises(ValueError):
        compare(baseline, candidate)


def test_compare_rejects_duplicate_ids_even_with_recomputed_digests(corpus):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    candidate["data_identity"]["records"][1]["sample"]["id"] = "0"
    resign(candidate)
    with pytest.raises(ValueError, match="duplicate"):
        compare(baseline, candidate)


def test_different_original_encoding_with_identical_pcm_is_a_different_pair(corpus):
    baseline = scored(corpus)
    rows = deepcopy(corpus["rows"])
    audio = corpus["root"] / rows[0]["audio"]
    pcm, rate = sf.read(audio, dtype="float32", always_2d=True)
    encoded = audio.with_suffix(".flac")
    sf.write(encoded, pcm, rate, subtype="PCM_16")
    rows[0].update({"audio": encoded.name, "audio_bytes": encoded.stat().st_size,
                    "audio_sha256": hashlib.sha256(encoded.read_bytes()).hexdigest()})
    candidate = scored(corpus, rows=rows, suffix="different-encoding")
    assert rows[0]["decoded_pcm_f32le_sha256"] == corpus["rows"][0]["decoded_pcm_f32le_sha256"]
    with pytest.raises(ValueError, match="frozen data identity"):
        compare(baseline, candidate)


def test_different_actual_pcm_with_same_id_reference_and_source_is_a_different_pair(corpus):
    baseline = scored(corpus)
    rows = deepcopy(corpus["rows"])
    audio = corpus["root"] / rows[0]["audio"]
    sf.write(audio, np.array([0.3, -0.4, 0.2, 0.1], dtype=np.float32), 16000, subtype="PCM_16")
    pcm, _ = sf.read(audio, dtype="float32", always_2d=True)
    rows[0].update({"audio_bytes": audio.stat().st_size,
                    "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                    "decoded_pcm_f32le_sha256": hashlib.sha256(pcm.astype("<f4").tobytes()).hexdigest()})
    candidate = scored(corpus, rows=rows, suffix="different-pcm")
    with pytest.raises(ValueError, match="frozen data identity"):
        compare(baseline, candidate)


def test_legitimate_reordered_manifest_is_a_different_pair(corpus):
    baseline = scored(corpus)
    rows = deepcopy(corpus["rows"])[::-1]
    for index, row in enumerate(rows):
        row["order"] = index
    candidate = scored(corpus, rows=rows, suffix="reordered")
    with pytest.raises(ValueError, match="frozen data identity"):
        compare(baseline, candidate)


@pytest.mark.parametrize("with_manifest", [True, False])
def test_scoring_cli_requires_frozen_binding_and_writes_new_output(corpus, with_manifest):
    selected = manifest(corpus)
    predictions = corpus["root"] / "predictions.jsonl"
    predictions.write_text("\n".join(json.dumps({"id": row["id"], "hypothesis": row["reference"]})
                                     for row in corpus["rows"]))
    output = corpus["root"] / "metrics.json"
    command = [sys.executable, "-m", "llm_quant.glmasr_nano.metrics", str(predictions), str(output)]
    if with_manifest:
        command += ["--manifest", str(selected.path), selected.sha256, "--audio-root", str(corpus["root"])]
    completed = subprocess.run(command, capture_output=True, text=True, env=os.environ.copy())
    assert completed.returncode == (0 if with_manifest else 2), completed.stderr
    assert output.exists() is with_manifest
    if with_manifest:
        result = json.loads(output.read_bytes())
        assert compare(result, result)["groups"][0]["delta_absolute_percentage_points"] == 0
        repeated = subprocess.run(command, capture_output=True, text=True, env=os.environ.copy())
        assert repeated.returncode != 0
        assert "FileExistsError" in repeated.stderr


def test_reordered_groups_pair_by_data_group_key(corpus):
    baseline = scored(corpus)
    candidate = scored(corpus, ["one two three", "", "six seven eight"])
    candidate["groups"].reverse()
    resign(candidate)
    paired = compare(baseline, candidate)
    assert group(paired)["delta_absolute_percentage_points"] == 40
    assert group(paired, "holdout")["delta_absolute_percentage_points"] == 50


@pytest.mark.parametrize("field,value", [("rate", 42), ("split", "holdout"), ("subset", "wrong-subset"),
                                         ("reference_units", 500), ("errors", 99), ("deletions", 99)])
def test_changed_groups_rejected_even_with_recomputed_result_digest(corpus, field, value):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    candidate["groups"][0][field] = value
    resign(candidate)
    with pytest.raises(ValueError, match="aggregate group"):
        compare(baseline, candidate)


@pytest.mark.parametrize("field,value", [("reference_units", 500), ("errors", 99), ("deletions", 99),
                                         ("rate", 3), ("hypothesis", "wrong prediction")])
def test_changed_row_arithmetic_rejected_even_with_recomputed_result_digest(corpus, field, value):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    candidate["records"][0][field] = value
    resign(candidate)
    with pytest.raises(ValueError, match="metric row"):
        compare(baseline, candidate)


@pytest.mark.parametrize("field,value", [("order", False), ("order", 0.0), ("sampling_rate", 16000.0),
                                         ("channels", True), ("samples", 4.0), ("audio_bytes", True)])
def test_compare_rejects_identity_boolean_or_float_even_with_recomputed_digests(corpus, field, value):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    candidate["data_identity"]["records"][0]["sample"][field] = value
    resign(candidate)
    with pytest.raises(ValueError):
        compare(baseline, candidate)


@pytest.mark.parametrize("field,value", [("samples", 3.0), ("samples", True), ("bytes", True),
                                         ("schema", ""), ("language", "")])
def test_compare_rejects_incomplete_or_wrong_type_manifest_identity(corpus, field, value):
    baseline = scored(corpus)
    candidate = deepcopy(baseline)
    candidate["data_identity"]["manifests"][0][field] = value
    resign(candidate)
    with pytest.raises(ValueError):
        compare(baseline, candidate)


@pytest.mark.parametrize("field", ["order", "sampling_rate", "channels", "samples", "audio_bytes"])
def test_predictions_cannot_supply_equal_float_for_integer_identity(corpus, field):
    records = [{"id": str(i), "hypothesis": ""} for i in range(3)]
    records[0][field] = float(corpus["rows"][0][field])
    with pytest.raises(ValueError, match="data identity differs"):
        score(records, manifests=[manifest(corpus)], root=corpus["root"])


@pytest.mark.parametrize("field,value", [("order", False), ("channels", True)])
def test_predictions_cannot_supply_equal_boolean_for_integer_identity(corpus, field, value):
    records = [{"id": str(i), "hypothesis": ""} for i in range(3)]
    records[0][field] = value
    with pytest.raises(ValueError, match="data identity differs"):
        score(records, manifests=[manifest(corpus)], root=corpus["root"])


@pytest.mark.parametrize("case", POLICY_CASES["cases"])
def test_v2_machine_readable_normalization_cases(case):
    assert POLICY_CASES["normalization"] == NORMALIZATION_VERSION
    assert normalize(case["input"], case["language"]) == case["expected"]
    assert normalize(case["expected"], case["language"]) == case["expected"]


@pytest.mark.parametrize("case", POLICY_CASES["distinct_pairs"])
def test_v2_does_not_merge_unapproved_semantics(case):
    assert normalize(case["a"], case["language"]) != normalize(case["b"], case["language"])


@pytest.mark.parametrize("case", POLICY_CASES["raw_cases"])
def test_raw_auxiliary_only_nfc_and_whitespace(case):
    assert POLICY_CASES["raw_normalization"] == RAW_NORMALIZATION_VERSION
    assert normalize_raw(case["input"], case["language"]) == case["expected"]


@pytest.mark.parametrize("value", [False, 0.0])
@pytest.mark.parametrize("duplicate", ["source", "data_identity"])
def test_serialized_repeated_row_identity_has_strict_json_types(corpus, duplicate, value):
    baseline = scored(corpus)
    candidate = json.loads(json.dumps(baseline))
    row = candidate["records"][0]
    source = row["source"] if duplicate == "source" else row["data_identity"]["sample"]["source"]
    source["parquet_row"] = value
    resign(candidate)
    with pytest.raises(ValueError, match="bound data identity|row data identity"):
        compare(baseline, candidate)


@pytest.mark.parametrize("field", IMPLEMENTATION_FIELDS)
@pytest.mark.parametrize("mutation", ["missing", None, "", 0, False, [], {}])
def test_both_results_require_complete_valid_implementation_identity(corpus, field, mutation):
    baseline = scored(corpus)
    candidate = json.loads(json.dumps(baseline))
    for result in (baseline, candidate):
        if mutation == "missing":
            result.pop(field)
        else:
            result[field] = mutation
        resign(result)
    with pytest.raises(ValueError, match="metric implementation identity"):
        compare(baseline, candidate)


@pytest.mark.parametrize("field", ["source_sha256", "identity_source_sha256", "normalization_policy_sha256"])
@pytest.mark.parametrize("value", ["g" * 64, "0" * 63, "0" * 65, "A" * 64])
def test_implementation_sha_must_be_lowercase_sha256(corpus, field, value):
    baseline = scored(corpus)
    candidate = json.loads(json.dumps(baseline))
    for result in (baseline, candidate):
        result[field] = value
        resign(result)
    with pytest.raises(ValueError, match="metric implementation digest"):
        compare(baseline, candidate)


@pytest.mark.parametrize("field", ["normalization", "raw_normalization", "engine", "unicode_version", "aggregation"])
def test_serialized_implementation_must_be_supported_not_just_present(corpus, field):
    baseline = scored(corpus)
    candidate = json.loads(json.dumps(baseline))
    for result in (baseline, candidate):
        result[field] = "unsupported"
        resign(result)
    with pytest.raises(ValueError, match="unsupported metric implementation identity"):
        compare(baseline, candidate)


def test_v2_main_and_raw_metrics_remain_separate(bound_score):
    baseline = bound_score([record("a", "en", "US", "US")])
    candidate = bound_score([record("a", "en", "US", "us")])
    assert candidate["normalization_policy_sha256"] == POLICY_SHA256
    assert group(candidate)["rate"] == 0
    assert candidate["raw_groups"][0]["rate"] == 1
    assert candidate["records"][0]["raw"]["normalized_reference"] == "US"
    paired = compare(baseline, candidate)
    assert group(paired)["delta_errors"] == 0
    assert paired["raw_groups"][0]["delta_errors"] == 1
    assert paired["raw_groups"][0]["delta_absolute_percentage_points"] == 100


@pytest.mark.parametrize("mutation", ["missing-raw", "wrong-raw", "missing-groups", "wrong-groups"])
def test_serialized_raw_auxiliary_is_rechecked(corpus, mutation):
    baseline = scored(corpus)
    candidate = json.loads(json.dumps(baseline))
    if mutation == "missing-raw":
        candidate["records"][0].pop("raw")
    elif mutation == "wrong-raw":
        candidate["records"][0]["raw"]["errors"] = 100
    elif mutation == "missing-groups":
        candidate.pop("raw_groups")
    else:
        candidate["raw_groups"][0]["rate"] = 100
    resign(candidate)
    with pytest.raises(ValueError, match="raw metric"):
        compare(baseline, candidate)


@pytest.mark.parametrize("language,reference,hypothesis", [
    ("en", "one", "one two three"), ("zh", "\u4e00", "\u4e00\u4e8c\u4e09"),
])
def test_insertion_rate_greater_than_one_is_not_clipped(bound_score, language, reference, hypothesis):
    baseline = bound_score([record("a", language, reference, reference)])
    candidate = bound_score([record("a", language, reference, hypothesis)])
    assert group(candidate, language=language)["rate"] == 2
    assert candidate["records"][0]["insertions"] == 2
    assert candidate["records"][0]["raw"]["rate"] == 2
    paired = compare(baseline, candidate)
    assert group(paired, language=language)["delta_absolute_percentage_points"] == 200
    assert group(paired, language=language)["delta_errors"] == 2


def test_paired_increases_and_reductions_do_not_cancel_each_other(corpus):
    baseline = scored(corpus, ["one two three", "five", "six seven"])
    candidate = scored(corpus, ["one two three four", "", "six seven"])
    paired = compare(baseline, candidate)
    main = group(paired)
    assert main["baseline_errors"] == main["candidate_errors"] == 1
    assert main["delta_errors"] == main["delta_absolute_percentage_points"] == 0
    assert main["increased_errors"] == main["reduced_errors"] == 1
    raw = paired["raw_groups"][0]
    assert raw["increased_errors"] == raw["reduced_errors"] == 1


@pytest.mark.parametrize("value", [False, 0.0])
def test_prediction_nested_source_identity_requires_exact_integer_type(corpus, value):
    records = [{"id": str(i), "hypothesis": ""} for i in range(3)]
    records[0]["source"] = deepcopy(corpus["rows"][0]["source"])
    records[0]["source"]["parquet_row"] = value
    with pytest.raises(ValueError, match="data identity differs"):
        score(records, manifests=[manifest(corpus)], root=corpus["root"])


def test_legitimate_explicit_prediction_identity_fields_still_pass(corpus):
    selected = manifest(corpus)
    records = [{**row, "hypothesis": row["reference"]} for row in corpus["rows"]]
    result = score(records, manifests=[selected], root=corpus["root"])
    assert all(row["errors"] == 0 for row in result["records"])
