from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import wave

import pytest

from llm_quant.glmasr_nano import metrics as v2
from llm_quant.glmasr_nano import metrics_v3 as v3
from llm_quant.glmasr_nano.data_identity import ManifestSpec, content_digest


@pytest.fixture
def corpus(tmp_path):
    """Small generated PCM fixtures, never real ASR quality evidence."""
    rows = []
    for order, reference in enumerate(["\u6ea2\u4ef7\u7387\u767e\u5206\u4e4b\u4e09\u70b9\u4e09\u4e94", "\u6ea2\u4ef7\u7387\u8fbe\u5230\u767e\u5206\u4e4b\u4e5d\u70b9\u4e8c"]):
        audio = tmp_path / f"{order}.wav"
        samples = [0, 100 + order, -100, 0]
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(struct.pack("<4h", *samples))
        pcm = struct.pack("<4f", *(value / 32768 for value in samples))
        rows.append({"id": str(order), "language": "zh", "split": "development", "order": order,
            "data_role": "public-engineering", "label_source": "human", "reference": reference,
            "audio": audio.name, "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            "audio_bytes": audio.stat().st_size, "decoded_pcm_f32le_sha256": hashlib.sha256(pcm).hexdigest(),
            "sampling_rate": 16000, "channels": 1, "samples": len(samples), "derived_from": None,
            "source": {"dataset": "shenyunhang/AISHELL-1", "revision": "a" * 40, "path": "fixture.wav",
                "official_split": "dev", "source_lfs_sha256": "b" * 64, "source_git_oid": "c" * 40,
                "transcript_dataset": "AISHELL/AISHELL-1", "transcript_revision": "d" * 40,
                "transcript_sha256": "e" * 64}})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema": "glmasr-public-engineering-data-v1", "language": "zh", "records": rows}))
    return tmp_path, rows, ManifestSpec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def scored(corpus, hypotheses=None, model=None):
    root, rows, manifest = corpus
    hypotheses = [row["reference"] for row in rows] if hypotheses is None else hypotheses
    return v3.score([{"id": row["id"], "hypothesis": text} for row, text in zip(rows, hypotheses)],
                    manifests=[manifest], root=root, model_identity=model)


def reseal(result):
    result["result_sha256"] = content_digest({key: value for key, value in result.items() if key != "result_sha256"})
    return result


def test_required_numeric_examples_use_new_denominators(corpus):
    result = scored(corpus, ["\u6ea2\u4ef7\u73873.35%", "\u6ea2\u4ef7\u7387\u8fbe\u52309.2%\u3002"])
    assert result["schema"] == "glmasr-human-asr-metrics-v3"
    assert result["groups"][0]["errors"] == 0
    assert [row["reference_units"] for row in result["records"]] == [4, 6]
    assert result["groups"][0]["reference_units"] == 10
    assert result["approved"] is False
    assert result["raw_groups"][0]["errors"] > 0
    assert v2.normalize(corpus[1][0]["reference"], "zh") != v2.normalize("\u6ea2\u4ef7\u73873.35%", "zh")


def test_numeric_value_error_is_not_equated_and_models_may_differ(corpus):
    baseline = scored(corpus, ["\u6ea2\u4ef7\u73873.35%", "\u6ea2\u4ef7\u7387\u8fbe\u52309.2%"], {"model": "hf"})
    candidate = scored(corpus, ["\u6ea2\u4ef7\u73873.53%", "\u6ea2\u4ef7\u7387\u8fbe\u52309.2%"], {"model": "native"})
    row = v3.compare(baseline, candidate)["groups"][0]
    assert row["delta_errors"] == 1 and row["candidate_substitutions"] == 1
    assert row["delta_absolute_percentage_points"] == 10
    assert baseline["data_identity_sha256"] == candidate["data_identity_sha256"]


def test_mixed_number_and_nonnumeric_errors_are_retained():
    row = v3.transcript_metrics("\u4e09\u6e58\u80a1\u4efd\u4ee5\u4e5d\u70b9\u516d\u4e94\u4ebf\u5143\u62cd\u4e0b\u8be5\u5730\u5757",
                                "\u4e09\u7965\u80a1\u4efd\u4ee59.65\u4ebf\u5143\u62cd\u4e0b\u8be5\u5757\u5730", "zh")
    assert row["errors"] >= 3
    assert row["reference_normalization"]["matches"]
    assert row["hypothesis_normalization"]["matches"]


@pytest.mark.parametrize("field", ["reference_sequence", "hypothesis_sequence", "reference_normalization",
                                   "reference_units", "reference_unit", "edits", "errors"])
def test_rehashed_unit_and_alignment_tampering_is_rejected(corpus, field):
    baseline = scored(corpus)
    changed = deepcopy(baseline)
    changed["records"][0][field] = 999 if field in {"errors", "reference_units"} else "TAMPERED"
    with pytest.raises(ValueError, match="units, traces, S/D/I/N"):
        v3.compare(baseline, reseal(changed))


@pytest.mark.parametrize("field", ["normalizer_source_sha256", "base_normalization_source_sha256",
                                   "normalization_implementation_sha256", "identity_source_sha256"])
def test_rehashed_implementation_drift_is_rejected(corpus, field):
    baseline = scored(corpus)
    changed = deepcopy(baseline)
    changed[field] = "0" * 64
    with pytest.raises(ValueError, match="implementation identity"):
        v3.compare(baseline, reseal(changed))


def test_rehashed_dependency_closure_tamper_is_rejected(corpus):
    baseline = scored(corpus)
    changed = deepcopy(baseline)
    changed["normalization_implementation_files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="implementation closure"):
        v3.compare(baseline, reseal(changed))


@pytest.mark.parametrize("change", [{"split": "holdout"}, {"audio_sha256": "0" * 64},
                                    {"source": {"dataset": "HF"}}, {"order": True}, {"label_source": "hf"}])
def test_prediction_identity_changes_rejected(corpus, change):
    root, rows, manifest = corpus
    records = [{"id": row["id"], "hypothesis": row["reference"]} for row in rows]
    records[0].update(change)
    with pytest.raises(ValueError, match="identity differs"):
        v3.score(records, manifests=[manifest], root=root)


def test_duplicate_ids_and_unlabeled_input_are_rejected(corpus):
    root, rows, manifest = corpus
    with pytest.raises(ValueError, match="duplicate"):
        v3.score([{"id": "0", "hypothesis": ""}] * 2, manifests=[manifest], root=root)
    with pytest.raises(ValueError, match="frozen manifest"):
        v3.score([{"id": "0", "hypothesis": "", "label_source": "human"}])


def test_empty_hypothesis_is_full_deletion_and_rates_are_not_clipped(corpus):
    empty = scored(corpus, ["", ""])
    assert empty["groups"][0]["errors"] == empty["groups"][0]["deletions"] == 10
    assert empty["groups"][0]["rate"] == 1
    long = scored(corpus, ["\u9519" * 50, "\u9519" * 50])
    assert long["groups"][0]["rate"] > 1


def test_raw_scoring_is_the_unchanged_literal_auxiliary(corpus):
    reference = corpus[1][0]["reference"]
    hypothesis = "\u6ea2\u4ef7\u73873.35%\u3002"
    assert v3.transcript_metrics(reference, hypothesis, "zh", raw=True) == v2._transcript_metrics(
        reference, hypothesis, "zh", v2._engine(), raw=True)
