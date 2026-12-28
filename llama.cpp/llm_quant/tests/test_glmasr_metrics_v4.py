from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import wave

import pytest

from llm_quant.glmasr_nano import metrics as v2
from llm_quant.glmasr_nano import metrics_v3 as v3
from llm_quant.glmasr_nano import metrics_v4 as v4
from llm_quant.glmasr_nano.data_identity import ManifestSpec, content_digest


def make_corpus(tmp_path, references, language="zh"):
    """Generated PCM and labels exercise identity plumbing, never ASR quality."""
    rows = []
    for order, reference in enumerate(references):
        audio = tmp_path / f"{order}.wav"
        samples = [0, 100 + order, -100, 0]
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(struct.pack("<4h", *samples))
        source = {"dataset": "shenyunhang/AISHELL-1", "revision": "a" * 40,
            "path": "fixture.wav", "official_split": "dev", "source_lfs_sha256": "b" * 64,
            "source_git_oid": "c" * 40, "transcript_dataset": "AISHELL/AISHELL-1",
            "transcript_revision": "d" * 40, "transcript_sha256": "e" * 64}
        if language == "en":
            source = {"dataset": "openslr/librispeech_asr", "revision": "a" * 40,
                "path": "fixture.parquet", "official_split": "validation.clean",
                "source_lfs_sha256": "b" * 64, "parquet_row": order}
        pcm = struct.pack("<4f", *(value / 32768 for value in samples))
        rows.append({"id": str(order), "language": language, "split": "development", "order": order,
            "data_role": "public-engineering", "label_source": "human", "reference": reference,
            "audio": audio.name, "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            "audio_bytes": audio.stat().st_size, "decoded_pcm_f32le_sha256": hashlib.sha256(pcm).hexdigest(),
            "sampling_rate": 16000, "channels": 1, "samples": len(samples), "derived_from": None,
            "source": source})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema": "glmasr-public-engineering-data-v1", "language": language,
                                "records": rows}), encoding="utf-8")
    return tmp_path, rows, ManifestSpec(path, hashlib.sha256(path.read_bytes()).hexdigest())


def score(corpus, hypotheses=None, model=None):
    root, rows, manifest = corpus
    hypotheses = [row["reference"] for row in rows] if hypotheses is None else hypotheses
    return v4.score([{"id": row["id"], "hypothesis": text} for row, text in zip(rows, hypotheses)],
                    manifests=[manifest], root=root, model_identity=model)


def reseal(result):
    result["result_sha256"] = content_digest({key: value for key, value in result.items() if key != "result_sha256"})
    return result


@pytest.mark.parametrize("reference,hypothesis,language,counts", [
    ("我明天去北京", "我明天去南京", "zh", (1, 0, 0, 6)),
    ("我明天去北京", "我明天去京", "zh", (0, 1, 0, 6)),
    ("我用Python写代码", "我用Java写代码", "zh-en", (1, 0, 0, 6)),
    ("we use python", "we use java", "en", (1, 0, 0, 3)),
])
def test_standard_minimum_edit_examples(reference, hypothesis, language, counts):
    result = v4.transcript_metrics(reference, hypothesis, language)
    assert (result["substitutions"], result["deletions"], result["insertions"], result["reference_units"]) == counts
    assert result["errors"] == sum(counts[:3])
    assert result["rate"] == pytest.approx(sum(counts[:3]) / counts[3])
    assert result["rate_percent"] == pytest.approx(100 * sum(counts[:3]) / counts[3])
    assert len(result["edits"]) == result["errors"]


@pytest.mark.parametrize("language,text,expected", [
    ("zh", "百分之九点二", list("9.2%")),
    ("zh", "九点六五亿元", list("965000000元")),
    ("zh", "3、-4", list("3、-4")),
    ("en", "three yuan", ["3", "yuan"]),
    ("en", "nine point two percent", ["9.2%"]),
    ("zh", "甲e\u0301乙", ["甲", "é", "乙"]),
    ("zh-en", "我用Python写代码", ["我", "用", "python", "写", "代", "码"]),
    ("zh-en", "我去New York旅行", ["我", "去", "new", "york", "旅", "行"]),
    ("zh-en", "我用well-known软件", ["我", "用", "well", "known", "软", "件"]),
    ("zh-en", "我说can't然后走", ["我", "说", "can't", "然", "后", "走"]),
    ("zh-en", "我用Python☆写代码", ["我", "用", "python", "☆", "写", "代", "码"]),
])
def test_units_are_actual_characters_or_words(language, text, expected):
    result = v4.normalization_result(text, language)
    assert result["units"] == result["unit_keys"] == expected
    assert v4.units(text, language) == expected
    assert result["display"] == result["canonical_text"]
    assert len(result["unit_source_spans"]) == len(result["unit_normalized_spans"]) == len(expected)
    canonical = result["canonical_text"]
    for unit, span in zip(expected, result["unit_normalized_spans"]):
        assert canonical[span[0]:span[1]] == unit
    for left, right in result["unit_source_spans"]:
        assert 0 <= left < right <= len(result["base_v2"])
    if language == "zh":
        assert expected == [char for char in canonical if not char.isspace()]
    elif language == "en":
        assert expected == canonical.split()


@pytest.mark.parametrize("left,right,language", [
    ("9.2%", "百分之九点二", "zh"),
    ("3.35%", "百分之三点三五", "zh"),
    ("溢价率达到百分之九点二", "溢价率达到9.2%。", "zh"),
    ("九点六五亿元", "965000000元", "zh"),
    ("九 点 六五 亿元", "9.65亿元", "zh"),
    ("nine point two percent", "9.2%", "en"),
    ("three yuan", "3 yuan", "en"),
    ("溢价率百分之九点二和Python", "溢价率9.2%和Python", "zh-en"),
])
def test_numeric_equivalence_is_symmetric_before_counting(left, right, language):
    assert v4.normalization_result(left, language)["canonical_text"] == v4.normalization_result(right, language)["canonical_text"]
    for reference, hypothesis in [(left, right), (right, left)]:
        result = v4.transcript_metrics(reference, hypothesis, language)
        assert result["errors"] == 0
        assert result["reference_sequence"] == result["hypothesis_sequence"]


@pytest.mark.parametrize("text,canonical", [
    ("负零点零零零一元", "-0.0001元"),
    ("数值为.5", "数值为0.5"),
    ("数值为-0", "数值为-0"),
    ("数值为0.123456789012345678901234567890123456789", "数值为0.123456789012345678901234567890123456789"),
])
def test_canonical_numeric_text_uses_exact_decimal_without_float_rounding(text, canonical):
    result = v4.normalization_result(text, "zh")
    assert result["canonical_text"] == canonical
    assert result["units"] == list(canonical)


@pytest.mark.parametrize("text,language,spans", [
    ("甲乙", "zh", [[0, 1], [1, 2]]),
    ("red blue", "en", [[0, 3], [4, 8]]),
    ("我用Python写代码", "zh-en", [[0, 1], [1, 2], [2, 8], [8, 9], [9, 10], [10, 11]]),
])
def test_plain_text_source_spans_do_not_expand_to_the_whole_sentence(text, language, spans):
    result = v4.normalization_result(text, language)
    assert result["unit_source_spans"] == spans


@pytest.mark.parametrize("reference,hypothesis,language", [
    ("9.2%", "92%", "zh"),
    ("-9.2%", "9.2%", "zh"),
    ("+9.2%", "-9.2%", "zh"),
    ("9.2%", "9.2倍", "zh"),
    ("三元", "3美元", "zh"),
    ("三米", "3厘米", "zh"),
    ("三元股份", "3元股份", "zh"),
    ("名称为三元股份", "名称为3元股份", "zh"),
    ("三人行公司", "3人行公司", "zh"),
    ("3、-4", "3-4", "zh"),
    ("3元、-4元", "3元-4元", "zh"),
    ("数值为3..35", "数值为3.35", "zh"),
    ("编号三", "编号3", "zh"),
    ("03元", "三元", "zh"),
    ("六月", "6月", "zh"),
    ("①", "1", "zh"),
    ("Ambrosch", "Ambrosh", "en"),
    ("Otto winked", "Auto winked", "en"),
    ("我用Python写代码", "我用Python说代码", "zh-en"),
])
def test_true_errors_and_unsupported_fragments_are_not_erased(reference, hypothesis, language):
    result = v4.transcript_metrics(reference, hypothesis, language)
    assert result["errors"] > 0
    assert result["reference_sequence"] != result["hypothesis_sequence"]


def test_numeric_equivalence_does_not_excuse_surrounding_content():
    result = v4.transcript_metrics("三湘股份以九点六五亿元拍下该地块", "三祥股份以9.65亿元拍下该地块", "zh")
    assert (result["substitutions"], result["deletions"], result["insertions"]) == (1, 0, 0)
    assert result["reference_units"] == len(result["normalized_reference"])


def test_protected_numeric_spaces_are_printable_characters_without_literal_escape_collision():
    spaced = v4.normalization_result("3 4", "zh")
    literal = v4.normalization_result(r"3\s4", "zh")
    assert spaced["canonical_text"] == r"3\s4"
    assert literal["canonical_text"] == r"3\\s4"
    assert spaced["units"] == list(r"3\s4")
    assert spaced["unit_keys"] != literal["unit_keys"]
    assert spaced["unsupported"] and not spaced["matches"]
    assert v4.transcript_metrics("3 4", "34", "zh")["errors"] > 0
    assert v4.transcript_metrics("3 .4", "3. 4", "zh")["errors"] > 0
    assert v4.transcript_metrics("甲3 4乙", "丙3 4乙", "zh")["errors"] == 1


def test_literal_backslashes_are_escaped_outside_numeric_fragments_too():
    result = v4.normalization_result(r"甲\s乙", "zh")
    assert result["canonical_text"] == r"甲\\s乙"
    assert result["units"] == list(result["canonical_text"])


def test_explicit_metric_mode_is_not_guessed_from_prediction():
    cer = v4.transcript_metrics("我用Python", "我用Java", "zh")
    mer = v4.transcript_metrics("我用Python", "我用Java", "zh-en")
    assert cer["reference_units"] == 8
    assert mer["reference_units"] == 3 and mer["errors"] == 1


def test_multiple_optimal_edits_remain_reproducible():
    first = v4.transcript_metrics("甲乙", "乙甲", "zh")
    second = v4.transcript_metrics("甲乙", "乙甲", "zh")
    assert first["errors"] == 2
    assert first["edits"] == second["edits"]
    assert (first["substitutions"], first["deletions"], first["insertions"]) == (
        second["substitutions"], second["deletions"], second["insertions"])


@pytest.mark.parametrize("language,reference", [("zh", "我明天去北京"), ("en", "we use python"), ("zh-en", "我用Python写代码")])
def test_empty_output_is_full_deletion(language, reference):
    result = v4.transcript_metrics(reference, "", language)
    assert result["errors"] == result["deletions"] == result["reference_units"]
    assert result["substitutions"] == result["insertions"] == 0
    assert result["rate"] == 1
    assert result["rate_percent"] == 100


@pytest.mark.parametrize("language", ["zh", "en", "zh-en"])
@pytest.mark.parametrize("reference", ["", "   ", "。"])
def test_empty_normalized_reference_is_explicitly_rejected(language, reference):
    with pytest.raises(ValueError, match="empty"):
        v4.transcript_metrics(reference, "wrong", language)


def test_insertions_can_exceed_one_hundred_percent():
    result = v4.transcript_metrics("甲", "甲乙丙丁", "zh")
    assert (result["substitutions"], result["deletions"], result["insertions"]) == (0, 0, 3)
    assert result["rate"] == 3
    assert result["rate_percent"] == 300


def test_nonuniform_lengths_use_corpus_micro_not_sentence_mean(tmp_path):
    result = score(make_corpus(tmp_path, ["甲", "乙丙丁戊己庚辛壬癸"]), ["乙", "乙丙丁戊己庚辛壬癸"])
    group = result["groups"][0]
    assert (group["errors"], group["reference_units"], group["samples"]) == (1, 10, 2)
    assert group["rate"] == pytest.approx(0.1)
    assert group["rate_percent"] == pytest.approx(10)
    assert group["rate"] != sum(row["rate"] for row in result["records"]) / 2


def test_edit_distance_is_not_computed_across_sentence_boundaries(tmp_path):
    result = score(make_corpus(tmp_path, ["甲乙", "丙丁"]), ["甲", "乙丙丁"])
    assert [row["errors"] for row in result["records"]] == [1, 1]
    assert (result["groups"][0]["errors"], result["groups"][0]["reference_units"]) == (2, 4)


def test_synthetic_mer_micro_uses_one_mixed_sequence_per_sample():
    result = v4.aggregate_transcripts([
        {"id": "mixed-error", "language": "zh-en", "reference": "我用Python", "hypothesis": "我用Java"},
        {"id": "mixed-correct", "language": "zh-en", "reference": "甲乙丙丁戊己庚", "hypothesis": "甲乙丙丁戊己庚"},
    ])
    group = result["groups"][0]
    assert (group["errors"], group["reference_units"], group["samples"]) == (1, 10, 2)
    assert group["metric"] == "MER"
    assert group["rate"] == pytest.approx(0.1)
    assert group["rate_percent"] == pytest.approx(10)


def test_cer_wer_and_mer_groups_are_not_combined_or_offset():
    result = v4.aggregate_transcripts([
        {"id": "cer", "language": "zh", "reference": "甲", "hypothesis": "乙"},
        {"id": "wer", "language": "en", "reference": "one word", "hypothesis": "one word"},
        {"id": "mer", "language": "zh-en", "reference": "我用Python", "hypothesis": "我用Java"},
    ])
    groups = {group["language"]: group for group in result["groups"]}
    assert set(groups) == {"zh", "en", "zh-en"}
    assert [(groups[key]["errors"], groups[key]["reference_units"], groups[key]["metric"])
            for key in ["zh", "en", "zh-en"]] == [(1, 1, "CER"), (0, 2, "WER"), (1, 3, "MER")]


def test_numeric_denominator_comes_from_canonical_characters(tmp_path):
    result = score(make_corpus(tmp_path, ["百分之九点二", "百分之三点三五"]), ["9.2%", "3.35%"])
    assert [row["reference_units"] for row in result["records"]] == [4, 5]
    assert result["groups"][0]["reference_units"] == 9
    assert result["groups"][0]["errors"] == 0


def test_english_numeric_unit_is_a_real_separate_word(tmp_path):
    result = score(make_corpus(tmp_path, ["three yuan"], "en"), ["3 yuan"])
    assert result["records"][0]["reference_sequence"] == ["3", "yuan"]
    assert result["groups"][0]["reference_units"] == 2
    assert result["groups"][0]["errors"] == 0


def test_old_v2_and_typed_v3_apis_are_unchanged():
    assert v2.NORMALIZATION_VERSION == "glmasr-engineering-text-v2"
    assert v3.NORMALIZATION_VERSION == "glmasr-engineering-text-v3-numeric-r1"
    assert v2.normalize("百分之九点二", "zh") != v2.normalize("9.2%", "zh")
    assert len(v3.units("百分之九点二", "zh")) == 1
    assert len(v4.units("百分之九点二", "zh")) == 4


@pytest.mark.parametrize("field", ["reference_sequence", "hypothesis_sequence", "reference_normalization",
                                   "reference_units", "reference_unit", "edits", "errors", "rate"])
def test_rehashed_counting_or_alignment_changes_are_rejected(tmp_path, field):
    baseline = score(make_corpus(tmp_path, ["百分之九点二"]))
    changed = deepcopy(baseline)
    changed["records"][0][field] = 999 if field in {"reference_units", "errors", "rate"} else "TAMPERED"
    with pytest.raises(ValueError):
        v4.compare(baseline, reseal(changed))


@pytest.mark.parametrize("change", [{"split": "holdout"}, {"audio_sha256": "0" * 64},
                                    {"source": {"dataset": "HF"}}, {"order": False}, {"order": 0.0},
                                    {"sampling_rate": 16000.0}, {"label_source": "hf"}])
def test_frozen_sample_identity_cannot_be_changed(tmp_path, change):
    root, rows, manifest = make_corpus(tmp_path, ["我明天去北京"])
    prediction = {"id": rows[0]["id"], "hypothesis": rows[0]["reference"], **change}
    with pytest.raises(ValueError):
        v4.score([prediction], manifests=[manifest], root=root)


def test_unbound_scoring_and_duplicate_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        v4.score([])
    with pytest.raises(ValueError):
        v4.score([{"id": "0", "hypothesis": "甲", "label_source": "human"}])
    root, _, manifest = make_corpus(tmp_path, ["甲", "乙"])
    with pytest.raises(ValueError):
        v4.score([{"id": "0", "hypothesis": "甲"}] * 2, manifests=[manifest], root=root)


def test_pairing_allows_different_models_but_binds_the_same_human_corpus(tmp_path):
    corpus = make_corpus(tmp_path, ["我明天去北京"])
    baseline = score(corpus, ["我明天去北京"], {"model": "hf"})
    candidate = score(corpus, ["我明天去南京"], {"model": "native"})
    comparison = v4.compare(baseline, candidate)["groups"][0]
    assert comparison["delta_errors"] == 1
    assert comparison["delta_absolute_percentage_points"] == pytest.approx(100 / 6)


@pytest.mark.parametrize("language", ["auto", "de", "mixed-by-prediction"])
def test_evaluation_language_must_be_explicit_and_supported(language):
    with pytest.raises(ValueError):
        v4.transcript_metrics("我用Python", "我用Java", language)
