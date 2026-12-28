from copy import deepcopy

import pytest

from llm_quant.glmasr_nano import critical_spans_v4 as spans, metrics_v4 as metrics
from llm_quant.glmasr_nano.acceptance import contracts, score
from llm_quant.glmasr_nano.data_identity import content_digest


def row(reference, hypothesis, language="zh", sample_id="synthetic-v4-critical"):
    return {"id": sample_id, "reference": reference, "hypothesis": hypothesis, "language": language,
        "split": "development", "data_identity": {"synthetic_text_fixture": True, "id": sample_id,
            "reference": reference, "language": language}}


def result(record):
    return {"normalization": metrics.NORMALIZATION_VERSION, "records": [record], "result_sha256": content_digest(record)}


def full_annotation(record):
    return spans.make_annotation(record, 0, len(metrics.units(record["reference"], record["language"])))


@pytest.mark.parametrize("reference,hypothesis,language", [
    ("9.2%", "百分之九点二", "zh"),
    ("百分之三点三五", "3.35%", "zh"),
    ("three yuan", "3 yuan", "en"),
    ("我用Python写代码", "我用Python写代码", "zh-en"),
])
def test_v4_canonical_equality_is_shared_by_critical_consumers(reference, hypothesis, language):
    baseline = row(reference, reference, language)
    candidate = row(reference, hypothesis, language)
    annotation = full_annotation(baseline)
    diagnostic = spans.evaluate(annotation, baseline, candidate)
    document = {"evaluation_version": metrics.NORMALIZATION_VERSION,
        "records": [{"sample_id": baseline["id"], "language": language,
            "data_identity_sha256": content_digest(baseline["data_identity"]), "annotations": [annotation]}]}
    formal = score.critical_results(document, result(baseline), {"structure": result(candidate)}, spans)
    assert metrics.transcript_metrics(reference, hypothesis, language)["errors"] == 0
    assert diagnostic["diagnostic_verdict"] == formal[0]["diagnostic_verdict"] == "preserved"
    assert annotation["counting_contract"] == metrics.COUNTING_CONTRACT
    assert annotation["reference_units"] == metrics.units(reference, language)
    assert all(type(unit) is str for unit in annotation["reference_units"])


@pytest.mark.parametrize("reference,hypothesis", [
    ("9.2%", "92%"), ("-9.2%", "9.2%"), ("9.2%", "9.2倍"),
    ("三元股份", "3元股份"), ("三人行公司", "3人行公司"),
    ("3、-4", "3-4"), ("数值为3..35", "数值为3.35"),
])
def test_v4_true_errors_cannot_be_preserved_by_full_critical_spans(reference, hypothesis):
    baseline = row(reference, reference)
    candidate = row(reference, hypothesis)
    annotation = full_annotation(baseline)
    measured = metrics.transcript_metrics(reference, hypothesis, "zh")
    diagnostic = spans.evaluate(annotation, baseline, candidate)
    assert measured["errors"] > 0
    assert diagnostic["diagnostic_verdict"] in {"introduced_critical_error", "requires_adjudication"}
    assert diagnostic["native"]["status"] != "correct"
    assert diagnostic["formal_gate_accepted"] is None


def test_v4_nonnumeric_error_does_not_invalidate_equal_protected_number():
    reference = "三湘股份以九点六五亿元拍下该地块"
    hypothesis = "三祥股份以9.65亿元拍下该地块"
    baseline = row(reference, reference)
    candidate = row(reference, hypothesis)
    normalized = metrics.normalization_result(reference, "zh")
    source = normalized["matches"][0]["source_span"]
    indices = [index for index, span in enumerate(normalized["unit_source_spans"]) if
               source[0] <= span[0] < span[1] <= source[1]]
    annotation = spans.make_annotation(baseline, min(indices), max(indices) + 1, "number")
    measured = metrics.transcript_metrics(reference, hypothesis, "zh")
    assert (measured["substitutions"], measured["deletions"], measured["insertions"]) == (1, 0, 0)
    assert spans.evaluate(annotation, baseline, candidate)["diagnostic_verdict"] == "preserved"


@pytest.mark.parametrize("field,value", [
    ("counting_contract", "OLD-TYPED-ATOMS"),
    ("canonical_reference_text_sha256", "0" * 64),
    ("canonical_reference_span", [0, 1]),
    ("canonical_reference_span", [False, 4]),
    ("base_v2_source_span", [False, 4]),
    ("reference_unit", "typed-numeric-atom"),
    ("occurrence_zero_based", True),
    ("normalization_implementation_sha256", "0" * 64),
])
def test_v4_annotation_binds_real_units_canonical_text_and_source(field, value):
    baseline = row("9.2%", "9.2%")
    annotation = full_annotation(baseline)
    changed = deepcopy(annotation)
    changed[field] = value
    with pytest.raises(ValueError):
        spans.validate_annotation(changed, baseline)


def test_v4_repeated_phrase_occurrence_and_annotation_reorder_are_bound():
    baseline = row("9.2%和百分之九点二", "9.2%和9.2%")
    candidate = row(baseline["reference"], baseline["hypothesis"])
    units = metrics.units(baseline["reference"], "zh")
    phrase = list("9.2%")
    positions = spans.occurrences(units, phrase)
    assert len(positions) == 2
    annotations = [spans.make_annotation(baseline, position, position + len(phrase), "number") for position in positions]
    assert [item["occurrence_zero_based"] for item in annotations] == [0, 1]
    document = {"evaluation_version": metrics.NORMALIZATION_VERSION, "records": [{"sample_id": baseline["id"],
        "language": "zh", "data_identity_sha256": content_digest(baseline["data_identity"]), "annotations": annotations}]}
    forward = score.critical_results(document, result(baseline), {"structure": result(candidate)}, spans)
    reverse_document = deepcopy(document)
    reverse_document["records"][0]["annotations"].reverse()
    reverse = score.critical_results(reverse_document, result(baseline), {"structure": result(candidate)}, spans)
    assert sorted(forward, key=lambda item: item["annotation_sha256"]) == sorted(reverse, key=lambda item: item["annotation_sha256"])
    changed = deepcopy(annotations[1])
    changed["occurrence_zero_based"] = 0
    with pytest.raises(ValueError, match="occurrence"):
        spans.validate_annotation(changed, baseline)


def test_v4_explicit_routing_and_package_core_loading_preserve_legacy_choices():
    from llm_quant.glmasr_nano import metrics as literal, metrics_v3
    assert contracts.scoring_module({}) is literal
    assert contracts.scoring_module({"evaluation_version": metrics_v3.NORMALIZATION_VERSION}) is metrics_v3
    assert contracts.scoring_module({"evaluation_version": metrics.NORMALIZATION_VERSION}) is metrics
    assert score.load_span_core(contracts.identity(spans.__file__)) is spans


def test_v4_consistency_labels_actual_units_and_keeps_both_reference_types_separate():
    baseline = row("另一份人工参考", "9.2%")
    native = row(baseline["reference"], "百分之九点二")
    producers = {"hf": {"samples": [{"id": baseline["id"], "output_ids": [1, 59253]}]},
        "structure": {"samples": [{"id": baseline["id"], "generation": {"generation_ids": [2, 59253]}}]}}
    measured = score.numeric_consistency(result(baseline), {"structure": result(native)}, producers, metrics)
    assert measured["schema"] == "glmasr-hf-engine-consistency-v4"
    assert measured["groups"][0]["normalized_exact"] == 1
    assert measured["groups"][0]["hf_reference_differences"]["reference_units"] == 4
    assert measured["records"][0]["hf_text"] == "9.2%"
    assert measured["records"][0]["native_text"] == "百分之九点二"
    assert measured["formal_quality_accepted"] is False
    assert not measured["all_normalized_mismatches"]
