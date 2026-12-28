"""Behavioral regressions for compatible and conflicting mixed numeric candidates."""
from copy import deepcopy

import pytest

from llm_quant.glmasr_nano import critical_spans_v4 as critical
from llm_quant.glmasr_nano import metrics_v4 as metrics
from llm_quant.glmasr_nano import numeric_equivalence as numeric
from llm_quant.glmasr_nano import text_normalization_v4 as normalization


def assert_coordinates(normalized):
    canonical = normalized["canonical_text"]
    base = normalized["base_v2"]
    units = normalized["units"]
    assert units == normalized["unit_keys"]
    assert len(units) == len(normalized["unit_normalized_spans"]) == len(normalized["unit_source_spans"])
    origins = normalized["canonical_character_source_spans"]
    assert len(origins) == len(canonical)
    for start, end in origins:
        assert type(start) is type(end) is int and 0 <= start < end <= len(base)
    previous = 0
    for unit, canonical_span, source_span in zip(units, normalized["unit_normalized_spans"], normalized["unit_source_spans"]):
        start, end = canonical_span
        assert previous <= start < end <= len(canonical)
        assert canonical[start:end] == unit
        assert source_span == [origins[start][0], origins[end - 1][1]]
        assert 0 <= source_span[0] < source_span[1] <= len(base)
        previous = end
    for match in normalized["matches"]:
        start, end = match["source_span"]
        left, right = match["canonical_span"]
        assert 0 <= start < end <= len(base)
        assert base[start:end] == match["surface"]
        assert canonical[left:right] == match["canonical_number"]
    for unsupported in normalized["unsupported"]:
        if "source_span" in unsupported:
            start, end = unsupported["source_span"]
            assert 0 <= start < end <= len(base)


@pytest.mark.parametrize("text,canonical,units", [
    ("value is 3元", "value is 3元", ["value", "is", "3", "元"]),
    ("value is 2015年", "value is 2015年", ["value", "is", "2015", "年"]),
    ("value is 3美元", "value is 3美元", ["value", "is", "3", "美", "元"]),
    ("value is 3米", "value is 3米", ["value", "is", "3", "米"]),
    ("count is 3个", "count is 3个", ["count", "is", "3", "个"]),
    ("amount is 3万元", "amount is 30000元", ["amount", "is", "30000", "元"]),
    ("value is -3元", "value is -3元", ["value", "is", "-3", "元"]),
    ("value is 3.00元", "value is 3元", ["value", "is", "3", "元"]),
    ("value is 3%", "value is 3%", ["value", "is", "3%"]),
])
def test_mixed_numeric_self_comparison_is_valid_and_preserves_full_units(text, canonical, units):
    result = metrics.transcript_metrics(text, text, "zh-en")
    assert (result["errors"], result["substitutions"], result["deletions"], result["insertions"]) == (0, 0, 0, 0)
    assert result["reference_units"] == len(units)
    assert result["reference_sequence"] == units
    assert result["normalized_reference"] == canonical
    assert result["normalized_hypothesis"] == canonical
    assert_coordinates(result["reference_normalization"])
    assert_coordinates(result["hypothesis_normalization"])


@pytest.mark.parametrize("left,right", [
    ("value is 3元", "value is 4元"),
    ("value is 2015年", "value is 2016年"),
    ("value is 3美元", "value is 4美元"),
    ("value is 3米", "value is 4米"),
    ("count is 3个", "count is 4个"),
    ("amount is 3万元", "amount is 4万元"),
    ("value is -3元", "value is 3元"),
    ("value is +3元", "value is -3元"),
])
def test_mixed_numeric_value_or_sign_change_is_one_substitution_both_directions(left, right):
    for reference, hypothesis in [(left, right), (right, left)]:
        result = metrics.transcript_metrics(reference, hypothesis, "zh-en")
        assert (result["substitutions"], result["deletions"], result["insertions"], result["errors"]) == (1, 0, 0, 1)
        assert_coordinates(result["reference_normalization"])
        assert_coordinates(result["hypothesis_normalization"])


@pytest.mark.parametrize("left,right", [
    ("value is 3元", "value is 3美元"),
    ("value is 3元", "value is 3"),
    ("value is 3米", "value is 3厘米"),
    ("value is 2015年", "value is 2015"),
    ("value is 3%", "value is 3倍"),
    ("value is 9.2%", "value is 92%"),
    ("value is 3元", "value is -3美元"),
])
def test_mixed_units_and_real_numeric_errors_are_never_equated(left, right):
    for reference, hypothesis in [(left, right), (right, left)]:
        result = metrics.transcript_metrics(reference, hypothesis, "zh-en")
        assert result["errors"] > 0
        assert result["reference_sequence"] != result["hypothesis_sequence"]
        assert_coordinates(result["reference_normalization"])
        assert_coordinates(result["hypothesis_normalization"])


def test_mixed_compatible_english_coefficient_writing_is_symmetric():
    left, right = "value is three元", "value is 3元"
    for reference, hypothesis in [(left, right), (right, left)]:
        result = metrics.transcript_metrics(reference, hypothesis, "zh-en")
        assert result["errors"] == 0
        assert result["normalized_reference"] == result["normalized_hypothesis"]
        assert_coordinates(result["reference_normalization"])
        assert_coordinates(result["hypothesis_normalization"])


@pytest.mark.parametrize("left,right", [
    ("value is 三元", "value is 3元"),
    ("value is 三美元", "value is 3美元"),
    ("value is 二零一五年", "value is 2015年"),
    ("value is 三米", "value is 3米"),
    ("amount is 三万元", "amount is 30000元"),
])
def test_preexisting_unsupported_chinese_coefficient_context_remains_literal(left, right):
    normalized = metrics.normalization_result(left, "zh-en")
    assert normalized["canonical_text"] == normalized["base_v2"]
    assert not normalized["matches"]
    assert any("ASCII alphanumeric prefix" in item["reason"] for item in normalized["unsupported"])
    for text in (left, right):
        self_result = metrics.transcript_metrics(text, text, "zh-en")
        assert self_result["errors"] == 0
        assert_coordinates(self_result["reference_normalization"])
        assert_coordinates(self_result["hypothesis_normalization"])
    for reference, hypothesis in [(left, right), (right, left)]:
        result = metrics.transcript_metrics(reference, hypothesis, "zh-en")
        assert result["errors"] > 0
        assert_coordinates(result["reference_normalization"])
        assert_coordinates(result["hypothesis_normalization"])


def test_preexisting_unsupported_literal_context_does_not_erase_real_errors():
    for reference, hypothesis in [("value is 三元", "value is 四元"),
                                  ("value is 三元", "value is 三美元")]:
        for left, right in [(reference, hypothesis), (hypothesis, reference)]:
            result = metrics.transcript_metrics(left, right, "zh-en")
            assert result["errors"] > 0
            assert_coordinates(result["reference_normalization"])
            assert_coordinates(result["hypothesis_normalization"])


def test_same_span_duplicate_percentage_does_not_duplicate_output_or_metadata():
    normalized = metrics.normalization_result("value is 3%", "zh-en")
    assert normalized["canonical_text"] == "value is 3%"
    assert len(normalized["matches"]) == 1
    assert normalized["matches"][0]["atom"]["kind"] == "percentage"
    assert_coordinates(normalized)


def test_multiple_overlaps_preserve_surrounding_text_errors_and_all_coordinates():
    reference = "甲 value is 3元 and value is 2015年 乙"
    hypothesis = "丙 value is 3元 and value is 2015年 乙"
    result = metrics.transcript_metrics(reference, hypothesis, "zh-en")
    assert (result["substitutions"], result["deletions"], result["insertions"]) == (1, 0, 0)
    assert_coordinates(result["reference_normalization"])
    assert_coordinates(result["hypothesis_normalization"])


@pytest.mark.parametrize("hypothesis,verdict", [("value is 3元", "preserved"), ("value is 4元", "introduced_critical_error")])
def test_full_mixed_number_and_unit_are_protected_by_critical_span(hypothesis, verdict):
    baseline = {"id": "synthetic-mer-critical", "reference": "value is 3元", "hypothesis": "value is 3元",
        "language": "zh-en", "split": "development", "data_identity": {"synthetic": True}}
    candidate = {**baseline, "hypothesis": hypothesis}
    annotation = critical.make_annotation(baseline, 2, 4, "number")
    result = critical.evaluate(annotation, baseline, candidate)
    assert result["diagnostic_verdict"] == verdict
    assert result["formal_gate_accepted"] is None
    assert annotation["canonical_reference_span"] == [9, 11]


def test_standard_mer_control_still_has_one_substitution_over_six_units():
    result = metrics.transcript_metrics("我用Python写代码", "我用Java写代码", "zh-en")
    assert (result["substitutions"], result["deletions"], result["insertions"], result["reference_units"]) == (1, 0, 0, 6)
    assert_coordinates(result["reference_normalization"])
    assert_coordinates(result["hypothesis_normalization"])


def real_candidates(text):
    analyses = [(language, numeric.normalize(text, language, base_profile="mixed")) for language in ("zh", "en")]
    base = analyses[0][1]["base_v2"]
    assert all(analysis["base_v2"] == base for _, analysis in analyses)
    return base, [{**candidate, "grammar_language": language,
        "canonical_number": normalization.number_text(candidate["atom"], "zh-en", language)}
        for language, analysis in analyses for candidate in analysis["matches"]]


@pytest.mark.parametrize("text,value", [
    ("value is 3元", "3"),
    ("amount is 3万元", "30000"),
    ("amount is 9.65亿元", "965000000"),
    ("value is -3元", "-3"),
    ("value is +3元", "3"),
    ("value is -0元", "-0"),
    ("value is 2015年", "2015"),
])
def test_containment_requires_a_proven_complete_coefficient_and_keeps_full_semantics(text, value):
    base, numbers = real_candidates(text)
    assert len(numbers) >= 2
    resolved = normalization.resolve_numeric_candidates(base, numbers)
    assert len(resolved["accepted"]) == 1
    assert not resolved["literal"]
    assert not resolved["unsupported"]
    complete = resolved["accepted"][0]
    assert complete["atom"]["value"] == value
    assert complete["atom"]["unit"]
    assert complete["source_span"][1] == len(base)
    assert resolved["resolutions"]


def test_same_span_different_semantics_are_not_deduplicated_or_resolved_by_order():
    base, numbers = real_candidates("value is 3%")
    assert len(numbers) == 2 and numbers[0]["source_span"] == numbers[1]["source_span"]
    conflicting = deepcopy(numbers[1])
    conflicting["atom"] = {**conflicting["atom"], "value": "4"}
    conflicting["canonical_number"] = "4%"
    for candidates in ([numbers[0], conflicting], [conflicting, numbers[0]]):
        result = normalization.resolve_numeric_candidates(base, candidates)
        assert not result["accepted"]
        assert len(result["literal"]) == 1
        assert result["literal"][0]["source_span"] == numbers[0]["source_span"]
        assert result["unsupported"]


def test_a_longer_candidate_with_incompatible_value_does_not_silently_win():
    base, numbers = real_candidates("value is 3元")
    conflicting = deepcopy(numbers)
    longer = max(conflicting, key=lambda value: value["source_span"][1])
    longer["atom"] = {**longer["atom"], "value": "4"}
    longer["canonical_number"] = "4元"
    result = normalization.resolve_numeric_candidates(base, conflicting)
    assert not result["accepted"]
    assert result["literal"][0]["source_span"] == longer["source_span"]
    assert result["unsupported"]


def test_crossing_candidates_form_one_local_conflict_component():
    base = "甲1234乙"
    candidates = []
    for start, end in ((1, 3), (2, 4), (3, 5)):
        surface = base[start:end]
        candidates.append({"source_span": [start, end], "surface": surface,
            "atom": {"type": "number", "kind": "scalar", "unit": "", "value": surface},
            "parse_basis": {"negative_zero": False, "scale": 1, "coefficient_surface": surface},
            "grammar_language": "en", "canonical_number": surface})
    result = normalization.resolve_numeric_candidates(base, candidates)
    assert not result["accepted"]
    assert len(result["literal"]) == 1
    assert result["literal"][0]["source_span"] == [1, 5]
    assert result["unsupported"]


def test_natural_incompatible_decimal_candidates_are_retained_locally_without_exception():
    reference = "甲 溢价率三点3% 乙"
    normalized = metrics.normalization_result(reference, "zh-en")
    assert normalized["canonical_text"] == "甲溢价率三点3%乙"
    assert normalized["unsupported"]
    assert not normalized["matches"]
    assert_coordinates(normalized)
    assert metrics.transcript_metrics(reference, reference, "zh-en")["errors"] == 0
    changed = "丙 溢价率三点3% 乙"
    measured = metrics.transcript_metrics(reference, changed, "zh-en")
    assert (measured["substitutions"], measured["deletions"], measured["insertions"]) == (1, 0, 0)
    assert_coordinates(measured["reference_normalization"])
    assert_coordinates(measured["hypothesis_normalization"])


def test_true_conflict_fallback_does_not_erase_value_or_unit_changes():
    for left, right in [("溢价率三点3%", "溢价率四点3%"),
                        ("溢价率三点3%", "溢价率三点3倍")]:
        for reference, hypothesis in [(left, right), (right, left)]:
            result = metrics.transcript_metrics(reference, hypothesis, "zh-en")
            assert result["errors"] > 0
            assert_coordinates(result["reference_normalization"])
            assert_coordinates(result["hypothesis_normalization"])
