from fractions import Fraction
import json
from pathlib import Path

import pytest

from llm_quant.glmasr_nano import numeric_equivalence as numeric

CASES = json.loads(Path(__file__).with_name("glmasr_numeric_v3_cases.json").read_bytes())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_policy_case(case):
    left = numeric.normalize(case["a"], case["language"])
    right = numeric.normalize(case["b"], case["language"])
    assert (left["unit_keys"] == right["unit_keys"]) is case["equal"]
    assert (right["unit_keys"] == left["unit_keys"]) is case["equal"]


@pytest.mark.parametrize("text,value", [
    ("百分之三点三五", Fraction(335, 100)),
    ("九点六五亿元", Fraction(965000000)),
    ("四千亿元", Fraction(400000000000)),
    ("一亿零三万元", Fraction(100030000)),
    ("负零点零零零一元", Fraction(-1, 10000)),
    ("数值为0.123456789012345678901234567890123456789", Fraction(123456789012345678901234567890123456789, 10 ** 39)),
])
def test_independent_exact_value(text, value):
    result = numeric.normalize(text, "zh")
    assert len(result["matches"]) == 1
    atom = result["matches"][0]["atom"]
    assert Fraction(atom["value"]) == value
    assert result["matches"][0]["parse_basis"]["numerator"] == value.numerator
    assert result["matches"][0]["parse_basis"]["denominator"] == value.denominator


def test_arbitrary_precision_last_digit_is_not_epsilon_equal():
    prefix = "0." + "0" * 80
    left = numeric.normalize("数值为" + prefix + "1", "zh")
    right = numeric.normalize("数值为" + prefix + "2", "zh")
    assert len(left["matches"]) == len(right["matches"]) == 1
    assert left["unit_keys"] != right["unit_keys"]


@pytest.mark.parametrize("text,language", [
    ("溢价率百分之三点三五", "zh"),
    ("三湘股份以九点六五亿元拍下该地块", "zh"),
    ("甲3、4乙", "zh"),
    ("value is three point five yuan", "en"),
    ("one of them has three books", "en"),
])
def test_trace_units_are_semantic_and_positions_separate(text, language):
    result = numeric.normalize(text, language)
    assert len(result["units"]) == len(result["unit_keys"]) == len(result["unit_source_spans"])
    previous = 0
    for unit, key, span in zip(result["units"], result["unit_keys"], result["unit_source_spans"]):
        assert json.loads(key) == unit
        assert set(unit).isdisjoint({"source_span", "raw_span", "surface"})
        assert previous <= span[0] < span[1] <= len(result["base_v2"])
        previous = span[1]
    assert numeric.normalize(text, language) == result


def test_opaque_is_local_and_preserves_nonnumeric_error_granularity():
    result = numeric.normalize("甲3、4乙", "zh")
    assert [unit["type"] for unit in result["units"]] == ["text", "opaque", "text"]
    assert result["units"][0] == {"type": "text", "value": "甲"}
    assert result["units"][2] == {"type": "text", "value": "乙"}
    assert result["unsupported"][0]["raw_span"] == [1, 4]
    assert result["unsupported"][0]["source_span"] == [1, 3]


@pytest.mark.parametrize("text", ["编号三元", "二零一五年一月五日", "3-4元", "03元", "一百一元"])
def test_rejected_fragment_is_never_partially_numeric(text):
    result = numeric.normalize(text, "zh")
    assert not result["matches"]
    assert result["unsupported"]


def test_year_and_duration_context_are_part_of_the_type():
    calendar = numeric.normalize("二零一五年", "zh")["matches"][0]["atom"]
    duration = numeric.normalize("持续二零一五年", "zh")["matches"][0]["atom"]
    assert calendar["kind"] == "calendar_year"
    assert duration["kind"] == "quantity" and duration["unit"] == "year_duration"
    cardinal = numeric.normalize("二千零一十五年", "zh")["matches"][0]
    assert cardinal["atom"]["kind"] == "calendar_year" and cardinal["parse_basis"]["year_context"] is True
    assert cardinal["parse_basis"]["digit_by_digit_year"] is False


def test_english_pound_does_not_guess_currency():
    atom = numeric.normalize("three pounds", "en")["matches"][0]["atom"]
    assert atom["kind"] == "quantity" and atom["unit"] == "pounds_unspecified"


def test_english_dollar_does_not_guess_national_currency():
    atom = numeric.normalize("three dollars", "en")["matches"][0]["atom"]
    assert atom["unit"] == "dollars_unspecified"


@pytest.mark.parametrize("text", [None, 3, ["三"]])
def test_transcript_types_are_rejected(text):
    with pytest.raises(TypeError, match="transcript must be a string"):
        numeric.normalize(text, "zh")


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError, match="unsupported numeric-equivalence language"):
        numeric.normalize("3", "de")


@pytest.mark.parametrize("left,right", [
    ("三元股份", "3元股份"),
    ("参观三元股份", "参观3元股份"),
    ("名称为三元股份", "名称为3元股份"),
    ("以三元股份为例", "以3元股份为例"),
    ("金额为三元股份", "金额为3元股份"),
    ("三人行公司", "3人行公司"),
    ("三人成虎", "3人成虎"),
    ("三元投资公司", "3元投资公司"),
    ("名称为三元投资公司", "名称为3元投资公司"),
    ("3、-4", "3-4"),
    ("3、+4", "3+4"),
    ("３、－４", "3-4"),
    ("3元、-4元", "3元-4元"),
    ("3%、-4%", "3%-4%"),
    ("数值为3..35", "数值为3.35"),
    ("数值为３．．３５", "数值为3.35"),
    ("数值为3.35.元", "数值为3.35元"),
])
def test_r1_does_not_equate_lexical_quantities_or_erased_numeric_syntax(left, right):
    assert numeric.normalize(left, "zh")["unit_keys"] != numeric.normalize(right, "zh")["unit_keys"]


@pytest.mark.parametrize("text", ["甲3、-4乙", "甲3元、-4元乙", "甲3..35乙"])
def test_r1_raw_barriers_stay_local(text):
    result = numeric.normalize(text, "zh")
    assert [unit["type"] for unit in result["units"]] == ["text", "opaque", "text"]
    assert result["units"][0]["value"] == "甲" and result["units"][-1]["value"] == "乙"


@pytest.mark.parametrize("left,right", [
    ("三 元", "3元"),
    ("九 点 六五 亿元", "9.65亿元"),
    ("溢价率 百分之 九 点 二", "溢价率9.2%"),
])
def test_r1_keeps_chinese_transcript_word_segmentation_compatible(left, right):
    assert numeric.normalize(left, "zh")["unit_keys"] == numeric.normalize(right, "zh")["unit_keys"]


@pytest.mark.parametrize("left,right,language", [
    ("在二零一五年全国成交", "在2015年全国成交", "zh"),
    ("六万平方米的住宅", "60000平方米的住宅", "zh"),
    ("成交量为七万平方米", "成交量为70000平方米", "zh"),
    ("全年七万平方米", "全年70000平方米", "zh"),
    ("八点五折房贷优惠政策", "8.5折房贷优惠政策", "zh"),
    ("七折房贷概率较小", "7折房贷概率较小", "zh"),
    ("八折利率附加条件", "8折利率附加条件", "zh"),
    ("二套房首付七成的制约", "2套房首付7成的制约", "zh"),
    ("八宗地块以及其他交易", "8宗地块以及其他交易", "zh"),
    ("利率九折已是较大优惠", "利率9折已是较大优惠", "zh"),
    ("出台七折利率的文件", "出台7折利率的文件", "zh"),
    ("3 dollars, -4 dollars", "3 DOLLARS, -4 DOLLARS", "en"),
    ("3 percent, -4 percent", "3 PERCENT, -4 PERCENT", "en"),
])
def test_r1_preserves_supported_quantity_and_ascii_case_grammar(left, right, language):
    assert numeric.normalize(left, language)["unit_keys"] == numeric.normalize(right, language)["unit_keys"]


@pytest.mark.parametrize("left,right", [("名称为三元", "名称为3元"), ("品牌名是三本", "品牌名是3本")])
def test_r1_explicit_entity_field_is_not_a_quantity_field(left, right):
    assert numeric.normalize(left, "zh")["unit_keys"] != numeric.normalize(right, "zh")["unit_keys"]
