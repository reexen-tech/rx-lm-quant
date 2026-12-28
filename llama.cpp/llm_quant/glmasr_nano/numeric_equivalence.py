"""Finite exact numeric equivalence with typed units and independently derived traces."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from . import metrics as v2

POLICY_PATH = Path(__file__).with_name("normalization_v3.json")
POLICY_BYTES = POLICY_PATH.read_bytes()
POLICY = json.loads(POLICY_BYTES)
POLICY_SHA256 = hashlib.sha256(POLICY_BYTES).hexdigest()
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
NORMALIZATION_VERSION = POLICY["normalization"]
UNIT_VERSION = POLICY["unit_version"]
RAW_NORMALIZATION_VERSION = v2.RAW_NORMALIZATION_VERSION

DIGITS = dict(zip("零〇一二两三四五六七八九", [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
ZH_CHARS = "0-9零〇一二两三四五六七八九十百千万亿点."
ZH_RUN = re.compile(r"(?:[正负+\-]?百分之[正负+\-]?|[正负+\-]?)[" + ZH_CHARS + r"]+")
SMALL = {"十": 10, "百": 100, "千": 1000}
SCALES = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000, "万亿": 1000000000000,
          "hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
EN_SMALL = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
EN_TENS = {word: value for word, value in zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))}
EN_NUMBER_WORDS = set(EN_SMALL) | set(EN_TENS) | {"hundred", "thousand", "million", "billion", "and", "point"}
EN_WORD = r"(?:" + "|".join(sorted(EN_NUMBER_WORDS, key=len, reverse=True)) + r"|\d+(?:\.\d+)?|\.\d+)"
EN_RUN = re.compile(r"(?<![\w])(?:(?:minus|negative|plus|positive)\s+|[+\-])?" + EN_WORD + r"(?:\s+" + EN_WORD + r")*(?![\w])")
EN_RUN_MIXED = re.compile(EN_RUN.pattern.replace(r"[\w]", r"[A-Za-z0-9_]"))

# Unit names are explicit; physical conversion and colloquial currency guesses are absent.
ZH_UNITS = {
    "个百分点": ("percentage_point", "percentage_point"), "百分点": ("percentage_point", "percentage_point"),
    "%": ("percentage", "percent"), "倍": ("multiplier", "倍"), "折": ("discount", "折"), "成": ("share_tenth", "成"),
    "美元": ("currency", "USD"), "欧元": ("currency", "EUR"), "英镑": ("currency", "GBP"), "元": ("currency", "yuan"),
    "平方厘米": ("quantity", "平方厘米"), "平方米": ("quantity", "平方米"), "厘米": ("quantity", "厘米"),
    "毫米": ("quantity", "毫米"), "千米": ("quantity", "千米"), "公里": ("quantity", "公里"), "米": ("quantity", "米"),
    "公斤": ("quantity", "公斤"), "千克": ("quantity", "千克"), "克": ("quantity", "克"), "吨": ("quantity", "吨"),
    "个月": ("quantity", "month_duration"), "小时": ("quantity", "小时"), "分钟": ("quantity", "分钟"),
    "秒": ("quantity", "秒"), "天": ("quantity", "天"), "年": ("quantity", "year_duration"),
    "季度": ("quantity", "季度"), "个": ("quantity", "个"), "条": ("quantity", "条"), "宗": ("quantity", "宗"),
    "区": ("quantity", "区"), "套": ("quantity", "套"), "名": ("quantity", "名"), "人": ("quantity", "人"),
    "次": ("quantity", "次"), "件": ("quantity", "件"), "本": ("quantity", "本"), "只": ("quantity", "只"),
}
EN_UNITS = {
    "%": ("percentage", "percent"), "percent": ("percentage", "percent"), "per cent": ("percentage", "percent"),
    "percentage point": ("percentage_point", "percentage_point"), "percentage points": ("percentage_point", "percentage_point"),
    "times": ("multiplier", "times"), "yuan": ("currency", "yuan"), "dollar": ("currency", "dollar_unspecified"), "dollars": ("currency", "dollars_unspecified"),
    "euro": ("currency", "euro"), "euros": ("currency", "euros"), "pound": ("quantity", "pound_unspecified"), "pounds": ("quantity", "pounds_unspecified"),
}
for _singular in ["year", "month", "day", "hour", "minute", "second", "meter", "centimeter", "kilometer", "gram", "kilogram", "book", "person"]:
    EN_UNITS[_singular] = ("quantity", _singular)
    EN_UNITS[_singular + "s"] = ("quantity", _singular + "s")
EN_UNITS["people"] = ("quantity", "people")


def _key(unit):
    return json.dumps(unit, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _zh_integer_text(value):
    if value == 0:
        return "零"
    groups = []
    while value:
        groups.append(value % 10000)
        value //= 10000
    output = ""
    skipped = False
    names = "零一二三四五六七八九"
    for group_index in range(len(groups) - 1, -1, -1):
        group = groups[group_index]
        if group == 0:
            skipped = True
            continue
        if output and (skipped or group < 1000):
            output += "零"
        section = ""
        zero = False
        for position, unit in [(1000, "千"), (100, "百"), (10, "十"), (1, "")]:
            digit, group = divmod(group, position)
            if digit:
                if zero:
                    section += "零"
                section += names[digit] + unit
                zero = False
            elif section and group:
                zero = True
        if not output and section.startswith("一十"):
            section = section[1:]
        output += section + ["", "万", "亿", "万亿"][group_index]
        skipped = False
    return output


def _zh_integer(text, *, year=False):
    normalized = text.replace("两", "二").replace("〇", "零")
    if year and len(normalized) == 4 and all(char in DIGITS for char in normalized):
        value = int("".join(str(DIGITS[char]) for char in normalized))
        if 1000 <= value <= 9999:
            return value
        raise ValueError("four-digit year outside finite calendar range")
    if not normalized or any(char not in DIGITS and char not in "十百千万亿" for char in normalized):
        raise ValueError("unsupported Chinese integer syntax")
    total, section, pending = 0, 0, 0
    for index, char in enumerate(normalized):
        if char in DIGITS:
            pending = DIGITS[char]
        elif char in SMALL:
            coefficient = pending or (1 if index == 0 and char == "十" else 0)
            section += coefficient * SMALL[char]
            pending = 0
        elif char == "万":
            total += (section + pending) * 10000
            section, pending = 0, 0
        else:
            total = (total + section + pending) * 100000000
            section, pending = 0, 0
    value = total + section + pending
    if value >= 10 ** 16 or _zh_integer_text(value) != normalized:
        raise ValueError("noncanonical or ambiguous Chinese integer")
    return value


def _arabic(text):
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?|\.[0-9]+", text):
        raise ValueError("unsupported Arabic syntax or leading zeros")
    integer, separator, decimal = text.partition(".")
    if separator:
        return Fraction(int((integer or "0") + decimal), 10 ** len(decimal))
    return Fraction(int(integer))


def _english_small(words):
    if not words:
        raise ValueError("missing English coefficient")
    if "hundred" in words:
        if words.count("hundred") != 1 or words.index("hundred") != 1 or words[0] not in EN_SMALL or not 1 <= EN_SMALL[words[0]] <= 9:
            raise ValueError("unsupported English hundred grammar")
        result = EN_SMALL[words[0]] * 100
        rest = words[2:]
        if rest[:1] == ["and"]:
            rest = rest[1:]
            if not rest:
                raise ValueError("incomplete English and")
        return result + (_english_small(rest) if rest else 0)
    if len(words) == 1 and words[0] in EN_SMALL:
        return EN_SMALL[words[0]]
    if words[0] in EN_TENS and (len(words) == 1 or len(words) == 2 and words[1] in EN_SMALL and 1 <= EN_SMALL[words[1]] <= 9):
        return EN_TENS[words[0]] + (EN_SMALL[words[1]] if len(words) == 2 else 0)
    raise ValueError("unsupported English cardinal grammar")


def _english_integer(words):
    total, previous = 0, 10 ** 12
    rest = list(words)
    for index, word in enumerate(words):
        if word not in {"thousand", "million", "billion"}:
            continue
        scale = SCALES[word]
        if scale >= previous:
            raise ValueError("English magnitudes are not strictly descending")
        offset = len(words) - len(rest)
        group = rest[:index - offset]
        coefficient = _english_small(group)
        if coefficient == 0:
            raise ValueError("zero English magnitude coefficient")
        total += coefficient * scale
        rest = rest[index - offset + 1:]
        previous = scale
    if rest[:1] == ["and"] and total:
        rest = rest[1:]
        if not rest:
            raise ValueError("incomplete English and")
    return total + (_english_small(rest) if rest else 0)


def _body(text, language, *, year=False):
    sign = 1
    original = text
    for marker in ["negative ", "positive ", "minus ", "plus ", "负", "正", "-", "+"]:
        if text.startswith(marker):
            sign = -1 if marker in {"negative ", "minus ", "负", "-"} else 1
            text = text[len(marker):]
            break
    if not text:
        raise ValueError("missing numeric coefficient")
    scale = 1
    # A decimal or Arabic coefficient may carry one explicit magnitude suffix.
    for suffix in sorted(SCALES, key=len, reverse=True):
        if text.endswith(suffix) and text != suffix:
            coefficient = text[:-len(suffix)].strip()
            if re.search(r"[0-9.]", coefficient) or "点" in coefficient or " point " in coefficient:
                scale, text = SCALES[suffix], coefficient
                break
    if re.fullmatch(r"[0-9.]+", text):
        value, grammar = _arabic(text), "arabic-decimal"
    elif "点" in text:
        if text.count("点") != 1:
            raise ValueError("multiple Chinese decimal points")
        integer, decimal = text.split("点")
        if not decimal or any(char not in DIGITS and char not in "0123456789" for char in decimal):
            raise ValueError("Chinese decimal requires individual digits")
        digits = "".join(str(DIGITS[char]) if char in DIGITS else char for char in decimal)
        value = Fraction(_zh_integer(integer)) + Fraction(int(digits), 10 ** len(digits))
        grammar = "chinese-decimal"
    elif all(char in DIGITS or char in "十百千万亿" for char in text):
        value, grammar = Fraction(_zh_integer(text, year=year)), "chinese-calendar-digits" if year else "chinese-cardinal"
    elif language == "en":
        words = text.split()
        if words.count("point") == 1:
            at = words.index("point")
            decimal = words[at + 1:]
            if not decimal or any(word not in EN_SMALL or EN_SMALL[word] > 9 for word in decimal):
                raise ValueError("English decimal requires individual digit words")
            digits = "".join(str(EN_SMALL[word]) for word in decimal)
            value = Fraction(_english_integer(words[:at])) + Fraction(int(digits), 10 ** len(digits))
            grammar = "english-decimal"
        else:
            value, grammar = Fraction(_english_integer(words)), "english-cardinal"
    else:
        raise ValueError("unsupported numeric coefficient")
    value *= sign * scale
    negative_zero = sign < 0 and value == 0
    canonical = "-0" if negative_zero else str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    return canonical, {"grammar": grammar, "coefficient_surface": original, "scale": scale,
                       "numerator": value.numerator, "denominator": value.denominator, "negative_zero": negative_zero}


def _mapped(text):
    fullwidth = v2.POLICY["mapping"]["fullwidth_ascii"]
    mapping = v2.POLICY["mapping"]["characters"]
    return unicodedata.normalize("NFC", "".join(chr(ord(char) - fullwidth["subtract"])
        if fullwidth["first"] <= ord(char) <= fullwidth["last"] else mapping.get(char, char) for char in text))


def _is_han(char):
    value = ord(char)
    return 0x3400 <= value <= 0x4DBF or 0x4E00 <= value <= 0x9FFF or 0xF900 <= value <= 0xFAFF or 0x20000 <= value <= 0x323AF


def _base_text(text, language, base_profile=None):
    if base_profile is None:
        return v2.normalize(text, language)
    if base_profile != "mixed":
        raise ValueError("unsupported numeric base profile")
    base = v2.normalize(text, "en")
    return "".join(char for index, char in enumerate(base) if not (char.isspace() and
        (index and _is_han(base[index - 1]) or index + 1 < len(base) and _is_han(base[index + 1]))))


def _raw_barriers(text, base, language, base_profile=None):
    numeric = r"[0-9０-９零〇一二两三四五六七八九十百千万亿点.．]"
    sign = r"(?:[正负+\-＋－−﹣]\s*)?"
    unit_names = ZH_UNITS if language == "zh" else EN_UNITS
    unit = r"(?:" + "|".join(re.escape(value) for value in sorted(unit_names, key=len, reverse=True)) + r"|％)"
    token = sign + numeric + r"+(?:\s*" + unit + r")?"
    spaced_token = sign + r"[0-9０-９.．]+(?:\s*" + unit + r")?"
    pattern = re.compile(
        r"(?P<list>" + token + r"(?:\s*[,，、;；]\s*" + token + r")+)"
        r"|(?P<spacing>" + spaced_token + r"(?:\s+" + spaced_token + r")+)"
        r"|(?P<malformed>" + numeric + r"+[.．]{2,}" + numeric + r"+|" + numeric + r"+[.．]" + unit + r")",
        re.IGNORECASE)
    result = []
    for found in pattern.finditer(text):
        raw = found.group()
        piece = _base_text(raw, language, base_profile)
        end = len(_base_text(text[:found.end()], language, base_profile))
        start = end - len(piece)
        if not piece or base[start:end] != piece:
            raise ValueError("raw numeric barrier does not map exactly into base_v2")
        # Existing numeric punctuation already preserved by v2 needs no extra opaque unit.
        mapped = re.sub(r"\s+", " ", _mapped(raw))
        if language == "en" or base_profile == "mixed":
            mapped = "".join(chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in mapped)
        if mapped.replace(" ", "") == piece and found.lastgroup != "spacing":
            continue
        result.append({"source_span": [start, end], "raw_span": [found.start(), found.end()],
            "surface": raw, "mapped_surface": mapped,
            "reason": "raw numeric " + found.lastgroup + " barrier preserved before v2 deletion"})
    return result


def _blocked(base, language):
    run = r"[0-9零〇一二两三四五六七八九十百千万亿点.]+"
    unit = r"(?:%|元|米|倍|折|成)?"
    patterns = [
        (run + r"年" + run + r"月(?:" + run + r"[日号])?", "calendar date is outside finite grammar"),
        (run + r"月(?:" + run + r"[日号]?)?", "month/date context is ambiguous"),
        (run + r"[日号]", "day/identifier context is ambiguous"),
        (run + unit + r"(?:到|至|~|～|—|–|/|:|,|-)[+\-]?" + run + unit, "range, ratio, grouping or list is outside finite grammar"),
        (r"[0-9]+\.[0-9]+\.[0-9]+", "dotted date/version is outside finite grammar"),
        (r"[0-9]+(?:\.[0-9]+)?[eE][+\-]?[0-9]+", "scientific notation is outside finite grammar"),
        (r"(?:编号|号码|电话|手机|序号|邮编|账户|身份证|型号|编码|代码|房号|门牌)[:：#]?" + run + r"[A-Za-z0-9./_\-]*", "identifier context is not a scalar"),
        (r"[A-Za-z][A-Za-z0-9]*[-_][0-9][A-Za-z0-9./_\-]*", "alphanumeric identifier is not a scalar"),
    ]
    patterns.append((r"\b(?:number|id|phone|telephone|code|serial|account|model|postcode)\s*[:#]?\s*" + run + r"[A-Za-z0-9./_\-]*", "identifier context is not a scalar"))
    result = []
    for expression, reason in patterns:
        for found in re.finditer(expression, base):
            result.append({"source_span": [found.start(), found.end()], "surface": found.group(), "reason": reason})
    return result


def _suffix(base, start, end, language, base_profile=None):
    units = ZH_UNITS if language == "zh" else EN_UNITS
    for surface in sorted(units, key=len, reverse=True):
        separator = "" if language == "zh" or surface == "%" else " "
        if base.startswith(separator + surface, end):
            stop = end + len(separator) + len(surface)
            if language == "en" and stop < len(base) and base[stop].isalnum() and not (base_profile == "mixed" and _is_han(base[stop])):
                continue
            end = stop
            break
    full = base[start:end]
    for surface in sorted(units, key=len, reverse=True):
        if full.endswith(surface):
            body = full[:-len(surface)].rstrip()
            if body:
                return end, body, units[surface], surface
    return end, full, None, ""


def _zh_quantity_context(base, start, end, kind, unit):
    """Accept finite quantity grammar; a unit-shaped lexical prefix is insufficient."""
    left, right = base[:start], base[end:]
    if re.search(r"(?:名称|名字|姓名|公司名|品牌名)(?:为|是|叫|叫做)?$", left):
        return None
    if kind == "percentage":
        return "explicit-percentage"
    if start == 0 and not right:
        return "isolated-complete-quantity"
    if kind == "calendar_year":
        return "explicit-calendar-year"
    quantity_prefix = re.search(
        r"(?:(?:数值|数量|金额|总金额|总额|价格|楼面价|楼板价|成交价|售价|报价|单价|费用|成本|时长|首付|首付款|成交量|交易量|总量|面积|长度|距离|重量|体积|容量|人数|利率|汇率|税率)"
        r"(?:为|是|达到|等于)?|出价|花费|支付|投入|持续|历时|长达|经过|超过|不少于|不超过|至少|至多|增长|增加|减少|下降|达到|等于)$", left)
    if not right:
        return "complete-unit-at-phrase-end"
    continuation = r"(?:今年|去年|明年|本年|已经|已|将|共有|总|分别|合计|以上|以下|以内|以外|左右|之前|之后|以来|以前|以后|开始|结束|以及|及|和|与|首付|附加|较|更|的|之内|之外)"
    if right.startswith(("的", "之内", "之外")):
        return "explicit-quantity-structural-linker"

    def noun_phrase(expression):
        match = re.match(expression, right)
        return match is not None and (match.end() == len(right) or re.match(continuation, right[match.end():]))

    if unit == "个" and noun_phrase(r"(?:一线城市|二线城市|三线城市|城市|国家|地区|项目|样本|文件|对象|问题|任务|订单|公司)"):
        return "finite-count-classifier-and-noun"
    if unit == "套" and noun_phrase(r"(?:房屋|住宅|住房|房|设备|工具|系统|家具)"):
        return "finite-count-classifier-and-noun"
    if unit == "宗" and noun_phrase(r"(?:地块|土地|交易|案件)"):
        return "finite-count-classifier-and-noun"
    if unit in {"year", "year_duration", "month_duration", "季度"}:
        if re.match(r"(?:上半年|下半年|年初|年末|年底|期间|至今)|" + continuation, right) or (kind == "calendar_year" and right.startswith("的")):
            return "finite-calendar-or-duration-continuation"
    if kind == "currency":
        predicate = re.match(r"(?:拍下|成交|购得|买入|卖出|出售|购入|购买|兑换|支付|缴纳|投资|投入|用于|用来)", right)
        if predicate and (predicate.end() == len(right) or re.match(r"(?:该|这|那|了)", right[predicate.end():])):
            return "finite-amount-predicate-and-object-boundary"
        if quantity_prefix and noun_phrase(r"(?:现金|人民币|钱|整)"):
            return "finite-amount-prefix-and-continuation"
    if unit == "折" and noun_phrase(r"(?:房贷|贷款|商品|服务|优惠|折扣|利率)(?:优惠|折扣|利率|概率)?(?:政策|价格|活动|方案)?"):
        return "finite-discount-noun"
    if quantity_prefix and re.match(continuation, right):
        return "finite-quantity-prefix-and-continuation"
    return None


def normalize(text, language, *, base_profile=None):
    if type(text) is not str:
        raise TypeError("transcript must be a string")
    if language not in {"zh", "en"}:
        raise ValueError("unsupported numeric-equivalence language: " + str(language))
    base = _base_text(text, language, base_profile)
    opaque = _raw_barriers(text, base, language, base_profile)
    unsupported = [{**record, "preserved": True} for record in opaque]
    blocked = _blocked(base, language)
    unsupported.extend({**record, "preserved": True} for record in blocked)
    matches, replacements = [], [(record["source_span"][0], record["source_span"][1],
        {"type": "opaque", "value": record["mapped_surface"]}) for record in opaque]
    pattern = ZH_RUN if language == "zh" else EN_RUN_MIXED if base_profile == "mixed" else EN_RUN
    consumed = -1
    for found in pattern.finditer(base):
        start, end = found.span()
        if start < consumed or any(start < right and end > left for left, right, _ in replacements):
            continue
        end, body, semantic_unit, unit_surface = _suffix(base, start, end, language, base_profile)
        if any(start < record["source_span"][1] and end > record["source_span"][0] for record in blocked):
            consumed = end
            continue
        surface = base[start:end]
        prefix_percent = False
        if language == "zh" and "百分之" in body:
            before, body = body.split("百分之", 1)
            body = before + body
            prefix_percent = True
            if semantic_unit is not None:
                unsupported.append({"source_span": [start, end], "surface": surface,
                    "reason": "conflicting explicit percentage and trailing unit", "preserved": True})
                consumed = end
                continue
            semantic_unit = ("percentage", "percent")
        digit_year = semantic_unit == ("quantity", "year_duration") and re.fullmatch(r"[0-9零〇一二两三四五六七八九]{4}", body) is not None
        duration_context = re.search(r"(?:持续|经历|过去|长达|历时|经过)$", base[:start]) is not None
        year = digit_year
        scalar_prefix = re.search(r"(?:数值|数量|金额|价格|总额|达到|等于|价为|值为|为)$", base[:start]) if language == "zh" else re.search(r"\b(?:value|count|amount|equals|is|has)\s+$", base[:start])
        right_boundary = end == len(base) or (language == "en" and (base[end].isspace() or base_profile == "mixed" and _is_han(base[end])))
        isolated = start == 0 and end == len(base)
        def word_character(char):
            return char.isalnum() and not (base_profile == "mixed" and _is_han(char))

        if language == "en" and (start and word_character(base[start - 1]) or end < len(base) and word_character(base[end])):
            semantic_unit = None
            scalar_prefix = None
            isolated = False
        if semantic_unit is None and not isolated and not (scalar_prefix and right_boundary):
            unsupported.append({"source_span": [start, end], "surface": surface,
                "reason": "no explicit supported numeric context", "preserved": True})
            consumed = end
            continue
        if semantic_unit is None and not scalar_prefix and re.fullmatch(r"[+\-]?[0-9]{5,}", body):
            unsupported.append({"source_span": [start, end], "surface": surface,
                "reason": "long untyped digit string needs an explicit scalar or unit context", "preserved": True})
            consumed = end
            continue
        if start and base[start - 1].isascii() and base[start - 1].isalnum() and language == "zh":
            unsupported.append({"source_span": [start, end], "surface": surface,
                "reason": "ASCII alphanumeric prefix is not a numeric boundary", "preserved": True})
            consumed = end
            continue
        try:
            value, basis = _body(body, language, year=year)
        except ValueError as error:
            unsupported.append({"source_span": [start, end], "surface": surface, "reason": str(error), "preserved": True})
            consumed = end
            continue
        kind, unit = semantic_unit or ("scalar", "")
        if year:
            if not 1000 <= int(Fraction(value)) <= 9999:
                unsupported.append({"source_span": [start, end], "surface": surface, "reason": "four-digit year outside finite calendar range", "preserved": True})
                consumed = end
                continue
            kind, unit = ("quantity", "year_duration") if duration_context else ("calendar_year", "year")
        elif semantic_unit == ("quantity", "year_duration") and Fraction(value).denominator == 1 and 1000 <= Fraction(value) <= 9999 and not duration_context:
            kind, unit = "calendar_year", "year"
        elif language == "zh" and base[:start].endswith("第") and kind == "quantity":
            kind = "ordinal"
        quantity_context = None
        if language == "zh" and semantic_unit is not None:
            quantity_context = _zh_quantity_context(base, start, end, kind, unit)
            if quantity_context is None:
                unsupported.append({"source_span": [start, end], "surface": surface,
                    "reason": "unit-shaped fragment lacks a finite Chinese quantity context", "preserved": True})
                consumed = end
                continue
        atom = {"type": "number", "kind": kind, "value": value, "unit": unit}
        replacements.append((start, end, atom))
        matches.append({"source_span": [start, end], "surface": surface, "atom": atom,
            "parse_basis": {**basis, "unit_surface": unit_surface, "prefix_percent": prefix_percent,
                "year_context": kind == "calendar_year", "digit_by_digit_year": bool(digit_year),
                "duration_context": duration_context,
                "quantity_context": quantity_context,
                "scalar_context": "isolated" if isolated else "explicit-unit" if semantic_unit else "finite-prefix"}})
        consumed = end
    replacements.sort(key=lambda item: item[0])
    units, spans, display_parts = [], [], []

    def append_text(left, right):
        expression = r"." if language == "zh" else r"\S+"
        for found in re.finditer(expression, base[left:right], re.DOTALL):
            value = found.group()
            units.append({"type": "text", "value": value})
            spans.append([left + found.start(), left + found.end()])
            display_parts.append(value)

    position = 0
    for start, end, atom in replacements:
        if start < position:
            raise ValueError("numeric or opaque spans overlap")
        append_text(position, start)
        units.append(atom)
        spans.append([start, end])
        display_parts.append(atom["value"] if atom["type"] == "opaque" else "[[" + atom["kind"] + ":" + atom["unit"] + ":" + atom["value"] + "]]")
        position = end
    append_text(position, len(base))
    return {"normalization": NORMALIZATION_VERSION, "unit_version": UNIT_VERSION, "base_v2": base,
        "display": ("" if language == "zh" else " ").join(display_parts), "units": units,
        "unit_keys": [_key(unit) for unit in units], "unit_source_spans": spans,
        "matches": matches, "unsupported": unsupported}
