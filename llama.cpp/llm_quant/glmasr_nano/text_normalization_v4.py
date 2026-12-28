"""Symmetric canonical text followed by actual character/word/MER segmentation."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from . import numeric_equivalence as numeric

POLICY_PATH = Path(__file__).with_name("normalization_v4.json")
POLICY_BYTES = POLICY_PATH.read_bytes()
POLICY = json.loads(POLICY_BYTES)
POLICY_SHA256 = hashlib.sha256(POLICY_BYTES).hexdigest()
NORMALIZATION_VERSION = POLICY["normalization"]
UNIT_VERSION = POLICY["unit_version"]
LANGUAGES = {"zh": "CER", "en": "WER", "zh-en": "MER"}
ZH_UNIT_TEXT = {"percent": "%", "percentage_point": "个百分点", "year": "年", "year_duration": "年",
    "month_duration": "个月", "yuan": "元", "USD": "美元", "EUR": "欧元", "GBP": "英镑"}
EN_UNIT_TEXT = {"percent": "%", "percentage_point": "percentage points", "dollar_unspecified": "dollar",
    "dollars_unspecified": "dollars", "pound_unspecified": "pound", "pounds_unspecified": "pounds"}


def decimal_text(value):
    if value == "-0":
        return value
    number = Fraction(value)
    sign = "-" if number < 0 else ""
    numerator, denominator = abs(number.numerator), number.denominator
    whole, remainder = divmod(numerator, denominator)
    digits = []
    finite = denominator
    for factor in (2, 5):
        while finite % factor == 0:
            finite //= factor
    if finite != 1:
        raise ValueError("numeric grammar produced a nonterminating decimal")
    while remainder:
        digit, remainder = divmod(remainder * 10, denominator)
        digits.append(str(digit))
    return sign + str(whole) + ("." + "".join(digits) if digits else "")


def number_text(atom, language, grammar_language):
    value = decimal_text(atom["value"])
    unit = atom["unit"]
    if not unit:
        return value
    use_zh = language == "zh" or (language == "zh-en" and
        (grammar_language == "zh" or unit in ZH_UNIT_TEXT))
    spelling = (ZH_UNIT_TEXT if use_zh else EN_UNIT_TEXT).get(unit, unit)
    return value + ("" if use_zh or spelling == "%" else " ") + spelling


def _word_character(char):
    return char.isdecimal() or "LATIN" in unicodedata.name(char, "")


def _mixed_spans(text):
    result = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        start = index
        signed = text[index] in "+-" and index + 1 < len(text) and (
            text[index + 1].isdecimal() or text[index + 1] == "." and index + 2 < len(text) and text[index + 2].isdecimal())
        leading_dot = text[index] == "." and index + 1 < len(text) and text[index + 1].isdecimal()
        if signed:
            index += 1
        if _word_character(text[index]) or leading_dot or signed:
            index += 1
            while index < len(text):
                char = text[index]
                if _word_character(char) or unicodedata.category(char).startswith("M"):
                    index += 1
                elif char == "'" and index + 1 < len(text) and _word_character(text[index - 1]) and _word_character(text[index + 1]):
                    index += 1
                elif char == "." and index + 1 < len(text) and text[index - 1].isdecimal() and text[index + 1].isdecimal():
                    index += 1
                elif char == "%" and any(value.isdecimal() for value in text[start:index]):
                    index += 1
                    break
                else:
                    break
        else:
            index += 1
        result.append((start, index))
    return result


def _semantic_identity(entry):
    atom = entry["atom"]
    negative_zero = atom["value"] == "-0" or entry.get("parse_basis", {}).get("negative_zero", False)
    return atom["type"], atom["kind"], atom["unit"], Fraction(atom["value"]), negative_zero, entry["canonical_number"]


def _coefficient_projection(base, outer, inner):
    outer_span, inner_span = outer["source_span"], inner["source_span"]
    if outer_span == inner_span or not (outer_span[0] <= inner_span[0] < inner_span[1] <= outer_span[1]):
        return None
    if inner["atom"]["kind"] != "scalar" or inner["atom"]["unit"]:
        return None
    outer_basis, inner_basis = outer.get("parse_basis", {}), inner.get("parse_basis", {})
    outer_body, inner_body = outer_basis.get("coefficient_surface"), inner_basis.get("coefficient_surface")
    if not outer_body or not inner_body or base[slice(*inner_span)] != inner_body:
        return None
    surface = base[slice(*outer_span)]
    offset = surface.find(outer_body)
    if offset < 0 or surface.rfind(outer_body) != offset:
        return None
    coefficient_start = outer_span[0] + offset
    if inner_span != [coefficient_start, coefficient_start + len(inner_body)] or not outer_body.startswith(inner_body):
        return None
    outer_scale, inner_scale = outer_basis.get("scale"), inner_basis.get("scale")
    if type(outer_scale) is not int or type(inner_scale) is not int or min(outer_scale, inner_scale) <= 0:
        return None
    ratio = Fraction(outer_scale, inner_scale)
    suffix = outer_body[len(inner_body):].strip()
    if not ((not suffix and ratio == 1) or suffix in numeric.SCALES and numeric.SCALES[suffix] == ratio):
        return None
    outer_value, inner_value = Fraction(outer["atom"]["value"]), Fraction(inner["atom"]["value"])
    outer_zero = outer["atom"]["value"] == "-0" or outer_basis.get("negative_zero", False)
    inner_zero = inner["atom"]["value"] == "-0" or inner_basis.get("negative_zero", False)
    if outer_value != inner_value * ratio or outer_zero != inner_zero:
        return None
    unit_surface = outer_basis.get("unit_surface", "")
    if unit_surface and not surface.endswith(unit_surface):
        return None
    return {"relation": "complete_scalar_coefficient_projection", "coefficient_source_span": list(inner_span),
        "outer_coefficient_source_span": [coefficient_start, coefficient_start + len(outer_body)],
        "scale_ratio": str(ratio), "inner_value": inner["atom"]["value"], "outer_value": outer["atom"]["value"],
        "negative_zero": bool(outer_zero), "outer_kind": outer["atom"]["kind"], "outer_unit": outer["atom"]["unit"]}


def resolve_numeric_candidates(base, numbers, opaque=()):
    """Resolve whole overlap components; unproved interpretations remain local literal text."""
    available, resolutions = [], []
    for index, original in enumerate(numbers):
        entry = {**original, "candidate_id": index}
        start, end = entry["source_span"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(base):
            raise ValueError("invalid internal numeric candidate source span")
        if entry["surface"] != base[start:end]:
            raise ValueError("internal numeric candidate surface differs from source span")
        blocked = [record["source_span"] for record in opaque if start < record["source_span"][1] and end > record["source_span"][0]]
        if blocked:
            resolutions.append({"status": "protected_structure", "source_span": [start, end],
                "selected_candidate_id": None, "protected_source_spans": blocked,
                "candidates": [{"candidate_id": index, "candidate": dict(original), "emitted": False,
                    "represented_by": None, "compatibility": None}]})
        else:
            available.append(entry)
    components = []
    for entry in sorted(available, key=lambda value: (value["source_span"][0], -value["source_span"][1], value["candidate_id"])):
        if components and entry["source_span"][0] < components[-1]["end"]:
            components[-1]["entries"].append(entry)
            components[-1]["end"] = max(components[-1]["end"], entry["source_span"][1])
        else:
            components.append({"entries": [entry], "end": entry["source_span"][1]})
    accepted, literal, unsupported = [], [], []
    for component in components:
        entries = component["entries"]
        span = [min(entry["source_span"][0] for entry in entries), component["end"]]
        unique, representatives = [], {}
        for entry in entries:
            duplicate = next((previous for previous in unique if previous["source_span"] == entry["source_span"]
                and _semantic_identity(previous) == _semantic_identity(entry)), None)
            if duplicate is None:
                unique.append(entry)
            representatives[entry["candidate_id"]] = (duplicate or entry)["candidate_id"]
        winners = []
        for entry in unique:
            proofs = {other["candidate_id"]: _coefficient_projection(base, entry, other)
                for other in unique if other is not entry}
            if all(proofs.values()):
                winners.append((entry, proofs))
        resolution_index = len(resolutions)
        winner, proofs = winners[0] if len(winners) == 1 else (None, {})
        candidates = []
        for entry in entries:
            representative = representatives[entry["candidate_id"]]
            duplicate = representative != entry["candidate_id"]
            compatibility = ({"relation": "same_span_semantic_duplicate", "representative": representative} if duplicate else
                proofs.get(representative))
            candidates.append({"candidate_id": entry["candidate_id"],
                "candidate": {key: value for key, value in entry.items() if key != "candidate_id"},
                "emitted": winner is not None and entry["candidate_id"] == winner["candidate_id"],
                "represented_by": winner["candidate_id"] if winner else None, "compatibility": compatibility})
        if winner is not None:
            status = "single" if len(entries) == 1 else "same_span_duplicate" if len(unique) == 1 else "compatible_containment"
            accepted.append({**winner, "resolution_index": resolution_index})
        else:
            status = "conflict_literal"
            record = {"source_span": span, "value": base[slice(*span)], "resolution_index": resolution_index}
            literal.append(record)
            unsupported.append({"source_span": span, "surface": record["value"], "preserved": True,
                "reason": "overlapping numeric interpretations have no unique proved complete interpretation",
                "candidate_ids": [entry["candidate_id"] for entry in entries]})
        resolutions.append({"status": status, "source_span": span, "selected_candidate_id": winner["candidate_id"] if winner else None,
            "candidates": candidates})
    return {"accepted": accepted, "literal": literal, "unsupported": unsupported, "resolutions": resolutions}


def normalize(text, language):
    if type(text) is not str:
        raise TypeError("transcript must be a string")
    if language not in LANGUAGES:
        raise ValueError("unsupported v4 evaluation language: " + str(language))
    grammars = ["zh", "en"] if language == "zh-en" else [language]
    analyses = [{"grammar_language": grammar, "analysis": numeric.normalize(text, grammar,
        base_profile="mixed" if language == "zh-en" else None)} for grammar in grammars]
    base = analyses[0]["analysis"]["base_v2"]
    if any(record["analysis"]["base_v2"] != base for record in analyses):
        raise ValueError("mixed numeric grammars do not share one normalized base")
    unsupported = [{"grammar_language": record["grammar_language"], **entry}
        for record in analyses for entry in record["analysis"]["unsupported"]]
    opaque = []
    numbers = []
    for record in analyses:
        analysis, grammar = record["analysis"], record["grammar_language"]
        for unit, span in zip(analysis["units"], analysis["unit_source_spans"]):
            if unit["type"] == "opaque":
                original = next(entry for entry in analysis["unsupported"]
                    if entry.get("raw_span") and entry["source_span"] == span)
                opaque.append({"source_span": span, "raw_span": original["raw_span"], "value": unit["value"]})
        numbers.extend({**entry, "grammar_language": grammar,
            "canonical_number": number_text(entry["atom"], language, grammar)} for entry in analysis["matches"])
    merged = []
    for entry in sorted(opaque, key=lambda value: (value["source_span"][0], -value["source_span"][1])):
        if merged and entry["source_span"][0] < merged[-1]["source_span"][1]:
            previous = merged[-1]
            previous["source_span"] = [min(previous["source_span"][0], entry["source_span"][0]),
                max(previous["source_span"][1], entry["source_span"][1])]
            previous["raw_span"] = [min(previous["raw_span"][0], entry["raw_span"][0]),
                max(previous["raw_span"][1], entry["raw_span"][1])]
            raw = numeric._mapped(text[slice(*previous["raw_span"])])
            previous["value"] = " ".join(raw.split())
            if language != "zh":
                previous["value"] = "".join(chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in previous["value"])
        else:
            merged.append(dict(entry))
    resolved = resolve_numeric_candidates(base, numbers, merged)
    accepted = resolved["accepted"]
    unsupported.extend(resolved["unsupported"])
    replacements = sorted([(entry["source_span"], entry["canonical_number"], "number", entry) for entry in accepted] +
        [(entry["source_span"], entry["value"], "opaque", entry) for entry in merged] +
        [(entry["source_span"], entry["value"], "text", entry) for entry in resolved["literal"]], key=lambda value: value[0][0])
    characters, origins = [], []

    def emit(value, source_span, kind):
        for offset, char in enumerate(value):
            span = [source_span[0] + offset, source_span[0] + offset + 1] if kind == "text" else list(source_span)
            rendered = "\\\\" if char == "\\" else "\\s" if char.isspace() and kind == "opaque" and language == "zh" else char
            if language == "zh" and char.isspace() and kind != "opaque":
                continue
            characters.extend(rendered)
            origins.extend([span] * len(rendered))

    position = 0
    for span, value, kind, entry in replacements:
        start, end = span
        emit(base[position:start], [position, start], "text")
        canonical_start = len(characters)
        emit(value, span, kind)
        entry["canonical_span"] = [canonical_start, len(characters)]
        if "resolution_index" in entry:
            resolution = resolved["resolutions"][entry["resolution_index"]]
            resolution["canonical_span"] = list(entry["canonical_span"])
            for candidate in resolution["candidates"]:
                if candidate["emitted"]:
                    candidate["canonical_span"] = list(entry["canonical_span"])
        position = end
    emit(base[position:], [position, len(base)], "text")
    canonical = "".join(characters)
    spans = ([(index, index + 1) for index, char in enumerate(canonical) if not char.isspace()] if language == "zh" else
        [(match.start(), match.end()) for match in re.finditer(r"\S+", canonical)] if language == "en" else _mixed_spans(canonical))
    units = [canonical[start:end] for start, end in spans]
    return {"normalization": NORMALIZATION_VERSION, "unit_version": UNIT_VERSION,
        "metric": LANGUAGES[language], "base_v2": base, "canonical_text": canonical, "display": canonical,
        "units": units, "unit_keys": units, "unit_normalized_spans": [list(span) for span in spans],
        "unit_source_spans": [[origins[start][0], origins[end - 1][1]] for start, end in spans],
        "canonical_character_source_spans": origins, "matches": accepted, "opaque_spans": merged,
        "unsupported": unsupported, "numeric_analysis": analyses,
        "candidate_resolutions": resolved["resolutions"],
        "numeric_metadata_is_counting_unit": False}
