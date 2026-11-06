"""Actual GGUF tokenizer mutations cannot hide behind unchanged source hashes."""
from copy import deepcopy
import json

import pytest

from test_glmasr_pair_validation import (
    _pair, _text_metadata, _write, gguf, read_checked_gguf, source_model,
)
from llm_quant.glmasr_nano.tokenizer_validation import validate_text_tokenizer
from llm_quant.glmasr_nano.verify import VerificationError


def _candidate(tmp_path, source_model, key, value, *, missing=False, forced_type=None):
    metadata = _text_metadata(source_model)
    original_identity = {k: v for k, v in metadata.items() if k.startswith("reex.glmasr.")}
    if missing:
        metadata.pop(key)
    else:
        metadata[key] = value
    reader = read_checked_gguf(_write(tmp_path / "candidate.gguf", metadata,
                                    forced_types={key: forced_type} if forced_type else None))
    assert {k: reader.get_field(k).contents() for k in original_identity} == original_identity
    return reader


def test_accepts_complete_source_derived_tokenizer(tmp_path, source_model):
    text, _ = _pair(tmp_path, source_model)
    result = validate_text_tokenizer(source_model, text)
    assert result["pre"] == "glm4"
    assert result["vocabulary_count"] == 59264
    assert result["merge_count"] == 1
    assert result["unsupported_tokenizer_overrides_rejected"]


@pytest.mark.parametrize("key,value", [
    ("tokenizer.ggml.model", "llama"),
    ("tokenizer.ggml.pre", "chatglm-bpe"),
    ("tokenizer.ggml.bos_token_id", 0),
    ("tokenizer.ggml.eos_token_id", 0),
    ("tokenizer.ggml.padding_token_id", 0),
    ("tokenizer.ggml.unknown_token_id", 0),
    ("tokenizer.ggml.eot_token_id", 0),
    ("tokenizer.ggml.eom_token_id", 0),
    ("tokenizer.ggml.add_bos_token", True),
    ("tokenizer.ggml.add_eos_token", True),
    ("tokenizer.ggml.clean_spaces", True),
    ("tokenizer.chat_template", "BROKEN_TEMPLATE"),
    ("tokenizer.ggml.tokens", ["a", "b"]),
    ("tokenizer.ggml.token_type", [1, 1]),
    ("tokenizer.ggml.merges", ["b a"]),
])
def test_rejects_actual_semantics_with_unchanged_identity(tmp_path, source_model, key, value):
    reader = _candidate(tmp_path, source_model, key, value)
    with pytest.raises(VerificationError, match="metadata mismatch"):
        validate_text_tokenizer(source_model, reader)


@pytest.mark.parametrize("key", [
    "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.clean_spaces", "tokenizer.chat_template",
])
def test_rejects_missing_required_actual_fields(tmp_path, source_model, key):
    reader = _candidate(tmp_path, source_model, key, None, missing=True)
    with pytest.raises(VerificationError, match="missing GGUF metadata"):
        validate_text_tokenizer(source_model, reader)


@pytest.mark.parametrize("key,value,forced_type", [
    ("tokenizer.ggml.bos_token_id", 59246, gguf.GGUFValueType.UINT64),
    ("tokenizer.ggml.eos_token_id", "59246", None),
    ("tokenizer.ggml.add_bos_token", 0, None),
    ("tokenizer.ggml.pre", ["glm4"], None),
    ("tokenizer.chat_template", 1, None),
    ("tokenizer.ggml.tokens", [1, 2], None),
    ("tokenizer.ggml.token_type", ["NORMAL"], None),
    ("tokenizer.ggml.merges", [1, 2], None),
])
def test_rejects_wrong_actual_storage_type(tmp_path, source_model, key, value, forced_type):
    reader = _candidate(tmp_path, source_model, key, value, forced_type=forced_type)
    with pytest.raises(VerificationError, match="metadata mismatch"):
        validate_text_tokenizer(source_model, reader)


@pytest.mark.parametrize("key,value", [
    ("tokenizer.ggml.add_space_prefix", True),
    ("tokenizer.ggml.remove_extra_whitespaces", True),
    ("tokenizer.ggml.add_sep_token", True),
    ("tokenizer.ggml.normalizer.lowercase", True),
    ("tokenizer.ggml.normalizer.nfc", True),
    ("tokenizer.ggml.normalizer.strip_accents", True),
    ("tokenizer.ggml.scores", [0.0, 0.0]),
    ("tokenizer.ggml.mask_token_id", 0),
    ("tokenizer.chat_template.alternate", "unexpected template"),
    ("tokenizer.ggml.future_semantic_flag", False),
])
def test_rejects_unsupported_tokenizer_overrides(tmp_path, source_model, key, value):
    reader = _candidate(tmp_path, source_model, key, value)
    with pytest.raises(VerificationError, match="unsupported tokenizer metadata"):
        validate_text_tokenizer(source_model, reader)


@pytest.mark.parametrize("key", ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type"])
def test_rejects_same_length_array_content_or_id_order_change(tmp_path, source_model, key):
    value = deepcopy(_text_metadata(source_model)[key])
    if key.endswith("tokens"):
        value[0], value[1] = value[1], value[0]
    else:
        value[59246] = int(gguf.TokenType.NORMAL)
    reader = _candidate(tmp_path, source_model, key, value)
    with pytest.raises(VerificationError, match="metadata mismatch"):
        validate_text_tokenizer(source_model, reader)


def test_source_ignore_merges_selects_runtime_semantics(tmp_path, source_model):
    source_path = source_model / "tokenizer.json"
    source = json.loads(source_path.read_text())
    source["model"]["ignore_merges"] = False
    source_path.write_text(json.dumps(source))
    metadata = _text_metadata(source_model)
    metadata["tokenizer.ggml.pre"] = "chatglm-bpe"
    reader = read_checked_gguf(_write(tmp_path / "valid.gguf", metadata))
    assert validate_text_tokenizer(source_model, reader)["pre"] == "chatglm-bpe"


def test_accepts_ordinary_nonsemantic_description(tmp_path, source_model):
    reader = _candidate(tmp_path, source_model, "general.description", "structural fixture")
    assert validate_text_tokenizer(source_model, reader)["vocabulary_count"] == 59264
