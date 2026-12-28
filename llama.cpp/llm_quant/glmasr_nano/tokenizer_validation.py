"""Validate exported tokenizer semantics directly against the source JSON files."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import gguf


GLM_SPLIT_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _same_json(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_same_json(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same_json(left, right) for left, right in zip(actual, expected))
    return actual == expected


def _source_metadata(model_dir: Path) -> dict[str, Any]:
    from .verify import VerificationError, _json

    source = _json(model_dir / "tokenizer.json")
    config = _json(model_dir / "tokenizer_config.json")
    model_config = _json(model_dir / "config.json")
    generation = _json(model_dir / "generation_config.json")
    try:
        vocab_size = model_config["text_config"]["vocab_size"]
        if type(vocab_size) is not int or vocab_size <= 0 or model_config.get("vocab_size") != vocab_size:
            raise VerificationError("invalid source tokenizer vocabulary size")
        fixed_source = {
            "version": "1.0", "truncation": None, "padding": None, "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": GLM_SPLIT_REGEX}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ]},
            "post_processor": {"type": "Sequence", "processors": [
                {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
            ]},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        }
        if set(source) != set(fixed_source) | {"model", "added_tokens"}:
            raise VerificationError("unsupported source tokenizer fields")
        for key, value in fixed_source.items():
            if not _same_json(source[key], value):
                raise VerificationError(f"unsupported source tokenizer {key}")
        bpe = source["model"]
        fixed_bpe = {
            "type": "BPE", "dropout": None, "unk_token": None,
            "continuing_subword_prefix": None, "end_of_word_suffix": None,
            "fuse_unk": False, "byte_fallback": False,
        }
        if set(bpe) != set(fixed_bpe) | {"vocab", "merges", "ignore_merges"}:
            raise VerificationError("unsupported source BPE fields")
        if any(not _same_json(bpe[key], value) for key, value in fixed_bpe.items()) or type(bpe["ignore_merges"]) is not bool:
            raise VerificationError("unsupported source BPE model semantics")
        # These runtime profiles share the source regex, but only glm4 skips
        # merging a piece already present in the vocabulary (ignore_merges).
        pre = "glm4" if bpe["ignore_merges"] else "chatglm-bpe"
        vocab = bpe["vocab"]
        if not isinstance(vocab, dict) or not vocab:
            raise VerificationError("invalid source BPE vocabulary")
        indexed: dict[int, tuple[str, int]] = {}
        for token, token_id in vocab.items():
            if not token or type(token_id) is not int or not 0 <= token_id < vocab_size or token_id in indexed:
                raise VerificationError("invalid or duplicate source vocabulary ID")
            indexed[token_id] = (token, int(gguf.TokenType.NORMAL))
        added: dict[str, int] = {}
        if not isinstance(source["added_tokens"], list):
            raise VerificationError("invalid source added tokens")
        for entry in source["added_tokens"]:
            fixed_added = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            if not isinstance(entry, dict) or set(entry) != set(fixed_added) | {"id", "content"}:
                raise VerificationError("unsupported source added-token fields")
            if any(type(entry[key]) is not bool or entry[key] != value for key, value in fixed_added.items()):
                raise VerificationError("unsupported source added-token semantics")
            token, token_id = entry["content"], entry["id"]
            if not isinstance(token, str) or not token or type(token_id) is not int or not 0 <= token_id < vocab_size:
                raise VerificationError("invalid source added-token ID or content")
            if token in added or token_id in indexed or token in vocab:
                raise VerificationError("overlapping source added-token ID or content")
            added[token] = token_id
            indexed[token_id] = (token, int(gguf.TokenType.CONTROL))
        tokens, types = [], []
        for token_id in range(vocab_size):
            token, token_type = indexed.get(token_id, (f"[PAD{token_id}]", int(gguf.TokenType.UNUSED)))
            tokens.append(token)
            types.append(token_type)
        if len(set(tokens)) != vocab_size:
            raise VerificationError("duplicate exported source token strings")
        merges = []
        if not isinstance(bpe["merges"], list) or not bpe["merges"]:
            raise VerificationError("missing source BPE merges")
        for entry in bpe["merges"]:
            if isinstance(entry, list) and len(entry) == 2 and all(isinstance(part, str) and part for part in entry):
                merges.append(" ".join(part.replace(" ", "\u0120") for part in entry))
            elif isinstance(entry, str) and len(entry.split(" ")) == 2 and all(entry.split(" ")):
                merges.append(entry)
            else:
                raise VerificationError("invalid source BPE merge")
        fixed_config = {
            "clean_up_tokenization_spaces": False, "do_lower_case": False,
            "remove_space": False, "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>",
        }
        for key, value in fixed_config.items():
            if type(config.get(key)) is not type(value) or config[key] != value:
                raise VerificationError(f"unsupported source tokenizer config {key}")
        allowed_config = set(fixed_config) | {
            "backend", "extra_special_tokens", "is_local", "model_input_names", "model_max_length",
            "model_specific_special_tokens", "padding_side", "processor_class", "tokenizer_class",
            "name_or_path", "_name_or_path", "chat_template", "add_bos_token", "add_eos_token",
            "bos_token", "unk_token",
        }
        if unknown := set(config) - allowed_config:
            raise VerificationError(f"unsupported source tokenizer config fields: {sorted(unknown)}")
        for key in ("add_bos_token", "add_eos_token"):
            if key in config and (type(config[key]) is not bool or config[key]):
                raise VerificationError(f"source ByteLevel post-processor conflicts with {key}")
        for key in ("bos_token", "unk_token"):
            if key in config and config[key] != "<|endoftext|>":
                raise VerificationError(f"unsupported source tokenizer config {key}")
        if config.get("extra_special_tokens", list(added)) != list(added):
            raise VerificationError("source extra-special-token list mismatch")
        if config.get("model_specific_special_tokens", {}) != {}:
            raise VerificationError("unsupported source model-specific special tokens")
        template_path = model_dir / "chat_template.jinja"
        template = config.get("chat_template", template_path.read_text(encoding="utf-8"))
        if not isinstance(template, str) or not template:
            raise VerificationError("missing source chat template")
        if (model_dir / "additional_chat_templates").exists():
            raise VerificationError("unsupported additional source chat templates")
        end = added["<|endoftext|>"]
        end_of_turn, end_of_message = added["<|user|>"], added["<|observation|>"]
        eos_ids = [end, end_of_turn, end_of_message]
        for role, eos in (("generation", generation.get("eos_token_id")),
                          ("text", model_config["text_config"].get("eos_token_id"))):
            if not isinstance(eos, list) or any(type(token_id) is not int for token_id in eos) or eos != eos_ids:
                raise VerificationError(f"unsupported source {role} end-of-generation tokens")
        return {
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre,
            "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.eos_token_id": end, "tokenizer.ggml.padding_token_id": end,
            "tokenizer.ggml.eot_token_id": end_of_turn, "tokenizer.ggml.eom_token_id": end_of_message,
            "tokenizer.ggml.unknown_token_id": end, "tokenizer.ggml.bos_token_id": end,
            "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.add_eos_token": False,
            "tokenizer.chat_template": template, "tokenizer.ggml.clean_spaces": False,
        }
    except (KeyError, TypeError, ValueError, OSError, UnicodeError) as exc:
        if isinstance(exc, VerificationError):
            raise
        raise VerificationError(f"invalid source tokenizer: {exc}") from exc


def validate_text_tokenizer(model_dir: Path, reader: gguf.GGUFReader) -> dict[str, Any]:
    """Require exact source-derived arrays and reject unsupported tokenizer overrides."""
    from .verify import VerificationError, _metadata

    expected = _source_metadata(model_dir)
    for key, value in expected.items():
        if isinstance(value, list):
            subtype = gguf.GGUFValueType.INT32 if key.endswith(".token_type") else gguf.GGUFValueType.STRING
            field = reader.get_field(key)
            if field is None:
                raise VerificationError(f"missing GGUF metadata: {key}")
            if field.types != [gguf.GGUFValueType.ARRAY, subtype] or field.contents() != value:
                raise VerificationError(f"GGUF metadata mismatch: {key}: expected source array of {len(value)} items/{subtype.name}")
        else:
            _metadata(reader, key, value)
    for key in reader.fields:
        if key.startswith("tokenizer.") and key not in expected:
            raise VerificationError(f"unsupported tokenizer metadata: {key}")
    return {
        "model": expected["tokenizer.ggml.model"], "pre": expected["tokenizer.ggml.pre"],
        "vocabulary_count": len(expected["tokenizer.ggml.tokens"]),
        "merge_count": len(expected["tokenizer.ggml.merges"]),
        "end_of_generation_ids": [expected[f"tokenizer.ggml.{kind}_token_id"] for kind in ("eos", "eot", "eom")],
        "checked_fields": sorted(expected), "unsupported_tokenizer_overrides_rejected": True,
        "derivation": "source-json-and-template-independent-of-converter",
    }
