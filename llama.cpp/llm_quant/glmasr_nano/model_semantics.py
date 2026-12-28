"""Validate the effective model semantics of the supported BF16 GGUF pair."""

from __future__ import annotations

from pathlib import Path
from typing import Any


_DESCRIPTIVE_GENERAL = {
    "name", "author", "version", "organization", "finetune", "basename", "description",
    "quantized_by", "size_label", "license", "license.name", "license.link", "url", "doi",
    "uuid", "repo_url", "source.url", "source.doi", "source.uuid", "source.repo_url", "tags", "languages",
}


def required_text_metadata(config: dict[str, Any]) -> dict[str, Any]:
    text = config["text_config"]
    return {
        "llama.context_length": text["max_position_embeddings"],
        "llama.embedding_length": text["hidden_size"],
        "llama.block_count": text["num_hidden_layers"],
        "llama.feed_forward_length": text["intermediate_size"],
        "llama.attention.head_count": text["num_attention_heads"],
        "llama.attention.head_count_kv": text["num_key_value_heads"],
        "llama.attention.layer_norm_rms_epsilon": text["rms_norm_eps"],
        "llama.rope.dimension_count": text["head_dim"],
        "llama.rope.freq_base": config["text_config"]["rope_parameters"]["rope_theta"],
    }


def _descriptive_general(key: str) -> bool:
    if not key.startswith("general."):
        return False
    suffix = key[len("general."):]
    return suffix in _DESCRIPTIVE_GENERAL or suffix.startswith(("base_model.", "dataset."))


def validate_model_semantics(model_dir: Path, text: Any, audio: Any) -> dict[str, Any]:
    from .verify import VerificationError, _json, _metadata, expected_tensors, required_audio_metadata

    config = _json(model_dir / "config.json")
    expected_tensors(config)
    text_config = config["text_config"]
    required = required_text_metadata(config)
    # Absence uses the loader's equivalent default; explicit values must preserve it.
    optional_text = {
        "llama.vocab_size": text_config["vocab_size"],
        "llama.embedding_length_out": text_config["hidden_size"],
        "llama.attention.key_length": text_config["head_dim"],
        "llama.attention.value_length": text_config["head_dim"],
        "llama.attention.causal": True,
        "llama.rope.scaling.type": "none",
        "llama.rope.scaling.factor": 1.0,
        "llama.rope.scale_linear": 1.0,
        "llama.rope.scaling.original_context_length": text_config["max_position_embeddings"],
        "llama.rope.scaling.finetuned": False,
    }
    for key, value in required.items():
        _metadata(text, key, value)
    present_defaults = []
    for key, value in optional_text.items():
        if text.get_field(key) is not None:
            _metadata(text, key, value)
            present_defaults.append(key)
    audio_keys = {key for key in required_audio_metadata(model_dir) if key.startswith("clip.")}
    for role, reader in (("text", text), ("audio", audio)):
        allowed_general = {
            "general.type": "model" if role == "text" else "mmproj",
            "general.file_type": 32,
            "general.quantization_version": 2,
            "general.alignment": 32,
        }
        for key, value in allowed_general.items():
            if reader.get_field(key) is not None:
                _metadata(reader, key, value)
        for key in reader.fields:
            if key in {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}:
                continue
            if key in allowed_general or _descriptive_general(key) or key.startswith("reex.glmasr."):
                continue
            if role == "text" and (key in required or key in optional_text or key.startswith("tokenizer.")):
                continue
            if role == "audio" and key in audio_keys:
                continue
            raise VerificationError(f"unsupported {role} GGUF semantic field: {key}")
    return {
        "required_text_fields": sorted(required),
        "checked_present_defaults": sorted(present_defaults),
        "source_rope_type": text_config["rope_parameters"]["rope_type"],
        "effective_rope_frequency_scale": 1.0,
        "causal_attention": True,
        "unsupported_semantic_overrides": "rejected",
        "descriptive_metadata": "known general description/model-card fields only",
    }
