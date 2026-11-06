"""Small corruptible files exercise the same reader used for the real BF16 pair."""
from pathlib import Path
import json
import struct
import sys

import numpy as np
import pytest

LLAMA_ROOT = Path(__file__).resolve().parents[1] / "llama.cpp"
sys.path.insert(0, str(LLAMA_ROOT))
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import gguf
from llm_quant.glmasr_nano.contract import pair_metadata
from llm_quant.glmasr_nano.verify import (
    SourceTensor, TensorSpec, VerificationError, _source_tensors,
    check_pair_metadata, expected_tensors, read_checked_gguf,
    required_audio_metadata, verify_role,
)


def _write(path, metadata=None, tensors=None, arch="llama", forced_types=None):
    writer = gguf.GGUFWriter(path, arch)
    for key, value in (metadata or {}).items():
        if key in (forced_types or {}):
            writer.add_key_value(key, value, forced_types[key])
        elif isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, list):
            writer.add_array(key, value)
        else:
            writer.add_string(key, value)
    for name, array, dtype in tensors or [("tiny.weight", np.arange(6, dtype=np.uint16).reshape(2, 3), gguf.GGMLQuantizationType.BF16)]:
        writer.add_tensor(name, array, raw_dtype=dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture
def source_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    config = _config()
    config["text_config"]["eos_token_id"] = [59246, 59253, 59255]
    (model / "config.json").write_text(json.dumps(config))
    (model / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": [59246, 59253, 59255]}))
    from llm_quant.glmasr_nano.tokenizer_validation import GLM_SPLIT_REGEX
    special = ["<|endoftext|>", "[MASK]", "[gMASK]", "[sMASK]", "<sop>", "<eop>",
               "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
               "<|begin_of_image|>", "<|end_of_image|>", "<|begin_of_video|>",
               "<|end_of_video|>", "<|pad|>", "<|begin_of_audio|>", "<|end_of_audio|>"]
    (model / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "normalizer": None,
        "added_tokens": [{"id": 59246 + i, "content": token, "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False, "special": True}
                         for i, token in enumerate(special)],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": GLM_SPLIT_REGEX}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "post_processor": {"type": "Sequence", "processors": [
            {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True}]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
    }))
    (model / "tokenizer_config.json").write_text(json.dumps({
        "clean_up_tokenization_spaces": False, "do_lower_case": False, "remove_space": False,
        "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "extra_special_tokens": special,
    }))
    (model / "processor_config.json").write_text(json.dumps({
        "audio_token": "<|pad|>", "max_audio_len": 655, "processor_class": "GlmAsrProcessor",
        "default_transcription_prompt": "Please transcribe this audio into text",
        "feature_extractor": {
            "chunk_length": 30, "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor",
            "feature_size": 128, "hop_length": 160, "n_fft": 400, "n_samples": 480000,
            "nb_max_frames": 3000, "padding_side": "right", "padding_value": 0.0,
            "return_attention_mask": False, "sampling_rate": 16000,
        },
    }))
    (model / "chat_template.jinja").write_text("{{ messages }}")
    (model / "model.safetensors").write_bytes(b"identity-only-test-source")
    return model


def _text_metadata(model):
    source = json.loads((model / "tokenizer.json").read_text())
    tokens = [f"[PAD{i}]" for i in range(59264)]
    token_types = [int(gguf.TokenType.UNUSED)] * len(tokens)
    for token, i in source["model"]["vocab"].items():
        tokens[i], token_types[i] = token, int(gguf.TokenType.NORMAL)
    for entry in source["added_tokens"]:
        tokens[entry["id"]], token_types[entry["id"]] = entry["content"], int(gguf.TokenType.CONTROL)
    return pair_metadata(model, "text") | {
        "llama.context_length": 8192, "llama.embedding_length": 2048,
        "llama.block_count": 28, "llama.feed_forward_length": 6144,
        "llama.attention.head_count": 16, "llama.attention.head_count_kv": 4,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.dimension_count": 128, "llama.rope.freq_base": 10000.0,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "glm4",
        "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": token_types,
        "tokenizer.ggml.merges": ["a b"], "tokenizer.ggml.eos_token_id": 59246,
        "tokenizer.ggml.padding_token_id": 59246, "tokenizer.ggml.eot_token_id": 59253,
        "tokenizer.ggml.eom_token_id": 59255,
        "tokenizer.ggml.unknown_token_id": 59246, "tokenizer.ggml.bos_token_id": 59246,
        "tokenizer.ggml.add_bos_token": False, "tokenizer.ggml.add_eos_token": False,
        "tokenizer.chat_template": (model / "chat_template.jinja").read_text(),
        "tokenizer.ggml.clean_spaces": False,
    }


def _pair(tmp_path, model, mutate=None, forced_types=None):
    text_meta = _text_metadata(model)
    audio_meta = pair_metadata(model, "audio") | required_audio_metadata(model)
    if mutate:
        mutate(text_meta, audio_meta)
    text = _write(tmp_path / "text.gguf", text_meta, forced_types=forced_types)
    audio = _write(tmp_path / "audio.gguf", audio_meta, arch="clip", forced_types=forced_types)
    return read_checked_gguf(text), read_checked_gguf(audio)


def test_pair_identity_accepts_complete_metadata(tmp_path, source_model):
    text, audio = _pair(tmp_path, source_model)
    identity = check_pair_metadata(source_model, text, audio)
    assert identity["text"]["reex.glmasr.pair_id"] == identity["audio"]["reex.glmasr.pair_id"]


@pytest.mark.parametrize("key,value", [
    ("reex.glmasr.contract_version", 2),
    ("reex.glmasr.role", "text"),
    ("reex.glmasr.storage_dtype", "f16"),
    ("reex.glmasr.required_runtime", "legacy-glma"),
    ("reex.glmasr.pair_id", "f" * 64),
    ("reex.glmasr.config_sha256", "0" * 64),
    ("reex.glmasr.processor_sha256", "0" * 64),
    ("reex.glmasr.tokenizer_sha256", "0" * 64),
    ("reex.glmasr.audio.schema_version", 2),
    ("reex.glmasr.audio.rope.layout", "interleaved"),
    ("reex.glmasr.audio.rotary_dimension_count", 64),
    ("clip.audio.projector.stack_factor", 2),
    ("clip.audio.attention.head_count", 16),
    ("clip.has_vision_encoder", True),
])
def test_pair_rejects_wrong_identity_or_audio_semantics(tmp_path, source_model, key, value):
    text, audio = _pair(tmp_path, source_model, lambda _text, audio: audio.update({key: value}))
    with pytest.raises(VerificationError, match="metadata mismatch"):
        check_pair_metadata(source_model, text, audio)


def test_pair_rejects_missing_field(tmp_path, source_model):
    text, audio = _pair(tmp_path, source_model, lambda _text, audio: audio.pop("reex.glmasr.pair_id"))
    with pytest.raises(VerificationError, match="missing GGUF metadata"):
        check_pair_metadata(source_model, text, audio)


@pytest.mark.parametrize("key", ["reex.glmasr.unknown", "reex.glmasr.audio.unknown"])
def test_pair_rejects_unknown_contract_fields(tmp_path, source_model, key):
    text, audio = _pair(tmp_path, source_model, lambda _text, audio: audio.update({key: "unsupported"}))
    with pytest.raises(VerificationError, match="unknown pair metadata"):
        check_pair_metadata(source_model, text, audio)


def test_pair_rejects_wrong_schema_storage_type(tmp_path, source_model):
    text, audio = _pair(tmp_path, source_model, forced_types={"reex.glmasr.contract_version": gguf.GGUFValueType.UINT64})
    with pytest.raises(VerificationError, match="metadata mismatch"):
        check_pair_metadata(source_model, text, audio)


def test_pair_rejects_same_forged_identity_on_both_files(tmp_path, source_model):
    def mutate(text, audio):
        text["reex.glmasr.source_sha256"] = audio["reex.glmasr.source_sha256"] = "a" * 64
    text, audio = _pair(tmp_path, source_model, mutate)
    with pytest.raises(VerificationError, match="metadata mismatch"):
        check_pair_metadata(source_model, text, audio)


def test_pair_rejects_source_change_after_export(tmp_path, source_model):
    text, audio = _pair(tmp_path, source_model)
    (source_model / "chat_template.jinja").write_text("changed template")
    with pytest.raises(VerificationError, match="metadata mismatch"):
        check_pair_metadata(source_model, text, audio)


@pytest.mark.parametrize("key,value", [
    ("audio_token", "<wrong_audio_token>"),
    ("max_audio_len", 400),
    ("max_audio_len", 655.0),
    ("unknown_window_policy", "unreviewed"),
    ("default_transcription_prompt", None),
])
def test_self_consistent_pair_rejects_unsupported_processor_semantics(tmp_path, source_model, key, value):
    path = source_model / "processor_config.json"
    processor = json.loads(path.read_text())
    processor[key] = value
    path.write_text(json.dumps(processor))
    # Both GGUF identities are deliberately regenerated from the changed source.
    text, audio = _pair(tmp_path, source_model)
    with pytest.raises(VerificationError, match="processor|prompt"):
        check_pair_metadata(source_model, text, audio)


def test_reader_rejects_missing_and_truncated_files(tmp_path):
    with pytest.raises(VerificationError, match="missing GGUF"):
        read_checked_gguf(tmp_path / "missing.gguf")
    path = _write(tmp_path / "tiny.gguf")
    data = path.read_bytes()
    for index, length in enumerate((0, 3, 23, 30, len(data) - 32)):
        truncated = tmp_path / f"truncated-{index}.gguf"
        truncated.write_bytes(data[:length])
        with pytest.raises(VerificationError, match="truncated|invalid GGUF"):
            read_checked_gguf(truncated)


def test_reader_rejects_f16_payload(tmp_path):
    path = _write(tmp_path / "f16.gguf", tensors=[("tiny.weight", np.ones((2, 3), np.float16), gguf.GGMLQuantizationType.F16)])
    with pytest.raises(VerificationError, match="dtype is not BF16"):
        read_checked_gguf(path)


def test_reader_rejects_duplicate_tensor(tmp_path):
    path = _write(tmp_path / "duplicate.gguf", tensors=[
        ("first.weight", np.ones(2, np.uint16), gguf.GGMLQuantizationType.BF16),
        ("other.weight", np.ones(2, np.uint16), gguf.GGMLQuantizationType.BF16),
    ])
    path.write_bytes(path.read_bytes().replace(b"other.weight", b"first.weight"))
    with pytest.raises(VerificationError, match="duplicated tensor"):
        read_checked_gguf(path)


def test_reader_rejects_duplicate_metadata(tmp_path):
    path = _write(tmp_path / "duplicate-meta.gguf", {"private.one": "a", "private.two": "b"})
    path.write_bytes(path.read_bytes().replace(b"private.two", b"private.one"))
    with pytest.raises(VerificationError, match="Duplicate private.one"):
        read_checked_gguf(path)


def test_reader_rejects_overlapping_payload(tmp_path):
    path = _write(tmp_path / "overlap.gguf", tensors=[
        ("first.weight", np.ones(2, np.uint16), gguf.GGMLQuantizationType.BF16),
        ("other.weight", np.ones(2, np.uint16), gguf.GGMLQuantizationType.BF16),
    ])
    reader = read_checked_gguf(path)
    offset_field = reader.tensors[1].field.parts[-1]
    offset = offset_field.__array_interface__["data"][0] - reader.data.__array_interface__["data"][0]
    with path.open("r+b") as stream:
        stream.seek(offset)
        stream.write(struct.pack("<Q", 0))
    with pytest.raises(VerificationError, match="overlapping"):
        read_checked_gguf(path)


def _source_bits(tmp_path, array):
    path = tmp_path / "bits.raw"
    path.write_bytes(array.tobytes())
    return {"source.weight": SourceTensor(path, 0, tuple(array.shape), array.nbytes)}


def test_payload_verification_preserves_bf16_special_bits(tmp_path):
    bits = np.array([0, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x3F80], dtype=np.uint16).reshape(2, 3)
    source = _source_bits(tmp_path, bits)
    reader = read_checked_gguf(_write(tmp_path / "bits.gguf", tensors=[("tiny.weight", bits, gguf.GGMLQuantizationType.BF16)]))
    report = verify_role(reader, [TensorSpec("source.weight", "tiny.weight", (2, 3))], source)
    assert report[0]["source_payload_sha256"] == report[0]["payload_sha256"]
    assert report[0]["stored_shape"] == [3, 2]


def test_text_rope_permutation_is_checked_by_known_row_order(tmp_path):
    bits = np.arange(16, dtype=np.uint16).reshape(8, 2)
    source = _source_bits(tmp_path, bits)
    expected = bits[[0, 2, 1, 3, 4, 6, 5, 7]]
    reader = read_checked_gguf(_write(tmp_path / "rope.gguf", tensors=[("tiny.weight", expected, gguf.GGMLQuantizationType.BF16)]))
    spec = TensorSpec("source.weight", "tiny.weight", (8, 2), "hf-split-half-to-interleaved-rope", 2)
    report = verify_role(reader, [spec], source)
    assert report[0]["source_payload_sha256"] != report[0]["payload_sha256"]
    assert report[0]["expected_payload_sha256"] == report[0]["payload_sha256"]


@pytest.mark.parametrize("damage", ["shape", "payload", "unknown", "unpermuted-rope"])
def test_tensor_verification_rejects_damaged_mapping(tmp_path, damage):
    bits = np.arange(16, dtype=np.uint16).reshape(8, 2)
    source = _source_bits(tmp_path, bits)
    candidate, name, transform = bits.copy(), "tiny.weight", "identity"
    if damage == "shape":
        candidate = candidate.reshape(4, 4)
    elif damage == "payload":
        candidate[0, 0] ^= 1
    elif damage == "unknown":
        name = "wrong.weight"
    else:
        transform = "hf-split-half-to-interleaved-rope"
    reader = read_checked_gguf(_write(tmp_path / "bad.gguf", tensors=[(name, candidate, gguf.GGMLQuantizationType.BF16)]))
    with pytest.raises(VerificationError, match="shape mismatch|payload mismatch|inventory mismatch"):
        verify_role(reader, [TensorSpec("source.weight", "tiny.weight", (8, 2), transform, 2)], source)


def test_source_header_rejects_wrong_dtype_and_unknown_tensor(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    header = {"source.weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}
    encoded = json.dumps(header).encode()
    (source / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 4)
    specs = {"text": [TensorSpec("source.weight", "tiny.weight", (2,))], "audio": []}
    with pytest.raises(VerificationError, match="not BF16"):
        _source_tensors(source, specs)
    header["source.weight"]["dtype"] = "BF16"
    encoded = json.dumps(header).encode()
    (source / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 4)
    with pytest.raises(VerificationError, match="inventory mismatch"):
        _source_tensors(source, {"text": [], "audio": []})


def _config():
    return {
        "architectures": ["GlmAsrForConditionalGeneration"], "model_type": "glmasr",
        "hidden_size": 2048, "vocab_size": 59264,
        "audio_token_id": 59260, "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "llama", "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "vocab_size": 59264, "hidden_act": "silu",
            "attention_bias": False, "mlp_bias": False,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-5, "attention_dropout": 0.0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "audio_config": {
            "model_type": "glmasr_encoder", "hidden_size": 1280, "intermediate_size": 5120,
            "num_hidden_layers": 32, "num_attention_heads": 20, "num_key_value_heads": 20,
            "head_dim": 64, "num_mel_bins": 128, "hidden_act": "gelu", "partial_rotary_factor": 0.5,
            "max_position_embeddings": 1500,
            "attention_dropout": 0.0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        },
    }


def test_full_inventory_matches_frozen_parameter_and_storage_contract():
    specs = expected_tensors(_config())
    assert {role: len(group) for role, group in specs.items()} == {"text": 255, "audio": 490}
    assert sum(np.prod(spec.shape) * 2 for spec in specs["text"]) == 3186855936
    assert sum(np.prod(spec.shape) * 2 for spec in specs["audio"]) == 1328830464
    assert len({spec.source for group in specs.values() for spec in group}) == 745
    assert all(spec.transform == "identity" for spec in specs["audio"])


@pytest.mark.parametrize("section,key,value", [
    ("audio_config", "head_dim", 128),
    ("audio_config", "hidden_act", "relu"),
    ("text_config", "attention_bias", True),
    ("text_config", "num_hidden_layers", 27),
    ("audio_config", "rope_parameters", {"rope_type": "linear", "rope_theta": 10000.0}),
    ("audio_config", "new_unsupported_norm", "rmsnorm"),
])
def test_inventory_rejects_unsupported_source_config(section, key, value):
    config = _config()
    config[section][key] = value
    with pytest.raises(VerificationError, match="unsupported|unknown"):
        expected_tensors(config)


@pytest.mark.parametrize("key,value", [
    ("unknown_audio_window_policy", "unreviewed"),
    ("hidden_size", 1024),
    ("dtype", "float16"),
    ("chunk_size_feed_forward", 4),
])
def test_inventory_rejects_unsupported_root_config(key, value):
    config = _config()
    config[key] = value
    with pytest.raises(VerificationError, match="unsupported|unknown"):
        expected_tensors(config)


def test_inventory_accepts_known_hf_metadata_and_benign_defaults():
    config = _config()
    config.update({"transformers_version": "5.5.1", "output_hidden_states": False, "chunk_size_feed_forward": 0})
    config["audio_config"].update({"dtype": "bfloat16", "is_encoder_decoder": False, "_name_or_path": "example"})
    assert len(expected_tensors(config)["audio"]) == 490
