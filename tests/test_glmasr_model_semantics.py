"""Actual GGUF overrides must not bypass source-identity checks."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from test_glmasr_pair_validation import _pair, source_model, _config, LLAMA_ROOT
import gguf
from llm_quant.glmasr_nano.verify import VerificationError, check_pair_metadata, expected_tensors


@pytest.mark.parametrize("key,value", [
    ("llama.rope.scaling.type", "linear"),
    ("llama.rope.scaling.factor", 100.0),
    ("llama.rope.scale_linear", 100.0),
    ("llama.rope.scaling.original_context_length", 16384),
    ("llama.rope.scaling.finetuned", True),
    ("llama.rope.scaling.attn_factor", 2.0),
    ("llama.rope.scaling.alpha", 2.0),
    ("llama.rope.dimension_count_swa", 64),
    ("llama.attention.causal", False),
    ("llama.attention.key_length", 64),
    ("llama.attention.value_length", 64),
    ("llama.attention.head_count_kv", 8),
    ("llama.attention.scale", 2.0),
    ("llama.attention.sliding_window", 4096),
    ("llama.expert_count", 8),
    ("llama.pooling_type", 1),
    ("llama.logit_scale", 2.0),
    ("llama.unsupported_model_option", True),
    ("general.sampling.temperature", 9.0),
    ("general.tensor_extra.prec_a4.names", ["output.weight"]),
    ("prism.hadamard.enabled", True),
    ("qserve.s0_dtype", "f32"),
    ("split.count", 2),
    ("adapter.type", "lora"),
    ("general.type", "adapter"),
    ("general.file_type", 1),
])
def test_unchanged_source_and_identity_rejects_actual_semantic_override(tmp_path, source_model, key, value):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_model.iterdir()}
    text, audio = _pair(tmp_path, source_model, lambda text, _audio: text.update({key: value}))
    shared_identity = {name: field.contents() for name, field in text.fields.items() if name.startswith("reex.glmasr.")}
    with pytest.raises(VerificationError, match="metadata mismatch|unsupported"):
        check_pair_metadata(source_model, text, audio)
    assert shared_identity == {name: field.contents() for name, field in text.fields.items() if name.startswith("reex.glmasr.")}
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_model.iterdir()}


def test_source_compatible_explicit_defaults_and_description_are_accepted(tmp_path, source_model):
    def defaults(text, audio):
        text.update({"llama.attention.causal": True, "llama.rope.scaling.type": "none",
                     "llama.rope.scaling.factor": 1.0, "llama.rope.scale_linear": 1.0,
                     "llama.attention.key_length": 128, "llama.attention.value_length": 128,
                     "general.description": "Only a descriptive label has changed"})
        audio["general.description"] = "Audio description"
    text, audio = _pair(tmp_path, source_model, defaults)
    check_pair_metadata(source_model, text, audio)


def test_equivalent_value_with_wrong_metadata_type_is_rejected(tmp_path, source_model):
    text, audio = _pair(tmp_path, source_model, lambda text, _audio: text.update({"llama.attention.causal": True}),
                        forced_types={"llama.attention.causal": gguf.GGUFValueType.UINT32})
    with pytest.raises(VerificationError, match="metadata mismatch"):
        check_pair_metadata(source_model, text, audio)


@pytest.mark.parametrize("key,value", [("pretraining_tp", 2), ("pretraining_tp", True), ("use_cache", False), ("use_cache", 1)])
def test_source_profile_cannot_redefine_computation_policy(key, value):
    config = _config()
    config["text_config"][key] = value
    with pytest.raises(VerificationError, match="unsupported text"):
        expected_tensors(config)


def test_audio_cannot_add_unvalidated_clip_or_global_override(tmp_path, source_model):
    text, audio = _pair(tmp_path, source_model, lambda _text, audio: audio.update({"clip.audio.attention.scale": 2.0}))
    with pytest.raises(VerificationError, match="unsupported audio GGUF"):
        check_pair_metadata(source_model, text, audio)


@pytest.mark.parametrize("key,value", [("llama.attention.causal", False), ("tokenizer.ggml.pre", "gpt-2")])
def test_cli_writes_structured_rejection_for_imported_subvalidators(tmp_path, source_model, key, value):
    _pair(tmp_path, source_model, lambda text, _audio: text.update({key: value}))
    report = tmp_path / "rejected.json"
    command = [sys.executable, "-m", "llm_quant.glmasr_nano.verify", "--model", str(source_model),
               "--text", str(tmp_path / "text.gguf"), "--audio", str(tmp_path / "audio.gguf"), "--output", str(report)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(LLAMA_ROOT), str(LLAMA_ROOT / "gguf-py")]),
           "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert json.loads(report.read_text())["status"] == "failed"
    assert key in json.loads(report.read_text())["error"]
    assert "Traceback" not in result.stderr
