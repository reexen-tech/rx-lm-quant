"""Independent structural and bitwise verifier for a GLM-ASR-Nano BF16 pair."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import gguf

from .contract import pair_metadata


class VerificationError(ValueError):
    """A source or paired GGUF violates the frozen conversion contract."""


@dataclass(frozen=True)
class TensorSpec:
    source: str
    target: str
    shape: tuple[int, ...]
    transform: str = "identity"
    heads: int = 0


@dataclass(frozen=True)
class SourceTensor:
    path: Path
    offset: int
    shape: tuple[int, ...]
    nbytes: int


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise VerificationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise VerificationError(f"expected a JSON object: {path}")
    return result


def expected_tensors(config: dict[str, Any]) -> dict[str, list[TensorSpec]]:
    """Derive the inventory without using the converter or its name map."""
    try:
        if config["architectures"] != ["GlmAsrForConditionalGeneration"] or config["model_type"] != "glmasr":
            raise VerificationError("unsupported modern GLM-ASR source architecture")
        hf_metadata = {
            "transformers_version", "_name_or_path", "_commit_hash", "architectures",
            "output_hidden_states", "output_attentions", "return_dict", "id2label", "label2id", "problem_type",
        }
        allowed_global = {
            "architectures", "model_type", "audio_config", "text_config", "hidden_size",
            "audio_token_id", "projector_hidden_act", "vocab_size", "dtype", "torch_dtype",
            "auto_map", "vision_config", "quantization_config", "merge_factor", "stack_factor",
            "downsample_factor", "chunk_size_feed_forward", "is_encoder_decoder",
        } | hf_metadata
        if unknown := set(config) - allowed_global:
            raise VerificationError(f"unknown source configuration fields: {sorted(unknown)}")
        if config["hidden_size"] != 2048 or config["vocab_size"] != 59264:
            raise VerificationError("unsupported root hidden_size or vocab_size")
        for key in ("dtype", "torch_dtype"):
            if key in config and config[key] != "bfloat16":
                raise VerificationError(f"unsupported source {key}")
        for key, expected in (("chunk_size_feed_forward", 0), ("is_encoder_decoder", False)):
            if key in config and config[key] != expected:
                raise VerificationError(f"unsupported source {key}")
        text, audio = config["text_config"], config["audio_config"]
        fixed_text = {
            "model_type": "llama", "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "vocab_size": 59264, "hidden_act": "silu",
            "attention_bias": False, "mlp_bias": False,
            "max_position_embeddings": 8192, "rms_norm_eps": 1e-5,
            "attention_dropout": 0.0,
        }
        fixed_audio = {
            "model_type": "glmasr_encoder", "hidden_size": 1280, "intermediate_size": 5120,
            "num_hidden_layers": 32, "num_attention_heads": 20, "num_key_value_heads": 20,
            "head_dim": 64, "num_mel_bins": 128, "hidden_act": "gelu", "partial_rotary_factor": 0.5,
            "max_position_embeddings": 1500,
            "attention_dropout": 0.0,
        }
        for role, actual, fixed in (("text", text, fixed_text), ("audio", audio, fixed_audio)):
            for key, expected in fixed.items():
                if type(actual[key]) is not type(expected) or actual[key] != expected:
                    raise VerificationError(f"unsupported {role} config {key}: {actual[key]!r}")
            allowed = set(fixed) | {"rope_parameters", "initializer_range", "dtype", "chunk_size_feed_forward", "is_encoder_decoder"} | hf_metadata
            allowed |= {"pretraining_tp", "use_cache", "eos_token_id"} if role == "text" else {"layer_norm_eps"}
            if unknown := set(actual) - allowed:
                raise VerificationError(f"unknown {role} configuration fields: {sorted(unknown)}")
            if actual.get("dtype") not in (None, "bfloat16"):
                raise VerificationError(f"unsupported {role} dtype")
            for key, expected in (("chunk_size_feed_forward", 0), ("is_encoder_decoder", False)):
                if key in actual and actual[key] != expected:
                    raise VerificationError(f"unsupported {role} {key}")
        for role, section in (("text", text), ("audio", audio)):
            rope = section["rope_parameters"]
            expected_rope = {"rope_type": "default", "rope_theta": 10000.0}
            if role == "audio":
                expected_rope["partial_rotary_factor"] = 0.5
            if rope != expected_rope:
                raise VerificationError(f"unsupported {role} rope config: {rope!r}")
        if config["projector_hidden_act"] != "gelu" or config["audio_token_id"] != 59260:
            raise VerificationError("unsupported projector activation or audio token")
        if audio.get("layer_norm_eps", 1e-5) != 1e-5:
            raise VerificationError("unsupported audio LayerNorm epsilon")
        for key in ("merge_factor", "stack_factor", "downsample_factor"):
            if key in config and config[key] != 4:
                raise VerificationError(f"unsupported {key}")
        if config.get("vision_config") or config.get("quantization_config"):
            raise VerificationError("unsupported vision or prequantized source config")
        if config.get("auto_map"):
            raise VerificationError("unsupported source auto_map for the fixed built-in architecture")
        for key, value in (("pretraining_tp", 1), ("use_cache", True)):
            if key in text and (type(text[key]) is not type(value) or text[key] != value):
                raise VerificationError(f"unsupported text {key}")
    except (KeyError, TypeError) as exc:
        raise VerificationError(f"missing or invalid source config: {exc}") from exc

    specs: dict[str, list[TensorSpec]] = {"text": [], "audio": []}

    def add(role: str, source: str, target: str, shape: tuple[int, ...], transform: str = "identity", heads: int = 0) -> None:
        specs[role].append(TensorSpec(source, target, shape, transform, heads))

    add("text", "language_model.model.embed_tokens.weight", "token_embd.weight", (59264, 2048))
    add("text", "language_model.model.norm.weight", "output_norm.weight", (2048,))
    add("text", "language_model.lm_head.weight", "output.weight", (59264, 2048))
    text_layers = (
        ("input_layernorm.weight", "attn_norm.weight", (2048,), 0),
        ("post_attention_layernorm.weight", "ffn_norm.weight", (2048,), 0),
        ("self_attn.q_proj.weight", "attn_q.weight", (2048, 2048), 16),
        ("self_attn.k_proj.weight", "attn_k.weight", (512, 2048), 4),
        ("self_attn.v_proj.weight", "attn_v.weight", (512, 2048), 0),
        ("self_attn.o_proj.weight", "attn_output.weight", (2048, 2048), 0),
        ("mlp.gate_proj.weight", "ffn_gate.weight", (6144, 2048), 0),
        ("mlp.up_proj.weight", "ffn_up.weight", (6144, 2048), 0),
        ("mlp.down_proj.weight", "ffn_down.weight", (2048, 6144), 0),
    )
    for layer in range(28):
        for source, target, shape, heads in text_layers:
            add("text", f"language_model.model.layers.{layer}.{source}", f"blk.{layer}.{target}", shape,
                "hf-split-half-to-interleaved-rope" if heads else "identity", heads)

    for number, shape in ((1, (1280, 128, 3)), (2, (1280, 1280, 3))):
        add("audio", f"audio_tower.conv{number}.weight", f"a.conv1d.{number}.weight", shape)
        add("audio", f"audio_tower.conv{number}.bias", f"a.conv1d.{number}.bias", (1280,))
    for kind in ("weight", "bias"):
        add("audio", f"audio_tower.norm.{kind}", f"a.post_ln.{kind}", (1280,))
    audio_layers = (
        ("input_layernorm", "ln1", (1280,), True),
        ("post_attention_layernorm", "ln2", (1280,), True),
        ("self_attn.q_proj", "attn_q", (1280, 1280), True),
        ("self_attn.k_proj", "attn_k", (1280, 1280), False),
        ("self_attn.v_proj", "attn_v", (1280, 1280), True),
        ("self_attn.o_proj", "attn_out", (1280, 1280), True),
        ("mlp.fc1", "ffn_up", (5120, 1280), True),
        ("mlp.fc2", "ffn_down", (1280, 5120), True),
    )
    for layer in range(32):
        for source, target, shape, bias in audio_layers:
            add("audio", f"audio_tower.layers.{layer}.{source}.weight", f"a.blk.{layer}.{target}.weight", shape)
            if bias:
                add("audio", f"audio_tower.layers.{layer}.{source}.bias", f"a.blk.{layer}.{target}.bias", (shape[0],))
    for number, shape in ((1, (4096, 5120)), (2, (2048, 4096))):
        for kind in ("weight", "bias"):
            add("audio", f"multi_modal_projector.linear_{number}.{kind}", f"mm.a.mlp.{number}.{kind}",
                shape if kind == "weight" else (shape[0],))
    return specs


def _source_tensors(model_dir: Path, specs: dict[str, list[TensorSpec]]) -> dict[str, SourceTensor]:
    result: dict[str, SourceTensor] = {}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise VerificationError("source has no safetensors weights")
    for path in shards:
        size = path.stat().st_size
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise VerificationError(f"truncated safetensors header: {path}")
            length = int.from_bytes(length_bytes, "little")
            if length > 16 * 1024 * 1024 or length + 8 > size:
                raise VerificationError(f"invalid safetensors header length: {path}")
            try:
                header = json.loads(stream.read(length), object_pairs_hook=_unique_object)
            except (ValueError, UnicodeError) as exc:
                raise VerificationError(f"invalid safetensors JSON: {path}: {exc}") from exc
        if not isinstance(header, dict):
            raise VerificationError(f"invalid safetensors header object: {path}")
        ranges: list[tuple[int, int]] = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in result:
                raise VerificationError(f"duplicate source tensor: {name}")
            try:
                shape = tuple(tensor["shape"])
                begin, end = tensor["data_offsets"]
                if tensor["dtype"] != "BF16":
                    raise VerificationError(f"source tensor is not BF16: {name}")
                if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
                    raise VerificationError(f"invalid source tensor shape: {name}")
                if type(begin) is not int or type(end) is not int or not 0 <= begin < end <= size - 8 - length:
                    raise VerificationError(f"invalid source tensor offsets: {name}")
                if end - begin != math.prod(shape) * 2:
                    raise VerificationError(f"source tensor byte/shape mismatch: {name}")
            except (KeyError, TypeError, ValueError) as exc:
                raise VerificationError(f"invalid source tensor {name}: {exc}") from exc
            result[name] = SourceTensor(path, 8 + length + begin, shape, end - begin)
            ranges.append((begin, end))
        cursor = 0
        for begin, end in sorted(ranges):
            if begin != cursor:
                raise VerificationError(f"source tensor overlap or gap: {path}")
            cursor = end
        if cursor != size - 8 - length:
            raise VerificationError(f"unaccounted source tensor data: {path}")
    expected = {spec.source: spec for group in specs.values() for spec in group}
    if set(result) != set(expected):
        raise VerificationError(f"source inventory mismatch: missing={sorted(set(expected) - set(result))}; unknown={sorted(set(result) - set(expected))}")
    for name, tensor in result.items():
        if tensor.shape != expected[name].shape:
            raise VerificationError(f"source shape mismatch: {name}: {tensor.shape} != {expected[name].shape}")
    return result


class _BoundedGGUFReader(gguf.GGUFReader):
    """Add exact read and interval bounds before the shared reader maps payloads."""

    def _get(self, offset: int, dtype: Any, count: int = 1, override_order: Any = None) -> np.ndarray:
        offset, count = int(offset), int(count)
        end = offset + np.dtype(dtype).itemsize * count
        if offset < 0 or count < 0 or end > self.data.nbytes:
            raise VerificationError(f"truncated GGUF read: offset={offset}, count={count}, end={end}, size={self.data.nbytes}")
        return super()._get(offset, dtype, count, override_order)

    def _get_field_parts(self, orig_offs: int, raw_type: int) -> Any:
        if raw_type == gguf.GGUFValueType.ARRAY:
            subtype = int(self._get(orig_offs, np.uint32)[0])
            length = int(self._get(orig_offs + 4, np.uint64)[0])
            if subtype == gguf.GGUFValueType.ARRAY:
                raise VerificationError("nested GGUF metadata arrays are unsupported")
            scalar = self.gguf_scalar_to_np.get(gguf.GGUFValueType(subtype))
            minimum = np.dtype(scalar).itemsize if scalar is not None else 8
            if length > (self.data.nbytes - orig_offs - 12) // minimum:
                raise VerificationError("truncated GGUF metadata array")
        return super()._get_field_parts(orig_offs, raw_type)

    def _build_tensors(self, start_offs: int, fields: list[Any]) -> None:
        ranges: list[tuple[int, int]] = []
        for field in fields:
            dims, raw_dtype, tensor_offset = field.parts[3:6]
            if int(raw_dtype[0]) != gguf.GGMLQuantizationType.BF16:
                raise VerificationError(f"GGUF tensor dtype is not BF16: {field.name}")
            shape = tuple(int(dim) for dim in dims)
            if not shape or any(dim <= 0 for dim in shape):
                raise VerificationError(f"invalid GGUF tensor shape: {field.name}")
            offset = int(tensor_offset[0])
            begin, end = start_offs + offset, start_offs + offset + math.prod(shape) * 2
            if offset % self.alignment or end > self.data.nbytes:
                raise VerificationError(f"unaligned or truncated GGUF tensor: {field.name}")
            ranges.append((begin, end))
        cursor = start_offs
        for begin, end in sorted(ranges):
            if begin < cursor:
                raise VerificationError("overlapping GGUF tensor payloads")
            if begin != (cursor + self.alignment - 1) // self.alignment * self.alignment:
                raise VerificationError("unaccounted gap in GGUF tensor payloads")
            cursor = end
        if len(ranges) == 0 or self.data.nbytes not in (cursor, (cursor + self.alignment - 1) // self.alignment * self.alignment):
            raise VerificationError("unaccounted or missing GGUF tensor payloads")
        super()._build_tensors(start_offs, fields)


def read_checked_gguf(path: Path) -> gguf.GGUFReader:
    if not path.is_file():
        raise VerificationError(f"missing GGUF file: {path}")
    if path.stat().st_size < 24:
        raise VerificationError(f"truncated GGUF header: {path}")
    try:
        reader = _BoundedGGUFReader(path)
        if reader.endianess != gguf.GGUFEndian.LITTLE:
            raise VerificationError("paired BF16 files must use little endian")
        return reader
    except (ValueError, KeyError, IndexError, OverflowError, OSError, UnicodeError) as exc:
        raise VerificationError(f"invalid GGUF {path}: {exc}") from exc


def _metadata(reader: gguf.GGUFReader, key: str, value: Any) -> None:
    field = reader.get_field(key)
    if field is None:
        raise VerificationError(f"missing GGUF metadata: {key}")
    if isinstance(value, bool):
        types = [gguf.GGUFValueType.BOOL]
    elif isinstance(value, int):
        types = [gguf.GGUFValueType.UINT32]
    elif isinstance(value, float):
        types = [gguf.GGUFValueType.FLOAT32]
        value = float(np.float32(value))
    elif isinstance(value, list):
        types = [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32]
    else:
        types = [gguf.GGUFValueType.STRING]
    if field.types != types or field.contents() != value:
        raise VerificationError(f"GGUF metadata mismatch: {key}: value={field.contents()!r}, types={field.types}, expected={value!r}/{types}")


def required_audio_metadata(model_dir: Path) -> dict[str, Any]:
    prefix = "reex.glmasr.audio."
    values: dict[str, Any] = {
        "schema_version": 1, "rotary_dimension_count": 32,
        "sample_rate": 16000, "fft_size": 400, "hop_length": 160,
        "chunk_samples": 480000, "max_mel_frames": 3000,
        "processor.max_audio_seconds": 655, "processor.max_windows": 21,
        "processor.max_effective_samples": 10080000, "text_context_length": 8192,
        "projector.input_dimension": 5120, "projector.hidden_dimension": 4096,
        "projector.output_dimension": 2048, "audio_token_id": 59260,
        "audio_start_token_id": 59261, "audio_end_token_id": 59262,
        "activation": "gelu", "projector.activation": "gelu", "rope.type": "default",
        "rope.layout": "split-half", "stack.layout": "time-contiguous",
        "valid_mel_formula": "ceil(valid_samples/hop_length)",
        "valid_projection_formula": "floor(ceil(valid_mel/2)/stack_factor)",
        "windowing": "waveform-first-no-empty-tail", "stft.window": "hann-periodic",
        "stft.padding": "center-reflect", "weight_storage": "BF16",
        "source_tensor_transform": "identity", "rope.theta": 10000.0,
        "rope.partial_factor": 0.5, "mel.floor": 1e-10,
        "conv.kernel_sizes": [3, 3], "conv.strides": [1, 2], "conv.padding": [1, 1],
        "default_transcription_prompt": _json(model_dir / "processor_config.json")["default_transcription_prompt"],
    }
    return {prefix + key: value for key, value in values.items()} | {
        "clip.has_vision_encoder": False, "clip.has_audio_encoder": True,
        "clip.projector_type": "glmasr_nano", "clip.audio.projector_type": "glmasr_nano",
        "clip.audio.num_mel_bins": 128, "clip.audio.embedding_length": 1280,
        "clip.audio.feed_forward_length": 5120, "clip.audio.block_count": 32,
        "clip.audio.attention.head_count": 20, "clip.audio.attention.head_count_kv": 20,
        "clip.audio.attention.head_dim": 64, "clip.audio.attention.layer_norm_epsilon": 1e-5,
        "clip.audio.projector.stack_factor": 4, "clip.audio.max_pos_emb": 1500,
        "clip.audio.projection_dim": 2048,
    }


def check_pair_metadata(
    model_dir: Path, text: gguf.GGUFReader, audio: gguf.GGUFReader,
    *, semantic_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_processor(_json(model_dir / "processor_config.json"))
    try:
        expected = {role: pair_metadata(model_dir, role) for role in ("text", "audio")}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise VerificationError(f"invalid pair source identity: {exc}") from exc
    for role, reader in (("text", text), ("audio", audio)):
        role_metadata = expected[role] | (required_audio_metadata(model_dir) if role == "audio" else {
            "llama.context_length": 8192, "llama.embedding_length": 2048,
            "llama.block_count": 28, "llama.feed_forward_length": 6144,
            "llama.attention.head_count": 16, "llama.attention.head_count_kv": 4,
            "llama.attention.layer_norm_rms_epsilon": 1e-5,
            "llama.rope.dimension_count": 128, "llama.rope.freq_base": 10000.0,
        })
        for key, value in role_metadata.items():
            _metadata(reader, key, value)
        for key in reader.fields:
            if key.startswith("reex.glmasr.") and key not in role_metadata:
                raise VerificationError(f"unknown pair metadata: {key}")
        _metadata(reader, "general.architecture", "llama" if role == "text" else "clip")
    from .model_semantics import validate_model_semantics
    from .tokenizer_validation import validate_text_tokenizer
    model_semantics = validate_model_semantics(model_dir, text, audio)
    tokenizer_semantics = validate_text_tokenizer(model_dir, text)
    if semantic_report is not None:
        semantic_report.update({"model": model_semantics, "tokenizer": tokenizer_semantics})
    return expected


def _validate_processor(processor: dict[str, Any]) -> None:
    allowed = {"audio_token", "default_transcription_prompt", "feature_extractor", "max_audio_len", "processor_class"}
    if unknown := set(processor) - allowed:
        raise VerificationError(f"unknown processor configuration fields: {sorted(unknown)}")
    if processor.get("audio_token") != "<|pad|>" or type(processor.get("max_audio_len")) is not int or processor["max_audio_len"] != 655:
        raise VerificationError("unsupported processor audio_token or max_audio_len")
    expected = {
        "chunk_length": 30, "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128, "hop_length": 160, "n_fft": 400, "n_samples": 480000,
        "nb_max_frames": 3000, "padding_side": "right", "padding_value": 0.0,
        "return_attention_mask": False, "sampling_rate": 16000,
    }
    if processor.get("processor_class") != "GlmAsrProcessor" or processor.get("feature_extractor") != expected:
        raise VerificationError("unsupported processor or mel feature configuration")
    if not isinstance(processor.get("default_transcription_prompt"), str):
        raise VerificationError("missing processor transcription prompt")


def _hash_buffer(data: np.ndarray) -> str:
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_role(reader: gguf.GGUFReader, specs: list[TensorSpec], source: dict[str, SourceTensor]) -> list[dict[str, Any]]:
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    expected_names = {spec.target for spec in specs}
    if len(tensors) != len(reader.tensors) or len(expected_names) != len(specs):
        raise VerificationError("duplicate GGUF tensor or expected mapping")
    if set(tensors) != expected_names:
        raise VerificationError(f"GGUF inventory mismatch: missing={sorted(expected_names - set(tensors))}; unknown={sorted(set(tensors) - expected_names)}")
    result: list[dict[str, Any]] = []
    for spec in specs:
        tensor, original = tensors[spec.target], source[spec.source]
        stored_shape = tuple(int(dim) for dim in tensor.shape)
        if stored_shape != tuple(reversed(spec.shape)) or original.shape != spec.shape:
            raise VerificationError(f"shape mismatch: {spec.source} -> {spec.target}")
        if tensor.tensor_type != gguf.GGMLQuantizationType.BF16 or tensor.n_bytes != math.prod(spec.shape) * 2:
            raise VerificationError(f"dtype/byte mismatch: {spec.target}")
        source_bits = np.memmap(original.path, mode="r", dtype="<u2", offset=original.offset, shape=original.shape)
        source_sha = _hash_buffer(source_bits)
        if spec.transform == "identity":
            expected_bits = source_bits
        elif spec.transform == "hf-split-half-to-interleaved-rope":
            head_dim = spec.shape[0] // spec.heads
            # Select rows by their mathematical head/half/pair coordinates.
            rows = np.arange(spec.shape[0])
            within = rows % head_dim
            source_rows = rows // head_dim * head_dim + within // 2 + within % 2 * (head_dim // 2)
            expected_bits = np.ascontiguousarray(source_bits[source_rows])
        else:
            raise VerificationError(f"unsupported tensor transformation: {spec.transform}")
        actual = tensor.data.view(np.uint8).reshape(-1)
        expected_bytes = expected_bits.view(np.uint8).reshape(-1)
        if actual.size != expected_bytes.size or not np.array_equal(actual, expected_bytes):
            raise VerificationError(f"BF16 payload mismatch: {spec.source} -> {spec.target}")
        result.append({
            "source": spec.source, "target": spec.target, "source_file": str(original.path.resolve()),
            "source_byte_offset": original.offset, "logical_shape": list(spec.shape),
            "stored_shape": list(stored_shape), "source_dtype": "BF16", "stored_dtype": "BF16",
            "payload_bytes": tensor.n_bytes, "source_payload_sha256": source_sha,
            "expected_payload_sha256": _hash_buffer(expected_bits), "payload_sha256": _hash_buffer(actual),
            "transformation": spec.transform, "transformation_heads": spec.heads,
            "exact_match": True,
        })
    return result


def verify_pair(model_dir: Path, text_path: Path, audio_path: Path) -> dict[str, Any]:
    model_dir, text_path, audio_path = Path(model_dir), Path(text_path), Path(audio_path)
    if text_path.resolve() == audio_path.resolve():
        raise VerificationError("text and audio must be different files")
    specs = expected_tensors(_json(model_dir / "config.json"))
    _validate_processor(_json(model_dir / "processor_config.json"))
    text, audio = read_checked_gguf(text_path), read_checked_gguf(audio_path)
    semantic_report: dict[str, Any] = {}
    identity = check_pair_metadata(model_dir, text, audio, semantic_report=semantic_report)
    source = _source_tensors(model_dir, specs)
    result: dict[str, Any] = {
        "schema": "reex-glmasr-bf16-pair-verification-v1", "status": "passed",
        "scope": "M1 structural and exact BF16 storage; native execution and ASR accuracy unverified",
        "model": str(model_dir.resolve()), "identity": identity, "semantic_validation": semantic_report, "files": {},
    }
    for role, path, reader in (("text", text_path, text), ("audio", audio_path, audio)):
        tensors = verify_role(reader, specs[role], source)
        result["files"][role] = {
            "path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _file_sha256(path),
            "tensor_count": len(tensors), "dtype_counts": {"BF16": len(tensors)},
            "payload_bytes": sum(tensor["payload_bytes"] for tensor in tensors), "tensors": tensors,
        }
    result["checks"] = {
        "full_source_coverage": True, "no_duplicate_or_unknown_tensors": True,
        "logical_and_stored_shapes": True, "all_745_tensors_bf16": True,
        "all_745_payloads_exact": True, "pair_identity": True,
        "source_tokenizer_contents": True, "supported_model_semantics": True,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = verify_pair(args.model, args.text, args.audio)
    except (VerificationError, OSError) as exc:
        report = {"schema": "reex-glmasr-bf16-pair-verification-v1", "status": "failed", "error": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=True)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "output": str(args.output.resolve()), "error": report.get("error")}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    # Subvalidators import this module; use its canonical exception identity in the CLI too.
    from .verify import main as cli_main
    sys.exit(cli_main())
