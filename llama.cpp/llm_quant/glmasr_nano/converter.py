"""Exact modern GLM-ASR audio export, separate from the legacy GLMA format."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import torch

from conversion.base import MmprojModel, ModelBase, gguf

from .contract import add_pair_metadata


ARCHITECTURE = "GlmAsrForConditionalGeneration"
AUDIO_METADATA_PREFIX = "reex.glmasr.audio."
PROJECTOR_TYPE = "glmasr_nano"
HF_METADATA_FIELDS = {
    "transformers_version", "_name_or_path", "_commit_hash", "architectures",
    "output_hidden_states", "output_attentions", "return_dict", "id2label", "label2id", "problem_type",
}


def validate_audio_config(config: dict[str, Any], processor: dict[str, Any]) -> None:
    """Reject unreviewed architectural semantics rather than exporting an old GLMA."""
    if config.get("architectures") != [ARCHITECTURE] or config.get("model_type") != "glmasr":
        raise ValueError("modern GLM-ASR requires the exact GlmAsrForConditionalGeneration architecture")
    if config.get("vision_config"):
        raise ValueError("modern GLM-ASR audio export does not support a vision encoder")
    if config.get("quantization_config"):
        raise ValueError("modern GLM-ASR M1 requires the original unquantized BF16 source")
    allowed_global = {
        "architectures", "model_type", "audio_config", "text_config", "hidden_size",
        "audio_token_id", "projector_hidden_act", "vocab_size", "dtype", "torch_dtype",
        "transformers_version", "_name_or_path", "_commit_hash", "auto_map",
        "vision_config", "quantization_config", "merge_factor", "stack_factor", "downsample_factor",
        "chunk_size_feed_forward", "is_encoder_decoder",
    } | HF_METADATA_FIELDS
    if unknown := set(config) - allowed_global:
        raise ValueError(f"unknown modern GLM-ASR configuration fields: {sorted(unknown)}")
    for key in ("dtype", "torch_dtype"):
        if key in config and config[key] != "bfloat16":
            raise ValueError(f"modern GLM-ASR requires {key}=bfloat16")
    for key, expected_value in (("chunk_size_feed_forward", 0), ("is_encoder_decoder", False)):
        if key in config and config[key] != expected_value:
            raise ValueError(f"unsupported modern GLM-ASR {key}: {config[key]!r}")
    audio = config.get("audio_config")
    text = config.get("text_config")
    if not isinstance(audio, dict) or not isinstance(text, dict):
        raise ValueError("modern GLM-ASR requires audio_config and text_config objects")
    expected = {
        "model_type": "glmasr_encoder",
        "hidden_size": 1280,
        "intermediate_size": 5120,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "num_key_value_heads": 20,
        "head_dim": 64,
        "hidden_act": "gelu",
        "max_position_embeddings": 1500,
        "attention_dropout": 0.0,
        "num_mel_bins": 128,
        "partial_rotary_factor": 0.5,
    }
    for key, value in expected.items():
        if audio.get(key) != value:
            raise ValueError(f"unsupported modern GLM-ASR audio_config.{key}: {audio.get(key)!r}; expected {value!r}")
    allowed_audio = set(expected) | {
        "initializer_range", "rope_parameters", "layer_norm_eps",
        "dtype", "chunk_size_feed_forward", "is_encoder_decoder",
    } | HF_METADATA_FIELDS
    if unknown := set(audio) - allowed_audio:
        raise ValueError(f"unknown modern GLM-ASR audio configuration fields: {sorted(unknown)}")
    if audio.get("layer_norm_eps", 1e-5) != 1e-5:
        raise ValueError("modern GLM-ASR LayerNorm epsilon must be 1e-5")
    if audio.get("dtype") not in (None, "bfloat16"):
        raise ValueError("modern GLM-ASR audio dtype must be BF16")
    for key, expected_value in (("chunk_size_feed_forward", 0), ("is_encoder_decoder", False)):
        if key in audio and audio[key] != expected_value:
            raise ValueError(f"unsupported modern GLM-ASR audio_config.{key}: {audio[key]!r}")
    rope = audio.get("rope_parameters")
    if rope != {"partial_rotary_factor": 0.5, "rope_theta": 10000.0, "rope_type": "default"}:
        raise ValueError(f"unsupported modern GLM-ASR rope_parameters: {rope!r}")
    if text.get("hidden_size") != 2048 or config.get("hidden_size") != 2048:
        raise ValueError("modern GLM-ASR projector requires text hidden_size=2048")
    if config.get("projector_hidden_act") != "gelu":
        raise ValueError("modern GLM-ASR projector_hidden_act must be gelu")
    if text.get("max_position_embeddings") != 8192:
        raise ValueError("modern GLM-ASR requires text max_position_embeddings=8192")
    if config.get("audio_token_id") != 59260:
        raise ValueError("modern GLM-ASR requires audio_token_id=59260")
    # These operations are fixed by the reviewed Transformers implementation.
    for key in ("merge_factor", "stack_factor", "downsample_factor"):
        if key in config and config[key] != 4:
            raise ValueError(f"unsupported modern GLM-ASR {key}: {config[key]!r}")
    feature = processor.get("feature_extractor")
    if processor.get("processor_class") != "GlmAsrProcessor" or not isinstance(feature, dict):
        raise ValueError("modern GLM-ASR requires the GlmAsrProcessor feature_extractor configuration")
    allowed_processor = {"audio_token", "default_transcription_prompt", "feature_extractor", "max_audio_len", "processor_class"}
    if unknown := set(processor) - allowed_processor:
        raise ValueError(f"unknown modern GLM-ASR processor configuration fields: {sorted(unknown)}")
    if processor.get("audio_token") != "<|pad|>" or processor.get("max_audio_len") != 655:
        raise ValueError("modern GLM-ASR requires audio_token='<|pad|>' and max_audio_len=655")
    if not isinstance(processor.get("default_transcription_prompt"), str):
        raise ValueError("modern GLM-ASR requires a string default_transcription_prompt")
    expected_feature = {
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "chunk_length": 30,
        "n_samples": 480000,
        "nb_max_frames": 3000,
        "dither": 0.0,
        "padding_side": "right",
        "padding_value": 0.0,
        "return_attention_mask": False,
    }
    for key, value in expected_feature.items():
        if feature.get(key) != value:
            raise ValueError(f"unsupported modern GLM-ASR feature_extractor.{key}: {feature.get(key)!r}; expected {value!r}")
    if unknown := set(feature) - set(expected_feature):
        raise ValueError(f"unknown modern GLM-ASR feature extractor fields: {sorted(unknown)}")


def expected_audio_tensors(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Source tensor set and shapes; no learned positions or synthetic boundary vectors."""
    audio = config["audio_config"]
    hidden = audio["hidden_size"]
    intermediate = audio["intermediate_size"]
    text_hidden = config["text_config"]["hidden_size"]
    tensors = {
        "audio_tower.conv1.weight": (hidden, audio["num_mel_bins"], 3),
        "audio_tower.conv1.bias": (hidden,),
        "audio_tower.conv2.weight": (hidden, hidden, 3),
        "audio_tower.conv2.bias": (hidden,),
        "audio_tower.norm.weight": (hidden,),
        "audio_tower.norm.bias": (hidden,),
        "multi_modal_projector.linear_1.weight": (text_hidden * 2, intermediate),
        "multi_modal_projector.linear_1.bias": (text_hidden * 2,),
        "multi_modal_projector.linear_2.weight": (text_hidden, text_hidden * 2),
        "multi_modal_projector.linear_2.bias": (text_hidden,),
    }
    for layer in range(audio["num_hidden_layers"]):
        prefix = f"audio_tower.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            for suffix in ("weight", "bias"):
                tensors[prefix + f"{norm}.{suffix}"] = (hidden,)
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[prefix + f"self_attn.{projection}.weight"] = (hidden, hidden)
            if projection != "k_proj":
                tensors[prefix + f"self_attn.{projection}.bias"] = (hidden,)
        tensors[prefix + "mlp.fc1.weight"] = (intermediate, hidden)
        tensors[prefix + "mlp.fc1.bias"] = (intermediate,)
        tensors[prefix + "mlp.fc2.weight"] = (hidden, intermediate)
        tensors[prefix + "mlp.fc2.bias"] = (hidden,)
    return tensors


@ModelBase.register(ARCHITECTURE)
class GlmAsrNanoAudioModel(MmprojModel):
    has_vision_encoder = False
    has_audio_encoder = True

    def __init__(self, *args, **kwargs):
        ftype = kwargs.get("ftype", args[1] if len(args) > 1 else None)
        if ftype != gguf.LlamaFileType.MOSTLY_BF16:
            raise ValueError("modern GLM-ASR audio M1 supports only --outtype bf16")
        # This exact new architecture selects its own all-BF16 storage contract.
        kwargs["reex_outtype_all"] = True
        super().__init__(*args, **kwargs)
        if self.ftype != gguf.LlamaFileType.MOSTLY_BF16:
            raise ValueError("modern GLM-ASR audio M1 supports only --outtype bf16")
        if self.is_big_endian or self.remote_hf_model_id is not None:
            raise ValueError("modern GLM-ASR audio M1 requires local little-endian export")
        if self._gptq_adapter is not None or self.vision_quant_active or self.fuse_qkv:
            raise ValueError("modern GLM-ASR audio M1 does not support sidecars, quantization modes or fused QKV")
        validate_audio_config(self.global_config, self.preprocessor_config)
        self._expected_audio_tensors = expected_audio_tensors(self.global_config)
        actual = set(self.model_tensors)
        expected = set(self._expected_audio_tensors)
        if actual != expected:
            raise ValueError(f"modern GLM-ASR audio tensor set mismatch: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}")
        self._converted_source_names: set[str] = set()

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], torch.Tensor]]) -> tuple[str, Callable[[], torch.Tensor]] | None:
        name, _ = item
        if name.startswith("language_model."):
            return None
        if not name.startswith(("audio_tower.", "multi_modal_projector.")):
            raise ValueError(f"unknown modern GLM-ASR source tensor: {name!r}")
        return item

    def get_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in super().get_tensors():
            expected = self._expected_audio_tensors[name]
            if tuple(tensor.shape) != expected:
                raise ValueError(f"modern GLM-ASR tensor shape mismatch for {name}: {tuple(tensor.shape)} != {expected}")
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"modern GLM-ASR requires BF16 source tensor {name}, got {tensor.dtype}")
            yield name, tensor

    def map_tensor_name(self, name: str, try_suffixes: Sequence[str] = (".weight", ".bias")) -> str:
        del try_suffixes
        stem, separator, suffix = name.rpartition(".")
        if not separator or suffix not in ("weight", "bias"):
            raise ValueError(f"unknown modern GLM-ASR tensor: {name!r}")
        fixed = {
            "audio_tower.conv1": "a.conv1d.1",
            "audio_tower.conv2": "a.conv1d.2",
            "audio_tower.norm": "a.post_ln",
            "multi_modal_projector.linear_1": "mm.a.mlp.1",
            "multi_modal_projector.linear_2": "mm.a.mlp.2",
        }
        if stem in fixed:
            return fixed[stem] + "." + suffix
        parts = stem.split(".")
        if len(parts) >= 4 and parts[:2] == ["audio_tower", "layers"] and parts[2].isdecimal():
            layer = int(parts[2])
            if not 0 <= layer < self.block_count:
                raise ValueError(f"modern GLM-ASR layer index out of range: {layer}")
            layer_map = {
                "input_layernorm": "ln1",
                "post_attention_layernorm": "ln2",
                "self_attn.q_proj": "attn_q",
                "self_attn.k_proj": "attn_k",
                "self_attn.v_proj": "attn_v",
                "self_attn.o_proj": "attn_out",
                "mlp.fc1": "ffn_up",
                "mlp.fc2": "ffn_down",
            }
            if target := layer_map.get(".".join(parts[3:])):
                if target == "attn_k" and suffix == "bias":
                    raise ValueError("modern GLM-ASR does not have a K projection bias")
                return f"a.blk.{layer}.{target}.{suffix}"
        raise ValueError(f"unknown modern GLM-ASR tensor: {name!r}")

    def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None) -> Iterable[tuple[str, torch.Tensor]]:
        del bid
        if name in self._converted_source_names:
            raise ValueError(f"duplicate modern GLM-ASR source tensor: {name}")
        self._converted_source_names.add(name)
        # Retain HF split-half partial RoPE and all source shapes, including conv biases.
        yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        return gguf.GGMLQuantizationType.BF16

    def prepare_tensors(self):
        self._converted_source_names.clear()
        super().prepare_tensors()
        if self._converted_source_names != set(self._expected_audio_tensors):
            raise ValueError("modern GLM-ASR export did not consume every audio tensor exactly once")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        writer = self.gguf_writer
        writer.add_clip_has_vision_encoder(False)
        writer.add_string("clip.projector_type", PROJECTOR_TYPE)
        writer.add_string("clip.audio.projector_type", PROJECTOR_TYPE)
        writer.add_audio_num_mel_bins(self.hparams["num_mel_bins"])
        writer.add_audio_head_count_kv(self.hparams["num_key_value_heads"])
        writer.add_audio_head_dim(self.hparams["head_dim"])
        writer.add_audio_attention_layernorm_eps(1e-5)
        writer.add_audio_stack_factor(4)
        writer.add_audio_max_pos_emb(self.hparams["max_position_embeddings"])
        integers = {
            "schema_version": 1,
            "rotary_dimension_count": 32,
            "sample_rate": 16000,
            "fft_size": 400,
            "hop_length": 160,
            "chunk_samples": 480000,
            "max_mel_frames": 3000,
            "processor.max_audio_seconds": 655,
            "processor.max_windows": 21,
            "processor.max_effective_samples": 10080000,
            "text_context_length": 8192,
            "projector.input_dimension": 5120,
            "projector.hidden_dimension": 4096,
            "projector.output_dimension": 2048,
            "audio_token_id": 59260,
            "audio_start_token_id": 59261,
            "audio_end_token_id": 59262,
        }
        for key, value in integers.items():
            writer.add_uint32(AUDIO_METADATA_PREFIX + key, value)
        strings = {
            "activation": "gelu",
            "projector.activation": "gelu",
            "rope.type": "default",
            "rope.layout": "split-half",
            "stack.layout": "time-contiguous",
            "valid_mel_formula": "ceil(valid_samples/hop_length)",
            "valid_projection_formula": "floor(ceil(valid_mel/2)/stack_factor)",
            "windowing": "waveform-first-no-empty-tail",
            "stft.window": "hann-periodic",
            "stft.padding": "center-reflect",
            "weight_storage": "BF16",
            "source_tensor_transform": "identity",
            "default_transcription_prompt": self.preprocessor_config["default_transcription_prompt"],
        }
        for key, value in strings.items():
            writer.add_string(AUDIO_METADATA_PREFIX + key, value)
        writer.add_float32(AUDIO_METADATA_PREFIX + "rope.theta", 10000.0)
        writer.add_float32(AUDIO_METADATA_PREFIX + "rope.partial_factor", 0.5)
        writer.add_float32(AUDIO_METADATA_PREFIX + "mel.floor", 1e-10)
        writer.add_array(AUDIO_METADATA_PREFIX + "conv.kernel_sizes", [3, 3])
        writer.add_array(AUDIO_METADATA_PREFIX + "conv.strides", [1, 2])
        writer.add_array(AUDIO_METADATA_PREFIX + "conv.padding", [1, 1])
        add_pair_metadata(writer, self.dir_model, role="audio")
