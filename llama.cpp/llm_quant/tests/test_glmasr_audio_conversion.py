from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock

import torch

from conversion import ModelType, MMPROJ_MODEL_MAP, get_model_architecture, get_model_class
from conversion.base import gguf
from llm_quant.glmasr_nano.converter import GlmAsrNanoAudioModel, expected_audio_tensors, validate_audio_config


def model_config():
    return {
        "architectures": ["GlmAsrForConditionalGeneration"],
        "model_type": "glmasr",
        "hidden_size": 2048,
        "audio_token_id": 59260,
        "projector_hidden_act": "gelu",
        "text_config": {"hidden_size": 2048, "max_position_embeddings": 8192},
        "audio_config": {
            "model_type": "glmasr_encoder", "hidden_size": 1280,
            "intermediate_size": 5120, "num_hidden_layers": 32,
            "num_attention_heads": 20, "num_key_value_heads": 20,
            "head_dim": 64, "hidden_act": "gelu", "max_position_embeddings": 1500,
            "attention_dropout": 0.0, "num_mel_bins": 128,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0, "rope_type": "default"},
        },
    }


def processor_config():
    return {
        "processor_class": "GlmAsrProcessor",
        "audio_token": "<|pad|>",
        "max_audio_len": 655,
        "default_transcription_prompt": "Please transcribe this audio into text",
        "feature_extractor": {
            "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 128,
            "sampling_rate": 16000, "n_fft": 400, "hop_length": 160,
            "chunk_length": 30, "n_samples": 480000, "nb_max_frames": 3000,
            "dither": 0.0, "padding_side": "right", "padding_value": 0.0,
            "return_attention_mask": False,
        },
    }


class GlmAsrAudioConversionTests(unittest.TestCase):
    def converter_stub(self):
        model = GlmAsrNanoAudioModel.__new__(GlmAsrNanoAudioModel)
        model.block_count = 32
        model._converted_source_names = set()
        return model

    def test_exact_architecture_keeps_legacy_registration(self):
        from conversion.ultravox import GlmASRWhisperEncoderModel

        architecture = get_model_architecture(model_config(), ModelType.MMPROJ)
        self.assertEqual(MMPROJ_MODEL_MAP[architecture], "ultravox")
        self.assertIs(get_model_class(architecture, mmproj=True), GlmAsrNanoAudioModel)
        self.assertIs(get_model_class("GlmasrModel", mmproj=True), GlmASRWhisperEncoderModel)
        self.assertIsNot(GlmAsrNanoAudioModel, GlmASRWhisperEncoderModel)

    def test_complete_mapping_preserves_unique_audio_namespace(self):
        model = self.converter_stub()
        names = expected_audio_tensors(model_config())
        targets = [model.map_tensor_name(name) for name in names]
        self.assertEqual(len(names), 490)
        self.assertEqual(len(set(targets)), len(names))
        self.assertTrue(all(name.startswith(("a.", "mm.a.")) for name in targets))
        self.assertIn("a.blk.0.ln1.weight", targets)
        self.assertIn("a.blk.31.ln2.bias", targets)
        self.assertIn("a.blk.0.ffn_up.weight", targets)
        self.assertIn("a.blk.31.ffn_down.bias", targets)
        self.assertIn("mm.a.mlp.1.weight", targets)
        self.assertIn("mm.a.mlp.2.bias", targets)
        self.assertIn("a.post_ln.bias", targets)
        self.assertFalse(any("position" in name or "norm_pre" in name for name in targets))

    def test_source_tensors_are_identity_including_partial_rope_qk_and_conv_bias(self):
        model = self.converter_stub()
        for name in ("audio_tower.conv1.bias", "audio_tower.layers.0.self_attn.q_proj.weight", "audio_tower.layers.0.self_attn.k_proj.weight"):
            data = torch.arange(24).reshape(6, 4)
            output = list(model.modify_tensors(data, name, None))
            self.assertEqual(len(output), 1)
            self.assertIs(output[0][1], data)
            self.assertEqual(model.tensor_force_quant(name, output[0][0], None, data.ndim), gguf.GGMLQuantizationType.BF16)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(model.modify_tensors(data, "audio_tower.conv1.bias", None))

    def test_no_silent_unknown_or_legacy_mapping(self):
        model = self.converter_stub()
        for name in ("audio_tower.layers.32.self_attn.q_proj.weight", "audio_tower.layers.0.self_attn.k_proj.bias", "audio_tower.embed_positions.weight", "audio_tower.layers.0.mlp.fc3.weight", "audio_encoder.whisper.conv1.weight"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                model.map_tensor_name(name)
        self.assertIsNone(model.filter_tensors(("language_model.model.norm.weight", Mock())))
        with self.assertRaisesRegex(ValueError, "unknown"):
            model.filter_tensors(("unexpected_encoder.weight", Mock()))

    def test_supported_profile_without_merge_factor(self):
        validate_audio_config(model_config(), processor_config())

    def test_unsupported_config_fails_explicitly(self):
        changes = (
            ("hidden_act", "silu"), ("head_dim", 128),
            ("partial_rotary_factor", 1.0), ("num_key_value_heads", 4),
            ("unknown_semantic_mode", True),
            ("rope_parameters", {"rope_type": "linear", "factor": 2}),
        )
        for key, value in changes:
            config = deepcopy(model_config())
            config["audio_config"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_audio_config(config, processor_config())
        processor = processor_config()
        processor["feature_extractor"]["hop_length"] = 80
        with self.assertRaisesRegex(ValueError, "hop_length"):
            validate_audio_config(model_config(), processor)

    def test_non_bf16_export_rejected_before_model_read(self):
        for ftype in (gguf.LlamaFileType.MOSTLY_F16, gguf.LlamaFileType.MOSTLY_Q8_0, gguf.LlamaFileType.GUESSED):
            with self.subTest(ftype=ftype), self.assertRaisesRegex(ValueError, "only --outtype bf16"):
                GlmAsrNanoAudioModel(Path("/nonexistent"), ftype, Path("unused.gguf"))

    def test_tensor_shapes_and_dtype_checked_before_conversion(self):
        model = self.converter_stub()
        model._expected_audio_tensors = {"audio_tower.conv1.bias": (1280,)}
        model.model_tensors = {"audio_tower.conv1.bias": lambda: torch.zeros(1280, dtype=torch.float16)}
        with self.assertRaisesRegex(ValueError, "BF16 source"):
            list(model.get_tensors())
        model.model_tensors = {"audio_tower.conv1.bias": lambda: torch.zeros(64, dtype=torch.bfloat16)}
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            list(model.get_tensors())


if __name__ == "__main__":
    unittest.main()
