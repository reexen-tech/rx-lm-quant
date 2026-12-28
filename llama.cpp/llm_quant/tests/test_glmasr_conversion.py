from pathlib import Path
import unittest
from unittest.mock import Mock, patch, sentinel

from conversion import ModelType, TEXT_MODEL_MAP, get_model_architecture, get_model_class


class GlmAsrConversionTests(unittest.TestCase):
    architecture = "GlmAsrForConditionalGeneration"

    def model_config(self):
        return {
            "architectures": [self.architecture],
            "model_type": "glmasr",
            "audio_config": {"model_type": "glmasr_encoder"},
            "text_config": {
                "model_type": "llama",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "vocab_size": 59264,
            },
        }

    def test_modern_config_resolves_llama_decoder_without_nested_architectures(self):
        architecture = get_model_architecture(self.model_config(), ModelType.TEXT)

        self.assertEqual(architecture, self.architecture)
        self.assertEqual(TEXT_MODEL_MAP[architecture], "llama")
        converter = get_model_class(architecture)

        from conversion.llama import LlamaModel

        self.assertIs(converter, LlamaModel)

    def test_decoder_weights_are_normalized_and_audio_weights_are_excluded(self):
        converter = get_model_class(self.architecture)
        tensor = Mock()
        decoder_names = {
            "language_model.model.embed_tokens.weight": "model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight": "model.layers.0.self_attn.q_proj.weight",
            "language_model.model.norm.weight": "model.norm.weight",
            "language_model.lm_head.weight": "lm_head.weight",
        }
        for source, expected in decoder_names.items():
            with self.subTest(tensor=source):
                self.assertEqual(converter.filter_tensors((source, tensor)), (expected, tensor))

        audio_names = (
            "audio_tower.conv1.weight",
            "audio_tower.layers.0.self_attn.q_proj.weight",
            "audio_tower.norm.weight",
            "multi_modal_projector.linear_1.weight",
            "multi_modal_projector.linear_2.bias",
        )
        for name in audio_names:
            with self.subTest(tensor=name):
                self.assertIsNone(converter.filter_tensors((name, tensor)))

    def test_modern_and_legacy_architectures_use_glm_tokenizer(self):
        converter = get_model_class(self.architecture)
        for architecture in (self.architecture, "GlmasrModel"):
            with self.subTest(architecture=architecture):
                model = converter.__new__(converter)
                model.origin_hf_arch = architecture
                model.is_mistral_format = False
                model.dir_model = Path("/nonexistent/glmasr-conversion-test")
                with patch.object(model, "_set_vocab_glmedge", return_value=sentinel.vocab) as set_vocab:
                    self.assertIs(model.set_vocab(), sentinel.vocab)
                set_vocab.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
