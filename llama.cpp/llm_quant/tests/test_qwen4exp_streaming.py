"""Regression checks for bounded-memory Qwen4Exp SpinQuant and GPTQ exports."""

from __future__ import annotations

import tempfile
import unittest
import sys
import json
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))

import export_gptq_hf
from llm_quant.gptq import layer_runner
from llm_quant.spinquant.hadamard import random_signed_permutation_matrix
from llm_quant.qwen4exp_streaming import (
    CheckpointIndex, ShardedNgramEmbedding, export_spinquant_shards,
    load_gptq_layer,
)
from llm_quant.spinquant.runner import run_spinquant


def _model() -> Qwen4ExpForConditionalGeneration:
    text = {
        "vocab_size": 128, "hidden_size": 64, "head_dim": 32,
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
        "hc_count": 4, "hc_lowrank": 64, "num_attention_heads": 4,
        "num_key_value_heads": 1, "linear_key_head_dim": 32,
        "linear_value_head_dim": 64, "linear_num_key_heads": 1,
        "linear_num_value_heads": 1, "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64, "num_experts": 2,
        "num_experts_per_tok": 1, "indexer_n_heads": 2,
        "indexer_kv_heads": 1, "indexer_head_dim": 16,
        "indexer_budget": 8, "indexer_compress_ratio": 2,
        "ple_layer_ids": [1], "ple_embed_dim": 64, "split_ngram_parts": 64,
        "ngram_size": 3, "heads_per_ngram": 1,
        "ngram_vocab_size_base": 13, "make_ngram_vocab_size_divisible_by": 64,
        "eos_token_id": 1, "bos_token_id": 0,
        "rope_parameters": {
            "rope_type": "default", "rope_theta": 10000,
            "partial_rotary_factor": 0.25, "mrope_interleaved": False,
            "mrope_section": [1, 1, 2],
        },
    }
    config = Qwen4ExpConfig(
        text_config=text,
        vision_config={
            "depth": 1, "hidden_size": 64, "intermediate_size": 128,
            "num_heads": 4, "out_hidden_size": 64, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2,
        },
        image_token_id=100,
    )
    return Qwen4ExpForConditionalGeneration(config).to(torch.bfloat16).eval()


class _Tokenizer:
    pass


class Qwen4ExpStreamingTest(unittest.TestCase):
    def test_ple_rejects_signed_r1_before_writing_shards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "output"
            r1_path = Path(directory) / "signed_r1.pt"
            _model().save_pretrained(source, safe_serialization=True)
            torch.save(random_signed_permutation_matrix(64), r1_path)
            with self.assertRaisesRegex(ValueError, "unsigned R1 permutation"):
                export_spinquant_shards(
                    source, output, seed=0, r1_path=str(r1_path),
                    save_r1_path=None, resume=False,
                )
            self.assertFalse(output.exists())

    def test_unchanged_shard_uses_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "output"
            source.mkdir()
            (source / "config.json").write_text(json.dumps({
                "model_type": "qwen4_exp",
                "text_config": {"hidden_size": 64, "hc_count": 4},
            }))
            save_file({"unchanged.weight": torch.arange(8)}, source / "model.safetensors")
            for resume in (False, True):
                export_spinquant_shards(
                    source, output, seed=0, r1_path=None,
                    save_r1_path=None, resume=resume,
                )
            self.assertTrue((output / "model.safetensors").is_symlink())
            self.assertEqual(
                (output / "model.safetensors").resolve(),
                (source / "model.safetensors").resolve(),
            )

    def test_sharded_r1_matches_in_memory_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "output"
            model = _model()
            model.save_pretrained(source, safe_serialization=True)
            expected = Qwen4ExpForConditionalGeneration.from_pretrained(
                source, dtype=torch.bfloat16,
            ).eval()
            run_spinquant(expected, seed=7, apply_r2=False, apply_r4=False)
            export_spinquant_shards(
                source, output, seed=7, r1_path=None,
                save_r1_path=None, resume=False,
            )
            export_spinquant_shards(
                source, output, seed=7, r1_path=None,
                save_r1_path=None, resume=True,
            )
            actual = Qwen4ExpForConditionalGeneration.from_pretrained(
                output, dtype=torch.bfloat16,
            ).eval()
            for name, tensor in expected.state_dict().items():
                self.assertTrue(torch.equal(tensor, actual.state_dict()[name]), name)
            index = CheckpointIndex(output)
            layer = load_gptq_layer(index, model.config, 0)
            self.assertIsInstance(
                layer.ple.ple_embedding.ngram_embedding, ShardedNgramEmbedding,
            )
            table = expected.model.language_model.layers[0].ple.ple_embedding.ngram_embedding.weight
            ids = torch.tensor([[0, 3, 15, 24, 63]])
            self.assertTrue(torch.equal(
                layer.ple.ple_embedding.ngram_embedding(ids), table[ids],
            ))

    def test_streaming_gptq_resume_and_gguf_sidecar(self) -> None:
        import gguf
        from conversion.qwen4exp import Qwen4ExpTextModel
        from validate_gptq_gguf import validate_gguf, validate_sidecar

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, spin, output = root / "source", root / "spin", root / "output"
            _model().save_pretrained(source, safe_serialization=True)
            export_spinquant_shards(
                source, spin, seed=0, r1_path=None,
                save_r1_path=None, resume=False,
            )
            with patch.object(export_gptq_hf.AutoTokenizer, "from_pretrained", return_value=_Tokenizer()), \
                 patch.object(layer_runner, "get_calib_dataset", return_value=[torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])]):
                for resume in (False, True):
                    export_gptq_hf.export_gptq_hf(
                        str(spin), str(output), device="cpu", bits=8,
                        format_name="Q8_0_64", n_samples=1, seq_len=8,
                        streaming=True, resume=resume,
                    )
            self.assertTrue((output / "model.safetensors").is_symlink())
            self.assertEqual(len(list(output.glob("gptq_q8_0_64.layer*.pt"))), 2)

            def set_vocab(converter):
                converter.gguf_writer.add_tokenizer_model("gpt2")
                converter.gguf_writer.add_tokenizer_pre("qwen2")
                converter.gguf_writer.add_token_list(["<unk>", "<bos>", "<eos>"])

            gguf_path = root / "model.gguf"
            with patch.object(Qwen4ExpTextModel, "set_vocab", set_vocab), \
                 patch.object(Qwen4ExpTextModel, "no_mtp", True):
                converter = Qwen4ExpTextModel(
                    output, gguf.LlamaFileType.MOSTLY_BF16, gguf_path,
                    eager=True, reex_outtype_all=True,
                )
                converter.set_vocab()
                converter.write()
            validate_gguf(
                validate_sidecar(output / "gptq_q8_0_64.pt"), gguf_path,
            )
            shard = torch.load(
                output / "gptq_q8_0_64.layer001.pt",
                weights_only=True,
            )
            self.assertIn("blk.1.indexer.q_proj.weight", shard["tensors"])
            self.assertIn("blk.1.indexer.k_proj.weight", shard["tensors"])


if __name__ == "__main__":
    unittest.main()
