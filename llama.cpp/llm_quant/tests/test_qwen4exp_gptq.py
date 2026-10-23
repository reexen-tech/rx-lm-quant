from __future__ import annotations

from pathlib import Path
import json

import pytest
import torch
import torch.nn as nn

pytest.importorskip("transformers", minversion="5.16.1")

import export_gptq_hf
from llm_quant.adapters import resolve_model_adapter
from llm_quant.gptq import layer_runner
from llm_quant.gptq.adapters import get_model_adapter
from llm_quant.gptq.layer_runner import _move_layer
from llm_quant.gptq.sidecar import SidecarShardWriter
from llm_quant.targets import get_model_target_policy, select_layer_linears


def _tiny_text_config() -> dict:
    # Every GPTQ input width is divisible by the physical Q64 block size.
    return {
        "vocab_size": 128,
        "hidden_size": 64,
        "head_dim": 32,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hc_count": 4,
        "hc_lowrank": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 64,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "ple_layer_ids": [1],
        "ple_embed_dim": 64,
        "split_ngram_parts": 64,
        "ngram_size": 3,
        "heads_per_ngram": 1,
        "ngram_vocab_size_base": 13,
        "make_ngram_vocab_size_divisible_by": 64,
        "eos_token_id": 1,
        "bos_token_id": 0,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": False,
            "mrope_section": [1, 1, 2],
        },
    }


def _tiny_multimodal_model():
    from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration

    config = Qwen4ExpConfig(
        text_config=_tiny_text_config(),
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        image_token_id=100,
    )
    return Qwen4ExpForConditionalGeneration(config)


class _Tokenizer:
    def save_pretrained(self, directory: Path) -> None:
        (directory / "tokenizer_config.json").write_text("{}")


def test_qwen4exp_targets_include_fused_indexer() -> None:
    model = _tiny_multimodal_model()
    adapter = resolve_model_adapter(model)
    assert adapter.model_family == "qwen4exp"
    assert adapter.is_multimodal
    assert adapter.is_moe
    assert adapter.dtype == torch.bfloat16
    assert adapter.tensor_prefix() == "model.language_model.layers"
    assert get_model_adapter(model).text_model is model.model.language_model

    policy = get_model_target_policy("qwen4exp", model.config.text_config)
    layers = model.model.language_model.layers
    linear_targets = select_layer_linears(policy, layers[0], 0)
    sparse_targets = select_layer_linears(policy, layers[1], 1)
    assert "ple.key_proj" in linear_targets
    assert "ple.value_proj" in linear_targets
    assert "self_attn.q_proj" in sparse_targets
    assert "self_attn.indexer.index_qk_proj" in sparse_targets
    assert "mlp.shared_expert_gate" not in sparse_targets
    policy.validate_routed_experts(1, {"mlp.experts"})

    layers[1].self_attn.indexer.index_qk_proj = None
    with pytest.raises(RuntimeError, match="index_qk_proj"):
        select_layer_linears(policy, layers[1], 1)


def test_ple_table_stays_on_cpu_when_layer_moves() -> None:
    layer = nn.Module()
    layer.projection = nn.Linear(64, 64, bias=False)
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    table = nn.Embedding(16, 64)
    layer.ple.ple_embedding.ngram_embedding = table

    _move_layer(layer, "meta")
    assert layer.projection.weight.device.type == "meta"
    assert layer.ple.ple_embedding.ngram_embedding is table
    assert table.weight.device.type == "cpu"


@pytest.mark.parametrize("bits", [8, 4])
def test_qwen4exp_exports_hf_and_sidecar_with_q8_indexer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    bits: int,
) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    model = _tiny_multimodal_model()
    model.save_pretrained(source, safe_serialization=True)

    monkeypatch.setattr(
        export_gptq_hf.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: _Tokenizer(),
    )
    monkeypatch.setattr(
        layer_runner,
        "get_calib_dataset",
        lambda **_kwargs: [torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])],
    )

    main_format = f"Q{bits}_0_64"
    export_gptq_hf.export_gptq_hf(
        str(source), str(output), device="cpu", bits=bits,
        format_name=main_format, n_samples=1, seq_len=8,
    )
    if bits == 4:
        # Resume must unpack the Q8 Indexer entries inside a Q4 sidecar.
        export_gptq_hf.export_gptq_hf(
            str(source), str(output), device="cpu", resume=True, bits=bits,
            format_name=main_format, n_samples=1, seq_len=8,
        )

    manifest = torch.load(output / f"gptq_{main_format.lower()}.pt", weights_only=True)
    assert len(manifest["shards"]) == 2
    assert manifest["quantization_config"]["model_family"] == "Qwen3.8-Flash-Next"
    mode = "gptq"
    assert manifest["quantization_config"]["indexer_qk_mode"] == mode
    assert manifest["source_signature"]["indexer_qk_mode"] == mode
    assert manifest["quantization_config"]["indexer_qk_format"] == "Q8_0_64"
    assert json.loads((output / "gptq_export_meta.json").read_text())["indexer_qk_mode"] == mode
    shard = torch.load(output / f"gptq_{main_format.lower()}.layer001.pt", weights_only=True)
    names = set(shard["tensors"])
    assert "model.language_model.layers.1.self_attn.q_proj.weight" in names
    assert any(".mlp.experts." in name for name in names)
    q_name = "blk.1.indexer.q_proj.weight"
    k_name = "blk.1.indexer.k_proj.weight"
    assert q_name in names
    assert k_name in names
    if bits == 4:
        assert shard["tensors"][q_name]["format"] == "Q8_0_64"
        assert shard["tensors"][k_name]["format"] == "Q8_0_64"

    from transformers import AutoModelForImageTextToText

    restored = AutoModelForImageTextToText.from_pretrained(output, dtype=torch.bfloat16)
    indexer_after = (
        restored.model.language_model.layers[1]
        .self_attn.indexer.index_qk_proj.weight.detach()
    )
    from llm_quant.gptq.formats import Q8_0_64

    recovered = []
    for name in (q_name, k_name):
        entry = shard["tensors"][name]
        codes, scales = Q8_0_64.unpack(entry["packed"], logical_size=64)
        recovered.append(Q8_0_64.dequantize(codes, scales).to(torch.bfloat16))
    assert torch.equal(indexer_after, torch.cat(recovered))

    import gguf
    from conversion.qwen4exp import Qwen4ExpTextModel

    def set_test_vocab(instance: Qwen4ExpTextModel) -> None:
        instance.gguf_writer.add_tokenizer_model("gpt2")
        instance.gguf_writer.add_tokenizer_pre("qwen2")
        instance.gguf_writer.add_token_list(["<unk>", "<bos>", "<eos>"])

    monkeypatch.setattr(Qwen4ExpTextModel, "set_vocab", set_test_vocab)
    monkeypatch.setattr(Qwen4ExpTextModel, "no_mtp", True)
    gguf_path = tmp_path / f"model-indexer-{mode}.gguf"
    converter = Qwen4ExpTextModel(
        output, gguf.LlamaFileType.MOSTLY_BF16, gguf_path,
        eager=True, reex_outtype_all=True,
    )
    converter.set_vocab()
    converter.write()
    reader = gguf.GGUFReader(gguf_path)
    types = {tensor.name: tensor.tensor_type for tensor in reader.tensors}
    indexer_type = gguf.GGMLQuantizationType.Q8_0_64
    assert types[q_name] == indexer_type
    assert types[k_name] == indexer_type
    assert "qwen4exp.indexer_qk_mode" in reader.fields
    assert reader.fields["qwen4exp.indexer_qk_mode"].parts[-1].tobytes().decode() == mode
    assert reader.fields["qwen4exp.indexer_qk_format"].contents() == "Q8_0_64"
    if bits == 4:
        assert types["blk.1.attn_q.weight"] == gguf.GGMLQuantizationType.Q4_0_64

    from validate_gptq_gguf import validate_gguf, validate_sidecar

    validate_gguf(validate_sidecar(output / f"gptq_{main_format.lower()}.pt"), gguf_path)


def test_qwen4exp_sidecar_mode_rejects_old_and_cross_mode_cache(tmp_path: Path) -> None:
    from llm_quant.gptq.gguf_adapter import GPTQGGUFAdapter

    hparams = {"model_type": "qwen4_exp", "text_config": _tiny_text_config()}
    legacy = SidecarShardWriter(
        tmp_path,
        source_model="tiny-qwen4exp",
        source_signature={"model": "tiny-qwen4exp"},
        quantization_config={"indexer_q_rows": 32, "indexer_k_rows": 16},
        format_name="Q8_0_64",
    )
    legacy.finish()
    with pytest.raises(ValueError, match="lacks indexer_qk_mode"):
        GPTQGGUFAdapter.load(tmp_path, hparams)

    current = SidecarShardWriter(
        tmp_path,
        source_model="tiny-qwen4exp",
        source_signature={"model": "tiny-qwen4exp", "indexer_qk_mode": "bf16"},
        quantization_config={"indexer_q_rows": 32, "indexer_k_rows": 16, "indexer_qk_mode": "bf16"},
        format_name="Q8_0_64",
    )
    current.finish()
    with pytest.raises(ValueError, match="sidecar source mismatch"):
        SidecarShardWriter(
            tmp_path,
            source_model="tiny-qwen4exp",
            source_signature={"model": "tiny-qwen4exp", "indexer_qk_mode": "gptq"},
            quantization_config={"indexer_q_rows": 32, "indexer_k_rows": 16, "indexer_qk_mode": "gptq"},
            resume=True,
            format_name="Q8_0_64",
        )
