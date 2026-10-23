from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig,
)

from llm_quant.artifacts import build_source_signature
from llm_quant.gptq.q4_0_64 import quantize_q4_0_64
from llm_quant.gptq.q8_0_64 import quantize_q8_0_64
from llm_quant.gptq.sidecar import write_sidecar_v3
from conversion import qwen as converter
from validate_gptq_gguf import validate_gguf, validate_sidecar

import gguf

def _write_tiny_qwen2(
    path: Path,
    *,
    sidecar_version: int = 3,
    bits: int = 4,
    format_name: str | None = None,
) -> None:
    vocabulary = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for token in ByteLevel.alphabet():
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    config = Qwen2Config(
        vocab_size=len(vocabulary),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.save_pretrained(path, safe_serialization=True)

    backend = Tokenizer(BPE(vocabulary, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    tokenizer.save_pretrained(path)

    tensors: dict[str, dict[str, torch.Tensor]] = {}
    quantize = quantize_q4_0_64 if bits == 4 else quantize_q8_0_64
    format_name = f"Q{bits}_0_64"
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or not name.startswith("model.layers."):
            continue
        result = quantize(module.weight.detach())
        tensors[f"{name}.weight"] = {
            "codes": result.codes.cpu(),
            "scales": result.scales.cpu(),
            "packed": result.packed.cpu(),
        }
    if sidecar_version != 3:
        torch.save(
            {
                "format": format_name,
                "version": sidecar_version,
                "tensors": tensors,
            },
            path / f"gptq_{format_name.lower()}.pt",
        )
    else:
        write_sidecar_v3(
            path,
            tensors,
            source_model=str(path),
            source_signature=build_source_signature(path),
            quantization_config={
                "algorithm": "gptq",
                "format": format_name,
            },
            format_name=format_name,
        )


def _write_tiny_qwen35(path: Path) -> None:
    config = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        tie_word_embeddings=False,
        use_cache=False,
    )
    model = Qwen3_5MoeForCausalLM(config).to(dtype=torch.bfloat16).eval()
    model.save_pretrained(path, safe_serialization=True)

    name = "model.layers.3.self_attn.q_proj.weight"
    weight = dict(model.named_parameters())[name].detach()
    result = quantize_q8_0_64(weight)
    write_sidecar_v3(
        path,
        {
            name: {
                "codes": result.codes.cpu(),
                "scales": result.scales.cpu(),
                "packed": result.packed.cpu(),
            }
        },
        source_model=str(path),
        source_signature=build_source_signature(path),
        quantization_config={
            "algorithm": "gptq",
            "format": "Q8_0_64",
        },
        format_name="Q8_0_64",
    )


@pytest.mark.parametrize(
    "format_name,bits",
    # === REEX BEGIN: narrowed release validation matrix ===
    [("Q4_0_64", 4), ("Q8_0_64", 8)],
    # === REEX END: narrowed release validation matrix ===
)
def test_sidecar_is_written_directly_to_gguf(
    tmp_path: Path, monkeypatch, format_name: str, bits: int
) -> None:
    model_path = tmp_path / "tiny-qwen2"
    model_path.mkdir()
    _write_tiny_qwen2(model_path, bits=bits, format_name=format_name)
    gguf_path = tmp_path / "tiny-qwen2-gptq.gguf"

    def set_test_vocab(instance: converter.Qwen2Model) -> None:
        instance.gguf_writer.add_tokenizer_model("gpt2")
        instance.gguf_writer.add_tokenizer_pre("qwen2")
        instance.gguf_writer.add_token_list(["<unk>", "<bos>", "<eos>"])

    monkeypatch.setattr(converter.Qwen2Model, "set_vocab", set_test_vocab)
    model = converter.Qwen2Model(
        model_path,
        gguf.LlamaFileType.MOSTLY_F16,
        gguf_path,
        eager=True,
    )
    model.set_vocab()
    model.write()
    expected_ftype = {
        "Q4_0_64": gguf.LlamaFileType.MOSTLY_Q4_0_64,
        "Q8_0_64": gguf.LlamaFileType.MOSTLY_Q8_0_64,
    }[format_name]
    assert model.ftype == expected_ftype
    tensors = validate_sidecar(model_path / f"gptq_{format_name.lower()}.pt")
    validate_gguf(tensors, gguf_path)
    leftover = {
        tensor.name: tensor.tensor_type
        for tensor in gguf.GGUFReader(gguf_path).tensors
        if tensor.name in {"token_embd.weight", "output.weight"}
    }
    assert leftover["token_embd.weight"] == gguf.GGMLQuantizationType.F16
    assert leftover["output.weight"] == gguf.GGMLQuantizationType.F16


def test_q8_sidecar_bf16_outtype_all_writes_other_tensors_as_bf16(
    tmp_path: Path, monkeypatch,
) -> None:
    model_path = tmp_path / "tiny-qwen35"
    model_path.mkdir()
    _write_tiny_qwen35(model_path)
    gguf_path = tmp_path / "tiny-qwen35-gptq-bf16.gguf"

    def set_test_vocab(instance: converter.Qwen3_5MoeTextModel) -> None:
        instance.gguf_writer.add_tokenizer_model("gpt2")
        instance.gguf_writer.add_tokenizer_pre("qwen2")
        instance.gguf_writer.add_token_list(["<unk>", "<bos>", "<eos>"])

    monkeypatch.setattr(
        converter.Qwen3_5MoeTextModel, "set_vocab", set_test_vocab
    )
    monkeypatch.setattr(converter.Qwen3_5MoeTextModel, "no_mtp", True)
    model = converter.Qwen3_5MoeTextModel(
        model_path,
        gguf.LlamaFileType.MOSTLY_BF16,
        gguf_path,
        eager=True,
        reex_outtype_all=True,
    )
    model.set_vocab()
    model.write()

    assert model.ftype == gguf.LlamaFileType.MOSTLY_Q8_0_64
    sidecar = validate_sidecar(model_path / "gptq_q8_0_64.pt")
    assert sidecar.scale_dtype == "bf16"
    validate_gguf(sidecar, gguf_path)

    reader = gguf.GGUFReader(gguf_path)
    file_type = reader.fields["general.file_type"].contents()
    assert file_type == gguf.LlamaFileType.MOSTLY_Q8_0_64.value
    tensor_types = {
        tensor.name: tensor.tensor_type for tensor in reader.tensors
    }
    assert set(tensor_types.values()) == {
        gguf.GGMLQuantizationType.Q8_0_64,
        gguf.GGMLQuantizationType.BF16,
    }
    assert {
        name
        for name, tensor_type in tensor_types.items()
        if tensor_type == gguf.GGMLQuantizationType.Q8_0_64
    } == {
        "blk.3.attn_q.weight",
        # Quantized Qwen3.5 GGUF packs linear-attention conv kernels as Q8.
        "blk.0.ssm_conv1d.weight",
        "blk.1.ssm_conv1d.weight",
        "blk.2.ssm_conv1d.weight",
    }
    for name in (
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.post_attention_norm.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_norm.weight",
    ):
        assert tensor_types[name] == gguf.GGMLQuantizationType.BF16, name


@pytest.mark.parametrize("target_kind", ["attention", "hc", "indexer"])
def test_qwen4exp_sidecar_conversion_preserves_indexer_split(
    tmp_path: Path, monkeypatch, target_kind: str,
) -> None:
    pytest.importorskip("transformers", minversion="5.16.1")
    from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration

    from conversion.qwen4exp import Qwen4ExpTextModel
    from llm_quant.gptq.sidecar import SidecarShardWriter
    from llm_quant.tests.test_qwen4exp_gptq import _tiny_text_config

    text_config = _tiny_text_config()
    text_config["ple_layer_ids"] = []
    config = Qwen4ExpConfig(
        text_config=text_config,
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
    source = tmp_path / "qwen4exp"
    output = tmp_path / "qwen4exp.gguf"
    model = Qwen4ExpForConditionalGeneration(config).to(torch.bfloat16).eval()
    model.save_pretrained(source, safe_serialization=True)
    fused_name = "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight"
    target_name = {
        "attention": "model.language_model.layers.1.self_attn.o_proj.weight",
        "hc": "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight",
        "indexer": fused_name,
    }[target_kind]
    quantized = quantize_q8_0_64(dict(model.named_parameters())[target_name].detach())
    writer = SidecarShardWriter(
        source,
        source_model=str(source),
        source_signature={"model": "tiny-qwen4exp"},
        quantization_config={
            "indexer_q_rows": 32,
            "indexer_k_rows": 16,
            "indexer_qk_mode": "gptq" if target_kind == "indexer" else "bf16",
        },
        format_name="Q8_0_64",
    )
    writer.write_layer(1, {target_name: {
        "source_name": target_name,
        "codes": quantized.codes,
        "scales": quantized.scales,
        "packed": quantized.packed,
    }})
    sidecar_path = writer.finish()

    def set_test_vocab(instance: Qwen4ExpTextModel) -> None:
        instance.gguf_writer.add_tokenizer_model("gpt2")
        instance.gguf_writer.add_tokenizer_pre("qwen2")
        instance.gguf_writer.add_token_list(["<unk>", "<bos>", "<eos>"])

    monkeypatch.setattr(Qwen4ExpTextModel, "set_vocab", set_test_vocab)
    monkeypatch.setattr(Qwen4ExpTextModel, "no_mtp", True)
    converter_model = Qwen4ExpTextModel(
        source,
        gguf.LlamaFileType.MOSTLY_BF16,
        output,
        eager=True,
        reex_outtype_all=True,
    )
    converter_model.set_vocab()
    converter_model.write()

    sidecar = validate_sidecar(sidecar_path)
    validate_gguf(sidecar, output)
    reader = gguf.GGUFReader(output)
    types = {tensor.name: tensor.tensor_type for tensor in reader.tensors}
    assert "qwen4exp.indexer_qk_mode" in reader.fields
    assert reader.fields["qwen4exp.attention.compress_ratios"].contents() == [0, 2]
    expected_type = (
        gguf.GGMLQuantizationType.Q8_0_64 if target_kind == "indexer"
        else gguf.GGMLQuantizationType.BF16
    )
    assert types["blk.1.indexer.q_proj.weight"] == expected_type
    assert types["blk.1.indexer.k_proj.weight"] == expected_type
    assert "blk.1.indexer.index_qk_proj.weight" not in types
    if target_kind == "hc":
        assert types["blk.1.hc_attn_down.weight"] == gguf.GGMLQuantizationType.Q8_0_64


def test_legacy_sidecar_is_rejected(tmp_path: Path) -> None:
    model_path = tmp_path / "tiny-qwen2-v2"
    model_path.mkdir()
    _write_tiny_qwen2(model_path, sidecar_version=2)
    gguf_path = tmp_path / "tiny-qwen2-v2-gptq.gguf"
    try:
        converter.Qwen2Model(
            model_path,
            gguf.LlamaFileType.MOSTLY_F16,
            gguf_path,
            eager=True,
        )
    except ValueError as exc:
        assert "expected version 3" in str(exc)
    else:
        raise AssertionError("legacy sidecar was accepted")


def test_multiple_sidecar_formats_are_rejected(tmp_path: Path) -> None:
    model_path = tmp_path / "tiny-qwen2-multiple"
    model_path.mkdir()
    _write_tiny_qwen2(model_path, bits=4)
    _write_tiny_qwen2(model_path, bits=8)
    with pytest.raises(ValueError, match="multiple GPTQ sidecars"):
        converter.Qwen2Model(
            model_path,
            gguf.LlamaFileType.MOSTLY_F16,
            tmp_path / "unused.gguf",
            eager=True,
        )
