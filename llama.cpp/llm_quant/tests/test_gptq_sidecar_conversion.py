from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conversion import qwen as converter
from conversion.qwen4exp import Qwen4ExpTextModel
from llm_quant.gptq.formats import Q4_0_64, Q8_0_64
from llm_quant.gptq.gguf_adapter import GPTQGGUFAdapter
from llm_quant.gptq.sidecar import SidecarShardWriter, restore_layer_tensors
from llm_quant.gptq.q4_0_64 import pack_q4_0_64
from llm_quant.gptq.q8_0_64 import pack_q8_0_64
import validate_gptq_gguf as validator


def _qwen35_model() -> converter.Qwen3_5MoeTextModel:
    model = converter.Qwen3_5MoeTextModel.__new__(converter.Qwen3_5MoeTextModel)
    model.hparams = {
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 128,
    }
    model._is_nvfp4 = False
    model.fuse_gate_up_exps = False
    model.fuse_qkv = False
    model.map_tensor_name = lambda name: name
    return model


def test_lookup_distinguishes_split_gate_up_entries() -> None:
    source = "model.layers.0.mlp.experts.gate_up_proj"
    gate_name = "blk.0.ffn_gate_exps.weight"
    up_name = "blk.0.ffn_up_exps.weight"
    adapter = GPTQGGUFAdapter(
        {
            "gate": {"source_name": source, "gguf_name": gate_name},
            "up": {"source_name": source, "gguf_name": up_name},
        },
        Q4_0_64,
        {},
    )

    gate = adapter._lookup(source, gate_name)
    assert gate is not None and gate[0] == "gate"
    up = adapter._lookup(source, up_name)
    assert up is not None and up[0] == "up"


def test_qwen35_moe_experts_split_dim_minus_two_without_down_transpose() -> None:
    model = _qwen35_model()
    gate_up = torch.arange(2 * 6 * 64).reshape(2, 6, 64)
    outputs = list(model.modify_tensors(
        gate_up, "model.layers.0.mlp.experts.gate_up_proj", 0,
    ))
    assert [tensor.shape for _, tensor in outputs] == [(2, 3, 64), (2, 3, 64)]
    assert torch.equal(outputs[0][1], gate_up[:, :3, :])
    assert torch.equal(outputs[1][1], gate_up[:, 3:, :])

    down = torch.arange(2 * 64 * 3).reshape(2, 64, 3)
    [(_, converted_down)] = list(model.modify_tensors(
        down, "model.layers.0.mlp.experts.down_proj", 0,
    ))
    assert torch.equal(converted_down, down)


def test_linear_attention_sidecar_matches_v_head_reorder() -> None:
    model = _qwen35_model()
    adapter = GPTQGGUFAdapter({}, Q4_0_64, model.hparams)
    source = "model.layers.0.linear_attn.out_proj.weight"
    codes = (torch.arange(64 * 512).reshape(64, 512) % 16 - 8).to(torch.int8)
    scales = torch.arange(64 * 8, dtype=torch.float16).reshape(64, 8)

    converted_codes, converted_scales = adapter.transform(
        codes, scales, source,
    )
    expected_codes = model._reorder_v_heads(codes, 1, 2, 2, 128)
    expected_scales = model._reorder_v_heads(scales, 1, 2, 2, 2)
    assert torch.equal(converted_codes, expected_codes)
    assert torch.equal(converted_scales, expected_scales)
    assert pack_q4_0_64(converted_codes, converted_scales).shape == (64, 8 * 34)


def test_validator_accepts_gguf_names_and_3d_packed(
    tmp_path: Path, monkeypatch,
) -> None:
    codes = (torch.arange(2 * 3 * 64).reshape(2, 3, 64) % 16 - 8).to(torch.int8)
    scales = torch.ones((2, 3, 1), dtype=torch.float16)
    packed = pack_q4_0_64(codes, scales)
    gguf_name = "blk.0.ffn_gate_exps.weight"
    tensors = {
        "gate": {
            "source_name": "model.layers.0.mlp.experts.gate_up_proj",
            "gguf_name": gguf_name,
            "codes": codes,
            "scales": scales,
            "packed": packed,
        },
    }
    gguf_tensor = SimpleNamespace(
        name=gguf_name,
        tensor_type=validator.gguf.GGMLQuantizationType.Q4_0_64,
        data=np.asarray(packed),
    )
    monkeypatch.setattr(
        validator.gguf,
        "GGUFReader",
        lambda _: SimpleNamespace(tensors=[gguf_tensor]),
    )

    validator.validate_gguf(tensors, tmp_path / "test.gguf")


def test_validator_accepts_q8_3d_packed(
    tmp_path: Path, monkeypatch,
) -> None:
    codes = (torch.arange(2 * 3 * 64).reshape(2, 3, 64) % 255 - 127).to(
        torch.int8
    )
    scales = torch.ones((2, 3, 1), dtype=torch.float16)
    packed = pack_q8_0_64(codes, scales)
    gguf_name = "blk.0.ffn_gate_exps.weight"
    tensors = {
        "gate": {
            "source_name": "model.layers.0.mlp.experts.gate_up_proj",
            "gguf_name": gguf_name,
            "codes": codes,
            "scales": scales,
            "packed": packed,
        },
    }
    gguf_tensor = SimpleNamespace(
        name=gguf_name,
        tensor_type=validator.gguf.GGMLQuantizationType.Q8_0_64,
        data=np.asarray(packed),
    )
    monkeypatch.setattr(
        validator.gguf,
        "GGUFReader",
        lambda _: SimpleNamespace(tensors=[gguf_tensor]),
    )
    validator.validate_gguf(
        tensors, tmp_path / "test-q8.gguf", block_format=Q8_0_64
    )


def test_validator_keeps_qwen2_v1_name_mapping() -> None:
    entry = {
        "codes": torch.zeros((2, 64), dtype=torch.int8),
        "scales": torch.ones((2, 1), dtype=torch.float16),
    }
    assert validator.sidecar_gguf_name(
        "model.layers.3.self_attn.q_proj.weight", entry,
    ) == "blk.3.attn_q.weight"


def test_layout_hparams_prefers_qwen35_text_config() -> None:
    from llm_quant.gptq.gguf_adapter import layout_hparams

    root = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
        },
    }
    assert layout_hparams(root)["linear_num_key_heads"] == 16
    assert layout_hparams({"model_type": "qwen2"})["model_type"] == "qwen2"
    dense_root = {
        "model_type": "qwen3_5",
        "text_config": {
            "linear_num_key_heads": 8,
        },
    }
    assert layout_hparams(dense_root)["linear_num_key_heads"] == 8
    qwen4exp_root = {
        "model_type": "qwen4_exp",
        "text_config": {"indexer_n_heads": 2, "indexer_head_dim": 8},
    }
    assert layout_hparams(qwen4exp_root)["indexer_head_dim"] == 8


@pytest.mark.parametrize("block_format", [Q4_0_64, Q8_0_64])
def test_qwen4exp_fused_indexer_sidecar_splits_and_restores(
    tmp_path: Path, block_format
) -> None:
    source = "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"
    hparams = {
        "model_type": "qwen4_exp",
        "text_config": {
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 2,
        },
    }
    codes = (torch.arange(6 * 64).reshape(6, 64) % 15 - 7).to(torch.int8)
    scales = torch.ones((6, 1), dtype=torch.bfloat16)
    entry = {
        "source_name": source,
        "codes": codes,
        "scales": scales,
        "packed": block_format.pack(codes, scales),
        "shape": [6, 64],
    }
    sidecar_writer = SidecarShardWriter(
        tmp_path,
        source_model="synthetic-qwen4exp",
        source_signature={"model": "synthetic-qwen4exp"},
        quantization_config={"indexer_q_rows": 4, "indexer_k_rows": 2, "indexer_qk_mode": "gptq"},
        format_name=block_format.name,
    )
    sidecar_writer.write_layer(3, {source: entry})
    sidecar_writer.finish()
    shard = torch.load(
        tmp_path / f"{block_format.basename}.layer003.pt", weights_only=True
    )
    q_name = "blk.3.indexer.q_proj.weight"
    k_name = "blk.3.indexer.k_proj.weight"
    assert set(shard["tensors"]) == {q_name, k_name}
    assert shard["tensors"][q_name]["source_slice"] == [0, 4]
    assert shard["tensors"][k_name]["source_slice"] == [4, 6]

    restored = torch.zeros((6, 64), dtype=torch.float32)
    restore_layer_tensors(shard["tensors"], {source: restored}, block_format)
    assert torch.equal(restored, block_format.dequantize(codes, scales))

    hf_model = Qwen4ExpTextModel.__new__(Qwen4ExpTextModel)
    hf_model.hparams = hparams["text_config"]
    weight = torch.arange(6 * 64, dtype=torch.float32).reshape(6, 64)
    outputs = list(hf_model.modify_tensors(weight, source, 3))
    assert [name for name, _ in outputs] == [q_name, k_name]
    assert torch.equal(outputs[0][1], weight[:4])
    assert torch.equal(outputs[1][1], weight[4:])

    class Writer:
        def __init__(self):
            self.tensors = {}

        def add_tensor(self, name, data, *, raw_dtype):
            self.tensors[name] = (torch.from_numpy(data.copy()), raw_dtype)

    gguf_writer = Writer()
    adapter = GPTQGGUFAdapter.load(tmp_path, hparams)
    assert adapter is not None
    for name, split_weight in outputs:
        assert adapter.emit_if_present(
            writer=gguf_writer,
            source_name=source,
            gguf_name=name,
            weight=split_weight,
            old_dtype=torch.float32,
            max_name_len=64,
        )
    adapter.finish()
    assert torch.equal(
        gguf_writer.tensors[q_name][0], block_format.pack(codes[:4], scales[:4])
    )
    assert torch.equal(
        gguf_writer.tensors[k_name][0], block_format.pack(codes[4:], scales[4:])
    )

    with pytest.raises(ValueError, match="fused indexer Q/K rows"):
        list(hf_model.modify_tensors(weight[:-1], source, 3))


def test_qwen4exp_hc_sidecar_keeps_independent_packed_tensors(tmp_path: Path) -> None:
    model = Qwen4ExpTextModel.__new__(Qwen4ExpTextModel)
    model.hparams = {"layer_types": ["linear_attention"]}
    model._merge_parts = {}
    down_name = model.format_tensor_name(validator.gguf.MODEL_TENSOR.HC_ATTN_DOWN, 0)
    inject_name = model.format_tensor_name(validator.gguf.MODEL_TENSOR.HC_ATTN_INJECT, 0)

    entries = {}
    weights = {}
    for name, rows in ((down_name, 64), (inject_name, 4)):
        codes = (torch.arange(rows * 64).reshape(rows, 64) % 255 - 127).to(torch.int8)
        scales = (torch.arange(rows).reshape(rows, 1) + 1).to(torch.bfloat16)
        entries[name] = {
            "gguf_name": name,
            "codes": codes,
            "scales": scales,
            "packed": Q8_0_64.pack(codes, scales),
        }
        weights[name] = Q8_0_64.dequantize(codes, scales)

    adapter = GPTQGGUFAdapter(entries, Q8_0_64, model.hparams)
    model._gptq_adapter = adapter
    outputs = []
    for name, weight in weights.items():
        outputs.extend(model._merge_shared_input(name, weight, 0))

    assert [name for name, _ in outputs] == [down_name, inject_name]
    assert model._merge_parts == {}
    for name, weight in outputs:
        assert weight is weights[name]
        assert tuple(weight.shape) == tuple(entries[name]["codes"].shape)

    path = tmp_path / "hc-sidecar.gguf"
    writer = validator.gguf.GGUFWriter(
        path, validator.gguf.MODEL_ARCH_NAMES[model.model_arch]
    )
    try:
        for name, weight in outputs:
            assert adapter.emit_if_present(
                writer=writer,
                source_name=name,
                gguf_name=name,
                weight=weight,
                old_dtype=weight.dtype,
                max_name_len=64,
            )
        adapter.finish()
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()

    tensors = {tensor.name: tensor for tensor in validator.gguf.GGUFReader(path).tensors}
    assert set(tensors) == {down_name, inject_name}
    for name, tensor in tensors.items():
        assert tensor.tensor_type == validator.gguf.GGMLQuantizationType.Q8_0_64
        assert tuple(tensor.shape) == tuple(reversed(weights[name].shape))
        assert np.array_equal(tensor.data, entries[name]["packed"].numpy())


def test_qwen4exp_hc_without_sidecar_still_merges_shared_input() -> None:
    model = Qwen4ExpTextModel.__new__(Qwen4ExpTextModel)
    model.hparams = {"layer_types": ["linear_attention"]}
    model._gptq_adapter = None
    model._merge_parts = {}
    down_name = model.format_tensor_name(validator.gguf.MODEL_TENSOR.HC_ATTN_DOWN, 0)
    inject_name = model.format_tensor_name(validator.gguf.MODEL_TENSOR.HC_ATTN_INJECT, 0)
    merged_name = model.format_tensor_name(validator.gguf.MODEL_TENSOR.HC_ATTN_DOWN_INJECT, 0)
    down = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
    inject = torch.ones((4, 64), dtype=torch.float32)

    assert list(model._merge_shared_input(down_name, down, 0)) == []
    [(name, merged)] = list(model._merge_shared_input(inject_name, inject, 0))
    assert name == merged_name
    assert merged.shape == (68, 64)
    assert torch.equal(merged, torch.cat((down, inject), dim=0))
    assert model._merge_parts == {}


def test_validator_accepts_text_only_qwen35_projection_names(tmp_path: Path, monkeypatch) -> None:
    codes = (torch.arange(2 * 64).reshape(2, 64) % 16 - 8).to(torch.int8)
    scales = torch.ones((2, 1), dtype=torch.float16)
    packed = pack_q4_0_64(codes, scales)
    projections = {
        "in_proj_a": "ssm_alpha", "in_proj_b": "ssm_beta",
        "in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate", "out_proj": "ssm_out",
    }
    for prefix in ("model.layers", "model.language_model.layers"):
        for source, target in projections.items():
            source_name = f"{prefix}.0.linear_attn.{source}.weight"
            tensor = SimpleNamespace(name=f"blk.0.{target}.weight",
                                     tensor_type=validator.gguf.GGMLQuantizationType.Q4_0_64,
                                     data=np.asarray(packed))
            monkeypatch.setattr(validator.gguf, "GGUFReader", lambda _: SimpleNamespace(tensors=[tensor]))
            entries = {source_name: {"packed": packed}}
            validator.validate_gguf(entries, tmp_path / "text-only.gguf")
            tensor.data = np.asarray(packed).copy()
            tensor.data.flat[0] ^= 1
            try:
                validator.validate_gguf(entries, tmp_path / "corrupt.gguf")
            except ValueError as error:
                assert "differs from GPTQ sidecar" in str(error)
            else:
                raise AssertionError("corrupted packed bytes were accepted")
