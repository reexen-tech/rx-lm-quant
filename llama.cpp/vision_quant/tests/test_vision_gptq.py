from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import convert_hf_to_gguf as converter
from llm_quant.artifacts import build_source_signature
from vision_quant.benchmark import compare_weight_sets
from vision_quant.gguf_adapter import VisionQuantGGUFAdapter
from vision_quant.gptq import VisionGPTQConfig, VisionGPTQRunner
from vision_quant.q8_0_64 import pack_q8_0_64
from vision_quant.sidecar import (
    FORMAT_GPTQ_Q4_0_64_BF16,
    FORMAT_VISION_QUANT_PLAN,
    load_vision_sidecar,
    write_vision_sidecar,
)


class _TinyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(64, 64, bias=False)
        self.proj = nn.Linear(64, 64, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.tanh(self.qkv(value)))


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(64, 64, bias=False)
        self.linear_fc2 = nn.Linear(64, 64, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(torch.relu(self.linear_fc1(value)))


class _TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _TinyAttention()
        self.mlp = _TinyMLP()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.mlp(value + self.attn(value))


class _TinyMerger(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(64, 64, bias=False)
        self.linear_fc2 = nn.Linear(64, 64, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(torch.relu(self.linear_fc1(value)))


class _TinyVision(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock()])
        self.merger = _TinyMerger()

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> SimpleNamespace:
        del grid_thw
        value = hidden_states
        for block in self.blocks:
            value = block(value)
        return SimpleNamespace(pooler_output=self.merger(value).squeeze(0))


class _TinyUnalignedBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.linear_fc2 = nn.Linear(67, 3, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        padding = torch.zeros(
            *value.shape[:-1], 3, dtype=value.dtype, device=value.device
        )
        return self.mlp.linear_fc2(torch.cat((value, padding), dim=-1))


class _TinyUnalignedVision(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyUnalignedBlock()])

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> SimpleNamespace:
        del grid_thw
        value = hidden_states
        for block in self.blocks:
            value = block(value)
        return SimpleNamespace(pooler_output=value)


def _batches() -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    return [
        {
            "pixel_values": torch.randn(1, tokens, 64, generator=generator),
            "image_grid_thw": torch.tensor([[1, 1, tokens]]),
        }
        for tokens in (5, 13)
    ]


def test_gptq_target_method_does_not_pad_unaligned_linear() -> None:
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module()])
    model.blocks[0].mlp = nn.Module()
    model.blocks[0].mlp.linear_fc2 = nn.Linear(4304, 3, bias=False)

    runner = VisionGPTQRunner(model, VisionGPTQConfig(lazy_block_size=64))

    assert runner.target_method.config.pad is False
    assert "blocks.0.mlp.linear_fc2" not in runner.target_method.target_modules(model)


def test_gptq_pad_quantizes_unaligned_target_and_restores_model(
    tmp_path: Path,
) -> None:
    torch.manual_seed(23)
    model = _TinyUnalignedVision().eval()
    module = model.blocks[0].mlp.linear_fc2
    original_parameter = module.weight
    original_weight = module.weight.detach().clone()
    config = VisionGPTQConfig(
        lazy_block_size=64,
        max_tokens_per_image=8,
        hessian_input="bf16",
        pad=True,
    )

    result = VisionGPTQRunner(model, config).calibrate(_batches())

    source_name = "model.visual.blocks.0.mlp.linear_fc2.weight"
    assert set(result.weights) == {source_name}
    assert result.weights[source_name].shape == (3, 128)
    assert result.scales[source_name].shape == (3, 2)
    assert result.tensor_stats[0]["shape"] == [3, 67]
    assert result.tensor_stats[0]["method"] == "gptq"
    assert module.weight is original_parameter
    assert module.weight.shape == (3, 67)
    assert module.in_features == 67
    assert torch.equal(module.weight, original_weight)

    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights=result.weights,
        scales=result.scales,
        source_signature=build_source_signature(source),
        quantization_config={
            "method": config.to_dict(),
            "vision_policy": {
                "mode": "w8a8",
                "scale_dtype": config.scale_dtype,
                "fallback_dtype": config.fallback_dtype,
                "pad": config.pad,
                "weight_quantization": "gptq",
                "block_size": 64,
            },
        },
        calibration_samples=[],
        tensor_stats=result.tensor_stats,
        skipped_tensors=result.skipped_tensors,
        feature_metrics=asdict(result.feature_metrics),
        format=FORMAT_VISION_QUANT_PLAN,
        tensor_formats=result.formats,
    )
    loaded = load_vision_sidecar(manifest)
    assert loaded.manifest["vision_policy"]["pad"] is True
    plan_entry = loaded.manifest["source_tensor_plan"][source_name]
    assert plan_entry["logical_shape"] == [3, 67]
    assert plan_entry["stored_shape"] == [3, 128]


def test_gptq_parser_accepts_padding_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from vision_quant.cli import build_parser

    args = build_parser().parse_args(
        [
            "gptq-calibrate",
            "--model",
            "model",
            "--manifest",
            "manifest",
            "--output",
            "output",
            "--vision-quant-pad",
        ]
    )
    assert args.vision_quant_pad is True


def test_analysis_q4_gptq_rejects_fp16_scales() -> None:
    with pytest.raises(ValueError, match="requires bf16 scales"):
        VisionGPTQConfig(format_name="Q4_0_64", scale_dtype="fp16")


def test_vision_gptq_quantizes_targets_and_restores_model() -> None:
    torch.manual_seed(3)
    model = _TinyVision().eval()
    originals = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }
    runner = VisionGPTQRunner(
        model,
        VisionGPTQConfig(
            lazy_block_size=64,
            max_tokens_per_image=8,
            hessian_input="a8",
        ),
    )

    result = runner.calibrate(_batches())

    assert len(result.weights) == 6
    assert set(result.weights) == {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.proj.weight",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "model.visual.blocks.0.mlp.linear_fc2.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc2.weight",
    }
    assert all(scale.dtype == torch.float16 for scale in result.scales.values())
    assert all(item["observed_images"] == 2 for item in result.tensor_stats)
    assert all(item["observed_rows"] == 13 for item in result.tensor_stats)
    assert all(item["method"] == "gptq" for item in result.tensor_stats)
    assert all(
        0 < item["fixed_point_blocks"] <= item["total_blocks"]
        for item in result.tensor_stats
    )
    assert 0.0 <= result.feature_metrics.cosine <= 1.0
    comparison = compare_weight_sets(
        model,
        runner.target_method,
        _batches(),
        result.weights,
        latency_repeats=1,
        calibrated_label="gptq",
    )
    assert set(comparison) == {"fp", "basic_quantization_q8_0_64", "gptq_q8_0_64"}
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, originals[name])


def test_gptq_sidecar_uses_plan_policy_and_preserves_q8_blocks(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = _TinyVision().eval()
    config = VisionGPTQConfig(
        lazy_block_size=64,
        hessian_input="bf16",
        scale_dtype="bf16",
        fallback_dtype="f32",
    )
    result = VisionGPTQRunner(model, config).calibrate(_batches())
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights=result.weights,
        scales=result.scales,
        source_signature=build_source_signature(source),
        quantization_config={
            "method": config.to_dict(),
            "vision_policy": {
                "mode": "w8a8",
                "scale_dtype": "bf16",
                "fallback_dtype": "f32",
                "pad": False,
                "weight_quantization": "gptq",
                "block_size": 64,
            },
        },
        calibration_samples=[],
        tensor_stats=result.tensor_stats,
        skipped_tensors=result.skipped_tensors,
        feature_metrics=asdict(result.feature_metrics),
        format=FORMAT_VISION_QUANT_PLAN,
        tensor_formats=result.formats,
    )

    loaded = load_vision_sidecar(manifest)
    assert loaded.manifest["method"] == "gptq-w8a8-weight-only"
    adapter = VisionQuantGGUFAdapter.load(
        manifest, source, expected_outtype="q8_0_64"
    )
    assert adapter is not None
    for source_name, weight in result.weights.items():
        replacement = adapter.replace_if_present(source_name, torch.zeros_like(weight))
        packed = adapter.pack_if_present(source_name, replacement)
        assert packed is not None
        assert torch.equal(
            torch.from_numpy(packed),
            pack_q8_0_64(
                weight,
                result.scales[source_name],
                scale_dtype="bf16",
            ),
        )
        adapter.plan_entry(source_name)
    for entry in result.skipped_tensors:
        adapter.plan_entry(entry["source_name"])
    adapter.finish()


def test_vision_gptq_q4_calibration_sidecar(tmp_path: Path) -> None:
    torch.manual_seed(17)
    model = _TinyVision().eval()
    config = VisionGPTQConfig(
        format_name="Q4_0_64",
        lazy_block_size=64,
        hessian_input="a8",
        scale_dtype="bf16",
    )
    result = VisionGPTQRunner(model, config).calibrate(_batches())
    assert len(result.weights) == 6
    assert all(
        item["target_dtype"] == "Q4_0_64" for item in result.tensor_stats
    )
    assert all(scale.dtype == torch.bfloat16 for scale in result.scales.values())

    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    manifest = write_vision_sidecar(
        tmp_path / "q4-sidecar",
        weights=result.weights,
        scales=result.scales,
        source_signature=build_source_signature(source),
        quantization_config={"method": config.to_dict()},
        calibration_samples=[],
        tensor_stats=result.tensor_stats,
        skipped_tensors=result.skipped_tensors,
        feature_metrics=asdict(result.feature_metrics),
        format=FORMAT_GPTQ_Q4_0_64_BF16,
    )
    loaded = load_vision_sidecar(manifest)
    assert loaded.manifest["method"] == "gptq-q4_0_64-bf16-weight-only"
    assert loaded.manifest["scale_dtype"] == "bf16"


def test_converter_rejects_old_gptq_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_hf_to_gguf.py",
            "model",
            "--mmproj",
            "--outtype",
            "q8_0_64",
            "--vision-quant-sidecar",
            "sidecar",
            "--vision-gptq-w8a8-bf16",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        converter.parse_args()
    assert exc.value.code == 2


def test_converter_rejects_gptq_without_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_hf_to_gguf.py",
            "model",
            "--mmproj",
            "--outtype",
            "q8_0_64",
            "--vision-gptq-w8a8-bf16",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        converter.parse_args()
    assert exc.value.code == 2
