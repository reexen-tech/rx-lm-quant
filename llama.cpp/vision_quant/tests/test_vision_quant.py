from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import convert_hf_to_gguf as converter
import gguf
from llm_quant.artifacts import build_source_signature
from vision_quant.benchmark import compare_weight_sets
from vision_quant.calibration import (
    DecoderCalibrationRunner,
    FeatureCalibrationRunner,
    load_calibration_manifest,
)
from vision_quant.config import CalibrationConfig, PTQ4ViTWeightConfig
from vision_quant.gguf_adapter import VisionQuantGGUFAdapter
from vision_quant.methods.ptq4vit import (
    PTQ4ViTWeightMethod,
    classify_qwen_weight,
)
from vision_quant.objectives import (
    DecoderKLObjective,
    FeatureReconstructionObjective,
    LanguageModelObjective,
)
from vision_quant.q8_0 import (
    fake_quantize_q8_0,
    pack_q8_0,
    search_q8_0_scales,
)
from vision_quant.q8_0_64 import (
    fake_quantize_q8_0_64,
    pack_q8_0_64,
    search_q8_0_64_scales,
)
from vision_quant.sidecar import (
    FORMAT_Q8_0_64,
    load_vision_sidecar,
    write_vision_sidecar,
)


def test_q8_0_pack_matches_reference_block() -> None:
    values = torch.zeros(1, 32)
    values[0, :8] = torch.tensor(
        [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 126.5, -126.5]
    )
    packed = pack_q8_0(values)

    expected_codes = torch.zeros(32, dtype=torch.int8)
    expected_codes[:8] = torch.tensor(
        [127, -127, 1, -1, 2, -2, 127, -127], dtype=torch.int8
    )
    expected = torch.cat(
        (torch.tensor([0x00, 0x3C], dtype=torch.uint8), expected_codes.view(torch.uint8))
    ).reshape(1, 34)
    assert torch.equal(packed, expected)


def test_q8_0_rejects_unaligned_last_dimension() -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        fake_quantize_q8_0(torch.zeros(2, 33))


def test_q8_0_ptqsl_search_does_not_regress_weighted_error() -> None:
    torch.manual_seed(0)
    weight = torch.randn(12, 64)
    weight[:, 0] *= 20
    result = search_q8_0_scales(
        weight,
        input_second_moment=torch.linspace(0.1, 2.0, 64),
        output_grad_second_moment=torch.linspace(0.5, 1.5, 12),
        eq_alpha=0.2,
        eq_beta=1.1,
        eq_n=12,
        candidate_chunk_size=4,
        row_chunk_size=5,
    )
    assert result.scales.shape == (12, 2)
    assert result.optimized_error <= result.baseline_error


def test_q8_0_ptqsl_always_includes_minmax_baseline() -> None:
    torch.manual_seed(3)
    weight = torch.randn(5, 32)
    result = search_q8_0_scales(
        weight,
        input_second_moment=torch.ones(32),
        eq_alpha=0.5,
        eq_beta=0.5,
        eq_n=1,
    )
    assert result.optimized_error <= result.baseline_error


def test_q8_0_64_ptqsl_search_does_not_regress_weighted_error() -> None:
    torch.manual_seed(0)
    weight = torch.randn(12, 128)
    weight[:, 0] *= 20
    result = search_q8_0_64_scales(
        weight,
        input_second_moment=torch.linspace(0.1, 2.0, 128),
        output_grad_second_moment=torch.linspace(0.5, 1.5, 12),
        eq_alpha=0.2,
        eq_beta=1.1,
        eq_n=12,
        candidate_chunk_size=4,
        row_chunk_size=5,
    )
    assert result.scales.shape == (12, 2)
    assert result.optimized_error <= result.baseline_error


def test_q8_0_64_fake_quant_scale_shape() -> None:
    weight = torch.randn(4, 128)
    dequant, _codes, scales = fake_quantize_q8_0_64(weight, return_codes=True)
    assert scales.shape == (4, 2)
    assert dequant.shape == weight.shape
    reproduced = fake_quantize_q8_0_64(dequant, scales)
    assert torch.equal(reproduced.float(), dequant.float())


def test_q8_0_64_rejects_unaligned_weight() -> None:
    with pytest.raises(ValueError, match="divisible by 64"):
        fake_quantize_q8_0_64(torch.zeros(2, 32))


@pytest.mark.parametrize(
    ("name", "shape", "quantize", "dtype"),
    [
        ("blocks.0.attn.qkv.weight", (96, 32), True, "Q8_0"),
        ("blocks.0.attn.proj.weight", (32, 32), True, "Q8_0"),
        ("blocks.0.mlp.linear_fc1.weight", (64, 32), True, "Q8_0"),
        ("blocks.0.mlp.linear_fc2.weight", (32, 64), False, "F16"),
        ("merger.linear_fc1.weight", (128, 128), True, "Q8_0"),
        ("patch_embed.proj.weight", (32, 3, 2, 16, 16), False, "F32"),
    ],
)
def test_qwen_tensor_policy(
    name: str, shape: tuple[int, ...], quantize: bool, dtype: str
) -> None:
    decision = classify_qwen_weight(name, torch.zeros(shape))
    assert decision.quantize is quantize
    assert decision.target_dtype == dtype


@pytest.mark.parametrize(
    ("name", "shape", "quantize", "dtype"),
    [
        ("blocks.0.attn.qkv.weight", (96, 64), True, "Q8_0_64"),
        ("blocks.0.mlp.linear_fc2.weight", (64, 128), False, "F16"),
        ("merger.linear_fc2.weight", (64, 32), False, "F16"),
        ("merger.linear_fc1.weight", (128, 128), True, "Q8_0_64"),
    ],
)
def test_qwen_tensor_policy_block64(
    name: str, shape: tuple[int, ...], quantize: bool, dtype: str
) -> None:
    decision = classify_qwen_weight(name, torch.zeros(shape), block_size=64)
    assert decision.quantize is quantize
    assert decision.target_dtype == dtype


def test_feature_objective_reports_metrics_and_backpropagates() -> None:
    teacher = torch.randn(7, 16)
    prediction = (teacher + 0.1 * torch.randn_like(teacher)).requires_grad_()
    objective = FeatureReconstructionObjective()
    loss = objective(prediction, teacher)
    loss.backward()
    metrics = objective.metrics(prediction.detach(), teacher)
    assert prediction.grad is not None
    assert 0 < metrics.cosine <= 1
    assert metrics.relative_l2 > 0


def test_decoder_kl_prefers_teacher_logits() -> None:
    teacher = torch.randn(2, 3, 11)
    objective = DecoderKLObjective(temperature=2.0)
    exact = objective(teacher.clone(), teacher)
    perturbed = objective(teacher + torch.randn_like(teacher), teacher)
    assert exact.abs() < 1e-6
    assert perturbed > exact


def test_language_objective_backpropagates_through_logits() -> None:
    logits = torch.randn(2, 4, 17, requires_grad=True)
    labels = torch.randint(0, 17, (2, 4))
    loss = LanguageModelObjective()(logits, labels)
    loss.backward()
    assert logits.grad is not None


def test_calibration_manifest_verifies_image_hash(tmp_path: Path) -> None:
    image = tmp_path / "image.bin"
    image.write_bytes(b"vision")
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    manifest = tmp_path / "calibration.jsonl"
    manifest.write_text(
        json.dumps({"id": "one", "image": image.name, "sha256": digest}) + "\n",
        encoding="utf-8",
    )
    records = load_calibration_manifest(manifest)
    assert records[0].image == image

    manifest.write_text(
        json.dumps({"id": "one", "image": image.name, "sha256": "bad"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        load_calibration_manifest(manifest)


def test_calibration_manifest_reads_optional_prompt(tmp_path: Path) -> None:
    image = tmp_path / "image.bin"
    image.write_bytes(b"vision")
    manifest = tmp_path / "calibration.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "one",
                "image": str(image),
                "prompt": "Describe this image briefly.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = load_calibration_manifest(manifest)
    assert records[0].prompt == "Describe this image briefly."


class _TinyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(32, 96)
        self.proj = nn.Linear(32, 32)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(value).chunk(3, dim=-1)
        return self.proj((q + k + v) / 3)


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(32, 64)
        self.linear_fc2 = nn.Linear(64, 32)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(value)))


class _TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _TinyAttention()
        self.mlp = _TinyMLP()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.attn(value) + self.mlp(value)


class _TinyMerger(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(128, 128)
        self.linear_fc2 = nn.Linear(128, 32)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.repeat(1, 4)
        return self.linear_fc2(F.gelu(self.linear_fc1(value)))


class _TinyVision(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock()])
        self.merger = _TinyMerger()

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> SimpleNamespace:
        del grid_thw
        value = self.blocks[0](hidden_states)
        return SimpleNamespace(
            last_hidden_state=value,
            pooler_output=self.merger(value),
        )


class _TinyAttention64(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(64, 192)
        self.proj = nn.Linear(64, 64)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(value).chunk(3, dim=-1)
        return self.proj((q + k + v) / 3)


class _TinyMLP64(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(64, 128)
        self.linear_fc2 = nn.Linear(128, 64)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(value)))


class _TinyBlock64(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _TinyAttention64()
        self.mlp = _TinyMLP64()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.attn(value) + self.mlp(value)


class _TinyMerger64(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(256, 256)
        self.linear_fc2 = nn.Linear(256, 64)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.repeat(1, 4)
        return self.linear_fc2(F.gelu(self.linear_fc1(value)))


class _TinyVision64(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock64()])
        self.merger = _TinyMerger64()

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> SimpleNamespace:
        del grid_thw
        value = self.blocks[0](hidden_states)
        return SimpleNamespace(
            last_hidden_state=value,
            pooler_output=self.merger(value),
        )


def test_feature_calibration_runner_quantizes_deployable_qwen_weights() -> None:
    torch.manual_seed(1)
    model = _TinyVision()
    method = PTQ4ViTWeightMethod(
        PTQ4ViTWeightConfig(
            eq_alpha=0.5,
            eq_beta=1.1,
            eq_n=4,
            candidate_chunk_size=2,
            row_chunk_size=32,
        )
    )
    runner = FeatureCalibrationRunner(
        model,
        method,
        CalibrationConfig(max_samples=2, max_tokens_per_module=32),
    )
    batches = [
        {
            "pixel_values": torch.randn(4, 32),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        {
            "pixel_values": torch.randn(8, 32),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
        },
    ]
    result = runner.calibrate(batches)
    assert set(result.weights) == {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.proj.weight",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc2.weight",
    }
    assert result.feature_metrics.cosine > 0.99
    comparison = compare_weight_sets(
        model, method, batches, result.weights, latency_repeats=1
    )
    assert set(comparison) == {"fp", "rtn_q8_0", "ptq_q8_0"}


def test_feature_calibration_runner_quantizes_q8_0_64_weights() -> None:
    torch.manual_seed(1)
    model = _TinyVision64()
    method = PTQ4ViTWeightMethod(
        PTQ4ViTWeightConfig(
            eq_alpha=0.5,
            eq_beta=1.1,
            eq_n=4,
            candidate_chunk_size=2,
            row_chunk_size=32,
            block_size=64,
        )
    )
    runner = FeatureCalibrationRunner(
        model,
        method,
        CalibrationConfig(max_samples=2, max_tokens_per_module=32),
    )
    batches = [
        {
            "pixel_values": torch.randn(4, 64),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        {
            "pixel_values": torch.randn(8, 64),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
        },
    ]
    result = runner.calibrate(batches)
    assert set(result.weights) == {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.proj.weight",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc2.weight",
    }
    for name, weight in result.weights.items():
        assert result.scales[name].shape[-1] == weight.shape[-1] // 64
    assert result.feature_metrics.cosine > 0.99
    comparison = compare_weight_sets(
        model, method, batches, result.weights, latency_repeats=1
    )
    assert set(comparison) == {"fp", "rtn_q8_0_64", "ptq_q8_0_64"}


def test_decoder_calibration_runner_uses_frozen_decoder_logits() -> None:
    torch.manual_seed(2)
    model = _TinyVision()
    decoder = nn.Linear(32, 13).requires_grad_(False)
    method = PTQ4ViTWeightMethod(
        PTQ4ViTWeightConfig(
            eq_alpha=0.7,
            eq_beta=1.0,
            eq_n=2,
            candidate_chunk_size=2,
            row_chunk_size=64,
        )
    )
    runner = DecoderCalibrationRunner(
        model,
        method,
        CalibrationConfig(max_samples=1, max_tokens_per_module=16),
        decoder_forward=lambda features, _batch: decoder(features),
        temperature=2.0,
    )
    result = runner.calibrate(
        [
            {
                "pixel_values": torch.randn(4, 32),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }
        ]
    )
    assert result.objective_metrics.kl >= 0
    assert all(parameter.grad is None for parameter in decoder.parameters())


def test_decoder_evaluate_accepts_variable_sequence_lengths() -> None:
    torch.manual_seed(3)
    model = _TinyVision()
    projection = torch.randn(32, 13)

    def decoder_forward(features: torch.Tensor, _batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = features.reshape(-1, features.shape[-1])
        return (tokens @ projection).unsqueeze(0)

    runner = DecoderCalibrationRunner(
        model,
        PTQ4ViTWeightMethod(
            PTQ4ViTWeightConfig(
                eq_alpha=0.7,
                eq_beta=1.0,
                eq_n=2,
                candidate_chunk_size=2,
                row_chunk_size=64,
            )
        ),
        CalibrationConfig(max_samples=2, max_tokens_per_module=32),
        decoder_forward=decoder_forward,
        temperature=2.0,
    )
    result = runner.calibrate(
        [
            {
                "pixel_values": torch.randn(4, 32),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            {
                "pixel_values": torch.randn(8, 32),
                "image_grid_thw": torch.tensor([[1, 2, 4]]),
            },
        ]
    )
    assert result.objective_metrics.kl >= 0


def test_sidecar_round_trip_and_converter_overlay(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0(torch.randn(4, 32).float())
    scales = weight.reshape(4, 1, 32).abs().amax(dim=-1) / 127
    source_name = "model.visual.blocks.0.attn.qkv.weight"
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={source_name: weight},
        scales={source_name: scales},
        source_signature=build_source_signature(source),
        quantization_config={"format": "Q8_0"},
        calibration_samples=[{"id": "one", "grid_thw": [[1, 2, 2]]}],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={"cosine": 1.0, "relative_l2": 0.0, "mse": 0.0},
    )
    loaded = load_vision_sidecar(manifest)
    assert torch.equal(loaded.weights[source_name], weight)

    adapter = VisionQuantGGUFAdapter.load(manifest, source)
    assert adapter is not None
    replaced = adapter.replace_if_present(source_name, torch.zeros_like(weight))
    assert torch.equal(replaced, weight)
    adapter.finish()


def test_sidecar_q8_0_64_round_trip_and_converter_overlay(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(4, 64).float())
    scales = weight.reshape(4, 1, 64).abs().amax(dim=-1) / 127
    source_name = "model.visual.blocks.0.attn.qkv.weight"
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={source_name: weight},
        scales={source_name: scales},
        source_signature=build_source_signature(source),
        quantization_config={"format": "Q8_0_64"},
        calibration_samples=[{"id": "one", "grid_thw": [[1, 2, 2]]}],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={"cosine": 1.0, "relative_l2": 0.0, "mse": 0.0},
        format=FORMAT_Q8_0_64,
    )
    loaded = load_vision_sidecar(manifest)
    assert loaded.manifest["format"] == FORMAT_Q8_0_64
    assert loaded.manifest["method"] == "ptq4vit-q8_0_64-weight-only"
    assert list(loaded.scales[source_name].shape) == [4, 1]

    adapter = VisionQuantGGUFAdapter.load(
        manifest, source, expected_outtype="q8_0_64"
    )
    assert adapter is not None
    replaced = adapter.replace_if_present(source_name, torch.zeros_like(weight))
    assert torch.equal(replaced, weight)
    adapter.finish()


def test_adapter_rejects_format_outtype_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0(torch.randn(2, 32).float())
    scales = weight.reshape(2, 1, 32).abs().amax(dim=-1) / 127
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"model.visual.blocks.0.attn.qkv.weight": weight},
        scales={"model.visual.blocks.0.attn.qkv.weight": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
    )
    with pytest.raises(ValueError, match="requires --outtype q8_0"):
        VisionQuantGGUFAdapter.load(manifest, source, expected_outtype="q8_0_64")


def test_sidecar_rejects_tampered_weight_file(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0(torch.randn(2, 32))
    scales = weight.reshape(2, 1, 32).abs().amax(dim=-1) / 127
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"model.visual.blocks.0.attn.qkv.weight": weight},
        scales={"model.visual.blocks.0.attn.qkv.weight": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
    )
    with (manifest.parent / "vision_weights.safetensors").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="weight hash mismatch"):
        load_vision_sidecar(manifest)


def test_converter_requires_mmproj_q8_for_vision_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_hf_to_gguf.py",
            "model",
            "--vision-quant-sidecar",
            "sidecar",
        ],
    )
    with pytest.raises(SystemExit):
        converter.parse_args()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_hf_to_gguf.py",
            "model",
            "--mmproj",
            "--outtype",
            "f16",
            "--vision-quant-sidecar",
            "sidecar",
        ],
    )
    with pytest.raises(SystemExit):
        converter.parse_args()


def test_converter_accepts_mmproj_q8_0_64_without_sidecar(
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
        ],
    )
    args = converter.parse_args()
    assert args.outtype == "q8_0_64"
    assert args.vision_quant_sidecar is None


def test_converter_accepts_sidecar_with_q8_0_64(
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
        ],
    )
    args = converter.parse_args()
    assert args.outtype == "q8_0_64"
    assert args.vision_quant_sidecar is not None


def test_q8_0_64_python_pack_matches_llm_quant() -> None:
    import numpy as np

    from llm_quant.gptq.q8_0_64 import quantize_q8_0_64

    values = torch.zeros(2, 64)
    values[0, :8] = torch.tensor(
        [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 126.5, -126.5]
    )
    packed = gguf.quants.quantize(
        values.numpy().astype(np.float32), gguf.GGMLQuantizationType.Q8_0_64
    )
    reference = quantize_q8_0_64(values).packed.numpy()
    assert torch.equal(pack_q8_0_64(values).cpu(), torch.from_numpy(reference))
    assert packed.shape == (2, 66)
    assert np.array_equal(packed, reference)
    dequant = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q8_0_64)
    assert torch.allclose(
        fake_quantize_q8_0_64(values).float(),
        torch.from_numpy(dequant),
        atol=0,
        rtol=0,
    )


def test_q8_0_64_rejects_unaligned_last_dimension() -> None:
    import numpy as np

    with pytest.raises(gguf.QuantError, match="Can't quantize"):
        gguf.quants.quantize(
            np.zeros((2, 32), dtype=np.float32),
            gguf.GGMLQuantizationType.Q8_0_64,
        )
    with pytest.raises(gguf.QuantError, match="Can't quantize"):
        gguf.quants.quantize(
            np.zeros((2, 4304), dtype=np.float32),
            gguf.GGMLQuantizationType.Q8_0_64,
        )


def test_q8_block_contract_allows_only_q8_type_change() -> None:
    from vision_quant.gguf_inspect import compare_q8_block_contracts

    block32 = [
        {"name": "v.blk.0.attn_qkv.weight", "shape": [1152, 3456], "dtype": "Q8_0"},
        {"name": "v.blk.0.ffn_down.weight", "shape": [4304, 1152], "dtype": "F16"},
        {"name": "v.patch_embd.weight", "shape": [16, 16, 3, 1152], "dtype": "F32"},
    ]
    block64 = [
        {"name": "v.blk.0.attn_qkv.weight", "shape": [1152, 3456], "dtype": "Q8_0_64"},
        {"name": "v.blk.0.ffn_down.weight", "shape": [4304, 1152], "dtype": "F16"},
        {"name": "v.patch_embd.weight", "shape": [16, 16, 3, 1152], "dtype": "F32"},
    ]
    result = compare_q8_block_contracts(block32, block64)
    assert result["ok"] is True
    assert result["quant_pair_count"] == 1

    broken = [dict(block64[0]), block64[1], block64[2]]
    broken[1] = {**block64[1], "dtype": "Q8_0_64"}
    failed = compare_q8_block_contracts(block32, broken)
    assert failed["ok"] is False
    assert failed["mismatches"][0]["name"] == "v.blk.0.ffn_down.weight"
