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
from conversion.base import MmprojModel, ModelBase
from conversion.qwen3vl import Qwen3VLVisionModel
from llm_quant.artifacts import build_source_signature
from vision_quant.benchmark import compare_weight_sets
from vision_quant.calibration import (
    DecoderCalibrationRunner,
    FeatureCalibrationRunner,
    load_calibration_manifest,
)
from vision_quant.config import CalibrationConfig, PTQ4ViTWeightConfig
from vision_quant.gguf_adapter import (
    CONTRACT_W8A8_BF16_V1,
    VisionQuantGGUFAdapter,
    classify_contract,
)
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
    FORMAT_GPTQ_Q4_0_64_BF16,
    FORMAT_GPTQ_Q8_0_64_BF16,
    FORMAT_Q8_0,
    FORMAT_Q8_0_64,
    FORMAT_Q8_0_64_BF16,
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


def test_q8_0_64_bf16_search_scores_the_stored_scale_grid() -> None:
    torch.manual_seed(0)
    weight = torch.randn(1, 64) * 0.2
    weight[0, 0] *= 5

    result = search_q8_0_64_scales(
        weight,
        metric="mse",
        eq_alpha=0.94,
        eq_beta=1.02,
        eq_n=80,
        scale_dtype="bf16",
    )

    baseline = weight.abs().amax(dim=-1, keepdim=True) / 127
    multipliers = torch.unique(
        torch.cat((torch.linspace(0.94, 1.02, 81), torch.ones(1))), sorted=True
    )
    candidate_errors = []
    candidate_scales = []
    for multiplier in multipliers:
        stored = (multiplier * baseline).to(torch.bfloat16)
        divisor = stored.float().unsqueeze(-1)
        codes = torch.where(
            weight.reshape(1, 1, 64) >= 0,
            torch.floor(weight.reshape(1, 1, 64) / divisor + 0.5),
            torch.ceil(weight.reshape(1, 1, 64) / divisor - 0.5),
        ).clamp(-127, 127)
        dequantized = codes * divisor
        candidate_errors.append(
            (dequantized - weight.reshape(1, 1, 64)).square().sum()
        )
        candidate_scales.append(stored)
    best_index = int(torch.stack(candidate_errors).argmin())

    assert result.scales.dtype == torch.bfloat16
    assert torch.equal(result.scales, candidate_scales[best_index])
    assert result.optimized_error == pytest.approx(
        float(candidate_errors[best_index]), rel=0, abs=1e-10
    )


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


def test_sidecar_q8_0_64_bf16_preserves_scale_bits_and_packed_blocks(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    source_name = "model.visual.blocks.0.attn.qkv.weight"
    weight, _codes, scales = fake_quantize_q8_0_64(
        torch.randn(4, 64).float(),
        return_codes=True,
        scale_dtype="bf16",
    )
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={source_name: weight},
        scales={source_name: scales},
        source_signature=build_source_signature(source),
        quantization_config={"method": {"block_size": 64, "scale_dtype": "bf16"}},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_Q8_0_64_BF16,
    )

    loaded = load_vision_sidecar(manifest)
    assert loaded.manifest["method"] == "ptq4vit-q8_0_64-bf16-weight-only"
    assert loaded.manifest["scale_dtype"] == "bf16"
    assert loaded.scales[source_name].dtype == torch.bfloat16

    adapter = VisionQuantGGUFAdapter.load(
        manifest, source, expected_outtype="q8_0_64"
    )
    assert adapter is not None
    adapter.require_contract_requested(contract_active=True)
    converter_name = source_name.removeprefix("model.")
    replaced = adapter.replace_if_present(converter_name, torch.zeros_like(weight))
    packed = adapter.pack_if_present(converter_name, replaced)
    assert packed is not None
    assert torch.equal(torch.from_numpy(packed), pack_q8_0_64(weight, scales, scale_dtype="bf16"))
    adapter.finish()


class _StrictGateModel(ModelBase):
    """Minimal ModelBase subclass for testing strict-flag gating in __init__."""
    model_arch = gguf.MODEL_ARCH.MMPROJ


def test_bf16_sidecar_without_contract_is_rejected(tmp_path: Path) -> None:
    """BF16 sidecar without --vision-quant-contract raises in __init__."""
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")

    weight = fake_quantize_q8_0_64(
        torch.randn(4, 64).float(), scale_dtype="bf16"
    )
    scales = weight.reshape(4, 1, 64).abs().amax(dim=-1) / 127
    source_name = "model.visual.blocks.0.attn.qkv.weight"
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={source_name: weight},
        scales={source_name: scales},
        source_signature=build_source_signature(source),
        quantization_config={"method": {"block_size": 64, "scale_dtype": "bf16"}},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_Q8_0_64_BF16,
    )

    # No contract → ValueError from require_contract_requested in __init__.
    with pytest.raises(ValueError, match="requires --vision-quant-contract"):
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
            fname_out=tmp_path / "out.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=None,
        )

    # With contract, __init__ should not raise from the gate.
    # (The 83-weight check for calibrated export may still fire.)
    try:
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
            fname_out=tmp_path / "out2.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=CONTRACT_W8A8_BF16_V1,
        )
    except ValueError as exc:
        assert "83 sidecar weights" in str(exc), f"unexpected error: {exc}"
        assert "requires --vision-quant-contract" not in str(exc)


# ── contract tests ────────────────────────────────────────────────────────

def test_contract_classify_rtn_when_no_sidecar() -> None:
    rtn, ptq, gptq = classify_contract(CONTRACT_W8A8_BF16_V1, None)
    assert (rtn, ptq, gptq) == (True, False, False)


def test_contract_classify_ptq4vit_from_ptq_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(2, 64).float(), scale_dtype="bf16")
    scales = torch.ones(2, 1, dtype=torch.bfloat16)
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"a": weight},
        scales={"a": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_Q8_0_64_BF16,
    )
    sidecar = load_vision_sidecar(manifest)
    rtn, ptq, gptq = classify_contract(CONTRACT_W8A8_BF16_V1, sidecar)
    assert (rtn, ptq, gptq) == (False, True, False)


def test_contract_classify_gptq_from_gptq_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(2, 64).float(), scale_dtype="bf16")
    scales = torch.ones(2, 1, dtype=torch.bfloat16)
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"a": weight},
        scales={"a": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_GPTQ_Q8_0_64_BF16,
    )
    sidecar = load_vision_sidecar(manifest)
    rtn, ptq, gptq = classify_contract(CONTRACT_W8A8_BF16_V1, sidecar)
    assert (rtn, ptq, gptq) == (False, False, True)


def test_contract_classify_rejects_fp16_q8_0_64_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(2, 64).float())
    scales = torch.ones(2, 1)
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"a": weight},
        scales={"a": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_Q8_0_64,
    )
    sidecar = load_vision_sidecar(manifest)
    with pytest.raises(ValueError, match="does not support"):
        classify_contract(CONTRACT_W8A8_BF16_V1, sidecar)


def test_contract_classify_rejects_q8_0_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0(torch.randn(2, 32).float())
    scales = torch.ones(2, 1)
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"a": weight},
        scales={"a": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_Q8_0,
    )
    sidecar = load_vision_sidecar(manifest)
    with pytest.raises(ValueError, match="does not support"):
        classify_contract(CONTRACT_W8A8_BF16_V1, sidecar)


def test_contract_classify_rejects_gptq_q4_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = torch.randn(2, 64)
    scales = torch.ones(2, 1, dtype=torch.bfloat16)
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"a": weight},
        scales={"a": scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_GPTQ_Q4_0_64_BF16,
    )
    sidecar = load_vision_sidecar(manifest)
    with pytest.raises(ValueError, match="does not support"):
        classify_contract(CONTRACT_W8A8_BF16_V1, sidecar)


def test_contract_parse_rtn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--mmproj", "--outtype", "q8_0_64",
         "--vision-quant-contract", "w8a8-bf16-v1"],
    )
    args = converter.parse_args()
    assert args.vision_quant_contract == "w8a8-bf16-v1"
    assert args.vision_quant_sidecar is None


@pytest.mark.parametrize("flag", ["--no-mtp", "--no-nextn"])
def test_converter_no_mtp_aliases_share_dest(
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["convert_hf_to_gguf.py", "model", flag])

    args = converter.parse_args()

    assert args.no_mtp is True


def test_converter_mtp_flags_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    errors: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["convert_hf_to_gguf.py", str(tmp_path), "--mtp", "--no-nextn"],
    )
    monkeypatch.setattr(converter.ModelBase, "load_hparams", lambda *args: {})
    monkeypatch.setattr(converter, "get_model_architecture", lambda *args: "test")
    monkeypatch.setattr(
        converter,
        "get_model_class",
        lambda *args, **kwargs: SimpleNamespace(supports_mtp_export=True),
    )
    monkeypatch.setattr(converter.logger, "error", lambda *args: errors.append(args))

    with pytest.raises(SystemExit) as exc:
        converter.main()

    assert exc.value.code == 1
    assert errors == [("--mtp, --no-mtp, and --dspark are mutually exclusive",)]


def test_contract_parse_rejects_missing_mmproj(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--outtype", "q8_0_64",
         "--vision-quant-contract", "w8a8-bf16-v1"],
    )
    with pytest.raises(SystemExit):
        converter.parse_args()


def test_contract_parse_rejects_wrong_outtype(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--mmproj", "--outtype", "q8_0",
         "--vision-quant-contract", "w8a8-bf16-v1"],
    )
    with pytest.raises(SystemExit):
        converter.parse_args()


def test_contract_parse_rejects_reex_outtype_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--mmproj", "--outtype", "q8_0_64",
         "--reex-outtype-all", "--vision-quant-contract", "w8a8-bf16-v1"],
    )
    with pytest.raises(SystemExit):
        converter.parse_args()


def test_contract_parse_old_rtn_flag_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--mmproj", "--outtype", "q8_0_64",
         "--vision-rtn-w8a8-bf16"],
    )
    with pytest.raises(SystemExit) as exc:
        converter.parse_args()
    assert exc.value.code == 2


def test_contract_parse_old_ptq4vit_flag_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--mmproj", "--outtype", "q8_0_64",
         "--vision-ptq4vit-w8a8-bf16"],
    )
    with pytest.raises(SystemExit) as exc:
        converter.parse_args()
    assert exc.value.code == 2


def test_contract_parse_old_gptq_flag_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["convert_hf_to_gguf.py", "model", "--mmproj", "--outtype", "q8_0_64",
         "--vision-gptq-w8a8-bf16"],
    )
    with pytest.raises(SystemExit) as exc:
        converter.parse_args()
    assert exc.value.code == 2


def test_contract_model_rtn_when_no_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    # __init__ should derive RTN; no sidecar needed.
    model = _StrictGateModel(
        dir_model=source,
        ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
        fname_out=tmp_path / "out.gguf",
        hparams={"text_config": {}},
        vision_quant_sidecar=None,
        vision_quant_contract=CONTRACT_W8A8_BF16_V1,
    )
    assert model.vision_rtn_w8a8_bf16 is True
    assert model.vision_ptq4vit_w8a8_bf16 is False
    assert model.vision_gptq_w8a8_bf16 is False


def test_contract_model_reaches_83_weight_check_with_ptq_sidecar(tmp_path: Path) -> None:
    """PTQ BF16 sidecar + contract passes bool derivation and reaches 83-weight check."""
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(4, 64).float(), scale_dtype="bf16")
    scales = weight.reshape(4, 1, 64).abs().amax(dim=-1) / 127
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"model.visual.blocks.0.attn.qkv.weight": weight},
        scales={"model.visual.blocks.0.attn.qkv.weight": scales},
        source_signature=build_source_signature(source),
        quantization_config={"method": {"block_size": 64, "scale_dtype": "bf16"}},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_Q8_0_64_BF16,
    )
    with pytest.raises(ValueError, match="83 sidecar weights"):
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
            fname_out=tmp_path / "out.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=CONTRACT_W8A8_BF16_V1,
        )


def test_contract_model_reaches_83_weight_check_with_gptq_sidecar(tmp_path: Path) -> None:
    """GPTQ BF16 sidecar + contract passes bool derivation and reaches 83-weight check."""
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(4, 64).float(), scale_dtype="bf16")
    scales = weight.reshape(4, 1, 64).abs().amax(dim=-1) / 127
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={"model.visual.blocks.0.attn.qkv.weight": weight},
        scales={"model.visual.blocks.0.attn.qkv.weight": scales},
        source_signature=build_source_signature(source),
        quantization_config={"method": {"block_size": 64, "scale_dtype": "bf16"}},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_GPTQ_Q8_0_64_BF16,
    )
    with pytest.raises(ValueError, match="83 sidecar weights"):
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
            fname_out=tmp_path / "out.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=CONTRACT_W8A8_BF16_V1,
        )


def test_contract_model_rejects_fp16_q8_0_64_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0_64(torch.randn(4, 64).float())
    scales = weight.reshape(4, 1, 64).abs().amax(dim=-1) / 127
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
        format=FORMAT_Q8_0_64,
    )
    with pytest.raises(ValueError, match="does not support"):
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
            fname_out=tmp_path / "out.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=CONTRACT_W8A8_BF16_V1,
        )


def test_contract_model_rejects_q8_0_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = fake_quantize_q8_0(torch.randn(4, 32).float())
    scales = weight.reshape(4, 1, 32).abs().amax(dim=-1) / 127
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
        format=FORMAT_Q8_0,
    )
    # Use MOSTLY_Q8_0 to pass the outtype check, so classify_contract gets to reject.
    with pytest.raises(ValueError, match="does not support"):
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0,
            fname_out=tmp_path / "out.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=CONTRACT_W8A8_BF16_V1,
        )


def test_contract_model_rejects_gptq_q4_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weight = torch.randn(4, 64)
    scales = torch.ones(4, 1, dtype=torch.bfloat16)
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
        format=FORMAT_GPTQ_Q4_0_64_BF16,
    )
    with pytest.raises(ValueError, match="is not supported for GGUF export"):
        _StrictGateModel(
            dir_model=source,
            ftype=gguf.LlamaFileType.MOSTLY_Q8_0_64,
            fname_out=tmp_path / "out.gguf",
            hparams={"text_config": {}},
            vision_quant_sidecar=manifest,
            vision_quant_contract=CONTRACT_W8A8_BF16_V1,
        )


def test_qwen3vl_bf16_all_writes_precision_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written_strings: dict[str, str] = {}
    monkeypatch.setattr(MmprojModel, "set_gguf_parameters", lambda self: None)

    model = Qwen3VLVisionModel.__new__(Qwen3VLVisionModel)
    model.has_audio_encoder = False
    model.hparams_vision = None
    model.global_config = {"text_config": {}, "architectures": ["Qwen3_5ForConditionalGeneration"]}
    model.is_deepstack_layers = []
    model.ftype = gguf.LlamaFileType.MOSTLY_BF16
    model.reex_outtype_all = True
    model.vision_w8a8_bf16 = False
    model.gguf_writer = SimpleNamespace(
        add_clip_projector_type=lambda value: None,
        add_vision_use_gelu=lambda value: None,
        add_vision_attention_layernorm_eps=lambda value: None,
        add_string=lambda key, value: written_strings.__setitem__(key, value),
    )

    model.set_gguf_parameters()

    assert written_strings["reex.vision.precision_contract"] == "bf16-v1"


@pytest.mark.parametrize("archs", [["Qwen3VLForConditionalGeneration"], None])
def test_bf16_v1_not_written_for_non_qwen35(
    archs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    written_strings: dict[str, str] = {}
    monkeypatch.setattr(MmprojModel, "set_gguf_parameters", lambda self: None)

    model = Qwen3VLVisionModel.__new__(Qwen3VLVisionModel)
    model.has_audio_encoder = False
    model.hparams_vision = None
    model.global_config = {"text_config": {}, "architectures": archs}
    model.is_deepstack_layers = []
    model.ftype = gguf.LlamaFileType.MOSTLY_BF16
    model.reex_outtype_all = True
    model.vision_w8a8_bf16 = False
    model.gguf_writer = SimpleNamespace(
        add_clip_projector_type=lambda value: None,
        add_vision_use_gelu=lambda value: None,
        add_vision_attention_layernorm_eps=lambda value: None,
        add_string=lambda key, value: written_strings.__setitem__(key, value),
    )

    model.set_gguf_parameters()

    assert "reex.vision.precision_contract" not in written_strings


def test_w8a8_bf16_v1_unified_contract_metadata(tmp_path: Path) -> None:
    """All W8A8 BF16 exports write unified precision_contract and correct provenance."""
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")

    for method, flag_rtn, flag_ptq, flag_gptq, expected_provenance in [
        ("rtn",    True,  False, False, "rtn"),
        ("ptq4vit", False, True,  False, "ptq4vit"),
        ("gptq",   False, False, True,  "gptq"),
    ]:
        written_strings: dict[str, str] = {}
        written_u32: dict[str, int] = {}
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(MmprojModel, "set_gguf_parameters", lambda self: None)
        model = Qwen3VLVisionModel.__new__(Qwen3VLVisionModel)
        model.has_audio_encoder = False
        model.hparams_vision = None
        model.global_config = {"text_config": {}}
        model.is_deepstack_layers = []
        model.ftype = gguf.LlamaFileType.MOSTLY_Q8_0_64
        model.reex_outtype_all = False
        model.vision_w8a8_bf16 = True
        model.vision_rtn_w8a8_bf16 = flag_rtn
        model.vision_ptq4vit_w8a8_bf16 = flag_ptq
        model.vision_gptq_w8a8_bf16 = flag_gptq
        model.gguf_writer = SimpleNamespace(
            add_clip_projector_type=lambda value: None,
            add_vision_use_gelu=lambda value: None,
            add_vision_attention_layernorm_eps=lambda value: None,
            add_string=lambda key, value: written_strings.__setitem__(key, value),
            add_uint32=lambda key, value: written_u32.__setitem__(key, value),
        )
        model.set_gguf_parameters()
        # Unified precision contract for all paths.
        assert written_strings["reex.vision.precision_contract"] == "w8a8-bf16-v1"
        # Provenance key preserved.
        assert written_strings.get("reex.vision.weight_quantization") == expected_provenance
        # Physical metadata unchanged.
        assert written_strings["reex.q8_0_64.scale_dtype"] == "bf16"
        assert written_strings["reex.vision.activation_quantization"] == "dynamic_symmetric_int8"
        assert written_strings["reex.vision.activation_scale_dtype"] == "bf16"
        assert written_u32["reex.vision.activation_group_size"] == 64
        monkeypatch.undo()


def test_qwen3vl_strict_tensor_contract_rejects_wrong_q8_assignment() -> None:
    expected_q8 = Qwen3VLVisionModel._expected_w8a8_weight_names()
    assert len(expected_q8) == 83
    tensor_types = {
        name: gguf.GGMLQuantizationType.Q8_0_64 for name in expected_q8
    }
    tensor_types.update({
        f"other.{index}": gguf.GGMLQuantizationType.BF16 for index in range(251)
    })
    model = Qwen3VLVisionModel.__new__(Qwen3VLVisionModel)
    model.validate_vision_w8a8_tensor_contract(tensor_types)

    removed = "v.blk.0.attn_qkv.weight"
    tensor_types[removed] = gguf.GGMLQuantizationType.BF16
    tensor_types["other.0"] = gguf.GGMLQuantizationType.Q8_0_64

    with pytest.raises(ValueError, match="tensor assignment mismatch") as exc:
        model.validate_vision_w8a8_tensor_contract(tensor_types)

    assert removed in str(exc.value)
    assert "other.0" in str(exc.value)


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


def test_converter_rejects_old_ptq4vit_flag(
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
            "--vision-ptq4vit-w8a8-bf16",
        ],
    )

    with pytest.raises(SystemExit):
        converter.parse_args()


def test_converter_rejects_old_ptq4vit_without_sidecar(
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
            "--vision-ptq4vit-w8a8-bf16",
        ],
    )

    with pytest.raises(SystemExit):
        converter.parse_args()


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
    reference = quantize_q8_0_64(values, scale_dtype="fp16").packed.numpy()
    assert torch.equal(
        pack_q8_0_64(values, scale_dtype="fp16").cpu(),
        torch.from_numpy(reference),
    )
    assert packed.shape == (2, 66)
    assert np.array_equal(packed, reference)
    dequant = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q8_0_64)
    assert torch.allclose(
        fake_quantize_q8_0_64(values).float(),
        torch.from_numpy(dequant),
        atol=0,
        rtol=0,
    )


def test_q8_0_64_bf16_python_pack_matches_llm_quant() -> None:
    import numpy as np

    from llm_quant.gptq.q8_0_64 import quantize_q8_0_64

    values = torch.linspace(-3.25, 4.5, 128).reshape(2, 64)
    packed = gguf.quants.quantize_q8_0_64_bf16(
        values.numpy().astype(np.float32)
    )
    reference = quantize_q8_0_64(values, scale_dtype="bf16").packed.numpy()

    assert np.array_equal(packed, reference)
    assert torch.equal(
        pack_q8_0_64(values, scale_dtype="bf16").cpu(),
        torch.from_numpy(reference),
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
