from __future__ import annotations

import hashlib
import ast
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
import vision_quant.cli as vision_cli
from conversion.qwen3vl import (
    Qwen3ASRMmprojModel,
    Qwen3OmniMmprojModel,
    Qwen3VLVisionModel,
)
from conversion.youtuvl import YoutuVLVisionModel
from llm_quant.artifacts import build_source_signature, canonical_digest
from vision_quant.benchmark import compare_weight_sets
from vision_quant.cli import (
    _calibrated_sidecar_format,
    _vision_quant_pad,
    build_parser,
)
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
    pad_vision_linear_weight,
)
from vision_quant.objectives import (
    DecoderKLObjective,
    FeatureReconstructionObjective,
    LanguageModelObjective,
)
from vision_quant.plan import VisionQuantPolicy
from vision_quant.q8_0 import (
    fake_quantize_dynamic_a8,
    fake_quantize_q8_0,
    pack_q8_0,
    search_q8_0_scales,
)
from vision_quant.q4_0_64 import (
    fake_quantize_q4_0_64,
    search_q4_0_64_scales,
)
from vision_quant.q8_0_64 import (
    fake_quantize_q8_0_64,
    pack_q8_0_64,
    search_q8_0_64_scales,
)
from vision_quant.sidecar import (
    FORMAT_GPTQ_Q4_0_64_BF16,
    FORMAT_VISION_QUANT_PLAN,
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

    # Codes are rounded against the full-precision scale (deployment-aligned
    # generation arithmetic, matching the C converter) while the stored scale
    # stays bf16: the final weight must be reconstructed from the fp32-divisor
    # codes against the bf16 stored scale, not from the bf16-divisor codes the
    # search grid scored.
    best_fp32 = multipliers[best_index] * baseline
    blocks = weight.reshape(1, 1, 64)
    expected_codes = torch.where(
        blocks >= 0,
        torch.floor(blocks / best_fp32.unsqueeze(-1) + 0.5),
        torch.ceil(blocks / best_fp32.unsqueeze(-1) - 0.5),
    ).clamp(-127, 127)
    stored_divisor = candidate_scales[best_index].float().unsqueeze(-1)
    expected_weight = expected_codes * stored_divisor
    expected_error = (expected_weight - blocks).square().sum()

    assert torch.equal(result.weight.reshape(1, 1, 64), expected_weight)
    assert result.optimized_error == pytest.approx(
        float(expected_error), rel=0, abs=1e-10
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


def test_q4_0_64_ptqsl_does_not_regress_physical_baseline() -> None:
    torch.manual_seed(7)
    weight = torch.randn(5, 128)
    weight[:, 0] *= -12
    result = search_q4_0_64_scales(
        weight,
        metric="mse",
        eq_alpha=0.5,
        eq_beta=1.1,
        eq_n=12,
        candidate_chunk_size=4,
        row_chunk_size=3,
        scale_dtype="bf16",
    )
    assert result.scales.dtype == torch.bfloat16
    assert result.scales.shape == (5, 2)
    assert result.optimized_error <= result.baseline_error
    assert torch.equal(
        fake_quantize_q4_0_64(result.weight, result.scales).float(),
        result.weight.float(),
    )


@pytest.mark.parametrize(
    ("name", "shape", "quantize", "dtype"),
    [
        ("blocks.0.attn.qkv.weight", (96, 64), True, "Q8_0_64"),
        ("blocks.0.mlp.linear_fc2.weight", (64, 128), True, "Q8_0_64"),
        ("merger.linear_fc2.weight", (64, 32), False, "BF16"),
        ("patch_embed.proj.weight", (32, 3, 2, 16, 16), False, "BF16"),
        ("merger.linear_fc1.weight", (128, 128), True, "Q8_0_64"),
    ],
)
def test_qwen_tensor_policy_block64(
    name: str, shape: tuple[int, ...], quantize: bool, dtype: str
) -> None:
    decision = classify_qwen_weight(name, torch.zeros(shape), block_size=64)
    assert decision.quantize is quantize
    assert decision.target_dtype == dtype


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        ("blocks.0.attn.qkv.weight", "Q8_0_64"),
        ("blocks.0.attn.proj.weight", "Q8_0_64"),
        ("blocks.0.mlp.linear_fc1.weight", "Q4_0_64"),
        ("blocks.0.mlp.linear_fc2.weight", "Q8_0_64"),
        ("merger.linear_fc1.weight", "Q8_0_64"),
        ("merger.linear_fc2.weight", "Q8_0_64"),
    ],
)
def test_qwen_mixed_tensor_policy(name: str, dtype: str) -> None:
    decision = classify_qwen_weight(
        name,
        torch.zeros(64, 64),
        block_size=64,
        mode="w8w4a8",
    )
    assert decision.target_dtype == dtype
    assert decision.quantize is (dtype not in {"F16", "BF16"})


def test_calibration_padding_is_explicit_and_selects_expected_sidecar_format() -> None:
    parser = build_parser()
    default_args = parser.parse_args([
        "calibrate",
        "--model", "model",
        "--manifest", "manifest",
        "--output", "output",
    ])
    assert not hasattr(default_args, "block_size")
    assert not hasattr(default_args, "scale_dtype")
    assert not hasattr(default_args, "precision_plan")
    assert default_args.vision_scale_dtype == "fp16"
    assert default_args.vision_fallback_dtype == "bf16"
    assert default_args.vision_quant_mode == "w8a8"
    assert _vision_quant_pad(default_args) is False
    default_config = PTQ4ViTWeightConfig()
    assert default_config.block_size == 64
    assert default_config.scale_dtype == "fp16"
    assert default_config.mode == "w8a8"
    assert default_config.pad is False
    assert default_config.fallback_dtype == "bf16"
    assert _calibrated_sidecar_format(default_config) == FORMAT_VISION_QUANT_PLAN

    mode_args = parser.parse_args([
        "calibrate",
        "--model", "model",
        "--manifest", "manifest",
        "--output", "output",
        "--vision-quant-mode", "w8w4a8",
        "--vision-scale-dtype", "bf16",
        "--vision-fallback-dtype", "f32",
    ])
    assert mode_args.vision_quant_mode == "w8w4a8"

    base_args = [
        "calibrate",
        "--model", "model",
        "--manifest", "manifest",
        "--output", "output",
        "--vision-scale-dtype", "bf16",
        "--vision-quant-mode", "w8w4a8",
    ]
    args = parser.parse_args(base_args)
    assert _vision_quant_pad(args) is False

    args = parser.parse_args([*base_args, "--vision-quant-pad"])
    assert _vision_quant_pad(args) is True

    for removed_flag, value in (
        ("--block-size", "64"),
        ("--scale-dtype", "bf16"),
        ("--precision-plan", "uniform-q8"),
        ("--pad-ffn-down", None),
        ("--no-pad-ffn-down", None),
    ):
        argv = [*base_args, removed_flag]
        if value is not None:
            argv.append(value)
        with pytest.raises(SystemExit) as error:
            parser.parse_args(argv)
        assert error.value.code == 2


def test_calibration_help_exposes_modes_and_hides_precision_plan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["calibrate", "--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "--vision-quant-mode" in output
    assert "--vision-scale-dtype" in output
    assert "--vision-fallback-dtype" in output
    assert "--vision-quant-pad" in output
    assert "--pad-ffn-down" not in output
    assert "--no-pad-ffn-down" not in output
    assert "--precision-plan" not in output
    assert "--block-size" not in output
    assert "--scale-dtype" not in output


@pytest.mark.parametrize("padded_dim", [None, 4352])
def test_compare_uses_sidecar_padding_metadata(
    monkeypatch: pytest.MonkeyPatch, padded_dim: int | None
) -> None:
    sidecar = SimpleNamespace(
        manifest={
            "format": FORMAT_VISION_QUANT_PLAN,
            "method": "ptq4vit-q8_0_64-bf16-weight-only",
            "vision_policy": {
                "mode": "w8a8",
                "scale_dtype": "bf16",
                "fallback_dtype": "bf16",
                "pad": padded_dim == 4352,
                "weight_quantization": "ptq4vit",
                "block_size": 64,
            },
            "quantization_config": {
                "method": {
                    "block_size": 64,
                    "scale_dtype": "bf16",
                    "fallback_dtype": "bf16",
                }
            },
        },
        weights={},
    )
    captured: list[bool] = []
    monkeypatch.setattr(
        vision_cli, "load_calibration_manifest", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        vision_cli,
        "prepare_calibration_batches",
        lambda *args, **kwargs: ([], []),
    )
    monkeypatch.setattr(
        vision_cli,
        "load_qwen35_vision_model",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        vision_cli, "load_vision_sidecar", lambda *args, **kwargs: sidecar
    )

    def fake_compare(_model, method, _batches, _weights, **_kwargs):
        captured.append(method.config.pad)
        probe = nn.Module()
        probe.blocks = nn.ModuleList([nn.Module()])
        probe.blocks[0].mlp = nn.Module()
        probe.blocks[0].mlp.linear_fc2 = nn.Linear(4304, 3, bias=False)
        target_name = "blocks.0.mlp.linear_fc2"
        assert (target_name in method.target_modules(probe)) is (padded_dim == 4352)
        return {}

    monkeypatch.setattr(vision_cli, "compare_weight_sets", fake_compare)
    vision_cli._compare(
        SimpleNamespace(
            model=Path("model"),
            manifest=Path("manifest"),
            sidecar=Path("sidecar"),
            max_samples=1,
            device="cpu",
            dtype=torch.float32,
            latency_repeats=1,
            output=None,
        )
    )

    assert captured == [padded_dim == 4352]


def test_compare_basic_quantization_blocks_does_not_pad_visual_linears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[bool] = []
    monkeypatch.setattr(
        vision_cli, "load_calibration_manifest", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        vision_cli,
        "prepare_calibration_batches",
        lambda *args, **kwargs: ([], []),
    )
    monkeypatch.setattr(
        vision_cli,
        "load_qwen35_vision_model",
        lambda *args, **kwargs: object(),
    )

    def fake_compare(_model, method, _batches, **_kwargs):
        captured.append(method.config.pad)
        return {}

    monkeypatch.setattr(vision_cli, "compare_basic_quantization_q8_blocks", fake_compare)
    vision_cli._compare_basic_quantization_blocks(
        SimpleNamespace(
            model=Path("model"),
            manifest=Path("manifest"),
            max_samples=1,
            device="cpu",
            dtype=torch.float32,
            latency_repeats=1,
            output=None,
        )
    )

    assert captured == [False]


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


class _TinyPaddedFfnDownVision(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].mlp = nn.Module()
        self.blocks[0].mlp.linear_fc2 = nn.Linear(4304, 3, bias=False)

    def forward(
        self, *, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        del grid_thw
        return self.blocks[0].mlp.linear_fc2(hidden_states)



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
        "model.visual.blocks.0.mlp.linear_fc2.weight",
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc2.weight",
    }
    for name, weight in result.weights.items():
        assert result.scales[name].shape[-1] == weight.shape[-1] // 64
    assert result.feature_metrics.cosine > 0.99
    comparison = compare_weight_sets(
        model, method, batches, result.weights, latency_repeats=1
    )
    assert set(comparison) == {"fp", "basic_quantization_q8_0_64", "ptq_q8_0_64"}


def test_compare_weight_sets_crops_padded_linear_for_basic_quantization_and_sidecar() -> None:
    torch.manual_seed(23)
    model = _TinyPaddedFfnDownVision().eval()
    method = PTQ4ViTWeightMethod(
        PTQ4ViTWeightConfig(
            block_size=64,
            scale_dtype="bf16",
            pad=True,
            eq_n=1,
        )
    )
    module = model.blocks[0].mlp.linear_fc2
    assert isinstance(module, nn.Linear)
    padded = pad_vision_linear_weight(module.weight.detach().float())
    sidecar_weight = method.fake_quantize(padded)
    batches = [
        {
            "pixel_values": torch.randn(1, 2, 4304),
            "image_grid_thw": torch.tensor([[1, 1, 2]]),
        }
    ]

    comparison = compare_weight_sets(
        model,
        method,
        batches,
        {"model.visual.blocks.0.mlp.linear_fc2.weight": sidecar_weight},
        latency_repeats=1,
    )

    assert set(comparison) == {"fp", "basic_quantization_q8_0_64", "ptq_q8_0_64"}
    assert tuple(module.weight.shape) == (3, 4304)


def test_calibration_accumulates_grad_sum_once() -> None:
    source = Path(__file__).resolve().parents[1] / "calibration.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "grad_sum"
    ]
    assert len(calls) == 1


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
    assert result.objective_metrics.kl >= -1e-6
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


def test_unaligned_linear_falls_back_without_padding() -> None:
    name = "blocks.0.mlp.linear_fc2.weight"
    weight = torch.randn(3, 4304)
    decision = classify_qwen_weight(name, weight, block_size=64)
    assert not decision.quantize
    assert decision.target_dtype == "BF16"
    assert tuple(weight.shape) == (3, 4304)


@pytest.mark.parametrize("scale_dtype", ["fp16", "bf16"])
def test_vision_quant_padding_accepts_each_scale_dtype(scale_dtype: str) -> None:
    config = PTQ4ViTWeightConfig(
        scale_dtype=scale_dtype,
        pad=True,
    )
    assert config.block_size == 64
    assert config.scale_dtype == scale_dtype
    assert config.pad is True


def test_vision_quant_rejects_non_q64_block_size() -> None:
    with pytest.raises(ValueError, match="block_size must be 64"):
        PTQ4ViTWeightConfig(block_size=32)


def test_target_selection_padding_applies_to_every_linear_module() -> None:
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module()])
    model.blocks[0].mlp = nn.Module()
    model.blocks[0].mlp.linear_fc2 = nn.Linear(4304, 3, bias=False)
    model.other = nn.Linear(4304, 3, bias=False)

    unpadded = PTQ4ViTWeightMethod(
        PTQ4ViTWeightConfig(block_size=64, pad=False)
    )
    assert "blocks.0.mlp.linear_fc2" not in unpadded.target_modules(model)
    assert not unpadded._should_pad_weight(
        "blocks.0.mlp.linear_fc2.weight", model.blocks[0].mlp.linear_fc2.weight
    )

    padded = PTQ4ViTWeightMethod(
        PTQ4ViTWeightConfig(
            block_size=64,
            scale_dtype="fp16",
            pad=True,
        )
    )
    assert "blocks.0.mlp.linear_fc2" in padded.target_modules(model)
    assert padded._should_pad_weight(
        "blocks.0.mlp.linear_fc2.weight", model.blocks[0].mlp.linear_fc2.weight
    )
    assert "other" in padded.target_modules(model)
    assert padded._should_pad_weight("other.weight", model.other.weight)


def test_deployment_padding_is_zero_and_group64_aligned() -> None:
    weight = torch.randn(3, 65)
    padded = pad_vision_linear_weight(weight)
    assert tuple(padded.shape) == (3, 128)
    assert torch.count_nonzero(padded[:, 65:]) == 0
    assert padded.shape[-1] % 64 == 0


def test_padding_helper_handles_arbitrary_linear_width() -> None:
    padded = pad_vision_linear_weight(torch.ones(2, 129))
    assert padded.shape == (2, 192)
    assert torch.count_nonzero(padded[:, 129:]) == 0


def test_padded_linear_is_q8_and_has_expected_scales() -> None:
    original = torch.randn(2, 65)
    weight = pad_vision_linear_weight(original)
    decision = classify_qwen_weight(
        "blocks.0.mlp.linear_fc2.weight", original, block_size=64, pad=True
    )
    assert decision.quantize and decision.target_dtype == "Q8_0_64"
    assert weight.shape[-1] // 64 == 2
    scales = weight.reshape(2, 2, 64).abs().amax(dim=-1) / 127
    assert scales.shape == (2, 2)


def _write_tiny_plan_sidecar(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "model"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}", encoding="utf-8")
    q8_name = "model.visual.blocks.0.attn.qkv.weight"
    q4_name = "model.visual.blocks.0.mlp.linear_fc1.weight"
    q8_weight = fake_quantize_q8_0_64(
        torch.randn(2, 64), scale_dtype="fp16"
    )
    q4_weight = fake_quantize_q4_0_64(
        torch.randn(3, 64), scale_dtype="fp16"
    )
    q8_scales = q8_weight.reshape(2, 1, 64).abs().amax(dim=-1) / 127
    q4_scales = torch.ones(3, 1, dtype=torch.float16)
    q4_weight = fake_quantize_q4_0_64(
        q4_weight, q4_scales, scale_dtype="fp16"
    )
    policy = VisionQuantPolicy(
        mode="w8w4a8",
        scale_dtype="fp16",
        fallback_dtype="f32",
        pad=False,
        weight_quantization="ptq4vit",
    )
    manifest = write_vision_sidecar(
        tmp_path / "sidecar",
        weights={q8_name: q8_weight, q4_name: q4_weight},
        scales={q8_name: q8_scales, q4_name: q4_scales},
        source_signature=build_source_signature(source),
        quantization_config={
            "vision_policy": policy.to_dict(),
            "method": {"block_size": 64, "fallback_dtype": "f32"},
        },
        calibration_samples=[],
        tensor_stats=[
            {
                "source_name": q8_name,
                "shape": [2, 64],
                "role": "attention",
            },
            {
                "source_name": q4_name,
                "shape": [3, 64],
                "role": "mlp_expand",
            },
        ],
        skipped_tensors=[
            {
                "source_name": "model.visual.blocks.0.norm1.weight",
                "shape": [64],
                "target_dtype": "F32",
                "reason": "bias_or_vector",
                "role": "other",
            }
        ],
        feature_metrics={},
        format=FORMAT_VISION_QUANT_PLAN,
        tensor_formats={q8_name: "Q8_0_64", q4_name: "Q4_0_64"},
    )
    return source, manifest


def test_plan_sidecar_round_trip_and_adapter_pack_use_policy_scale(
    tmp_path: Path,
) -> None:
    source, manifest = _write_tiny_plan_sidecar(tmp_path)
    sidecar = load_vision_sidecar(manifest)
    assert sidecar.manifest["format"] == FORMAT_VISION_QUANT_PLAN
    assert sidecar.manifest["vision_policy"]["scale_dtype"] == "fp16"
    assert len(sidecar.manifest["source_tensor_plan"]) == 3
    assert "vision_ffn_down_original_input_dim" not in sidecar.manifest
    assert "vision_ffn_down_padded_input_dim" not in sidecar.manifest

    adapter = VisionQuantGGUFAdapter.load(
        manifest, source, expected_outtype="q8_0_64"
    )
    assert adapter is not None
    for name, weight in sidecar.weights.items():
        source_weight = torch.zeros(adapter.source_plan[name]["logical_shape"])
        replaced = adapter.replace_if_present(name, source_weight)
        packed = adapter.pack_if_present(name, replaced)
        assert packed is not None
        adapter.plan_entry(name)
    adapter.plan_entry("model.visual.blocks.0.norm1.weight")
    adapter.finish()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("w8a8_q4", "Q4 tensor is not allowed"),
        ("fallback_type", "fallback mismatch"),
        ("shrinking_shape", "shape mismatch"),
        ("coverage", "coverage mismatch"),
        ("policy_copy", "policy metadata mismatch"),
    ],
)
def test_plan_sidecar_rejects_tampered_policy_and_tensor_plan(
    tmp_path: Path, case: str, message: str
) -> None:
    _, manifest_path = _write_tiny_plan_sidecar(tmp_path / case)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    q8_name = "model.visual.blocks.0.attn.qkv.weight"
    fallback_name = "model.visual.blocks.0.norm1.weight"

    if case == "w8a8_q4":
        manifest["vision_policy"]["mode"] = "w8a8"
        manifest["quantization_config"]["vision_policy"]["mode"] = "w8a8"
        manifest["method"] = "ptq4vit-w8a8-weight-only"
    elif case == "fallback_type":
        manifest["source_tensor_plan"][fallback_name]["storage_type"] = "BF16"
    elif case == "shrinking_shape":
        manifest["source_tensor_plan"][q8_name]["logical_shape"] = [2, 65]
    elif case == "coverage":
        del manifest["source_tensor_plan"][fallback_name]
    else:
        manifest["quantization_config"]["vision_policy"]["pad"] = True

    if case != "policy_copy":
        manifest["source_plan_sha256"] = canonical_digest(
            manifest["source_tensor_plan"]
        )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=message):
        load_vision_sidecar(manifest_path)


def test_invalid_plan_sidecar_is_rejected_before_files_are_written(
    tmp_path: Path,
) -> None:
    output = tmp_path / "invalid-sidecar"
    name = "model.visual.encoder.linear.weight"
    policy = VisionQuantPolicy(
        mode="w8a8",
        scale_dtype="fp16",
        fallback_dtype="bf16",
        pad=False,
        weight_quantization="ptq4vit",
    )

    with pytest.raises(ValueError, match="Q4 tensor is not allowed"):
        write_vision_sidecar(
            output,
            weights={name: torch.zeros(2, 64)},
            scales={name: torch.ones(2, 1)},
            source_signature={},
            quantization_config={"vision_policy": policy.to_dict()},
            calibration_samples=[],
            tensor_stats=[
                {
                    "source_name": name,
                    "shape": [2, 64],
                    "role": "mlp_expand",
                }
            ],
            skipped_tensors=[],
            feature_metrics={},
            tensor_formats={name: "Q4_0_64"},
        )

    assert not output.exists()


def test_adapter_rejects_pre_plan_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    name = "model.visual.blocks.0.attn.qkv.weight"
    weight = fake_quantize_q8_0_64(torch.randn(2, 64))
    scales = weight.reshape(2, 1, 64).abs().amax(dim=-1) / 127
    manifest = write_vision_sidecar(
        tmp_path / "legacy",
        weights={name: weight},
        scales={name: scales},
        source_signature=build_source_signature(source),
        quantization_config={},
        calibration_samples=[],
        tensor_stats=[],
        skipped_tensors=[],
        feature_metrics={},
        format=FORMAT_GPTQ_Q4_0_64_BF16,
    )

    with pytest.raises(ValueError, match="recalibrate with vision-quant-plan"):
        VisionQuantGGUFAdapter.load(manifest, source, expected_outtype="q8_0_64")


def test_qwen_basic_quantization_policy_uses_roles_and_requested_fallback_dtype() -> None:
    model = Qwen3VLVisionModel.__new__(Qwen3VLVisionModel)
    model.vision_quant_active = True
    model.vision_quant_calibrated = False
    model.vision_quant_policy = VisionQuantPolicy(
        mode="w8w4a8",
        scale_dtype="fp16",
        fallback_dtype="f32",
        pad=True,
        weight_quantization="basic-quantization",
    )
    model.vision_quant_mixed = True

    data, logical_dim, qtype = model.prepare_vision_quant_tensor(
        "", "v.blk.2.ffn_up.weight", 2, torch.zeros(2, 64)
    )
    assert data.shape == (2, 64)
    assert logical_dim is None
    assert qtype == gguf.GGMLQuantizationType.Q4_0_64

    data, logical_dim, qtype = model.prepare_vision_quant_tensor(
        "", "v.blk.2.ffn_down.weight", 2, torch.zeros(2, 65)
    )
    assert data.shape == (2, 128)
    assert logical_dim == 65
    assert qtype == gguf.GGMLQuantizationType.Q8_0_64

    _, logical_dim, qtype = model.prepare_vision_quant_tensor(
        "", "v.blk.2.norm.weight", 2, torch.zeros(2)
    )
    assert logical_dim is None
    assert qtype == gguf.GGMLQuantizationType.F32


def test_youtuvl_adapter_reuses_plan_padding_for_arbitrary_linear_names() -> None:
    model = YoutuVLVisionModel.__new__(YoutuVLVisionModel)
    model.vision_quant_policy = VisionQuantPolicy(
        mode="w8w4a8",
        scale_dtype="fp16",
        fallback_dtype="f16",
        pad=True,
        weight_quantization="basic-quantization",
    )
    model.vision_quant_mixed = True
    model.vision_quant_calibrated = False

    data, logical_dim, qtype = model.prepare_vision_quant_tensor(
        "", "v.blk.3.ffn_up.weight", 3, torch.zeros(4, 65)
    )
    assert data.shape == (4, 128)
    assert logical_dim == 65
    assert qtype == gguf.GGMLQuantizationType.Q4_0_64

    data, logical_dim, qtype = model.prepare_vision_quant_tensor(
        "", "v.custom_linear.weight", None, torch.zeros(4, 64)
    )
    assert data.shape == (4, 64)
    assert logical_dim is None
    assert qtype == gguf.GGMLQuantizationType.Q8_0_64

    _, _, qtype = model.prepare_vision_quant_tensor(
        "", "v.position_embd.weight", None, torch.zeros(4, 65)
    )
    assert qtype == gguf.GGMLQuantizationType.F16


def test_mixed_audio_mmproj_does_not_inherit_vision_plan_capability() -> None:
    assert Qwen3OmniMmprojModel.supports_vision_quant_plan is False
    assert Qwen3ASRMmprojModel.supports_vision_quant_plan is False


def test_converter_clean_break_cli_and_policy_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = [
        "convert_hf_to_gguf.py",
        "model",
        "--mmproj",
        "--outtype",
        "q8_0_64",
        "--vision-quant-mode",
        "w8a8",
        "--vision-scale-dtype",
        "bf16",
        "--vision-fallback-dtype",
        "f32",
        "--vision-quant-pad",
    ]
    monkeypatch.setattr(sys, "argv", valid)
    args = converter.parse_args()
    assert args.vision_scale_dtype == "bf16"
    assert args.vision_fallback_dtype == "f32"
    assert args.vision_quant_pad is True

    for removed_flag, value in (
        ("--vision-quant-contract", "w8a8-bf16-v1"),
        ("--pad-ffn-down", None),
        ("--no-pad-ffn-down", None),
    ):
        argv = [*valid, removed_flag]
        if value is not None:
            argv.append(value)
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as error:
            converter.parse_args()
        assert error.value.code == 2


def test_converter_sidecar_is_the_only_policy_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = [
        "convert_hf_to_gguf.py",
        "model",
        "--mmproj",
        "--outtype",
        "q8_0_64",
        "--vision-quant-sidecar",
        "sidecar",
    ]
    monkeypatch.setattr(sys, "argv", base)
    assert converter.parse_args().vision_quant_sidecar == Path("sidecar")

    monkeypatch.setattr(sys, "argv", [*base, "--vision-scale-dtype", "bf16"])
    with pytest.raises(SystemExit) as error:
        converter.parse_args()
    assert error.value.code == 2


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


def test_fake_quantize_dynamic_a8() -> None:
    x = torch.randn(4, 16, 64)
    q_x = fake_quantize_dynamic_a8(x)
    assert q_x.shape == x.shape
    assert q_x.dtype == x.dtype
    # The quantization error should be bounded by max_abs / 127 / 2 approximately
    max_val = x.abs().amax(dim=-1, keepdim=True)
    scale = max_val / 127.0
    err = (x - q_x).abs()
    assert (err <= scale + 1e-4).all()


def test_calibration_runner_with_simulate_dynamic_act() -> None:
    class DummyVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(64, 64, bias=False)

        def forward(self, hidden_states, grid_thw=None):
            return self.linear(hidden_states)

    model = DummyVision()
    method_config = PTQ4ViTWeightConfig(block_size=64, mode="w8a8")
    method = PTQ4ViTWeightMethod(method_config)
    calib_config = CalibrationConfig(max_samples=2, simulate_dynamic_act=True)

    batches = [
        {"pixel_values": torch.randn(2, 64), "image_grid_thw": torch.tensor([1, 1, 1])}
    ]
    runner = FeatureCalibrationRunner(
        model=model,
        method=method,
        config=calib_config,
        output_extractor=lambda out: out,
    )
    result = runner.calibrate(batches)
    assert len(result.weights) == 1
    assert len(result.scales) == 1


def test_search_q8_0_scales_joint_metric() -> None:
    torch.manual_seed(42)
    weight = torch.randn(128, 128)
    sampled_x = torch.randn(256, 128)
    res = search_q8_0_scales(
        weight,
        sampled_inputs=sampled_x,
        output_grad_second_moment=torch.ones(128),
        metric="joint",
        block_size=64,
    )
    assert res.scales.shape == (128, 2)
    assert res.optimized_error <= res.baseline_error + 1e-5


def test_search_q4_0_64_scales_joint_metric() -> None:
    torch.manual_seed(42)
    weight = torch.randn(128, 128)
    sampled_x = torch.randn(256, 128)
    res = search_q4_0_64_scales(
        weight,
        sampled_inputs=sampled_x,
        output_grad_second_moment=torch.ones(128),
        metric="joint",
    )
    assert res.scales.shape == (128, 2)
    assert res.optimized_error <= res.baseline_error + 1e-5


def test_calibration_runner_with_joint_metric() -> None:
    class DummyVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(64, 64, bias=False)

        def forward(self, hidden_states, grid_thw=None):
            return self.linear(hidden_states)

    model = DummyVision()
    method_config = PTQ4ViTWeightConfig(block_size=64, mode="w8a8", metric="joint")
    method = PTQ4ViTWeightMethod(method_config)
    calib_config = CalibrationConfig(max_samples=2, simulate_dynamic_act=True)

    batches = [
        {"pixel_values": torch.randn(2, 64), "image_grid_thw": torch.tensor([1, 1, 1])}
    ]
    runner = FeatureCalibrationRunner(
        model=model,
        method=method,
        config=calib_config,
        output_extractor=lambda out: out,
    )
    result = runner.calibrate(batches)
    assert len(result.weights) == 1
    assert len(result.scales) == 1


def test_calibration_runner_sequential() -> None:
    class DummyMultiLinearVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(64, 64, bias=False)
            self.linear2 = nn.Linear(64, 64, bias=False)

        def forward(self, hidden_states, grid_thw=None):
            return self.linear2(self.linear1(hidden_states))

    model = DummyMultiLinearVision()
    method_config = PTQ4ViTWeightConfig(block_size=64, mode="w8a8", metric="joint")
    method = PTQ4ViTWeightMethod(method_config)
    calib_config = CalibrationConfig(
        max_samples=2, simulate_dynamic_act=True, sequential=True
    )

    batches = [
        {"pixel_values": torch.randn(2, 64), "image_grid_thw": torch.tensor([1, 1, 1])}
    ]
    runner = FeatureCalibrationRunner(
        model=model,
        method=method,
        config=calib_config,
        output_extractor=lambda out: out,
    )
    result = runner.calibrate(batches)
    assert len(result.weights) == 2
    assert len(result.scales) == 2


def _fake_vision_modules():
    class DenseVision:
        pass

    class MoeVision:
        pass

    dense = DenseVision
    moe = MoeVision

    def fake_import(name: str):
        if name.endswith("modeling_qwen3_5_moe"):
            return SimpleNamespace(Qwen3_5MoeVisionModel=moe)
        if name.endswith("modeling_qwen3_5"):
            return SimpleNamespace(Qwen3_5VisionModel=dense)
        raise ImportError(name)

    return dense, moe, fake_import


def test_vision_model_class_selects_dense_for_qwen3_5(monkeypatch) -> None:
    from vision_quant.qwen3vl import _vision_model_class

    dense, _, fake_import = _fake_vision_modules()
    monkeypatch.setattr("vision_quant.qwen3vl.importlib.import_module", fake_import)
    selected = _vision_model_class(
        SimpleNamespace(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForConditionalGeneration"],
        )
    )
    assert selected is dense


def test_vision_model_class_selects_moe_for_qwen3_5_moe(monkeypatch) -> None:
    from vision_quant.qwen3vl import _vision_model_class

    _, moe, fake_import = _fake_vision_modules()
    monkeypatch.setattr("vision_quant.qwen3vl.importlib.import_module", fake_import)
    selected = _vision_model_class(
        SimpleNamespace(
            model_type="qwen3_5_moe",
            architectures=["Qwen3_5MoeForConditionalGeneration"],
        )
    )
    assert selected is moe


def test_vision_model_class_selects_moe_from_architecture_when_model_type_missing(
    monkeypatch,
) -> None:
    from vision_quant.qwen3vl import _vision_model_class

    _, moe, fake_import = _fake_vision_modules()
    monkeypatch.setattr("vision_quant.qwen3vl.importlib.import_module", fake_import)
    selected = _vision_model_class(
        SimpleNamespace(
            model_type="",
            architectures=["Qwen3_5MoeForConditionalGeneration"],
        )
    )
    assert selected is moe


def test_vision_model_class_missing_dense_class_raises(monkeypatch) -> None:
    from vision_quant.qwen3vl import _vision_model_class

    monkeypatch.setattr(
        "vision_quant.qwen3vl.importlib.import_module",
        lambda name: SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match="Qwen3_5VisionModel"):
        _vision_model_class(SimpleNamespace(model_type="qwen3_5", architectures=[]))


