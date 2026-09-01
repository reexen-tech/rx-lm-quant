from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

import export_awq_hf
from llm_quant.adapters import registry
from llm_quant.awq.quantizer import pseudo_quantize_tensor


class _FakeModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(use_cache=True)

    def eval(self):
        return self

    def cpu(self):
        return self

    def save_pretrained(self, output, *, safe_serialization: bool) -> None:
        assert safe_serialization
        (Path(output) / "model.safetensors").write_bytes(b"fake")


class _FakeTokenizer:
    def save_pretrained(self, output) -> None:
        (Path(output) / "tokenizer.json").write_text("{}")


def test_awq_export_uses_adapter_dtype_by_default(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "output"
    source.mkdir()
    monkeypatch.setattr(
        export_awq_hf.AutoConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(model_type="qwen3_5_text"),
    )
    monkeypatch.setattr(
        export_awq_hf.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: _FakeTokenizer(),
    )
    load_kwargs = {}

    def load_model(*_args, **kwargs):
        load_kwargs.update(kwargs)
        return _FakeModel()

    monkeypatch.setattr(
        registry.AutoModelForCausalLM,
        "from_pretrained",
        load_model,
    )
    monkeypatch.setattr(export_awq_hf, "run_awq", lambda *_args, **_kwargs: {})

    export_awq_hf.export_awq_hf(str(source), str(destination))

    assert load_kwargs["dtype"] is torch.bfloat16
    assert (destination / "awq_export_meta.json").is_file()


def test_awq_cli_keeps_explicit_dtype_options() -> None:
    assert export_awq_hf.parse_args(
        ["--model_path", "model", "--output_dir", "output"]
    ).dtype == "auto"
    assert export_awq_hf.parse_args(
        [
            "--model_path",
            "model",
            "--output_dir",
            "output",
            "--dtype",
            "float16",
        ]
    ).dtype == "float16"


def test_symmetric_pseudo_quantization_supports_grouped_weights() -> None:
    weight = torch.tensor(
        [[-2.0, -1.0, 0.0, 1.0, 2.0, 0.5, -0.5, 0.25]], dtype=torch.float32
    )
    quantized = pseudo_quantize_tensor(
        weight, n_bit=4, zero_point=False, q_group_size=4
    )
    assert quantized.shape == weight.shape
    assert torch.isfinite(quantized).all()
    assert torch.all(quantized.abs() <= weight.abs().amax(dim=-1, keepdim=True) + 1e-6)
