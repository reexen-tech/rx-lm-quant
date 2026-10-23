"""Model-family adapter registry shared by GPTQ, AWQ, and exporters.

The algorithms still own their numerical policies. This module owns only the
stable model topology contract: model family, text tower, layer list, tensor
prefix, dtype, and the appropriate Transformers auto-model class.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)


@dataclass(frozen=True)
class ModelAdapter:
    """Resolved topology for one loaded or loadable HF model."""

    model_type: str
    family: str
    model_family: str
    is_multimodal: bool
    is_moe: bool
    dtype: torch.dtype
    auto_model_cls: Any

    def text_model(self, model: nn.Module) -> nn.Module:
        """Return the language/text tower for a loaded model."""
        if self.is_multimodal:
            outer = getattr(model, "model", None)
            text = getattr(outer, "language_model", None)
        else:
            text = getattr(model, "model", None)
        if text is None or not hasattr(text, "layers"):
            raise TypeError(
                f"{type(model).__name__} has no supported text tower with layers"
            )
        return text

    def layers(self, model: nn.Module) -> Any:
        return self.text_model(model).layers

    def text_config(self, model: nn.Module | None = None, config: Any = None) -> Any:
        """Return text config, preferring nested multimodal text_config."""
        source = config if config is not None else getattr(model, "config", None)
        if self.is_multimodal:
            nested = getattr(source, "text_config", None)
            if nested is not None:
                return nested
        return source

    def tensor_prefix(self) -> str:
        return "model.language_model.layers" if self.is_multimodal else "model.layers"

    def move_embeddings(self, model: nn.Module, device: torch.device | str) -> None:
        text = self.text_model(model)
        for attr in ("embed_tokens", "rotary_emb"):
            module = getattr(text, attr, None)
            if module is not None:
                setattr(text, attr, module.to(device))

    def forward_text(self, model: nn.Module, input_ids: torch.Tensor) -> Any:
        return self.text_model(model)(input_ids=input_ids)


def _family_for_model_type(model_type: str, source: Path) -> tuple[str, str, bool, bool]:
    if model_type == "qwen4_exp":
        return "qwen4exp", "qwen4exp", True, True
    if model_type == "qwen3_5_moe":
        return "qwen3_5", "qwen3_5_moe", True, True
    if model_type == "qwen3_5":
        return "qwen3_5", "qwen3_5", True, False
    if model_type == "qwen3":
        return "qwen3", "qwen3", False, False
    if model_type == "qwen2":
        return "qwen2", "qwen2", False, False
    if model_type == "kimi_linear":
        return "kimi_linear", "kimi_linear", False, True
    return source.name, model_type, False, False


def needs_trust_remote_code(config: Any) -> bool:
    """Return whether Transformers must execute remote modeling code."""

    if isinstance(config, dict):
        return config.get("model_type") in {"kimi_linear"}
    return str(getattr(config, "model_type", "")) in {"kimi_linear"}


def resolve_model_adapter(
    model_or_path: nn.Module | str | Path,
    *,
    config: Any | None = None,
    trust_remote_code: bool = False,
) -> ModelAdapter:
    """Resolve a supported topology from an HF config or loaded model."""

    source = (
        Path(model_or_path).expanduser()
        if isinstance(model_or_path, (str, Path))
        else Path("model")
    )
    if config is None and isinstance(model_or_path, (str, Path)):
        config = AutoConfig.from_pretrained(source, trust_remote_code=trust_remote_code)
    if config is None:
        config = getattr(model_or_path, "config", None)
    class_name = type(model_or_path).__name__ if isinstance(model_or_path, nn.Module) else ""
    model_type = str(getattr(config, "model_type", ""))
    is_text_only_config = model_type in {"qwen3_5_text", "qwen3_5_moe_text", "qwen4_exp_text"}
    # Text-only Qwen configurations can share a model_type across topologies.
    # The concrete model class is the authoritative topology signal.
    qwen_class_types = {
        "Qwen3_5ForCausalLM": "qwen3_5",
        "Qwen3_5ForConditionalGeneration": "qwen3_5",
        "Qwen3_5MoeForCausalLM": "qwen3_5_moe",
        "Qwen3_5MoeForConditionalGeneration": "qwen3_5_moe",
        "Qwen4ExpForCausalLM": "qwen4_exp",
        "Qwen4ExpForConditionalGeneration": "qwen4_exp",
    }
    kimi_class_types = {
        "KimiLinearForCausalLM": "kimi_linear",
    }
    model_type = qwen_class_types.get(class_name, model_type)
    model_type = kimi_class_types.get(class_name, model_type)
    model_type = {
        "qwen3_5_text": "qwen3_5",
        "qwen3_5_moe_text": "qwen3_5_moe",
        "qwen4_exp_text": "qwen4_exp",
    }.get(model_type, model_type)
    family, model_family, is_multimodal, is_moe = _family_for_model_type(
        model_type, source
    )
    if is_text_only_config or (
        isinstance(model_or_path, nn.Module)
        and class_name in {
            "Qwen3_5ForCausalLM",
            "Qwen3_5MoeForCausalLM",
            "Qwen4ExpForCausalLM",
        }
    ):
        is_multimodal = False
    use_bf16 = model_type in {
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "kimi_linear",
    }
    return ModelAdapter(
        model_type=model_type,
        family=family,
        model_family=model_family,
        is_multimodal=is_multimodal,
        is_moe=is_moe,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        auto_model_cls=(
            AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM
        ),
    )
