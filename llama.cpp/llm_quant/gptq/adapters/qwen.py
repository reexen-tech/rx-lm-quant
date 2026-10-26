"""Duck-typed access to supported text towers for GPTQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from llm_quant.adapters import resolve_model_adapter


@dataclass(frozen=True)
class GPTQAdapter:
    """The text-only pieces needed by layer-sequential GPTQ."""

    model: nn.Module
    text_model: nn.Module
    text_config: Any
    tensor_prefix: str
    model_family: str

    @property
    def layers(self) -> Any:
        return self.text_model.layers

    def move_text_inputs(self, device: torch.device | str) -> None:
        self.text_model.embed_tokens = self.text_model.embed_tokens.to(device)
        rotary_emb = getattr(self.text_model, "rotary_emb", None)
        if rotary_emb is not None:
            self.text_model.rotary_emb = rotary_emb.to(device)

    def forward_text(self, input_ids: torch.Tensor) -> Any:
        return self.text_model(input_ids=input_ids)

    def set_use_cache(self, value: bool) -> list[tuple[Any, Any]]:
        changed: list[tuple[Any, Any]] = []
        for config in (getattr(self.model, "config", None), self.text_config):
            if config is None or not hasattr(config, "use_cache"):
                continue
            if any(config is seen for seen, _ in changed):
                continue
            changed.append((config, config.use_cache))
            config.use_cache = value
        return changed


QwenGPTQAdapter = GPTQAdapter


_SUPPORTED_FAMILIES = frozenset(
    {"qwen2", "qwen3", "qwen3_5", "qwen3_5_moe", "qwen4exp", "kimi_linear"}
)


def get_model_adapter(model: nn.Module) -> GPTQAdapter:
    """Build the GPTQ view from the shared model topology adapter."""

    topology = resolve_model_adapter(model)
    if topology.model_family not in _SUPPORTED_FAMILIES:
        raise NotImplementedError(
            f"unsupported GPTQ model: {type(model).__name__}"
        )
    return GPTQAdapter(
        model=model,
        text_model=topology.text_model(model),
        text_config=topology.text_config(model=model),
        tensor_prefix=topology.tensor_prefix(),
        model_family=topology.model_family,
    )
