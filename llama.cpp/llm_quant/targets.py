"""Algorithm-independent model weight selection policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn


_DENSE_TRANSFORMER = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }
)
_QWEN35_SHARED_EXPERT = frozenset(
    {
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    }
)
_QWEN35_FULL_ATTENTION = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    }
) | _QWEN35_SHARED_EXPERT
_QWEN35_LINEAR_ATTENTION = frozenset(
    {
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
    }
) | _QWEN35_SHARED_EXPERT
_QWEN35_DENSE_LINEAR_ATTENTION = frozenset(
    {
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
    }
) | frozenset(
    {
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }
)
_QWEN35_DENSE_FULL_ATTENTION = _DENSE_TRANSFORMER

_KIMI_KDA_ATTENTION = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.f_a_proj",
        "self_attn.f_b_proj",
        "self_attn.b_proj",
        "self_attn.g_a_proj",
        "self_attn.g_b_proj",
        "self_attn.o_proj",
    }
)
_KIMI_MLA_ATTENTION = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_b_proj",
        "self_attn.o_proj",
    }
)
_KIMI_DENSE_MLP = frozenset(
    {
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }
)
_KIMI_MOE_SHARED = frozenset(
    {
        "block_sparse_moe.shared_experts.gate_proj",
        "block_sparse_moe.shared_experts.up_proj",
        "block_sparse_moe.shared_experts.down_proj",
    }
)


@dataclass(frozen=True)
class ModelTargetPolicy:
    """Exact per-layer target signatures for one model family."""

    family: str
    linear_signatures: tuple[frozenset[str], ...]
    excluded_linears: frozenset[str] = frozenset()
    routed_experts: frozenset[str] = frozenset()

    def select_linears(self, layer: nn.Module) -> dict[str, nn.Linear]:
        discovered = {
            name: module
            for name, module in layer.named_modules()
            if name and isinstance(module, nn.Linear)
        }
        candidates = frozenset(discovered) - self.excluded_linears
        if candidates not in self.linear_signatures:
            expected = " or ".join(
                "{" + ", ".join(sorted(signature)) + "}"
                for signature in self.linear_signatures
            )
            missing = sorted(
                min(
                    self.linear_signatures,
                    key=lambda signature: len(signature - candidates),
                )
                - candidates
            )
            allowed = frozenset().union(*self.linear_signatures)
            unexpected = sorted(candidates - allowed)
            raise RuntimeError(
                f"{self.family} layer target mismatch: "
                f"missing={missing}, unexpected={unexpected}; expected {expected}"
            )
        return {name: discovered[name] for name in sorted(candidates)}

    def validate_routed_experts(self, names: set[str]) -> None:
        if names != set(self.routed_experts):
            raise RuntimeError(
                f"{self.family} routed expert target mismatch: "
                f"expected={sorted(self.routed_experts)}, actual={sorted(names)}"
            )


@dataclass
class KimiLinearTargetPolicy:
    """Per-layer GPTQ targets for Kimi-Linear hybrid KDA/MLA + MoE."""

    config: Any
    family: str = "kimi_linear"

    def _linear_attn_config(self) -> dict[str, Any]:
        nested = getattr(self.config, "linear_attn_config", None)
        if isinstance(nested, dict):
            return nested
        raise ValueError("kimi_linear config lacks linear_attn_config")

    def is_kda_layer(self, layer_index: int) -> bool:
        return (layer_index + 1) in self._linear_attn_config()["kda_layers"]

    def is_dense_ffn(self, layer_index: int) -> bool:
        return layer_index < int(getattr(self.config, "first_k_dense_replace", 0))

    def expected_linears(self, layer_index: int) -> frozenset[str]:
        attention = (
            _KIMI_KDA_ATTENTION if self.is_kda_layer(layer_index) else _KIMI_MLA_ATTENTION
        )
        ffn = _KIMI_DENSE_MLP if self.is_dense_ffn(layer_index) else _KIMI_MOE_SHARED
        return attention | ffn

    def expected_routed_experts(self, layer_index: int) -> frozenset[str]:
        if self.is_dense_ffn(layer_index):
            return frozenset()
        return frozenset({"block_sparse_moe.experts"})

    def select_linears(
        self, layer: nn.Module, layer_index: int
    ) -> dict[str, nn.Linear]:
        discovered = {
            name: module
            for name, module in layer.named_modules()
            if name and isinstance(module, nn.Linear)
        }
        expected = self.expected_linears(layer_index)
        candidates = frozenset(discovered)
        if candidates != expected:
            missing = sorted(expected - candidates)
            unexpected = sorted(candidates - expected)
            raise RuntimeError(
                f"{self.family} layer {layer_index} target mismatch: "
                f"missing={missing}, unexpected={unexpected}; "
                f"expected {{{', '.join(sorted(expected))}}}"
            )
        return {name: discovered[name] for name in sorted(candidates)}

    def validate_routed_experts(self, layer_index: int, names: set[str]) -> None:
        expected = self.expected_routed_experts(layer_index)
        if names != set(expected):
            raise RuntimeError(
                f"{self.family} routed expert target mismatch: "
                f"expected={sorted(expected)}, actual={sorted(names)}"
            )


TargetPolicy = ModelTargetPolicy | KimiLinearTargetPolicy


def select_layer_linears(
    policy: TargetPolicy,
    layer: nn.Module,
    layer_index: int,
) -> dict[str, nn.Linear]:
    if isinstance(policy, KimiLinearTargetPolicy):
        return policy.select_linears(layer, layer_index)
    return policy.select_linears(layer)


def validate_layer_routed_experts(
    policy: TargetPolicy,
    layer_index: int,
    names: set[str],
) -> None:
    if isinstance(policy, KimiLinearTargetPolicy):
        policy.validate_routed_experts(layer_index, names)
        return
    policy.validate_routed_experts(names)


_POLICIES = {
    "qwen2": ModelTargetPolicy(
        family="qwen2",
        linear_signatures=(_DENSE_TRANSFORMER,),
    ),
    "qwen3": ModelTargetPolicy(
        family="qwen3",
        linear_signatures=(_DENSE_TRANSFORMER,),
    ),
    "qwen3_5": ModelTargetPolicy(
        family="qwen3_5",
        linear_signatures=(
            _QWEN35_DENSE_LINEAR_ATTENTION,
            _QWEN35_DENSE_FULL_ATTENTION,
        ),
    ),
    "qwen3_5_moe": ModelTargetPolicy(
        family="qwen3_5_moe",
        linear_signatures=(
            _QWEN35_LINEAR_ATTENTION,
            _QWEN35_FULL_ATTENTION,
        ),
        excluded_linears=frozenset({"mlp.shared_expert_gate"}),
        routed_experts=frozenset({"mlp.experts"}),
    ),
}


def get_model_target_policy(
    model_family: str,
    config: Any | None = None,
) -> TargetPolicy:
    if model_family == "kimi_linear":
        if config is None:
            raise ValueError("kimi_linear target policy requires model config")
        return KimiLinearTargetPolicy(config=config)
    try:
        return _POLICIES[model_family]
    except KeyError as exc:
        raise NotImplementedError(
            f"unsupported quantization target policy: {model_family}"
        ) from exc
