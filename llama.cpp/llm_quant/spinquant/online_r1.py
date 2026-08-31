"""Online residual-stream R1 for SpinQuant rotation learning.

Applies the same boundary transforms as ``absorb_r1``, but dynamically so R1
can receive gradients under weight fake-quant (see ``fake_quant``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MethodType
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_quant.gptq.adapters import QwenGPTQAdapter
from llm_quant.gptq.expert_quant import get_routed_experts

from .fake_quant import fake_quantize_weight

# Same residual-boundary paths as ``absorb_r1``.
_INPUT_LINEAR_PATHS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert_gate",
)
_OUTPUT_LINEAR_PATHS = (
    "self_attn.o_proj",
    "linear_attn.out_proj",
    "mlp.down_proj",
    "mlp.shared_expert.down_proj",
)

_ONLINE_R1_RESTORE = "_spinquant_online_r1_restore"


def _get_module(root: nn.Module, path: str) -> nn.Module | None:
    try:
        return root.get_submodule(path)
    except AttributeError:
        return None


def _maybe_fake_quant(
    weight: torch.Tensor,
    *,
    w_bits: int,
    groupsize: int,
) -> torch.Tensor:
    if w_bits >= 16:
        return weight
    return fake_quantize_weight(weight, bits=w_bits, groupsize=groupsize, sym=True)


def _rotate_weight_input(weight: torch.Tensor, r1: torch.Tensor) -> torch.Tensor:
    # W' = W @ R1. Keep compute dtype = weight dtype (bf16 on 35B) to limit VRAM.
    r = r1.to(device=weight.device, dtype=weight.dtype)
    return weight @ r


def _rotate_weight_output(weight: torch.Tensor, r1: torch.Tensor) -> torch.Tensor:
    # W' = R1.T @ W
    r = r1.to(device=weight.device, dtype=weight.dtype)
    return r.T @ weight


def _rotate_bias_output(bias: torch.Tensor, r1: torch.Tensor) -> torch.Tensor:
    r = r1.to(device=bias.device, dtype=bias.dtype)
    return r.T @ bias


@dataclass
class OnlineR1Handle:
    """Restore callbacks for modules patched by ``install_online_r1``."""

    restores: list[Callable[[], None]] = field(default_factory=list)
    n_linears: int = 0
    n_embeddings: int = 0
    n_routers: int = 0
    n_experts: int = 0

    def uninstall(self) -> None:
        for restore in reversed(self.restores):
            restore()
        self.restores.clear()


def install_online_r1(
    adapter: QwenGPTQAdapter,
    r1: nn.Parameter,
    *,
    w_bits: int = 4,
    groupsize: int = 64,
) -> OnlineR1Handle:
    """Patch residual-boundary modules to apply ``r1`` online (+ optional W fake-quant)."""

    handle = OnlineR1Handle()

    def get_r1() -> torch.Tensor:
        return r1

    # --- embed_tokens: E' = E @ R1 ---
    embed = adapter.text_model.embed_tokens
    if not isinstance(embed, nn.Embedding):
        raise TypeError("text_model.embed_tokens must be nn.Embedding")
    orig_embed_forward = embed.forward

    def embed_forward(self, input_ids, *args, **kwargs):
        out = orig_embed_forward(input_ids, *args, **kwargs)
        rot = get_r1().to(device=out.device, dtype=out.dtype)
        return out @ rot

    embed.forward = MethodType(embed_forward, embed)
    handle.restores.append(lambda m=embed, f=orig_embed_forward: setattr(m, "forward", f))
    handle.n_embeddings += 1

    def wrap_linear(linear: nn.Linear, *, output_side: bool) -> None:
        orig_forward = linear.forward

        def linear_forward(self, x, *args, **kwargs):
            rot = get_r1()
            if output_side:
                weight = _rotate_weight_output(self.weight, rot)
                bias = (
                    _rotate_bias_output(self.bias, rot) if self.bias is not None else None
                )
            else:
                weight = _rotate_weight_input(self.weight, rot)
                bias = self.bias
            weight = _maybe_fake_quant(weight, w_bits=w_bits, groupsize=groupsize)
            return F.linear(x, weight, bias)

        linear.forward = MethodType(linear_forward, linear)
        handle.restores.append(
            lambda m=linear, f=orig_forward: setattr(m, "forward", f)
        )
        handle.n_linears += 1

    # --- lm_head (input side) ---
    lm_head = getattr(adapter.model, "lm_head", None)
    if isinstance(lm_head, nn.Linear):
        wrap_linear(lm_head, output_side=False)

    for layer in adapter.layers:
        for path in _INPUT_LINEAR_PATHS:
            module = _get_module(layer, path)
            if isinstance(module, nn.Linear):
                wrap_linear(module, output_side=False)
        for path in _OUTPUT_LINEAR_PATHS:
            module = _get_module(layer, path)
            if isinstance(module, nn.Linear):
                wrap_linear(module, output_side=True)

        # MoE router: F.linear(h, weight) with weight [E, H] → weight @ R1
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and not isinstance(gate, nn.Linear):
            weight = getattr(gate, "weight", None)
            if isinstance(weight, nn.Parameter) and weight.ndim == 2:
                orig_gate_forward = gate.forward

                def gate_forward(self, hidden_states, *args, _orig=orig_gate_forward, **kwargs):
                    # Prefer reimplementing the linear with rotated weight when the
                    # module looks like Qwen3.5 TopKRouter.
                    rot = get_r1()
                    w = _rotate_weight_input(self.weight, rot)
                    w = _maybe_fake_quant(w, w_bits=w_bits, groupsize=groupsize)
                    if hasattr(self, "top_k") and hasattr(self, "num_experts"):
                        hs = hidden_states.reshape(-1, self.hidden_dim)
                        router_logits = F.linear(hs, w)
                        router_logits = torch.nn.functional.softmax(
                            router_logits, dtype=torch.float, dim=-1
                        )
                        router_top_value, router_indices = torch.topk(
                            router_logits, self.top_k, dim=-1
                        )
                        router_top_value = router_top_value / router_top_value.sum(
                            dim=-1, keepdim=True
                        )
                        router_top_value = router_top_value.to(router_logits.dtype)
                        return router_logits, router_top_value, router_indices
                    return _orig(hidden_states, *args, **kwargs)

                gate.forward = MethodType(gate_forward, gate)
                handle.restores.append(
                    lambda m=gate, f=orig_gate_forward: setattr(m, "forward", f)
                )
                handle.n_routers += 1

        for experts in get_routed_experts(layer).values():
            orig_experts_forward = experts.forward

            def experts_forward(
                self,
                hidden_states,
                top_k_index,
                top_k_weights,
                *args,
                _orig=orig_experts_forward,
                **kwargs,
            ):
                rot = get_r1().to(
                    device=self.gate_up_proj.device, dtype=self.gate_up_proj.dtype
                )
                final_hidden_states = torch.zeros_like(hidden_states)
                with torch.no_grad():
                    expert_mask = torch.nn.functional.one_hot(
                        top_k_index, num_classes=self.num_experts
                    )
                    expert_mask = expert_mask.permute(2, 1, 0)
                    expert_hit = torch.greater(
                        expert_mask.sum(dim=(-1, -2)), 0
                    ).nonzero()

                for expert_idx in expert_hit:
                    expert_idx = expert_idx[0]
                    if expert_idx == self.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                    current_state = hidden_states[token_idx]
                    gate_w = self.gate_up_proj[expert_idx] @ rot
                    down_w = rot.T @ self.down_proj[expert_idx]
                    gate_w = _maybe_fake_quant(
                        gate_w, w_bits=w_bits, groupsize=groupsize
                    )
                    down_w = _maybe_fake_quant(
                        down_w, w_bits=w_bits, groupsize=groupsize
                    )
                    gate_act, up = F.linear(current_state, gate_w).chunk(2, dim=-1)
                    current_hidden_states = self.act_fn(gate_act) * up
                    current_hidden_states = F.linear(current_hidden_states, down_w)
                    current_hidden_states = (
                        current_hidden_states
                        * top_k_weights[token_idx, top_k_pos, None]
                    )
                    final_hidden_states.index_add_(
                        0,
                        token_idx,
                        current_hidden_states.to(final_hidden_states.dtype),
                    )
                return final_hidden_states

            experts.forward = MethodType(experts_forward, experts)
            handle.restores.append(
                lambda m=experts, f=orig_experts_forward: setattr(m, "forward", f)
            )
            handle.n_experts += 1

    setattr(adapter.model, _ONLINE_R1_RESTORE, handle)
    return handle


def uninstall_online_r1(adapter: QwenGPTQAdapter) -> None:
    handle = getattr(adapter.model, _ONLINE_R1_RESTORE, None)
    if handle is None:
        return
    handle.uninstall()
    delattr(adapter.model, _ONLINE_R1_RESTORE)
