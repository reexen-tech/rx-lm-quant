"""Absorb SpinQuant R1/R2/R4 into attention / residual / FFN boundary weights."""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_quant.gptq.adapters import QwenGPTQAdapter
from llm_quant.gptq.expert_quant import get_routed_experts

from .hadamard import (
    apply_hadamard_last_dim,
    fixed_hadamard_matrix,
    is_power_of_two,
    random_hadamard_matrix,
)

# Attribute / buffer name used by online R4 + expert GPTQ calibration.
SPINQUANT_R4_ATTR = "_spinquant_r4"
# Per-head R2 matrix on full-attention modules (online gate sandwich).
SPINQUANT_R2_ATTR = "_spinquant_r2"


@dataclass(frozen=True)
class RotateStats:
    input_side: int
    output_side: int
    expert_tensors: int
    r2_layers: int = 0
    r2_online_layers: int = 0
    r4_linears: int = 0
    r4_expert_modules: int = 0
    r4_skipped: int = 0


def apply_r2_to_heads(
    x: torch.Tensor,
    r2: torch.Tensor,
    *,
    head_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Right-multiply per-head slices of ``x[..., H*D]`` by ``R2`` or ``R2.T``."""

    if x.shape[-1] % head_dim != 0:
        raise ValueError(
            f"last dim {x.shape[-1]} not divisible by head_dim {head_dim}"
        )
    r = r2.T if inverse else r2
    r = r.to(device=x.device, dtype=torch.float64)
    orig_shape = x.shape
    tmp = x.reshape(*orig_shape[:-1], -1, head_dim).to(torch.float64)
    tmp = tmp @ r
    return tmp.to(dtype=x.dtype).reshape(orig_shape)


def _rotate_linear_input(linear: nn.Linear, r1: torch.Tensor) -> None:
    # y = x @ W.T + b  with W [out, in]
    # After x' = x @ R1, need W' = W @ R1  so W'.T = R1.T @ W.T.
    r1 = r1.to(device=linear.weight.device, dtype=torch.float64)
    with torch.no_grad():
        w = linear.weight.data.to(torch.float64)
        linear.weight.data.copy_((w @ r1).to(linear.weight.dtype))


def _rotate_linear_output(linear: nn.Linear, r1t: torch.Tensor) -> None:
    # Output side: y' = y @ R1 = (x @ W.T) @ R1 ⇒ W'.T = W.T @ R1 ⇒ W' = R1.T @ W
    r1t = r1t.to(device=linear.weight.device, dtype=torch.float64)
    with torch.no_grad():
        w = linear.weight.data.to(torch.float64)
        linear.weight.data.copy_((r1t @ w).to(linear.weight.dtype))
        if linear.bias is not None:
            b = linear.bias.data.to(torch.float64)
            linear.bias.data.copy_((r1t @ b).to(linear.bias.dtype))


def _rotate_param_input(param: nn.Parameter, r1: torch.Tensor) -> None:
    # Last dim is in-features / residual dim.
    r1 = r1.to(device=param.device, dtype=torch.float64)
    with torch.no_grad():
        w = param.data.to(torch.float64)
        param.data.copy_((w @ r1).to(param.dtype))


def _rotate_param_output_experts_down(param: nn.Parameter, r1t: torch.Tensor) -> None:
    # experts.down_proj: (E, hidden, intermediate) — rotate output (dim=1).
    r1t = r1t.to(device=param.device, dtype=torch.float64)
    with torch.no_grad():
        w = param.data.to(torch.float64)
        param.data.copy_(
            torch.einsum("hk,eki->ehi", r1t, w).to(param.dtype).contiguous()
        )


def _signed_permutation_indices(r1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return old-channel indices and signs in the rotated channel order."""

    matrix = r1.detach().to(device="cpu", dtype=torch.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"R1 must be square, got {tuple(matrix.shape)}")
    nonzero = matrix.abs() > 1e-8
    if (
        not torch.isfinite(matrix).all()
        or not torch.all(nonzero.sum(dim=0) == 1)
        or not torch.all(nonzero.sum(dim=1) == 1)
        or not torch.allclose(
            matrix.abs()[nonzero],
            torch.ones_like(matrix[nonzero]),
            atol=1e-8,
            rtol=0,
        )
        or not torch.all(matrix.abs()[~nonzero] <= 1e-8)
    ):
        raise ValueError(
            "Qwen4Exp R1 must be a signed permutation: channel-wise hyper-connection "
            "sigmoid gates do not commute with a dense Hadamard/learned rotation"
        )
    source_for_output = nonzero.long().argmax(dim=0)
    signs = matrix[source_for_output, torch.arange(matrix.shape[0])]
    return source_for_output, signs


def _qwen4exp_r1_indices(r1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    indices, signs = _signed_permutation_indices(r1)
    if torch.any(signs < 0):
        raise ValueError(
            "Qwen4Exp requires an unsigned R1 permutation: "
            "SiLU does not commute with channel sign flips"
        )
    return indices, signs


def _permute_parameter(
    param: nn.Parameter,
    indices: torch.Tensor,
    signs: torch.Tensor | None,
    *,
    dim: int,
) -> None:
    indices = indices.to(param.device)
    with torch.no_grad():
        value = param.data.index_select(dim, indices)
        if signs is not None:
            shape = [1] * param.ndim
            shape[dim] = -1
            value = value * signs.to(device=param.device, dtype=param.dtype).view(*shape)
        param.data.copy_(value)


def _permute_linear_input(linear: nn.Linear, indices: torch.Tensor, signs: torch.Tensor) -> None:
    _permute_parameter(linear.weight, indices, signs, dim=1)


def _permute_linear_output(
    linear: nn.Linear,
    indices: torch.Tensor,
    signs: torch.Tensor | None,
) -> None:
    _permute_parameter(linear.weight, indices, signs, dim=0)
    if linear.bias is not None:
        _permute_parameter(linear.bias, indices, signs, dim=0)


def _repeat_stream_indices(indices: torch.Tensor, count: int) -> torch.Tensor:
    hidden = indices.numel()
    return (indices.unsqueeze(0) + hidden * torch.arange(count).unsqueeze(1)).flatten()


@torch.no_grad()
def _absorb_qwen4exp_r1(adapter: QwenGPTQAdapter, r1: torch.Tensor) -> RotateStats:
    """Conjugate every Qwen4Exp residual consumer by a channel permutation."""

    indices, signs = _qwen4exp_r1_indices(r1)
    hidden = int(adapter.text_config.hidden_size)
    if indices.numel() != hidden:
        raise ValueError(f"R1 size {indices.numel()} != hidden_size {hidden}")
    hc_count = int(adapter.text_config.hc_count)
    hc_indices = _repeat_stream_indices(indices, hc_count)
    hc_signs = signs.repeat(hc_count)
    n_in = n_out = n_expert = 0

    embed = adapter.text_model.embed_tokens
    if not isinstance(embed, nn.Embedding):
        raise TypeError("text_model.embed_tokens must be nn.Embedding")
    _permute_parameter(embed.weight, indices, signs, dim=1)
    n_in += 1
    lm_head = getattr(adapter.model, "lm_head", None)
    if isinstance(lm_head, nn.Linear):
        if lm_head.weight is embed.weight:
            raise ValueError("Qwen4Exp SpinQuant requires untied embed_tokens and lm_head")
        _permute_linear_input(lm_head, indices, signs)
        n_in += 1

    input_paths = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.indexer.index_qk_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert_gate",
    )
    output_paths = (
        "self_attn.o_proj",
        "linear_attn.out_proj",
        "mlp.shared_expert.down_proj",
    )
    for layer in adapter.layers:
        for path in input_paths:
            module = _get_module(layer, path)
            if module is not None:
                if not isinstance(module, nn.Linear):
                    raise TypeError(f"{path} expected nn.Linear, got {type(module)}")
                _permute_linear_input(module, indices, signs)
                n_in += 1
        for path in output_paths:
            module = _get_module(layer, path)
            if module is not None:
                if not isinstance(module, nn.Linear):
                    raise TypeError(f"{path} expected nn.Linear, got {type(module)}")
                _permute_linear_output(module, indices, signs)
                n_out += 1

        gate = layer.mlp.gate
        _permute_parameter(gate.weight, indices, signs, dim=1)
        n_in += 1
        for experts in get_routed_experts(layer).values():
            _permute_parameter(experts.gate_up_proj, indices, signs, dim=2)
            _permute_parameter(experts.down_proj, indices, signs, dim=1)
            n_expert += 2

        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            _permute_parameter(hc.hc_norm.weight, hc_indices, None, dim=0)
            _permute_linear_input(hc.input_mix_weight_down, hc_indices, hc_signs)
            _permute_linear_output(hc.input_mix_weight_up, hc_indices, None)
            _permute_linear_input(hc.block_inject_weight, hc_indices, hc_signs)
            n_in += 2
            n_out += 1

        if layer.ple is not None:
            ple = layer.ple
            _permute_linear_output(ple.key_proj, hc_indices, hc_signs)
            _permute_linear_output(ple.value_proj, indices, signs)
            for norm in (ple.norm_key, ple.norm_query, ple.norm_conv):
                _permute_parameter(norm.weight, hc_indices, None, dim=0)
            _permute_parameter(ple.conv1d.weight, hc_indices, None, dim=0)
            if ple.conv1d.bias is not None:
                _permute_parameter(ple.conv1d.bias, hc_indices, hc_signs, dim=0)
            n_out += 2

    mixer = adapter.text_model.hyper_connection_mixer
    _permute_parameter(mixer.hc_norm.weight, hc_indices, None, dim=0)
    _permute_linear_input(mixer.input_mix_weight_down, hc_indices, hc_signs)
    _permute_linear_output(mixer.input_mix_weight_up, hc_indices, None)
    n_in += 1
    n_out += 1
    return RotateStats(input_side=n_in, output_side=n_out, expert_tensors=n_expert)


def _get_module(root: nn.Module, path: str) -> nn.Module | None:
    try:
        return root.get_submodule(path)
    except AttributeError:
        return None


def _attn_head_dims(config) -> tuple[int, int, int]:
    """Return (num_heads, num_kv_heads, head_dim)."""

    num_heads = int(config.num_attention_heads)
    num_kv = int(getattr(config, "num_key_value_heads", num_heads))
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = int(config.hidden_size) // num_heads
    else:
        head_dim = int(head_dim)
    return num_heads, num_kv, head_dim


def _apply_r2_to_linear(
    linear: nn.Linear,
    r2: torch.Tensor,
    *,
    head_dim: int,
    output: bool,
) -> None:
    """Absorb per-head R2 into a Linear, matching SpinQuant ``apply_exact_had_to_linear``.

    ``output=True``: rotate output features in blocks of ``head_dim`` (v_proj).
    ``output=False``: rotate input features in blocks of ``head_dim`` (o_proj).
    """

    if not is_power_of_two(head_dim):
        raise ValueError(f"R2 head_dim must be a power of two, got {head_dim}")
    r2 = r2.to(dtype=torch.float64)
    if tuple(r2.shape) != (head_dim, head_dim):
        raise ValueError(f"R2 shape {tuple(r2.shape)} != ({head_dim}, {head_dim})")

    with torch.no_grad():
        w = linear.weight.data.to(torch.float64)
        device = linear.weight.device
        dtype = linear.weight.dtype
        if output:
            # W [out, in] → rotate out features per head.
            if w.shape[0] % head_dim != 0:
                raise ValueError(
                    f"v_proj out_features {w.shape[0]} not divisible by head_dim {head_dim}"
                )
            wt = w.t().contiguous()  # [in, out]
            tmp = wt.reshape(-1, wt.shape[-1] // head_dim, head_dim)
            tmp = tmp @ r2.to(device=tmp.device)
            w = tmp.reshape(wt.shape).t().contiguous()
            if linear.bias is not None:
                b = linear.bias.data.to(torch.float64)
                b = (b.reshape(-1, head_dim) @ r2.to(device=b.device)).reshape(-1)
                linear.bias.data.copy_(b.to(device=device, dtype=dtype))
        else:
            # W [out, in] → rotate in features per head.
            if w.shape[1] % head_dim != 0:
                raise ValueError(
                    f"o_proj in_features {w.shape[1]} not divisible by head_dim {head_dim}"
                )
            tmp = w.reshape(-1, w.shape[-1] // head_dim, head_dim)
            tmp = tmp @ r2.to(device=tmp.device)
            w = tmp.reshape(linear.weight.shape).contiguous()
        linear.weight.data.copy_(w.to(device=device, dtype=dtype))


@torch.no_grad()
def absorb_r1(adapter: QwenGPTQAdapter, r1: torch.Tensor) -> RotateStats:
    """Bake residual-stream R1 into all residual boundary weights in-place."""

    if r1.ndim != 2 or r1.shape[0] != r1.shape[1]:
        raise ValueError(f"R1 must be square, got {tuple(r1.shape)}")
    hidden = int(adapter.text_config.hidden_size)
    if r1.shape[0] != hidden:
        raise ValueError(f"R1 size {r1.shape[0]} != hidden_size {hidden}")

    if adapter.model_family == "qwen4exp":
        return _absorb_qwen4exp_r1(adapter, r1)

    r1 = r1.to(dtype=torch.float64)
    r1t = r1.T.contiguous()
    n_in = n_out = n_expert = 0

    # Embedding (input side, no bias).
    embed = adapter.text_model.embed_tokens
    if not isinstance(embed, nn.Embedding):
        raise TypeError("text_model.embed_tokens must be nn.Embedding")
    with torch.no_grad():
        w = embed.weight.data.to(torch.float64)
        embed.weight.data.copy_((w @ r1.to(device=w.device)).to(embed.weight.dtype))
    n_in += 1

    # lm_head (input side; final-norm already fused).
    lm_head = getattr(adapter.model, "lm_head", None)
    if isinstance(lm_head, nn.Linear):
        _rotate_linear_input(lm_head, r1)
        n_in += 1

    input_paths = (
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
    output_paths = (
        "self_attn.o_proj",
        "linear_attn.out_proj",
        "mlp.down_proj",
        "mlp.shared_expert.down_proj",
    )

    for layer in adapter.layers:
        for path in input_paths:
            module = _get_module(layer, path)
            if module is None:
                continue
            if isinstance(module, nn.Linear):
                _rotate_linear_input(module, r1)
                n_in += 1
            else:
                raise TypeError(f"{path} expected nn.Linear, got {type(module)}")

        # MoE router: custom module with .weight Parameter [num_experts, hidden]
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and not isinstance(gate, nn.Linear):
            weight = getattr(gate, "weight", None)
            if isinstance(weight, nn.Parameter) and weight.ndim == 2:
                _rotate_param_input(weight, r1)
                n_in += 1

        for path in output_paths:
            module = _get_module(layer, path)
            if module is None:
                continue
            if isinstance(module, nn.Linear):
                _rotate_linear_output(module, r1t)
                n_out += 1
            else:
                raise TypeError(f"{path} expected nn.Linear, got {type(module)}")

        for experts in get_routed_experts(layer).values():
            _rotate_param_input(experts.gate_up_proj, r1)
            _rotate_param_output_experts_down(experts.down_proj, r1t)
            n_expert += 2

    return RotateStats(input_side=n_in, output_side=n_out, expert_tensors=n_expert)


def _install_online_r2_attn(attn: nn.Module, r2: torch.Tensor) -> None:
    """Attach ``R2`` buffer read by gated attention forward (online sandwich)."""

    if getattr(attn, SPINQUANT_R2_ATTR, None) is not None:
        raise RuntimeError("online R2 already installed on this attention module")
    attn.register_buffer(
        SPINQUANT_R2_ATTR,
        r2.detach().to(dtype=torch.float64).cpu(),
        persistent=False,
    )


@torch.no_grad()
def absorb_r2(
    adapter: QwenGPTQAdapter,
    *,
    seed: int = 0,
    r2_per_layer: dict[int, torch.Tensor] | None = None,
    online: bool = True,
) -> tuple[RotateStats, dict[int, torch.Tensor]]:
    """Bake per-layer head-wise R2 into ``v_proj`` / ``o_proj`` of full-attention layers.

    Skips layers without ``self_attn`` (e.g. Qwen3.5 Gated DeltaNet /
    ``linear_attention``). Each full-attn layer gets its own ``head_dim×head_dim``
    Hadamard (or a provided matrix).

    ``online=True`` (default): also install an online ``R2^T → gate → R2``
    sandwich so Qwen3.5's elementwise attention gate preserves exact
    invariance. ``online=False`` is the classic SpinQuant offline-only absorb
    (exact only without a gate; breaks on Qwen3.5 full-attention).
    """

    num_heads, num_kv, head_dim = _attn_head_dims(adapter.text_config)
    if not is_power_of_two(head_dim):
        raise ValueError(
            f"R2 requires power-of-two head_dim, got {head_dim} "
            f"(num_heads={num_heads}, num_kv={num_kv})"
        )

    used: dict[int, torch.Tensor] = {}
    n_layers = 0
    n_online = 0
    for idx, layer in enumerate(adapter.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        v_proj = getattr(attn, "v_proj", None)
        o_proj = getattr(attn, "o_proj", None)
        if not isinstance(v_proj, nn.Linear) or not isinstance(o_proj, nn.Linear):
            raise TypeError(f"layer {idx}: self_attn.v_proj/o_proj must be nn.Linear")

        expected_v = num_kv * head_dim
        expected_o = num_heads * head_dim
        if v_proj.out_features != expected_v:
            raise ValueError(
                f"layer {idx}: v_proj.out_features={v_proj.out_features} "
                f"!= num_kv_heads*head_dim={expected_v}"
            )
        if o_proj.in_features != expected_o:
            raise ValueError(
                f"layer {idx}: o_proj.in_features={o_proj.in_features} "
                f"!= num_heads*head_dim={expected_o}"
            )

        if r2_per_layer is not None and idx in r2_per_layer:
            r2 = r2_per_layer[idx].detach().to(dtype=torch.float64)
        else:
            # Distinct seed stream from R1 (which uses ``seed`` directly).
            r2 = random_hadamard_matrix(head_dim, seed=seed + 1_000_003 + idx)

        _apply_r2_to_linear(v_proj, r2, head_dim=head_dim, output=True)
        _apply_r2_to_linear(o_proj, r2, head_dim=head_dim, output=False)
        if online:
            _install_online_r2_attn(attn, r2)
            n_online += 1
        used[idx] = r2.cpu()
        n_layers += 1

    stats = RotateStats(
        input_side=0,
        output_side=0,
        expert_tensors=0,
        r2_layers=n_layers,
        r2_online_layers=n_online,
    )
    return stats, used


def _r4_cache_get(
    cache: dict[int, torch.Tensor],
    size: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if size not in cache:
        cache[size] = fixed_hadamard_matrix(size, device="cpu")
    r4 = cache[size]
    if device is not None:
        return r4.to(device=device)
    return r4


def _absorb_r4_into_linear_weight(linear: nn.Linear, r4: torch.Tensor) -> None:
    """``W' = W @ R4`` so that ``(x @ R4) @ W'.T = x @ W.T``."""

    if linear.weight.shape[1] != r4.shape[0]:
        raise ValueError(
            f"R4 size {r4.shape[0]} != down_proj.in_features {linear.weight.shape[1]}"
        )
    r4 = r4.to(device=linear.weight.device, dtype=torch.float64)
    with torch.no_grad():
        w = linear.weight.data.to(torch.float64)
        linear.weight.data.copy_((w @ r4).to(linear.weight.dtype))


def _absorb_r4_into_experts_down(param: nn.Parameter, r4: torch.Tensor) -> None:
    """``experts.down_proj`` is ``(E, hidden, intermediate)``; rotate last dim."""

    if param.shape[-1] != r4.shape[0]:
        raise ValueError(
            f"R4 size {r4.shape[0]} != experts.down_proj intermediate {param.shape[-1]}"
        )
    r4 = r4.to(device=param.device, dtype=torch.float64)
    with torch.no_grad():
        w = param.data.to(torch.float64)
        param.data.copy_((w @ r4).to(param.dtype).contiguous())


def _install_linear_r4_pre_hook(linear: nn.Linear, r4: torch.Tensor) -> None:
    """Online R4 before ``down_proj``; keeps ``nn.Linear`` for GPTQ discovery.

    Hooks are registered before GPTQ capture hooks, so Hessians see ``x @ R4``.
    """

    if getattr(linear, SPINQUANT_R4_ATTR, None) is not None:
        return
    # Non-persistent: metadata for in-process GPTQ; not part of HF state_dict.
    linear.register_buffer(
        SPINQUANT_R4_ATTR, r4.detach().to(dtype=torch.float64).cpu(), persistent=False
    )

    def _pre_hook(module: nn.Module, args: tuple) -> tuple:
        x = args[0]
        r = getattr(module, SPINQUANT_R4_ATTR)
        x2 = apply_hadamard_last_dim(x, r)
        return (x2,) + args[1:]

    linear.register_forward_pre_hook(_pre_hook)


def _experts_forward_with_r4(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Qwen3.5 MoE experts forward with online R4 after SwiGLU intermediate."""

    r4 = getattr(self, SPINQUANT_R4_ATTR)
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(
            top_k_index, num_classes=self.num_experts
        )
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(
            2, dim=-1
        )
        current_hidden_states = self.act_fn(gate) * up
        current_hidden_states = apply_hadamard_last_dim(current_hidden_states, r4)
        current_hidden_states = F.linear(
            current_hidden_states, self.down_proj[expert_idx]
        )
        current_hidden_states = (
            current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        )
        final_hidden_states.index_add_(
            0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
        )
    return final_hidden_states


def _install_experts_r4_online(experts: nn.Module, r4: torch.Tensor) -> None:
    if getattr(experts, SPINQUANT_R4_ATTR, None) is not None:
        return
    if not hasattr(experts, "num_experts"):
        # Toy / minimal experts used in unit tests.
        experts.num_experts = int(experts.down_proj.shape[0])
    experts.register_buffer(
        SPINQUANT_R4_ATTR, r4.detach().to(dtype=torch.float64).cpu(), persistent=False
    )
    experts.forward = MethodType(_experts_forward_with_r4, experts)


@torch.no_grad()
def absorb_r4(
    adapter: QwenGPTQAdapter,
    *,
    r4_by_size: dict[int, torch.Tensor] | None = None,
) -> tuple[RotateStats, dict[int, torch.Tensor]]:
    """Bake FFN-intermediate R4 into ``down_proj`` and install online Hadamard.

    Matches SpinQuant/QuaRot: absorb fixed ``H/sqrt(n)`` into down weights and
    apply the same transform online on the SwiGLU intermediate so FP forward
    stays equivalent. Required for correct GPTQ Hessians on down projections.

    Skips modules whose intermediate size is not a power of two.

    Warning: ``save_pretrained`` drops forward hooks / monkeypatched forwards.
    Exported HF / GGUF without a runtime online R4 will not match this model.
    """

    cache: dict[int, torch.Tensor] = {}
    if r4_by_size is not None:
        for size, matrix in r4_by_size.items():
            m = matrix.detach().to(dtype=torch.float64)
            if tuple(m.shape) != (size, size):
                raise ValueError(f"R4[{size}] shape {tuple(m.shape)} invalid")
            cache[size] = m.cpu()

    down_paths = (
        "mlp.down_proj",
        "mlp.shared_expert.down_proj",
    )
    n_linear = n_expert = n_skip = 0

    for layer in adapter.layers:
        for path in down_paths:
            module = _get_module(layer, path)
            if module is None:
                continue
            if not isinstance(module, nn.Linear):
                raise TypeError(f"{path} expected nn.Linear, got {type(module)}")
            inter = int(module.in_features)
            if not is_power_of_two(inter):
                n_skip += 1
                continue
            r4 = _r4_cache_get(cache, inter)
            _absorb_r4_into_linear_weight(module, r4)
            _install_linear_r4_pre_hook(module, r4)
            n_linear += 1

        for experts in get_routed_experts(layer).values():
            inter = int(experts.down_proj.shape[-1])
            if not is_power_of_two(inter):
                n_skip += 1
                continue
            r4 = _r4_cache_get(cache, inter)
            _absorb_r4_into_experts_down(experts.down_proj, r4)
            _install_experts_r4_online(experts, r4)
            n_expert += 1

    stats = RotateStats(
        input_side=0,
        output_side=0,
        expert_tensors=0,
        r4_linears=n_linear,
        r4_expert_modules=n_expert,
        r4_skipped=n_skip,
    )
    return stats, {k: v.cpu() for k, v in cache.items()}
