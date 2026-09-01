# -*- coding: utf-8 -*-
"""DeepCompressor LlmModelStruct factories for Qwen3.5-MoE (hybrid + 3D experts)."""

from __future__ import annotations

import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepcompressor.nn.struct.attn import AttentionConfigStruct, FeedForwardConfigStruct
from deepcompressor.nn.struct.base import BaseModuleStruct

from .storage_linear import materialize_expert_linears
from .struct import (
    LlmConfigStruct,
    LlmFeedForwardStruct,
    LlmModelStruct,
    LlmSelfAttentionStruct,
    LlmTransformerBlockStruct,
    LlmTransformerStruct,
)

try:
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeSparseMoeBlock,
        Qwen3_5MoeTextConfig,
        Qwen3_5MoeTextModel,
        Qwen3_5MoeTopKRouter,
    )
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Qwen3.5 MoE classes require transformers with models.qwen3_5_moe "
        "(use PYTHONPATH to /mnt/data8t/llq/pyuser/...)."
    ) from e


# === REEX_QOQ BEGIN: transformers 5.14 renamed DecoderLayer.layer_type -> block_type ===
def _qwen35_block_kind(module) -> str:
    """Return full_attention / linear_attention for old and new transformers."""
    kind = getattr(module, "layer_type", None) or getattr(module, "block_type", None)
    if kind is None:
        cfg = getattr(module, "config", None)
        idx = getattr(module, "layer_idx", None)
        types = getattr(cfg, "layer_types", None) if cfg is not None else None
        if types is not None and idx is not None:
            kind = types[idx]
    if kind is None:
        kind = "full_attention" if hasattr(module, "self_attn") else "linear_attention"
    return kind
# === REEX_QOQ END ===


class _SliceLinear(nn.Linear):
    """Row-slice view of a parent Linear.weight (for GDN fused qkv)."""

    def __init__(self, parent: nn.Linear, row_start: int, row_stop: int):
        nn.Module.__init__(self)
        self.in_features = parent.in_features
        self.out_features = row_stop - row_start
        self.bias = None
        object.__setattr__(self, "_parent", parent)
        self._row_start = row_start
        self._row_stop = row_stop

    @property
    def weight(self) -> torch.Tensor:
        return self._parent.weight[self._row_start : self._row_stop]

    @weight.setter
    def weight(self, value: torch.Tensor | nn.Parameter) -> None:
        src = value.data if isinstance(value, nn.Parameter) else value
        self._parent.weight.data[self._row_start : self._row_stop].copy_(src)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, None)


class Qwen35SelfAttentionStruct(LlmSelfAttentionStruct):
    """Qwen3.5 attention struct with the GDN Z projection in weight PTQ.

    Activation/KV quantization continues to use the standard q/k/v/o fields,
    so ``in_proj_z`` is W4/GPTQ calibrated without being mistaken for KV4.
    """

    def named_key_modules(self):
        yield from super().named_key_modules()
        z_proj = getattr(self, "z_proj", None)
        if z_proj is not None:
            yield self.qkv_proj_key, self.z_proj_name, z_proj, self, "z_proj"


def _as_linear_router(router: Qwen3_5MoeTopKRouter) -> nn.Linear:
    lin = nn.Linear(router.hidden_dim, router.num_experts, bias=False)
    lin.weight = router.weight
    return lin


def _split_qkv_linears(gdn: Qwen3_5MoeGatedDeltaNet) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    key_dim = gdn.key_dim
    value_dim = gdn.value_dim
    q = _SliceLinear(gdn.in_proj_qkv, 0, key_dim)
    k = _SliceLinear(gdn.in_proj_qkv, key_dim, 2 * key_dim)
    v = _SliceLinear(gdn.in_proj_qkv, 2 * key_dim, 2 * key_dim + value_dim)
    return q, k, v


def _patch_experts_forward_with_linears(experts_mod: nn.Module) -> None:
    """Route MoE expert compute through LinkedLinears so DC calib hooks fire.

    Experts must be registered as ``experts_mod.<i>.{gate,up,down}_proj`` children
    (see ``construct_qwen35_ffn``) so ``model.named_modules()`` yields names that
    match struct ``up_proj_names`` / ``needs_inputs`` (suffix ``up_proj``/``down_proj``).
    """
    if getattr(experts_mod, "_dc_forward_patched", False):
        return

    def _forward_via_linears(
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=experts_mod.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        # Prefer child buckets (hook-visible); fall back to plain list refs.
        gate_projs = getattr(experts_mod, "_dc_gate_projs", None)
        up_projs = getattr(experts_mod, "_dc_up_projs", None)
        down_projs = getattr(experts_mod, "_dc_down_projs", None)
        act_fn = experts_mod.act_fn

        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == experts_mod.num_experts:
                continue
            bucket = experts_mod._modules.get(str(expert_idx))
            if bucket is not None and hasattr(bucket, "gate_proj"):
                gate_m, up_m, down_m = bucket.gate_proj, bucket.up_proj, bucket.down_proj
            else:
                gate_m, up_m, down_m = gate_projs[expert_idx], up_projs[expert_idx], down_projs[expert_idx]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate = gate_m(current_state)
            up = up_m(current_state)
            current_hidden_states = act_fn(gate) * up
            current_hidden_states = down_m(current_hidden_states)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states

    experts_mod.forward = _forward_via_linears  # type: ignore[method-assign]
    experts_mod._dc_forward_patched = True


def _patch_gdn_forward_with_slices(
    gdn: Qwen3_5MoeGatedDeltaNet, q: nn.Linear, k: nn.Linear, v: nn.Linear
) -> None:
    """Route GDN qkv through slice Linears so DC calib hooks see activations."""
    if getattr(gdn, "_dc_qkv_patched", False):
        return
    gdn._dc_q, gdn._dc_k, gdn._dc_v = q, k, v  # type: ignore[attr-defined]

    def _qkv_forward(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([gdn._dc_q(x), gdn._dc_k(x), gdn._dc_v(x)], dim=-1)

    gdn.in_proj_qkv.forward = _qkv_forward  # type: ignore[method-assign]
    gdn._dc_qkv_patched = True  # type: ignore[attr-defined]


def construct_qwen35_attention(
    module: Qwen3_5MoeAttention | Qwen3_5MoeGatedDeltaNet,
    /,
    parent: LlmTransformerBlockStruct | None = None,
    fname: str = "",
    rname: str = "",
    rkey: str = "",
    idx: int = 0,
    **kwargs,
) -> LlmSelfAttentionStruct:
    if isinstance(module, Qwen3_5MoeAttention):
        with_rope = True
        num_query_heads = module.config.num_attention_heads
        num_key_value_heads = module.config.num_key_value_heads
        head_dim = module.head_dim
        q_proj, k_proj, v_proj, o_proj = module.q_proj, module.k_proj, module.v_proj, module.o_proj
        q_proj_rname, k_proj_rname, v_proj_rname, o_proj_rname = "q_proj", "k_proj", "v_proj", "o_proj"
        # Qwen3.5 splits the interleaved Q/gate projection before q_norm.  Use
        # the norm outputs for SmoothAttention so the gate is left untouched.
        q, k, v = module.q_norm, module.k_norm, v_proj
        q_rname, k_rname, v_rname = "q_norm", "k_norm", "v_proj"
        rope_parameters = getattr(module.config, "rope_parameters", None) or {}
        partial_rotary_factor = rope_parameters.get(
            "partial_rotary_factor", getattr(module.config, "partial_rotary_factor", 1.0)
        )
        module._dc_rope_dim = int(head_dim * partial_rotary_factor)
        linear_attn = False
        # inner_size excludes q-gate (o_proj in_features); q_proj may be 2x
        inner_size = num_query_heads * head_dim
        kwargs_names = (
            "attention_mask",
            "position_ids",
            "past_key_values",
            "output_attentions",
            "use_cache",
            "position_embeddings",
            "cache_position",
        )
    elif isinstance(module, Qwen3_5MoeGatedDeltaNet):
        with_rope = False
        linear_attn = True
        num_query_heads = module.num_k_heads
        num_key_value_heads = module.num_k_heads
        q_proj, k_proj, v_proj = _split_qkv_linears(module)
        o_proj = module.out_proj
        # Attach as children so DC calib hooks can discover them via named_modules().
        module.add_module("q_proj", q_proj)
        module.add_module("k_proj", k_proj)
        module.add_module("v_proj", v_proj)
        _patch_gdn_forward_with_slices(module, q_proj, k_proj, v_proj)
        q_proj_rname, k_proj_rname, v_proj_rname, o_proj_rname = "q_proj", "k_proj", "v_proj", "out_proj"
        q, k, v = q_proj, k_proj, v_proj
        q_rname, k_rname, v_rname = "q_proj", "k_proj", "v_proj"
        # Use key_dim as nominal inner_size; linear_attn skips coupled shape asserts.
        inner_size = module.key_dim
        kwargs_names = ("attention_mask", "cache_params", "position_ids")
    else:
        raise ValueError(f"Unsupported attention type: {type(module)}")

    config = AttentionConfigStruct(
        hidden_size=module.hidden_size if hasattr(module, "hidden_size") else q_proj.weight.shape[1],
        inner_size=inner_size,
        num_query_heads=num_query_heads,
        num_key_value_heads=num_key_value_heads,
        with_qk_norm=isinstance(module, Qwen3_5MoeAttention),
        with_rope=with_rope,
        linear_attn=linear_attn,
    )
    struct = Qwen35SelfAttentionStruct(
        module=module,
        parent=parent,
        fname=fname,
        idx=idx,
        rname=rname,
        rkey=rkey,
        config=config,
        q_proj=q_proj,
        k_proj=k_proj,
        v_proj=v_proj,
        o_proj=o_proj,
        q=q,
        k=k,
        v=v,
        q_proj_rname=q_proj_rname,
        k_proj_rname=k_proj_rname,
        v_proj_rname=v_proj_rname,
        o_proj_rname=o_proj_rname,
        q_rname=q_rname,
        k_rname=k_rname,
        v_rname=v_rname,
        kwargs=kwargs_names,
    )
    if isinstance(module, Qwen3_5MoeGatedDeltaNet):
        struct.z_proj = module.in_proj_z
        struct.z_proj_name = f"{struct.name}.in_proj_z"
    else:
        struct.z_proj = None
        struct.z_proj_name = ""
    return struct


def construct_qwen35_ffn(
    module: Qwen3_5MoeSparseMoeBlock,
    /,
    parent: LlmTransformerBlockStruct | None = None,
    fname: str = "",
    rname: str = "",
    rkey: str = "",
    idx: int = 0,
    **kwargs,
) -> LlmFeedForwardStruct:
    experts_mod = module.experts
    intermediate = experts_mod.intermediate_dim
    gate_projs, up_projs, down_projs, experts = materialize_expert_linears(
        experts_mod.gate_up_proj, experts_mod.down_proj, intermediate
    )
    # Plain lists (NOT ModuleList): ModuleList would re-parent LinkedLinears away from
    # buckets and break named_modules names like ``mlp.experts.0.up_proj``.
    experts_mod._dc_gate_projs = gate_projs
    experts_mod._dc_up_projs = up_projs
    experts_mod._dc_down_projs = down_projs
    for i, bucket in enumerate(experts):
        experts_mod.add_module(str(i), bucket)
    _patch_experts_forward_with_linears(experts_mod)

    # Shared MLP as last expert: re-parent Linears onto experts.<N> so DC cache keys
    # match struct names (``mlp.experts.256.*``), then patch shared.forward.
    shared = module.shared_expert
    n_routed = len(experts)
    shared_bucket = nn.Module()
    shared_bucket.gate_proj = shared.gate_proj
    shared_bucket.up_proj = shared.up_proj
    shared_bucket.down_proj = shared.down_proj
    experts_mod.add_module(str(n_routed), shared_bucket)
    act_fn = shared.act_fn

    def _shared_forward(x: torch.Tensor, _b: nn.Module = shared_bucket, _act=act_fn) -> torch.Tensor:
        return _b.down_proj(_act(_b.gate_proj(x)) * _b.up_proj(x))

    shared.forward = _shared_forward  # type: ignore[method-assign]

    experts_ext = list(experts) + [shared_bucket]
    up_all = list(up_projs) + [shared_bucket.up_proj] + list(gate_projs) + [shared_bucket.gate_proj]
    down_all = list(down_projs) + [shared_bucket.down_proj]
    num_experts = len(experts_ext)

    act_type = "silu_glu"
    config = FeedForwardConfigStruct(
        hidden_size=shared_bucket.gate_proj.weight.shape[1],
        intermediate_size=intermediate,
        intermediate_act_type=act_type,
        num_experts=num_experts,
    )
    return LlmFeedForwardStruct(
        module=module,
        parent=parent,
        fname=fname,
        idx=idx,
        rname=rname,
        rkey=rkey,
        config=config,
        up_projs=up_all,
        down_projs=down_all,
        moe_gate=_as_linear_router(module.gate),
        experts=experts_ext,
        up_proj_rnames=["up_proj", "gate_proj"],
        down_proj_rnames=["down_proj"],
        moe_gate_rname="gate",
        experts_rname="experts",
    )


def construct_qwen35_block(
    module: Qwen3_5MoeDecoderLayer,
    /,
    parent: LlmTransformerStruct | None = None,
    fname: str = "",
    rname: str = "",
    rkey: str = "",
    idx: int = 0,
    **kwargs,
) -> LlmTransformerBlockStruct:
    if _qwen35_block_kind(module) == "full_attention":
        attns = [module.self_attn]
        attn_rnames = ["self_attn"]
    else:
        attns = [module.linear_attn]
        attn_rnames = ["linear_attn"]
    return LlmTransformerBlockStruct(
        module=module,
        parent=parent,
        fname=fname,
        idx=idx,
        rname=rname,
        rkey=rkey,
        config=parent.config if parent is not None else None,
        pre_attn_norms=[module.input_layernorm],
        attns=attns,
        post_attn_norms=[],
        pre_ffn_norm=module.post_attention_layernorm,
        ffn=module.mlp,
        post_ffn_norm=None,
        pre_attn_norm_rnames=["input_layernorm"],
        attn_rnames=attn_rnames,
        post_attn_norm_rnames=[],
        pre_ffn_norm_rname="post_attention_layernorm",
        ffn_rname="mlp",
        post_ffn_norm_rname="",
    )


def construct_qwen35_backbone(
    module: Qwen3_5MoeTextModel,
    /,
    parent: LlmModelStruct | None = None,
    fname: str = "",
    rname: str = "",
    rkey: str = "",
    idx: int = 0,
    **kwargs,
) -> LlmTransformerStruct:
    return LlmTransformerStruct(
        module=module,
        parent=parent,
        fname=fname,
        idx=idx,
        rname=rname,
        rkey=rkey,
        config=parent.config if parent is not None else None,
        embed_tokens=module.embed_tokens,
        embed_positions=None,
        norm_in=None,
        proj_in=None,
        layers=module.layers,
        norm_out=module.norm,
        proj_out=None,
        embed_tokens_rname="embed_tokens",
        embed_positions_rname="",
        norm_in_rname="",
        proj_in_rname="",
        layers_rname="layers",
        norm_out_rname="norm",
        proj_out_rname="",
    )


def _text_config_struct(config: Qwen3_5MoeTextConfig) -> LlmConfigStruct:
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    # +1 shared expert folded into FFN expert list for DC calibration.
    return LlmConfigStruct(
        hidden_size=config.hidden_size,
        inner_size=config.num_attention_heads * head_dim,
        num_query_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        with_qk_norm=True,
        with_rope=True,
        intermediate_size=config.moe_intermediate_size,
        intermediate_act_type=f"{str(config.hidden_act).lower()}_glu",
        num_experts=int(config.num_experts) + 1,
        vocab_size=config.vocab_size,
        num_hidden_layers=config.num_hidden_layers,
        tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
    )


def construct_qwen35_model(
    model: nn.Module,
    /,
    parent: BaseModuleStruct | None = None,
    fname: str = "",
    rname: str = "",
    rkey: str = "",
    idx: int = 0,
    **kwargs,
) -> LlmModelStruct:
    if isinstance(model, Qwen3_5MoeForCausalLM):
        backbone = model.model
        backbone_rname = "model"
        head = model.lm_head
        head_rname = "lm_head"
        text_cfg = model.config
    elif isinstance(model, Qwen3_5MoeForConditionalGeneration):
        backbone = model.model.language_model
        backbone_rname = "model.language_model"
        head = model.lm_head
        head_rname = "lm_head"
        text_cfg = model.config.text_config
    elif isinstance(model, Qwen3_5MoeTextModel):
        backbone = model
        backbone_rname = ""
        head = None
        head_rname = ""
        text_cfg = model.config
    else:
        raise ValueError(f"Unsupported Qwen3.5 model type: {type(model)}")

    if not isinstance(text_cfg, Qwen3_5MoeTextConfig):
        text_cfg = getattr(text_cfg, "text_config", text_cfg)

    return LlmModelStruct(
        module=model,
        parent=parent,
        fname=fname,
        idx=idx,
        rname=rname,
        rkey=rkey,
        config=_text_config_struct(text_cfg),
        backbone=backbone,
        head=head,
        backbone_rname=backbone_rname,
        head_rname=head_rname,
    )


_REGISTERED = False


def register_qwen35_moe_factories() -> None:
    """Register Qwen3.5-MoE factories (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    LlmSelfAttentionStruct.register_factory(
        (Qwen3_5MoeAttention, Qwen3_5MoeGatedDeltaNet), construct_qwen35_attention, overwrite=True
    )
    LlmFeedForwardStruct.register_factory(Qwen3_5MoeSparseMoeBlock, construct_qwen35_ffn, overwrite=True)
    LlmTransformerBlockStruct.register_factory(Qwen3_5MoeDecoderLayer, construct_qwen35_block, overwrite=True)
    LlmTransformerStruct.register_factory(Qwen3_5MoeTextModel, construct_qwen35_backbone, overwrite=True)
    LlmModelStruct.register_factory(
        (Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeTextModel),
        construct_qwen35_model,
        overwrite=True,
    )
    _REGISTERED = True
