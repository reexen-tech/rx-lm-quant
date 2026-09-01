# -*- coding: utf-8 -*-
"""DeepCompressor structure factories for dense Qwen3.5."""

from __future__ import annotations

import torch.nn as nn

from deepcompressor.nn.struct.attn import AttentionConfigStruct, FeedForwardConfigStruct
from deepcompressor.nn.struct.base import BaseModuleStruct

from .qwen35_moe_struct import (
    Qwen35SelfAttentionStruct,
    _patch_gdn_forward_with_slices,
    _qwen35_block_kind,
    _split_qkv_linears,
)
from .struct import (
    LlmConfigStruct,
    LlmFeedForwardStruct,
    LlmModelStruct,
    LlmSelfAttentionStruct,
    LlmTransformerBlockStruct,
    LlmTransformerStruct,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5GatedDeltaNet,
    Qwen3_5MLP,
    Qwen3_5TextConfig,
    Qwen3_5TextModel,
)

_REGISTERED = False


def construct_qwen35_dense_attention(module, /, parent=None, fname="", rname="", rkey="", idx=0, **kwargs):
    if isinstance(module, Qwen3_5Attention):
        num_query_heads = module.config.num_attention_heads
        num_key_value_heads = module.config.num_key_value_heads
        head_dim = module.head_dim
        q_proj, k_proj, v_proj, o_proj = module.q_proj, module.k_proj, module.v_proj, module.o_proj
        q, k, v = module.q_norm, module.k_norm, v_proj
        q_proj_rname, k_proj_rname, v_proj_rname, o_proj_rname = "q_proj", "k_proj", "v_proj", "o_proj"
        q_rname, k_rname, v_rname = "q_norm", "k_norm", "v_proj"
        rope_parameters = getattr(module.config, "rope_parameters", None) or {}
        partial_rotary_factor = rope_parameters.get(
            "partial_rotary_factor", getattr(module.config, "partial_rotary_factor", 1.0)
        )
        module._dc_rope_dim = int(head_dim * partial_rotary_factor)
        inner_size = num_query_heads * head_dim
        linear_attn = False
        with_rope = True
        kwargs_names = (
            "attention_mask", "position_ids", "past_key_values", "output_attentions",
            "use_cache", "position_embeddings", "cache_position",
        )
    elif isinstance(module, Qwen3_5GatedDeltaNet):
        num_query_heads = module.num_k_heads
        num_key_value_heads = module.num_k_heads
        q_proj, k_proj, v_proj = _split_qkv_linears(module)
        o_proj = module.out_proj
        module.add_module("q_proj", q_proj)
        module.add_module("k_proj", k_proj)
        module.add_module("v_proj", v_proj)
        _patch_gdn_forward_with_slices(module, q_proj, k_proj, v_proj)
        q, k, v = q_proj, k_proj, v_proj
        q_proj_rname, k_proj_rname, v_proj_rname, o_proj_rname = "q_proj", "k_proj", "v_proj", "out_proj"
        q_rname, k_rname, v_rname = "q_proj", "k_proj", "v_proj"
        inner_size = module.key_dim
        linear_attn = True
        with_rope = False
        kwargs_names = ("attention_mask", "cache_params", "position_ids")
    else:
        raise ValueError(f"Unsupported attention type: {type(module)}")

    config = AttentionConfigStruct(
        hidden_size=q_proj.weight.shape[1], inner_size=inner_size,
        num_query_heads=num_query_heads, num_key_value_heads=num_key_value_heads,
        with_qk_norm=isinstance(module, Qwen3_5Attention), with_rope=with_rope,
        linear_attn=linear_attn,
    )
    struct = Qwen35SelfAttentionStruct(
        module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey, config=config,
        q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj, q=q, k=k, v=v,
        q_proj_rname=q_proj_rname, k_proj_rname=k_proj_rname,
        v_proj_rname=v_proj_rname, o_proj_rname=o_proj_rname,
        q_rname=q_rname, k_rname=k_rname, v_rname=v_rname, kwargs=kwargs_names,
    )
    if isinstance(module, Qwen3_5GatedDeltaNet):
        struct.z_proj = module.in_proj_z
        struct.z_proj_name = f"{struct.name}.in_proj_z"
    else:
        struct.z_proj = None
        struct.z_proj_name = ""
    return struct


def construct_qwen35_dense_ffn(module, /, parent=None, fname="", rname="", rkey="", idx=0, **kwargs):
    config = FeedForwardConfigStruct(
        hidden_size=module.gate_proj.weight.shape[1],
        intermediate_size=module.gate_proj.weight.shape[0],
        intermediate_act_type=f"{str(module.config.hidden_act).lower()}_glu",
        num_experts=1,
    )
    return LlmFeedForwardStruct(
        module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey, config=config,
        up_projs=[module.up_proj, module.gate_proj], down_projs=[module.down_proj],
        moe_gate=None, experts=[module], up_proj_rnames=["up_proj", "gate_proj"],
        down_proj_rnames=["down_proj"], moe_gate_rname="", experts_rname="",
    )


def construct_qwen35_dense_block(module, /, parent=None, fname="", rname="", rkey="", idx=0, **kwargs):
    # === REEX_QOQ BEGIN: transformers 5.14 uses block_type on DecoderLayer ===
    if _qwen35_block_kind(module) == "full_attention":
        attns, attn_rnames = [module.self_attn], ["self_attn"]
    else:
        attns, attn_rnames = [module.linear_attn], ["linear_attn"]
    # === REEX_QOQ END ===
    return LlmTransformerBlockStruct(
        module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey,
        config=parent.config if parent is not None else None,
        pre_attn_norms=[module.input_layernorm], attns=attns, post_attn_norms=[],
        pre_ffn_norm=module.post_attention_layernorm, ffn=module.mlp, post_ffn_norm=None,
        pre_attn_norm_rnames=["input_layernorm"], attn_rnames=attn_rnames, post_attn_norm_rnames=[],
        pre_ffn_norm_rname="post_attention_layernorm", ffn_rname="mlp", post_ffn_norm_rname="",
    )


def construct_qwen35_dense_backbone(module, /, parent=None, fname="", rname="", rkey="", idx=0, **kwargs):
    return LlmTransformerStruct(
        module=module, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey,
        config=parent.config if parent is not None else None,
        embed_tokens=module.embed_tokens, embed_positions=None, norm_in=None, proj_in=None,
        layers=module.layers, norm_out=module.norm, proj_out=None,
        embed_tokens_rname="embed_tokens", embed_positions_rname="", norm_in_rname="", proj_in_rname="",
        layers_rname="layers", norm_out_rname="norm", proj_out_rname="",
    )


def _text_config_struct(config: Qwen3_5TextConfig) -> LlmConfigStruct:
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    return LlmConfigStruct(
        hidden_size=config.hidden_size, inner_size=config.num_attention_heads * head_dim,
        num_query_heads=config.num_attention_heads, num_key_value_heads=config.num_key_value_heads,
        with_qk_norm=True, with_rope=True, intermediate_size=config.intermediate_size,
        intermediate_act_type=f"{str(config.hidden_act).lower()}_glu", num_experts=1,
        vocab_size=config.vocab_size, num_hidden_layers=config.num_hidden_layers,
        tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
    )


def construct_qwen35_dense_model(model: nn.Module, /, parent: BaseModuleStruct | None = None,
                                 fname="", rname="", rkey="", idx=0, **kwargs):
    if isinstance(model, Qwen3_5ForCausalLM):
        backbone, backbone_rname, head, head_rname, text_config = (
            model.model, "model", model.lm_head, "lm_head", model.config,
        )
    elif isinstance(model, Qwen3_5ForConditionalGeneration):
        backbone, backbone_rname, head, head_rname, text_config = (
            model.model.language_model, "model.language_model", model.lm_head, "lm_head", model.config.text_config,
        )
    elif isinstance(model, Qwen3_5TextModel):
        backbone, backbone_rname, head, head_rname, text_config = model, "", None, "", model.config
    else:
        raise ValueError(f"Unsupported Qwen3.5 dense model type: {type(model)}")
    return LlmModelStruct(
        module=model, parent=parent, fname=fname, idx=idx, rname=rname, rkey=rkey,
        config=_text_config_struct(text_config), backbone=backbone, head=head,
        backbone_rname=backbone_rname, head_rname=head_rname,
    )


def register_qwen35_dense_factories() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    LlmSelfAttentionStruct.register_factory(
        (Qwen3_5Attention, Qwen3_5GatedDeltaNet), construct_qwen35_dense_attention, overwrite=True
    )
    LlmFeedForwardStruct.register_factory(Qwen3_5MLP, construct_qwen35_dense_ffn, overwrite=True)
    LlmTransformerBlockStruct.register_factory(Qwen3_5DecoderLayer, construct_qwen35_dense_block, overwrite=True)
    LlmTransformerStruct.register_factory(Qwen3_5TextModel, construct_qwen35_dense_backbone, overwrite=True)
    LlmModelStruct.register_factory(
        (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextModel),
        construct_qwen35_dense_model, overwrite=True,
    )
    _REGISTERED = True
