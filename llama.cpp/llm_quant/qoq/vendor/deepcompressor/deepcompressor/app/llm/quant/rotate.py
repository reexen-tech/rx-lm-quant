# -*- coding: utf-8 -*-
"""Large Language Model Rotation module."""

import gc

import torch
from tqdm import tqdm
from transformers import PreTrainedModel

from deepcompressor.calib.config import QuantRotationConfig
from deepcompressor.calib.rotate import (
    get_rotation_matrix,
    hadamard_in_channels,
    rotate_in_channels,
    rotate_out_channels,
    transform_norm_and_linear,
)
from deepcompressor.utils import tools

from ..nn import LlmModelStruct

__all__ = ["rotate_llm"]


def _attn_input_projections(attn) -> list[torch.nn.Linear]:
    """Return every projection that directly consumes the attention input."""
    if attn.config.linear_attn:
        # q/k/v are slice adapters over this fused parameter.  Structural
        # transforms assign ``weight.data`` and therefore must target the real
        # parent Linear, not a temporary tensor view returned by _SliceLinear.
        projections = [attn.module.in_proj_qkv]
        for name in ("in_proj_z", "in_proj_b", "in_proj_a"):
            projection = getattr(attn.module, name, None)
            if projection is not None:
                projections.append(projection)
    else:
        projections = list(attn.qkv_proj)
    return projections


def _ffn_input_projections(ffn) -> list[torch.nn.Linear]:
    """Return every projection that directly consumes the FFN input."""
    projections = list(ffn.up_projs)
    if ffn.moe_gate is not None:
        projections.append(ffn.moe_gate)
    shared_gate = getattr(ffn.module, "shared_expert_gate", None)
    if shared_gate is not None:
        projections.append(shared_gate)
    return projections


@torch.inference_mode()
def rotate_llm(  # noqa: C901
    model: PreTrainedModel | LlmModelStruct,
    /,
    config: QuantRotationConfig,
    rotation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate the weights of the large language model.

    Args:
        model (`PreTrainedModel` or `LlmStruct`):
            Model to be rotated.
        config (`QuantRotationConfig`):
            Rotation configuration.
        rotation (`torch.Tensor` or `None`, *optional*, defaults to `None`):
            Rotation matrix.

    Returns:
        `torch.Tensor`:
            The rotation matrix.
    """
    if not isinstance(model, LlmModelStruct):
        model = LlmModelStruct.construct(model)
    assert isinstance(model, LlmModelStruct)
    devices: list[torch.device] = []
    dtypes: list[torch.dtype] = []
    linears: list[torch.nn.Linear] = []
    size: float = 0
    for m in model.module.modules():
        if isinstance(m, torch.nn.Linear):
            devices.append(m.weight.device)
            dtypes.append(m.weight.dtype)
            linears.append(m)
            size += m.weight.numel() / 1e9
    # Upstream uses size>30 (≈70B-class). On 32GB GPUs, Llama-3-8B already OOMs
    # when all linears are cast to fp32 on device (needs ~size*4 GB).
    bytes_fp32 = size * 1e9 * 4.0
    gpu_free = float(torch.cuda.mem_get_info()[0]) if torch.cuda.is_available() else 0.0
    use_cpu = size > 30 or bytes_fp32 > gpu_free * 0.85
    for linear in linears:
        linear.to(dtype=torch.float32, device="cpu" if use_cpu else None)

    for block in model.iter_transformer_block_structs():
        assert not block.post_attn_norms, "Rotation is only supported for models without post-attention norms."
        assert not block.post_ffn_norm, "Rotation is only supported for models without post-FFN norms."

    logger = tools.logging.getLogger(f"{__name__}.Rotate")
    backbone = model.backbone_struct
    layers = backbone.layer_structs
    # region transform norm and linear
    if backbone.norm_in is None:
        if backbone.proj_in is None:
            prev_modules = [backbone.embed_tokens]
            prev_out_channels_dims = 1
            if backbone.embed_positions is not None:
                prev_modules.append(backbone.embed_positions)
        elif backbone.embed_positions is None:
            prev_modules = [backbone.proj_in]
            prev_out_channels_dims = 0
        else:
            prev_modules = [backbone.proj_in, backbone.embed_positions]
            prev_out_channels_dims = [0, 1]
    else:
        prev_modules = [backbone.norm_in]
        prev_out_channels_dims = 0
    with tools.logging.redirect_tqdm():
        for layer in tqdm(layers, desc="Transforming norm and linear", dynamic_ncols=True):
            logger.debug(f"- Transforming norm and linear in {layer.name}")
            transform_norm_and_linear(
                parent=layer.module,
                norm_name=layer.pre_attn_norm_rname,
                next_modules=_attn_input_projections(layer.attn_struct),
                prev_modules=prev_modules,
                prev_out_channels_dims=prev_out_channels_dims,
            )
            prev_modules = [layer.attn_struct.out_proj]
            prev_out_channels_dims = 0
            transform_norm_and_linear(
                parent=layer.module,
                norm_name=layer.pre_ffn_norm_rname,
                next_modules=_ffn_input_projections(layer.ffn_struct),
                prev_modules=prev_modules,
                prev_out_channels_dims=prev_out_channels_dims,
            )
            prev_modules = layer.ffn_struct.down_projs
            prev_out_channels_dims = 0
            gc.collect()
            torch.cuda.empty_cache()
    logger.debug(f"- Transforming {backbone.norm_out_name}")
    transform_norm_and_linear(
        parent=backbone.module,
        norm_name=backbone.norm_out_rname,
        next_modules=[model.head if backbone.proj_out is None else backbone.proj_out],
        prev_modules=prev_modules,
        prev_out_channels_dims=prev_out_channels_dims,
    )
    # endregion
    if rotation is None:
        rotation = get_rotation_matrix(backbone.config.num_channels, random=config.random)
    # region rotate embeddings
    if backbone.proj_in is None:
        logger.debug(f"- Rotating {backbone.embed_tokens_name}")
        weight = backbone.embed_tokens.weight
        rotation = rotation.to(weight.device)
        rotate_in_channels(weight, rotation=rotation)
    else:
        logger.debug(f"- Rotating {backbone.proj_in_name} (out)")
        weight = backbone.proj_in.weight
        rotation = rotation.to(weight.device)
        rotate_out_channels(weight, rotation=rotation, bias=backbone.proj_in.bias)
    if backbone.embed_positions is not None:
        logger.debug(f"- Rotating {backbone.embed_positions_name}")
        weight = backbone.embed_positions.weight
        rotation = rotation.to(weight.device)
        rotate_in_channels(weight, rotation=rotation)
    # endregion
    down_proj = []
    # region rotate backbone layers
    head_rotation = get_rotation_matrix(model.config.num_head_channels, random=config.random)
    with tools.logging.redirect_tqdm():
        for layer in tqdm(layers, desc="Rotating backbone layers", dynamic_ncols=True):
            logger.debug(f"- Rotating {layer.name}")
            tools.logging.Formatter.indent_inc()
            attn, ffn = layer.attn_struct, layer.ffn_struct
            for proj in _attn_input_projections(attn):
                logger.debug("- Rotating attention input projection (in)")
                rotation = rotation.to(proj.weight.device)
                rotate_in_channels(proj.weight, rotation=rotation)
            logger.debug(f"- Rotating {attn.out_proj_name} (out)")
            rotation = rotation.to(attn.out_proj.weight.device)
            rotate_out_channels(attn.out_proj.weight, rotation=rotation, bias=attn.out_proj.bias)
            # A V/O head rotation is function-preserving for standard attention,
            # where V feeds O through attention mixing.  GatedDeltaNet feeds V
            # through a gated recurrent state, so rotating only V and O changes
            # the recurrence and destroys model semantics.
            has_q_gate = attn.q_proj.weight.shape[0] != attn.config.inner_size
            if (
                attn.out_proj_key in config.transforms
                and not attn.config.linear_attn
                and not has_q_gate
            ):
                logger.debug(f"- Rotating {attn.v_proj_name} (out)")
                rotate_out_channels(attn.v_proj.weight, rotation=head_rotation, bias=attn.v_proj.bias)
                logger.debug(f"- Rotating {attn.o_proj_name} (in)")
                rotate_in_channels(attn.o_proj.weight, rotation=head_rotation)
            for fc in _ffn_input_projections(ffn):
                logger.debug("- Rotating FFN input projection (in)")
                rotation = rotation.to(fc.weight.device)
                rotate_in_channels(fc.weight, rotation=rotation)
            for fc_name, fc in zip(ffn.down_proj_names, ffn.down_projs, strict=True):
                logger.debug(f"- Rotating {fc_name} (out)")
                rotation = rotation.to(fc.weight.device)
                rotate_out_channels(fc.weight, rotation=rotation, bias=fc.bias)
            if ffn.down_proj_key in config.transforms:
                down_proj.extend(ffn.down_projs)
            tools.logging.Formatter.indent_dec()
            gc.collect()
            torch.cuda.empty_cache()
    if backbone.proj_out is not None:
        logger.debug(f"- Rotating {backbone.proj_out_name} (in)")
        weight = backbone.proj_out.weight
        rotation = rotation.to(weight.device)
        rotate_in_channels(weight, rotation=rotation)
        logger.debug(f"- Rotating {backbone.proj_out_name} (out)")
        rotation = rotation.to(weight.device)
        rotate_out_channels(weight, rotation=rotation, bias=backbone.proj_out.bias)
    # endregion
    if down_proj:
        logger.debug(f"- Applying Hadamard transform on {backbone.name}.down_proj (in)")
        hadamard_in_channels(down_proj)
    if backbone.proj_out is not None:
        logger.debug(f"- Rotating {backbone.proj_out_name} (in)")
        weight = backbone.proj_out.weight
    else:
        logger.debug(f"- Rotating {model.head_name} (in)")
        weight = model.head.weight
    rotation = rotation.to(weight.device)
    rotate_in_channels(weight, rotation=rotation)
    for device, dtype, linear in zip(devices, dtypes, linears, strict=True):
        linear.to(device=device, dtype=dtype)
    return rotation.cpu()
