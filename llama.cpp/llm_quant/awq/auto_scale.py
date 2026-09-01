import gc
import torch
import torch.nn as nn

from transformers.models.bloom.modeling_bloom import BloomBlock, BloomGelu
from transformers.models.opt.modeling_opt import OPTDecoderLayer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.activations import GELUActivation
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm, Qwen2DecoderLayer

# llm-awq: from .qmodule import ScaledActivation  (WQLinear/CUDA omitted here)
from .scaled_act import ScaledActivation
from .utils.module import get_op_by_name, get_op_name, set_op_by_name

__all__ = ["auto_scale_block", "apply_scale"]

QWEN3_5_MOE_EXPERT_INPUT = "__qwen3_5_moe_expert_input__"
QWEN3_5_MOE_ROUTER_INPUT = "__qwen3_5_moe_router_input__"
QWEN3_5_MOE_ROUTER_WEIGHT = "__qwen3_5_moe_router_weight__"
QWEN3_5_MOE_EXPERT_GATE_UP = "__qwen3_5_moe_expert_gate_up__"
QWEN3_5_MOE_EXPERT_DOWN = "__qwen3_5_moe_expert_down__"


def is_qwen3_5_moe_decoder(module):
    return module.__class__.__name__ == "Qwen3_5MoeDecoderLayer"


def is_qwen3_5_decoder(module):
    return type(module).__name__ in {
        "Qwen3_5DecoderLayer",
        "Qwen3_5MoeDecoderLayer",
    }


def get_qwen3_5_layer_type(module):
    # transformers >=5.9 uses layer_type; older/custom builds used block_type.
    layer_type = getattr(module, "layer_type", None)
    if layer_type is None:
        layer_type = getattr(module, "block_type", None)
    if layer_type is None:
        raise AttributeError(
            f"{module.__class__.__name__} has neither layer_type nor block_type"
        )
    return layer_type


def is_rms_norm(module):
    return isinstance(module, (LlamaRMSNorm, Qwen2RMSNorm)) or (
        module.__class__.__name__ in {"Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm"}
    )


@torch.no_grad()
def get_weight_scale(weight, q_group_size=-1):
    org_shape = weight.shape
    if q_group_size > 0:
        weight = weight.view(-1, q_group_size)
    scale = weight.abs() / weight.abs().amax(dim=1, keepdim=True)
    scale = scale.view(org_shape)
    scale = scale.mean(0)
    return scale


@torch.no_grad()
def get_act_scale(x):
    return x.abs().view(-1, x.shape[-1]).mean(0)


@torch.no_grad()
def scale_ln_fcs(ln, fcs, scales):
    if not isinstance(fcs, list):
        fcs = [fcs]

    scales = scales.to(ln.weight.device).to(ln.weight.dtype)

    if ln.__class__.__name__ in {"Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm"}:
        # Qwen3.5 applies (1 + weight) after RMS normalization.  To divide
        # the normalized output by scales while preserving the FP16 function,
        # solve 1 + new_weight = (1 + old_weight) / scales.
        ln.weight.data = (1.0 + ln.weight.data) / scales - 1.0
    else:
        ln.weight.div_(scales)
    if hasattr(ln, "bias") and ln.bias is not None:
        ln.bias.div_(scales)

    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))

    for p in ln.parameters():
        assert torch.isnan(p).sum() == 0
    for fc in fcs:
        for p in fc.parameters():
            assert torch.isnan(p).sum() == 0


@torch.no_grad()
def scale_fc_fc(fc1, fc2, scales):
    assert isinstance(fc1, nn.Linear)
    assert isinstance(fc2, nn.Linear)
    # assert fc1.out_features == fc2.in_features

    scales = scales.to(fc1.weight.device).to(fc1.weight.dtype)

    # fc1.weight.div_(scales.view(-1, 1))
    fc1.weight[-scales.size(0) :].div_(scales.view(-1, 1))
    if fc1.bias is not None:
        fc1.bias.div_(scales.view(-1))

    fc2.weight.mul_(scales.view(1, -1))

    for p in fc1.parameters():
        assert torch.isnan(p).sum() == 0
    for p in fc2.parameters():
        assert torch.isnan(p).sum() == 0


@torch.no_grad()
def scale_gelu_fc(gelu, fc, scales):
    assert isinstance(gelu, (nn.GELU, BloomGelu, GELUActivation))
    assert isinstance(fc, nn.Linear)

    fc.weight.mul_(scales.view(1, -1).to(fc.weight.device).to(fc.weight.dtype))

    for p in fc.parameters():
        assert torch.isnan(p).sum() == 0


@torch.no_grad()
def auto_scale_block(
    module,
    module_kwargs,
    w_bit,
    q_config,
    input_feat,
    calib_batch_size=1,
    expert_batch=None,
):
    from .quantizer import pseudo_quantize_tensor
    from .utils.calib_batching import module_forward_batched
    from .utils.moe_calib import (
        blended_act_scale,
        log_expert_coverage,
        route_weighted_act_input,
    )

    # firstly, get the weight quantize function
    if w_bit is not None:

        def w_quantize_func(p):
            return pseudo_quantize_tensor(
                p,
                n_bit=w_bit,
                **q_config,
            ).detach()

    else:

        def w_quantize_func(p):
            return p

    if "use_cache" in module_kwargs:
        module_kwargs.pop("use_cache")

    # find the best scale ratio
    def _search_module_scale(
        block, linears2scale: list, x, kwargs={}, act_scale_inp=None
    ):
        # w: co, ci
        # x: n, ci  (or [batch, seq, hidden] for decoder submodules)
        device = next(block.parameters()).device
        with torch.no_grad():
            org_out = module_forward_batched(
                block, x, kwargs, calib_batch_size, device=device
            )
            if isinstance(org_out, tuple):
                org_out = org_out[0]

        x_max = blended_act_scale(x, act_scale_inp)

        best_error = float("inf")
        best_ratio = -1
        best_scales = None

        n_grid = 20
        history = []

        org_sd = {k: v.cpu() for k, v in block.state_dict().items()}
        for ratio in range(n_grid):
            ratio = ratio * 1 / n_grid
            scales = x_max.pow(ratio).clamp(min=1e-4).view(-1)
            scales = scales / (scales.max() * scales.min()).sqrt()
            for fc in linears2scale:
                fc.weight.mul_(scales.view(1, -1).to(fc.weight.device))
                fc.weight.data = w_quantize_func(fc.weight.data) / (
                    scales.view(1, -1).to(fc.weight.device)
                )
            out = module_forward_batched(
                block, x, kwargs, calib_batch_size, device=device
            )
            if isinstance(out, tuple):
                out = out[0]

            loss = (
                (org_out - out).float().pow(2).mean().item()
            )  # float prevents overflow
            history.append(loss)
            is_best = loss < best_error
            if is_best:
                best_error = loss
                best_ratio = ratio
                best_scales = scales
            block.load_state_dict(org_sd)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if best_ratio == -1:
            print(history)
            raise Exception
        # print(best_ratio)
        best_scales = best_scales.view(-1)

        assert torch.isnan(best_scales).sum() == 0, best_scales
        return best_scales.detach()

    def _auto_get_scale(
        prev_op, layers, inp, module2inspect=None, kwargs={}, act_scale_inp=None
    ):
        # module2inspect: if given, we will check the output diff of this module instead of layers
        if module2inspect is None:
            assert len(layers) == 1
            module2inspect = layers[0]

        scales = _search_module_scale(
            module2inspect, layers, inp, kwargs, act_scale_inp=act_scale_inp
        )
        scales = scales.detach().cpu()
        # prev_op_name, [layer_name], scale
        return (
            get_op_name(module, prev_op),
            tuple([get_op_name(module, m) for m in layers]),
            scales,
        )

    scales_list = []  # return the searched scales

    if isinstance(module, OPTDecoderLayer):
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.self_attn_layer_norm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )
        # attn out
        scales_list.append(
            _auto_get_scale(
                prev_op=module.self_attn.v_proj,
                layers=[module.self_attn.out_proj],
                inp=input_feat["self_attn.out_proj"],
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.final_layer_norm,
                layers=[module.fc1],
                inp=input_feat["fc1"],
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.fc1,
                layers=[module.fc2],
                inp=input_feat["fc2"],
            )
        )

    elif isinstance(module, (LlamaDecoderLayer, Qwen2DecoderLayer)):
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    inp=input_feat["self_attn.o_proj"],
                )
            )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat["mlp.gate_proj"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat["mlp.down_proj"],
            )
        )

    elif is_qwen3_5_decoder(module):
        layer_type = get_qwen3_5_layer_type(module)
        if layer_type == "full_attention":
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.self_attn.q_proj,
                        module.self_attn.k_proj,
                        module.self_attn.v_proj,
                    ],
                    inp=input_feat["self_attn.q_proj"],
                    module2inspect=module.self_attn,
                    kwargs=module_kwargs,
                )
            )
        elif layer_type == "linear_attention":
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.linear_attn.in_proj_qkv,
                        module.linear_attn.in_proj_z,
                        module.linear_attn.in_proj_b,
                        module.linear_attn.in_proj_a,
                    ],
                    inp=input_feat["linear_attn.in_proj_qkv"],
                    module2inspect=module.linear_attn,
                    kwargs=module_kwargs,
                )
            )
        else:
            raise NotImplementedError(
                f"Unsupported Qwen3.5 MoE block type: {layer_type}"
            )

        if not is_qwen3_5_moe_decoder(module):
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.post_attention_layernorm,
                    layers=[module.mlp.gate_proj, module.mlp.up_proj],
                    inp=input_feat["mlp.gate_proj"],
                    module2inspect=module.mlp,
                )
            )
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.mlp.up_proj,
                    layers=[module.mlp.down_proj],
                    inp=input_feat["mlp.down_proj"],
                )
            )
            return scales_list

        # MoE: one paired (layernorm, linear) scale broadcast to shared + routed experts.
        # Per-expert weight-only scales break FP16 equivalence (shared layernorm input).
        # MoE-aware calib only refines act-scale stats + clip (see auto_clip_block).
        mlp_input = input_feat["mlp.shared_expert.gate_proj"]
        if mlp_input.dim() == 2:
            mlp_input = mlp_input.unsqueeze(0)
        if expert_batch is not None:
            log_expert_coverage(
                expert_batch,
                module.mlp.experts.gate_up_proj.shape[0],
                prefix="AWQ ",
            )
        mlp_scale = _auto_get_scale(
            prev_op=module.post_attention_layernorm,
            layers=[
                module.mlp.shared_expert.gate_proj,
                module.mlp.shared_expert.up_proj,
                module.mlp.shared_expert_gate,
            ],
            inp=mlp_input,
            module2inspect=module.mlp,
            act_scale_inp=route_weighted_act_input(expert_batch),
        )
        scales_list.append(
            (
                mlp_scale[0],
                mlp_scale[1]
                + (QWEN3_5_MOE_EXPERT_INPUT, QWEN3_5_MOE_ROUTER_INPUT),
                mlp_scale[2],
            )
        )

    elif isinstance(module, BloomBlock):
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[module.self_attention.query_key_value],
                inp=input_feat["self_attention.query_key_value"],
                module2inspect=module,
                kwargs=module_kwargs,
            )
        )
        # attn out
        # Please refer to https://github.com/mit-han-lab/llm-awq/issues/2#issuecomment-1606297469
        """
        scales_list.append(_auto_get_scale(
            prev_op=module.self_attention.query_key_value,
            layers=[module.self_attention.dense],
            inp=input_feat['self_attention.dense'],
        ))
        """
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.dense_h_to_4h],
                inp=input_feat["mlp.dense_h_to_4h"],
                module2inspect=module,
                kwargs=module_kwargs,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.gelu_impl,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )
    elif "mpt" in str(module.__class__).lower():
        # attention input
        scales_list.append(
            _auto_get_scale(
                prev_op=module.norm_1,
                layers=[module.attn.Wqkv],
                inp=input_feat["attn.Wqkv"],
                module2inspect=module.attn,
                kwargs=module_kwargs,
            )
        )

        # attn out
        scales_list.append(
            _auto_get_scale(
                prev_op=module.attn.Wqkv,
                layers=[module.attn.out_proj],
                inp=input_feat["attn.out_proj"],
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.norm_2,
                layers=[module.ffn.up_proj],
                inp=input_feat["ffn.up_proj"],
                module2inspect=module.ffn,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.ffn.act,
                layers=[module.ffn.down_proj],
                inp=input_feat["ffn.down_proj"],
            )
        )

    elif "falcon" in str(module.__class__).lower():
        # attn out
        # Haotian: TBD: need to handle repeated scales for MQ
        """
        scales_list.append(_auto_get_scale(
            prev_op=module.self_attention.query_key_value,
            layers=[module.self_attention.dense],
            inp=input_feat['self_attention.dense'],
        ))
        """
        # fc1, as long as it is scaled, everything is screwed up
        if "falcon-7b" in str(module.__class__).lower():
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.input_layernorm,
                    layers=[
                        module.mlp.dense_h_to_4h,
                        module.self_attention.query_key_value,
                    ],
                    inp=input_feat["self_attention.query_key_value"],
                    module2inspect=module,
                    kwargs=module_kwargs,
                )
            )
        elif "falcon-40b" in str(module.__class__).lower():
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.ln_attn,
                    layers=[module.self_attention.query_key_value],
                    inp=input_feat["self_attention.query_key_value"],
                    module2inspect=module,
                    kwargs=module_kwargs,
                )
            )
            scales_list.append(
                _auto_get_scale(
                    prev_op=module.ln_mlp,
                    layers=[module.mlp.dense_h_to_4h],
                    inp=input_feat["mlp.dense_h_to_4h"],
                    module2inspect=module,
                    kwargs=module_kwargs,
                )
            )
        else:
            raise NotImplementedError(
                "Unknown Falcon architecture, currently only falcon-7b and falcon-40b are supported"
            )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.act,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )
    elif "bigcode" in str(module.__class__).lower():
        scales_list.append(
            _auto_get_scale(
                prev_op=module.ln_1,
                layers=[module.attn.c_attn],
                inp=input_feat["attn.c_attn"],
                module2inspect=module.attn,
                kwargs=module_kwargs,
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.ln_2,
                layers=[module.mlp.c_fc],
                inp=input_feat["mlp.c_fc"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.act,
                layers=[module.mlp.c_proj],
                inp=input_feat["mlp.c_proj"],
            )
        )
    elif "neox" in str(module.__class__).lower():
        scales_list.append(
            _auto_get_scale(
                prev_op=module.input_layernorm,
                layers=[module.attention.query_key_value],
                inp=input_feat["attention.query_key_value"],
                module2inspect=module.attention,
                kwargs=module_kwargs,
            )
        )
        # fc1
        scales_list.append(
            _auto_get_scale(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.dense_h_to_4h],
                inp=input_feat["mlp.dense_h_to_4h"],
                module2inspect=module.mlp,
            )
        )
        # fc2
        scales_list.append(
            _auto_get_scale(
                prev_op=module.mlp.act,
                layers=[module.mlp.dense_4h_to_h],
                inp=input_feat["mlp.dense_4h_to_h"],
            )
        )
    else:
        raise NotImplementedError(f"{type(module)} not supported yet!")

    return scales_list


def apply_scale(module, scales_list, input_feat_dict=None):
    for prev_op_name, layer_names, scales in scales_list:
        if prev_op_name == QWEN3_5_MOE_ROUTER_WEIGHT:
            if not is_qwen3_5_moe_decoder(module):
                raise TypeError("router weight scale used on a non-Qwen3.5 MoE block")
            gate = module.mlp.gate
            gate.cuda()
            router_scales = scales.to(gate.weight.device, gate.weight.dtype)
            gate.weight.mul_(router_scales.view(1, -1))
            gate.cpu()
            scales.cpu()
            continue

        if prev_op_name in (QWEN3_5_MOE_EXPERT_GATE_UP, QWEN3_5_MOE_EXPERT_DOWN):
            if not is_qwen3_5_moe_decoder(module):
                raise TypeError("expert weight scale used on a non-Qwen3.5 MoE block")
            if not layer_names:
                raise ValueError(f"missing expert index for {prev_op_name}")
            expert_index = int(layer_names[0])
            experts = module.mlp.experts
            experts.cuda()
            weight = (
                experts.gate_up_proj
                if prev_op_name == QWEN3_5_MOE_EXPERT_GATE_UP
                else experts.down_proj
            )
            expert_scales = scales.to(weight.device, weight.dtype)
            weight[expert_index].mul_(expert_scales.view(1, -1))
            experts.cpu()
            scales.cpu()
            continue

        prev_op = get_op_by_name(module, prev_op_name)
        qwen3_5_moe_input_scale = (
            QWEN3_5_MOE_EXPERT_INPUT in layer_names
            or QWEN3_5_MOE_ROUTER_INPUT in layer_names
        )
        real_layer_names = [
            name
            for name in layer_names
            if name
            not in (QWEN3_5_MOE_EXPERT_INPUT, QWEN3_5_MOE_ROUTER_INPUT)
        ]
        layers = [get_op_by_name(module, name) for name in real_layer_names]

        prev_op.cuda()
        for layer in layers:
            layer.cuda()
        scales.cuda()

        if isinstance(prev_op, nn.Linear):
            assert len(layers) == 1
            scale_fc_fc(prev_op, layers[0], scales)
        elif isinstance(prev_op, nn.LayerNorm) or is_rms_norm(prev_op):
            scale_ln_fcs(prev_op, layers, scales)
            if qwen3_5_moe_input_scale:
                if not is_qwen3_5_moe_decoder(module):
                    raise TypeError(
                        "Qwen3.5 MoE scale markers used on a non-Qwen3.5 block"
                    )
                mlp = module.mlp
                if QWEN3_5_MOE_EXPERT_INPUT in layer_names:
                    expert_scales = scales.to(
                        mlp.experts.gate_up_proj.device,
                        mlp.experts.gate_up_proj.dtype,
                    )
                    mlp.experts.gate_up_proj.mul_(expert_scales.view(1, 1, -1))
                if QWEN3_5_MOE_ROUTER_INPUT in layer_names:
                    router_scales = scales.to(mlp.gate.weight.device, mlp.gate.weight.dtype)
                    mlp.gate.weight.mul_(router_scales.view(1, -1))
        elif isinstance(prev_op, (nn.GELU, BloomGelu, GELUActivation, nn.SiLU)):
            new_module = ScaledActivation(prev_op, scales)
            set_op_by_name(module, prev_op_name, new_module)
            scale_gelu_fc(prev_op, layers[0], scales)
        else:
            raise NotImplementedError(f"prev_op {type(prev_op)} not supported yet!")

        # apply the scaling to input feat if given; prepare it for clipping
        if input_feat_dict is not None:
            for layer_name in real_layer_names:
                inp = input_feat_dict[layer_name]
                inp.div_(scales.view(1, -1).to(inp.device).to(inp.dtype))

        prev_op.cpu()
        for layer in layers:
            layer.cpu()
        scales.cpu()
