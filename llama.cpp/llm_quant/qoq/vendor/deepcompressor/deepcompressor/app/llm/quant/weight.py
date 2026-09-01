# -*- coding: utf-8 -*-
"""LLM weight quantization calibration module."""

import gc
import os
import typing as tp

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from deepcompressor.data.cache import IOTensorsCache
from deepcompressor.data.zero import ZeroPointDomain
from deepcompressor.quantizer.kernel.gptq import clear_gptq_hessian_cache
from deepcompressor.utils import tools

from ..nn.struct import LlmModelStruct, LlmSelfAttentionStruct, LlmTransformerBlockStruct
from .config import LlmQuantConfig
from .quantizer import LlmWeightQuantizer
from .utils import get_needs_inputs_fn, io_cache_has_acts

__all__ = ["quantize_llm_weights"]


_FAST_MEMORY = os.getenv("DEEPCOMPRESSOR_FAST_MEMORY", "0").lower() in {"1", "true", "yes"}


def _release_memory() -> None:
    if _FAST_MEMORY:
        return
    gc.collect()
    torch.cuda.empty_cache()


def _gptq_cache_key(module_name: str) -> str:
    for suffix in (".gate_proj", ".up_proj"):
        if module_name.endswith(suffix):
            return f"{module_name[: -len(suffix)]}.gate_up_proj"
    for suffix in (".q_proj", ".k_proj", ".v_proj"):
        if module_name.endswith(suffix):
            return f"{module_name[: -len(suffix)]}.qkv_proj"
    return module_name


@torch.inference_mode()
def quantize_llm_layer_weights(  # noqa: C901
    layer: LlmTransformerBlockStruct,
    config: LlmQuantConfig,
    quantizer_state_dict: dict[str, tp.Any],
    layer_cache: dict[str, IOTensorsCache] | None = None,
    layer_kwargs: dict[str, tp.Any] | None = None,
    return_with_scale_state_dict: bool = False,
) -> dict[str, torch.Tensor | float | None]:
    """Calibrate the weight quantization ranges of modules in a layer.

    Args:
        layer (`LlmTransformerBlockStruct`):
            Layer.
        config (`LlmQuantConfig`):
            Quantization config.
        quantizer_state_dict (`dict[str, Any]`):
            Weight quantizer.
        layer_cache (`dict[str, IOTensorsCache]` or `None`, *optional*, defaults to `None`):
            Layer activations cache.
        layer_kwargs (`dict[str, tp.Any]` or `None`, *optional*, defaults to `None`):
            Keyword arguments for the layer.
        return_with_scale_state_dict (bool, *optional*, defaults to `False`):
            Whether to return with scale state dict.

    Returns:
        `dict[str, torch.Tensor | float | None]`:
            Scale state dict.
    """
    logger = tools.logging.getLogger(f"{__name__}.WeightQuant")
    logger.debug("- Quantizing layer %s", layer.name)
    tools.logging.Formatter.indent_inc()
    layer_cache = layer_cache or {}
    layer_kwargs = layer_kwargs or {}
    for module_key, module_name, module, parent, field_name in layer.named_key_modules():
        assert isinstance(module, nn.Linear)
        if field_name in ("q_proj", "k_proj"):
            assert isinstance(parent, LlmSelfAttentionStruct)
            eval_name, eval_module, eval_kwargs = parent.name, parent.module, parent.filter_kwargs(layer_kwargs)
        else:
            eval_name, eval_module, eval_kwargs = module_name, module, None
        quantizer = LlmWeightQuantizer(config.wgts, develop_dtype=config.develop_dtype, key=module_key)
        if quantizer.is_enabled():
            if module_name not in quantizer_state_dict:
                logger.debug("- Calibrating %s.weight", module_name)
                if layer_cache is not None and (
                    module_name not in layer_cache or not io_cache_has_acts(layer_cache.get(module_name))
                ):
                    # Inactive / never-hit MoE experts → AbsMax RTN at quantize-time.
                    logger.debug("  (no calib activations for %s — RTN fallback)", module_name)
                    quantizer_state_dict[module_name] = quantizer.state_dict()
                    continue
                inputs = layer_cache[module_name].inputs if layer_cache else None
                # Hybrid attn: eval_name is parent (self_attn / linear_attn). Prefer
                # parent cache; fall back to the linear's own inputs if missing.
                eval_inputs = None
                if layer_cache is not None:
                    eval_cache = layer_cache.get(eval_name)
                    if io_cache_has_acts(eval_cache):
                        eval_inputs = eval_cache.inputs
                    elif eval_name != module_name and io_cache_has_acts(layer_cache.get(module_name)):
                        eval_inputs = layer_cache[module_name].inputs
                quantizer.calibrate_dynamic_range(
                    module=module,
                    inputs=inputs,
                    eval_inputs=eval_inputs,
                    eval_module=eval_module,
                    eval_kwargs=eval_kwargs,
                )
                quantizer_state_dict[module_name] = quantizer.state_dict()
                _release_memory()
    scale_state_dict: dict[str, torch.Tensor | float | None] = {}
    for module_key, module_name, module, _, _ in layer.named_key_modules():
        assert isinstance(module, nn.Linear)
        quantizer = LlmWeightQuantizer(config.wgts, develop_dtype=config.develop_dtype, key=module_key)
        param_name = f"{module_name}.weight"
        if quantizer.is_enabled():
            logger.debug("- Quantizing %s", param_name)
            quantizer.load_state_dict(quantizer_state_dict[module_name], device=module.weight.device)
            act_inputs = None
            if layer_cache and io_cache_has_acts(layer_cache.get(module_name)):
                act_inputs = layer_cache[module_name].inputs.front()
            # GPTQ needs activation inputs; inactive MoE experts fall back to RTN.
            q_kwargs = (
                {"inputs": act_inputs, "gptq_cache_key": _gptq_cache_key(module_name)}
                if act_inputs is not None
                else {"kernel": None}
            )
            result = quantizer.quantize(
                module.weight.data,
                return_with_dequant=True,
                return_with_quant=return_with_scale_state_dict,
                **q_kwargs,
            )
            # Prefer copy_ so StorageLinkedLinear / weight views write through to
            # parent 3D MoE Parameters (plain ``.data =`` rebinds storage).
            from ..nn.storage_linear import safe_assign_weight_data

            safe_assign_weight_data(module, result.data)
            if return_with_scale_state_dict:
                scale_state_dict.update(result.scale.state_dict(f"{param_name}.scale"))
                zero_name = "scaled_zero" if config.wgts.zero_domain is ZeroPointDomain.PostScale else "zero"
                if isinstance(result.zero, torch.Tensor):
                    scale_state_dict[f"{param_name}.{zero_name}"] = result.zero.to("cpu")
                else:
                    scale_state_dict[f"{param_name}.{zero_name}"] = result.zero
            del result
            _release_memory()
    # === REEX_QOQ BEGIN: keep scale.0 in the recipe dtype (bf16 / fp16) ===
    # simple_quantize() round-trips torch dtypes back to develop fp32, so the
    # dump would otherwise always be float32 even when yaml says bfloat16.
    s0_dt = config.wgts.scale_dtypes[0] if getattr(config.wgts, "scale_dtypes", None) else None
    if s0_dt in (torch.bfloat16, torch.float16):
        for key, value in list(scale_state_dict.items()):
            if key.endswith("scale.0") and isinstance(value, torch.Tensor):
                scale_state_dict[key] = value.detach().to(device="cpu", dtype=s0_dt)
    # === REEX_QOQ END ===
    if _FAST_MEMORY:
        clear_gptq_hessian_cache()
        torch.cuda.empty_cache()
    tools.logging.Formatter.indent_dec()
    return scale_state_dict


@torch.inference_mode()
def quantize_llm_weights(
    model: nn.Module | LlmModelStruct,
    config: LlmQuantConfig,
    tokenizer: PreTrainedTokenizer | None = None,
    quantizer_state_dict: dict[str, tp.Any] | None = None,
    return_with_scale_state_dict: bool = False,
) -> tuple[dict[str, tp.Any], dict[str, torch.Tensor | float | None]]:
    """Quantize the large language model weights.

    Args:
        model (`nn.Module` or `LlmStruct`):
            Model to be quantized.
        config (`LlmQuantConfig`):
            Quantization configuration.
        tokenizer (`PreTrainedTokenizer`, *optional*, defaults to `None`):
            Tokenizer.
        quantizer_state_dict (`dict[str, Any]`, *optional*, defaults to `None`):
            Weight quantizer state dict.
        return_with_scale_state_dict (bool, *optional*, defaults to `False`):
            Whether to return with scale state dict.

    Returns:
        `tuple[dict[str, Any], dict[str, torch.Tensor | float | None]`:
            Weight quantizer cache and scale state dict.
    """
    if not isinstance(model, LlmModelStruct):
        model = LlmModelStruct.construct(model)
    assert isinstance(model, LlmModelStruct)
    quantizer_state_dict = quantizer_state_dict or {}
    scale_state_dict: dict[str, torch.Tensor | float | None] = {}
    with tools.logging.redirect_tqdm():
        if config.wgts.enabled_gptq or (not quantizer_state_dict and config.wgts.needs_calib_data):
            for _, (layer, layer_cache, layer_kwargs) in tqdm(
                config.calib.build_loader(tokenizer).iter_layer_activations(
                    model,
                    needs_inputs_fn=get_needs_inputs_fn(model=model, config=config),
                ),
                desc="quantizing weights",
                leave=False,
                total=len(model.backbone_struct.layer_structs),
                dynamic_ncols=True,
            ):
                scale_state_dict.update(
                    quantize_llm_layer_weights(
                        layer=layer,
                        config=config,
                        quantizer_state_dict=quantizer_state_dict,
                        layer_cache=layer_cache,
                        layer_kwargs=layer_kwargs,
                        return_with_scale_state_dict=return_with_scale_state_dict,
                    )
                )
        else:
            for layer in tqdm(
                model.backbone_struct.layer_structs, desc="quantizing weights", leave=False, dynamic_ncols=True
            ):
                scale_state_dict.update(
                    quantize_llm_layer_weights(
                        layer=layer,
                        config=config,
                        quantizer_state_dict=quantizer_state_dict,
                        return_with_scale_state_dict=return_with_scale_state_dict,
                    )
                )
    return quantizer_state_dict, scale_state_dict
