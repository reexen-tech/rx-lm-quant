import os
import torch
import torch.nn as nn
import tqdm
import gc
import functools
from collections import defaultdict

from transformers.models.bloom.modeling_bloom import BloomForCausalLM
from transformers.models.opt.modeling_opt import OPTForCausalLM
from transformers.models.llama.modeling_llama import LlamaForCausalLM

try:
    from tinychat.models import LlavaLlamaForCausalLM  # optional (llm-awq TinyChat)
except ImportError:

    class LlavaLlamaForCausalLM:  # noqa: N801 — placeholder so isinstance checks are safe
        pass


from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from .utils.calib_batching import move_kwargs_to_device, slice_batch_kwargs

from .auto_scale import auto_scale_block, apply_scale, is_qwen3_5_moe_decoder
from .auto_clip import auto_clip_block, apply_clip
from .utils.moe_calib import (
    get_routed_experts,
    make_expert_capture_hook,
    merge_expert_batches,
    subsample_expert_batches,
)
from llm_quant.adapters import resolve_model_adapter

__all__ = ["run_awq"]


def _resolve_calib_batch_size(calib_batch_size: int | None, seqlen: int) -> int:
    if calib_batch_size is not None and calib_batch_size > 0:
        return calib_batch_size
    env = os.environ.get("AWQ_CALIB_BATCH_SIZE")
    if env:
        return max(1, int(env))
    # Long contexts (e.g. 2048) need micro-batching for MoE + linear-attn models.
    return 1 if seqlen > 1024 else 8


def _stash_kwargs_on_cpu(kwargs: dict) -> dict:
    def stash(val):
        if isinstance(val, torch.Tensor):
            return val.detach().cpu()
        if isinstance(val, tuple):
            return tuple(stash(v) for v in val)
        if isinstance(val, list):
            return [stash(v) for v in val]
        return val

    return {k: stash(v) for k, v in kwargs.items()}


def _forward_layer_batched(
    layer,
    inps: torch.Tensor,
    layer_kwargs: dict,
    calib_batch_size: int,
) -> torch.Tensor:
    device = next(layer.parameters()).device
    batch_size = inps.shape[0]
    if batch_size <= calib_batch_size:
        kw = move_kwargs_to_device(
            slice_batch_kwargs(layer_kwargs, 0, batch_size, batch_size), device
        )
        return get_hidden_states(layer(inps.to(device), **kw))

    out_chunks: list[torch.Tensor] = []
    for start in range(0, batch_size, calib_batch_size):
        end = min(start + calib_batch_size, batch_size)
        chunk = inps[start:end].to(device)
        chunk_kwargs = move_kwargs_to_device(
            slice_batch_kwargs(layer_kwargs, start, end, batch_size), device
        )
        out_chunks.append(get_hidden_states(layer(chunk, **chunk_kwargs)).detach().cpu())
        torch.cuda.empty_cache()
    return torch.cat(out_chunks, dim=0)


def _merge_batch_kwargs(kwargs_parts: list[dict]) -> dict:
    if not kwargs_parts:
        return {}
    merged = {}
    keys = kwargs_parts[0].keys()
    for key in keys:
        # Calibration blocks are independent sequences. Reusing a mutable
        # Qwen3.5 linear-attention cache across blocks corrupts conv state.
        if key in {"past_key_values", "cache_params"}:
            continue
        values = [part[key] for part in kwargs_parts]
        merged[key] = _concat_batch_values(values)
    return merged


def _concat_batch_values(values: list):
    """Concatenate captured kwargs, including nested position-embedding tuples."""
    non_none = [value for value in values if value is not None]
    if not non_none:
        return None
    first = non_none[0]
    if isinstance(first, torch.Tensor):
        if first.ndim > 0 and all(
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and value.shape[1:] == first.shape[1:]
            for value in non_none
        ):
            return torch.cat(non_none, dim=0)
        return non_none[-1]
    if isinstance(first, tuple):
        if all(isinstance(value, tuple) and len(value) == len(first) for value in non_none):
            return tuple(_concat_batch_values([value[index] for value in non_none]) for index in range(len(first)))
    if isinstance(first, list):
        if all(isinstance(value, list) and len(value) == len(first) for value in non_none):
            return [_concat_batch_values([value[index] for value in non_none]) for index in range(len(first))]
    return non_none[-1]


def _forward_full_model(model, input_ids: torch.Tensor) -> None:
    if model.__class__.__name__ == "LlavaLlamaModel":
        model.llm(input_ids)
    elif model.__class__.__name__ == "InternVL3":
        model.language_model(input_ids)
    elif is_qwen3_5_moe(model):
        # Avoid the vision tower on ConditionalGeneration; Catcher lives on the text decoder.
        _qwen3_5_text_tower(model)(input_ids)
    else:
        model(input_ids)


def _capture_embed_outputs(
    model,
    layers,
    blocks: torch.Tensor,
    calib_batch_size: int,
) -> tuple[torch.Tensor, dict]:
    """Run embedding + layer-0 catcher in micro-batches; return hidden states and kwargs."""
    # HF load keeps weights on CPU; capture must follow the Catcher/embed device (CUDA).
    device = torch.device("cuda") if torch.cuda.is_available() else next(model.parameters()).device
    caught_inps: list[torch.Tensor] = []
    kwargs_parts: list[dict] = []
    batch_kwargs: dict = {}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            caught_inps.append(inp.detach().cpu())
            batch_kwargs.clear()
            batch_kwargs.update(_stash_kwargs_on_cpu(kwargs))
            raise ValueError

    n_blocks = blocks.shape[0]
    layers[0] = Catcher(layers[0])
    move_embed(model, device)
    layers[0] = layers[0].to(device)

    for start in range(0, n_blocks, calib_batch_size):
        end = min(start + calib_batch_size, n_blocks)
        batch = blocks[start:end].to(device)
        n_before = len(caught_inps)
        batch_kwargs.clear()
        try:
            _forward_full_model(model, batch)
        except ValueError:
            pass
        if len(caught_inps) != n_before + 1:
            raise RuntimeError(
                f"AWQ embed capture produced no hidden states for batch [{start}:{end})"
            )
        kwargs_parts.append(dict(batch_kwargs))

    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    move_embed(model, "cpu")

    inps = torch.cat(caught_inps, dim=0)
    merged_kwargs = _merge_batch_kwargs(kwargs_parts)
    return inps, merged_kwargs


def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)}


def is_qwen3_5_moe(model_or_module):
    return model_or_module.__class__.__name__.startswith("Qwen3_5Moe")


def _qwen3_5_text_tower(model):
    """Return the module that owns `.layers` / `.embed_tokens`.

    Text-only CausalLM: ``model.model`` (Qwen3_5MoeTextModel).
    ConditionalGeneration: ``model.model.language_model``.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        raise AttributeError(f"{type(model).__name__} has no .model")
    if hasattr(inner, "layers"):
        return inner
    language_model = getattr(inner, "language_model", None)
    if language_model is not None and hasattr(language_model, "layers"):
        return language_model
    raise AttributeError(
        f"cannot find Qwen3.5 text layers on {type(model).__name__}"
    )


def get_hidden_states(output):
    """Return decoder hidden states from tensor, tuple, or model output."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"Unsupported decoder output type: {type(output)}")


def get_blocks(model):
    adapter = resolve_model_adapter(model)
    if adapter.model_type in {"qwen2", "qwen3", "qwen3_5", "qwen3_5_moe"}:
        return adapter.layers(model)
    if model.__class__.__name__ in ("LlamaForCausalLM", "Qwen2ForCausalLM"):
        layers = model.model.layers
    elif is_qwen3_5_moe(model):
        layers = _qwen3_5_text_tower(model).layers
    elif model.__class__.__name__ == "InternVL3":
        layers = model.language_model.model.layers
        # layers = [model.language_model.model.layers, model.vision_model.encoder.layers]
    elif model.__class__.__name__ == "LlavaLlamaForCausalLM":
        # layers = [model.model.layers, model.model.vision_tower.vision_tower.vision_model.encoder.layers]
        layers = model.model.layers
    elif isinstance(model, OPTForCausalLM):
        layers = model.model.decoder.layers
    elif isinstance(model, BloomForCausalLM):
        layers = model.transformer.h
    elif "mpt" in str(model.__class__).lower():
        layers = model.transformer.blocks
    elif "falcon" in str(model.__class__).lower():
        layers = model.transformer.h
    elif "bigcode" in str(model.__class__).lower():
        layers = model.transformer.h
    elif "neox" in str(model.__class__).lower():
        layers = model.gpt_neox.layers
    elif model.__class__.__name__ == "LlavaLlamaModel":
        layers = model.llm.model.layers
    else:
        raise NotImplementedError(
            f"Unsupported AWQ model type: {type(model)}. "
            "Add an architecture adapter in get_blocks() and move_embed()."
        )
    return layers


def move_embed(model, device):
    adapter = resolve_model_adapter(model)
    if adapter.model_type in {"qwen2", "qwen3", "qwen3_5", "qwen3_5_moe"}:
        adapter.move_embeddings(model, device)
        return
    if isinstance(model, (LlamaForCausalLM, Qwen2ForCausalLM)):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
    elif is_qwen3_5_moe(model):
        text = _qwen3_5_text_tower(model)
        text.embed_tokens = text.embed_tokens.to(device)
        if hasattr(text, "rotary_emb"):
            text.rotary_emb = text.rotary_emb.to(device)
    elif model.__class__.__name__ == "InternVL3":
        model.language_model.model.embed_tokens = (
            model.language_model.model.embed_tokens.to(device)
        )
        model.language_model.model.rotary_emb = (
            model.language_model.model.rotary_emb.to(device)
        )
        model.vision_model.embeddings.to(device)
    elif isinstance(model, LlavaLlamaForCausalLM):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.vision_tower.vision_tower.vision_model.embeddings.to(device)
    elif isinstance(model, OPTForCausalLM):
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(device)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(
            device
        )
    elif isinstance(model, BloomForCausalLM):
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
        model.transformer.word_embeddings_layernorm = (
            model.transformer.word_embeddings_layernorm.to(device)
        )
    elif "mpt" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.emb_drop = model.transformer.emb_drop.to(device)
    elif "falcon" in str(model.__class__).lower():
        model.transformer.word_embeddings = model.transformer.word_embeddings.to(device)
    elif "bigcode" in str(model.__class__).lower():
        model.transformer.wte = model.transformer.wte.to(device)
        model.transformer.wpe = model.transformer.wpe.to(device)
        model.transformer.drop = model.transformer.drop.to(device)
    elif "neox" in str(model.__class__).lower():
        model.gpt_neox.embed_in = model.gpt_neox.embed_in.to(device)
        model.gpt_neox.emb_dropout = model.gpt_neox.emb_dropout.to(device)
        model.embed_out = model.embed_out.to(device)
    elif "llavallamamodel" in str(model.__class__).lower():
        model.llm.model.embed_tokens = model.llm.model.embed_tokens.to(device)
    else:
        raise NotImplementedError(
            f"Unsupported AWQ model type: {type(model)}. "
            "Add an architecture adapter in get_blocks() and move_embed()."
        )


@torch.no_grad()
def run_awq(
    model,
    enc,
    w_bit,
    q_config,
    n_samples=512,
    seqlen=512,
    auto_scale=True,
    mse_range=True,
    # some configs for ablation study
    calib_data="pileval",
    calib_batch_size: int | None = None,
    awq_scale_max_seqs: int | None = None,
):
    from .utils.calib_data import get_calib_dataset
    from .utils.module import append_str_prefix, get_op_name
    from .utils.calib_batching import (
        resolve_awq_scale_max_seqs,
        subsample_batch_indices,
        subsample_input_feat,
        subsample_kwargs,
    )

    calib_batch_size = _resolve_calib_batch_size(calib_batch_size, seqlen)

    if "bigcode" in str(model.__class__).lower():
        # otherwise attention_mask will always be on cpu.
        model.transformer.bias = model.transformer.bias.to("cuda")

    layers = get_blocks(model)

    blocks = get_calib_dataset(
        data=calib_data, tokenizer=enc, n_samples=n_samples, block_size=seqlen
    )
    blocks = torch.cat(blocks, dim=0)
    print(
        f" * AWQ calib: {blocks.shape[0]} blocks × seqlen {blocks.shape[1]}, "
        f"micro-batch {calib_batch_size}"
    )

    inps, layer_kwargs = _capture_embed_outputs(model, layers, blocks, calib_batch_size)
    del blocks

    gc.collect()
    torch.cuda.empty_cache()

    awq_results = {
        "scale": [],
        "clip": [],
    }

    # solve layer by layer
    for i in tqdm.tqdm(range(len(layers)), desc="Running AWQ..."):
        layer = layers[i]
        layer = layer.cuda()
        named_linears = get_named_linears(layer)

        # firstly, get input features of all linear layers
        def cache_input_hook(m, x, y, name, feat_dict):
            x = x[0]
            x = x.detach().cpu()
            feat_dict[name].append(x)

        input_feat = defaultdict(list)
        expert_batch_chunks: list = []
        handles = []
        for name in named_linears:
            handles.append(
                named_linears[name].register_forward_hook(
                    functools.partial(cache_input_hook, name=name, feat_dict=input_feat)
                )
            )
        if is_qwen3_5_moe_decoder(layer):
            for _name, experts_mod in get_routed_experts(layer).items():
                handles.append(
                    experts_mod.register_forward_hook(
                        make_expert_capture_hook(expert_batch_chunks)
                    )
                )
        inps = _forward_layer_batched(layer, inps, layer_kwargs, calib_batch_size)
        for h in handles:
            h.remove()
        # now solve for scaling and clipping
        input_feat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}

        expert_batch = (
            merge_expert_batches(expert_batch_chunks) if expert_batch_chunks else None
        )

        batch_size = inps.shape[0]
        max_scale_seqs = resolve_awq_scale_max_seqs(batch_size, awq_scale_max_seqs)
        if max_scale_seqs < batch_size:
            seq_idx = subsample_batch_indices(batch_size, max_scale_seqs)
            scale_input_feat = subsample_input_feat(input_feat, seq_idx, batch_size)
            scale_kwargs = subsample_kwargs(layer_kwargs, seq_idx, batch_size)
            scale_expert_batch = (
                subsample_expert_batches(
                    expert_batch_chunks,
                    seq_idx,
                    batch_size=batch_size,
                    calib_batch_size=calib_batch_size,
                )
                if expert_batch_chunks
                else None
            )
            print(
                f" * AWQ scale search: using {max_scale_seqs}/{batch_size} calib sequences"
            )
        else:
            scale_input_feat = input_feat
            scale_kwargs = layer_kwargs
            scale_expert_batch = expert_batch

        # Clear GPU memory
        torch.cuda.empty_cache()

        if (
            auto_scale
        ):  # if it applies, we should also modify the input_feat with scales
            scales_list = auto_scale_block(
                layer,
                scale_kwargs,
                w_bit=w_bit,
                q_config=q_config,
                input_feat=scale_input_feat,
                calib_batch_size=calib_batch_size,
                expert_batch=scale_expert_batch,
            )
            # apply_scale(layer, scales_list, input_feat_dict=input_feat)
            apply_scale(layers[i], scales_list, input_feat_dict=input_feat)
            # append prefix to make names global
            awq_results["scale"] += append_str_prefix(
                scales_list, get_op_name(model, layer) + "."
            )

        # Clear GPU memory
        torch.cuda.empty_cache()
        # for line in torch.cuda.memory_summary().splitlines():
        #     if "Allocated" in line:
        #         print(line)

        if mse_range:
            clip_list = auto_clip_block(
                layer,
                w_bit=w_bit,
                q_config=q_config,
                input_feat=input_feat,
                expert_batch=expert_batch,
            )
            apply_clip(layer, clip_list)
            # append prefix to make names global
            awq_results["clip"] += append_str_prefix(
                clip_list, get_op_name(model, layer) + "."
            )

        layer = layer.cpu()
        # Haotian: check activation replacement
        del input_feat
        gc.collect()
        torch.cuda.empty_cache()
        # for line in torch.cuda.memory_summary().splitlines():
        #     if "Allocated" in line:
        #         print(line)

    return awq_results


def apply_awq(model, awq_results):
    apply_scale(model, awq_results["scale"])
    apply_clip(model, awq_results["clip"])
