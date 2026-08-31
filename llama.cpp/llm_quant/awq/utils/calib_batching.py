"""Micro-batching helpers for AWQ calibration (memory-safe long-context / many blocks)."""

from __future__ import annotations

import os
import inspect

import torch


def resolve_awq_scale_max_seqs(num_blocks: int, awq_scale_max_seqs: int | None = None) -> int:
    if awq_scale_max_seqs is not None and awq_scale_max_seqs > 0:
        return min(num_blocks, awq_scale_max_seqs)
    env = os.environ.get("AWQ_SCALE_MAX_SEQS")
    if env:
        return min(num_blocks, max(1, int(env)))
    # Scale search only needs a representative subset; full block count is for stats.
    return min(num_blocks, 32)


def _slice_batch_value(val, start: int, end: int, batch_size: int):
    if val is None:
        return None
    if isinstance(val, torch.Tensor) and val.dim() > 0 and val.shape[0] == batch_size:
        return val[start:end]
    if isinstance(val, tuple):
        return tuple(_slice_batch_value(v, start, end, batch_size) for v in val)
    if isinstance(val, list):
        return [_slice_batch_value(v, start, end, batch_size) for v in val]
    return val


def _move_value_to_device(val, device):
    if isinstance(val, torch.Tensor):
        return val.to(device)
    if isinstance(val, tuple):
        return tuple(_move_value_to_device(v, device) for v in val)
    if isinstance(val, list):
        return [_move_value_to_device(v, device) for v in val]
    return val


def move_kwargs_to_device(kwargs: dict, device) -> dict:
    if not kwargs:
        return kwargs
    return {k: _move_value_to_device(v, device) for k, v in kwargs.items()}


def slice_batch_kwargs(kwargs, start: int, end: int, batch_size: int):
    if not kwargs:
        return kwargs
    return {
        key: _slice_batch_value(val, start, end, batch_size)
        for key, val in kwargs.items()
    }


def subsample_batch_indices(batch_size: int, max_seqs: int) -> torch.Tensor:
    if batch_size <= max_seqs:
        return torch.arange(batch_size)
    return torch.linspace(0, batch_size - 1, max_seqs).long()


def subsample_tensor_batch(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if indices.numel() == x.shape[0] and torch.equal(indices, torch.arange(x.shape[0])):
        return x
    return x[indices]


def subsample_kwargs(kwargs: dict, indices: torch.Tensor, batch_size: int) -> dict:
    if not kwargs:
        return kwargs
    out = {}
    for key, val in kwargs.items():
        if isinstance(val, torch.Tensor) and val.dim() > 0 and val.shape[0] == batch_size:
            out[key] = val[indices]
        elif isinstance(val, tuple):
            out[key] = tuple(
                v[indices]
                if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == batch_size
                else v
                for v in val
            )
        else:
            out[key] = val
    return out


def subsample_input_feat(input_feat: dict, indices: torch.Tensor, batch_size: int) -> dict:
    return {
        name: subsample_tensor_batch(feat, indices)
        for name, feat in input_feat.items()
    }


def module_forward_batched(
    module,
    x: torch.Tensor,
    kwargs: dict,
    calib_batch_size: int,
    *,
    device=None,
):
    """Run ``module(x, **kwargs)`` in micro-batches; return output on CPU."""
    if device is None:
        device = next(module.parameters()).device
    kwargs = _filter_forward_kwargs(module, kwargs)
    batch_size = x.shape[0]
    if batch_size <= calib_batch_size:
        kw = move_kwargs_to_device(
            slice_batch_kwargs(kwargs, 0, batch_size, batch_size), device
        )
        out = module(x.to(device), **kw)
        return _detach_output(out)

    chunks = []
    for start in range(0, batch_size, calib_batch_size):
        end = min(start + calib_batch_size, batch_size)
        chunk_kw = move_kwargs_to_device(
            slice_batch_kwargs(kwargs, start, end, batch_size), device
        )
        out = module(x[start:end].to(device), **chunk_kw)
        chunks.append(_detach_output(out))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return _cat_outputs(chunks)


def _filter_forward_kwargs(module, kwargs: dict) -> dict:
    """Drop decoder-only kwargs unsupported by an attention submodule."""
    if not kwargs:
        return kwargs
    try:
        parameters = inspect.signature(module.forward).parameters.values()
    except (TypeError, ValueError):
        return kwargs
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return kwargs
    accepted = {
        parameter.name
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {key: value for key, value in kwargs.items() if key in accepted}


def _detach_output(out):
    if isinstance(out, tuple):
        return tuple(_detach_output(o) if isinstance(o, torch.Tensor) else o for o in out)
    if isinstance(out, torch.Tensor):
        return out.detach().cpu()
    if hasattr(out, "last_hidden_state"):
        out.last_hidden_state = out.last_hidden_state.detach().cpu()
    return out


def _cat_outputs(chunks):
    first = chunks[0]
    if isinstance(first, tuple):
        return tuple(_cat_outputs([c[i] for c in chunks]) for i in range(len(first)))
    if isinstance(first, torch.Tensor):
        return torch.cat(chunks, dim=0)
    if hasattr(first, "last_hidden_state"):
        first.last_hidden_state = torch.cat([c.last_hidden_state for c in chunks], dim=0)
    return first
