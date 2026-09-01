# -*- coding: utf-8 -*-
"""nn.Linear views that share storage with a parent 3D Parameter (Qwen3.5 MoE experts)."""

from __future__ import annotations

import typing as tp

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["StorageLinkedLinear", "safe_assign_weight_data"]


def safe_assign_weight_data(module: nn.Module, value: torch.Tensor) -> None:
    """Write ``value`` into ``module.weight`` in a storage-safe way.

    DeepCompressor historically used ``module.weight.data = result.data``, which
    **breaks** Parameter views into a parent 3D buffer. Always prefer ``copy_``.
    """
    w = module.weight
    if isinstance(w, nn.Parameter):
        w.data.copy_(value)
    else:
        # Property-backed view (StorageLinkedLinear)
        w.data.copy_(value)


class StorageLinkedLinear(nn.Linear):
    """Linear whose ``weight`` is a live view into ``storage[expert_idx, row_slice]``.

    Subclasses ``nn.Linear`` so ``isinstance(..., nn.Linear)`` checks in DC pass.
    Does **not** allocate a separate Parameter (avoids doubling MoE VRAM).
    """

    def __init__(
        self,
        storage: nn.Parameter,
        expert_idx: int,
        row_slice: slice,
        *,
        in_features: int | None = None,
        out_features: int | None = None,
    ) -> None:
        if storage.ndim != 3:
            raise ValueError(f"storage must be [E, Out, In], got shape {tuple(storage.shape)}")
        rs = row_slice
        start = 0 if rs.start is None else rs.start
        stop = storage.shape[1] if rs.stop is None else rs.stop
        out_f = out_features if out_features is not None else (stop - start)
        in_f = in_features if in_features is not None else storage.shape[2]
        # Skip nn.Linear.__init__ Parameter allocation.
        nn.Module.__init__(self)
        self.in_features = in_f
        self.out_features = out_f
        self.bias = None
        object.__setattr__(self, "_storage", storage)
        self._expert_idx = int(expert_idx)
        self._row_start = int(start)
        self._row_stop = int(stop)

    @property
    def weight(self) -> torch.Tensor:
        return self._storage[self._expert_idx, self._row_start : self._row_stop]

    @weight.setter
    def weight(self, value: torch.Tensor | nn.Parameter) -> None:
        src = value.data if isinstance(value, nn.Parameter) else value
        self._storage.data[self._expert_idx, self._row_start : self._row_stop].copy_(src)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, None)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias=False, "
            f"linked=({self._expert_idx},{self._row_start}:{self._row_stop})"
        )


def materialize_expert_linears(
    gate_up: nn.Parameter,
    down: nn.Parameter,
    intermediate_dim: int,
) -> tuple[list[nn.Linear], list[nn.Linear], list[nn.Linear], list[nn.Module]]:
    """Build per-expert gate/up/down LinkedLinears + dummy expert modules for naming."""
    num_experts = gate_up.shape[0]
    gate_projs: list[nn.Linear] = []
    up_projs: list[nn.Linear] = []
    down_projs: list[nn.Linear] = []
    experts: list[nn.Module] = []
    for e in range(num_experts):
        gate = StorageLinkedLinear(gate_up, e, slice(0, intermediate_dim))
        up = StorageLinkedLinear(gate_up, e, slice(intermediate_dim, 2 * intermediate_dim))
        # down: [E, hidden, intermediate] — full out-row slice
        dn = StorageLinkedLinear(down, e, slice(0, down.shape[1]))
        gate_projs.append(gate)
        up_projs.append(up)
        down_projs.append(dn)
        bucket = nn.Module()
        bucket.gate_proj = gate
        bucket.up_proj = up
        bucket.down_proj = dn
        experts.append(bucket)
    return gate_projs, up_projs, down_projs, experts
