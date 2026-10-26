"""Random / fixed Hadamard rotations for SpinQuant R1/R4."""

from __future__ import annotations

import math

import torch


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def sylvester_hadamard(n: int, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct an unnormalized Sylvester Hadamard matrix of order ``n``."""

    if not is_power_of_two(n):
        raise ValueError(f"Hadamard order must be a power of two, got {n}")
    h = torch.ones(1, 1, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return h


def fixed_hadamard_matrix(
    size: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Normalized Hadamard ``H / sqrt(n)`` (SpinQuant/QuaRot R4 style, no random signs)."""

    h = sylvester_hadamard(size, dtype=dtype) / math.sqrt(size)
    if device is not None:
        h = h.to(device)
    return h


def random_hadamard_matrix(
    size: int,
    *,
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build ``R = diag(±1) @ H / sqrt(n)`` (orthogonal, det ±1)."""

    if not is_power_of_two(size):
        raise ValueError(
            f"R1 hidden size must be a power of two for plain Hadamard, got {size}"
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    signs = torch.randint(0, 2, (size,), generator=generator, dtype=dtype) * 2 - 1
    h = sylvester_hadamard(size, dtype=dtype)
    r1 = (torch.diag(signs) @ h) / math.sqrt(size)
    if device is not None:
        r1 = r1.to(device)
    return r1


def random_signed_permutation_matrix(
    size: int,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Orthogonal R1 that can pass through channel-wise hyper-connection gates."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation = torch.randperm(size, generator=generator)
    signs = torch.randint(0, 2, (size,), generator=generator) * 2 - 1
    result = torch.zeros((size, size), dtype=dtype)
    result[torch.arange(size), permutation] = signs.to(dtype)
    return result


def random_permutation_matrix(
    size: int,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Orthogonal channel permutation without sign flips (safe across SiLU)."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation = torch.randperm(size, generator=generator)
    result = torch.zeros((size, size), dtype=dtype)
    result[torch.arange(size), permutation] = 1
    return result


def orthogonality_error(matrix: torch.Tensor) -> float:
    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    return float((matrix @ matrix.T - eye).abs().max().item())


def apply_hadamard_last_dim(x: torch.Tensor, had: torch.Tensor) -> torch.Tensor:
    """Apply orthogonal Hadamard on the last dimension: ``x @ had``."""

    had = had.to(device=x.device, dtype=torch.float64)
    out = x.to(torch.float64) @ had
    return out.to(dtype=x.dtype)
