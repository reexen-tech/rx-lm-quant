# === REEX_QOQ BEGIN: SmoothAttention lambda fuse ===
from __future__ import annotations

import numpy as np


def compute_lambda(key_amax: np.ndarray, *, head_dim: int, alpha: float = 0.5) -> np.ndarray:
    values = np.asarray(key_amax, dtype=np.float32).reshape(-1)
    if head_dim <= 0 or values.size % head_dim:
        raise ValueError("key_amax must contain complete attention heads")
    heads = values.reshape(-1, head_dim)
    half = head_dim // 2
    if head_dim % 2:
        raise ValueError("head_dim must be even")
    paired = np.maximum(heads[:, :half], heads[:, half:])
    lam = np.maximum(paired, 1e-6) ** alpha
    return np.concatenate((lam, lam), axis=1).reshape(-1).astype(np.float32)


def expand_lambda_for_q(lam_k: np.ndarray, *, n_embd_q: int, head_dim: int) -> np.ndarray:
    lam = np.asarray(lam_k, dtype=np.float32).reshape(-1, head_dim)
    if n_embd_q % head_dim or n_embd_q < lam.size:
        raise ValueError("invalid GQA dimensions")
    n_q = n_embd_q // head_dim
    if n_q % lam.shape[0]:
        raise ValueError("query heads must be divisible by KV heads")
    return np.repeat(lam, n_q // lam.shape[0], axis=0).reshape(-1)


def fuse_wq_wk(w_q: np.ndarray, w_k: np.ndarray, lam_k: np.ndarray, *, head_dim: int):
    q = np.asarray(w_q, dtype=np.float32)
    k = np.asarray(w_k, dtype=np.float32)
    lam_k = np.asarray(lam_k, dtype=np.float32).reshape(-1)
    lam_q = expand_lambda_for_q(lam_k, n_embd_q=q.shape[0], head_dim=head_dim)
    return q / lam_q[:, None], k * lam_k[:, None]


def apply_row_scales(weight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    w = np.asarray(weight, dtype=np.float32)
    s = np.asarray(scales, dtype=np.float32).reshape(-1)
    if w.shape[0] != s.size:
        raise ValueError("row scale count does not match weight rows")
    return w * s[:, None]


def write_smoothattn_stats(path: str, stats: dict[str, np.ndarray]) -> None:
    with open(path, "wb") as handle:
        np.savez(handle, **stats)


def read_smoothattn_stats(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {name: np.asarray(value) for name, value in data.items()}
# === REEX_QOQ END ===
