# === REEX_QOQ BEGIN: key-amax row scales ===
from __future__ import annotations

from .smooth_attention import compute_lambda, expand_lambda_for_q


def build_stats(head_dim: int, layers: dict, *, alpha: float = 0.5) -> dict:
    result = {}
    for prefix, values in layers.items():
        lam_k = compute_lambda(values["key_amax"], head_dim=head_dim, alpha=alpha)
        lam_q = expand_lambda_for_q(lam_k, n_embd_q=int(values["n_embd_q"]), head_dim=head_dim)
        result[f"{prefix}.attn_q.weight"] = 1.0 / lam_q
        result[f"{prefix}.attn_k.weight"] = lam_k
    return result
# === REEX_QOQ END ===
