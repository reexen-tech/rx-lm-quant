# === REEX_QOQ BEGIN: QoQ package exports ===
"""QoQ offline PTQ (progressive W4 + SmoothAttention) for llama.cpp QServe.

This package is a sibling of ``llm_quant.awq``, ``llm_quant.gptq`` and
``llm_quant.smoothquant``. QServe online kernels live in ggml, not here.
"""

from .qserve_quant import (
    QServeW4Tensor,
    QuantizedActivation,
    QuantizedKV4,
    dequantize_kv4,
    matmul_w4a8,
    quantize_activation,
    quantize_kv4,
    quantize_w4,
)
from .smooth_attention import (
    apply_row_scales,
    compute_lambda,
    expand_lambda_for_q,
    fuse_wq_wk,
    read_smoothattn_stats,
    write_smoothattn_stats,
)


def clip_weights(weights, group_size=64):
    """Select a per-row clipping ratio that never worsens W4 reconstruction MSE."""
    import numpy as np

    w = np.asarray(weights, dtype=np.float32)
    best = w.copy()
    best_err = np.mean((quantize_w4(best, group_size).dequantize() - w) ** 2, axis=1)
    row_amax = np.max(np.abs(w), axis=1)
    for ratio in (0.98, 0.95, 0.92, 0.88, 0.84, 0.80):
        candidate = np.clip(w, -row_amax[:, None] * ratio, row_amax[:, None] * ratio)
        err = np.mean((quantize_w4(candidate, group_size).dequantize() - w) ** 2, axis=1)
        take = err < best_err
        best[take] = candidate[take]
        best_err[take] = err[take]
    return best


__all__ = [name for name in globals() if not name.startswith("_")]
# === REEX_QOQ END ===
