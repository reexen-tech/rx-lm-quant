"""Optional REEX weight-quantization preprocessing for llama.cpp.

The converter imports only the GPTQ GGUF sidecar adapter. Keep heavyweight
calibration dependencies (notably ``datasets``) out of package import time so
normal HF-to-GGUF conversion remains usable in minimal environments.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "run_awq",
    "apply_awq",
    "run_gptq",
    "run_spinquant",
    "apply_spinquant",
    "run_smoothquant",
    "quantize_w4",
]

# === REEX BEGIN: lazy optional preprocessing exports ===
_LAZY_EXPORTS = {
    "run_awq": (".awq", "run_awq"),
    "apply_awq": (".awq", "apply_awq"),
    "run_gptq": (".gptq.layer_runner", "run_gptq"),
    "run_spinquant": (".spinquant", "run_spinquant"),
    "apply_spinquant": (".spinquant", "apply_spinquant"),
    "run_smoothquant": (".smoothquant", "run_smoothquant"),
    # === REEX_QOQ BEGIN: lazy export of progressive W4 reference ===
    "quantize_w4": (".qoq", "quantize_w4"),
    # === REEX_QOQ END ===
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
# === REEX END: lazy optional preprocessing exports ===
