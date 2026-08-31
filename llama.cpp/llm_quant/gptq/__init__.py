"""GPTQ preprocessing for physical REEX Q64 weight formats."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "GPTQQ4064",
    "GPTQQ4164",
    "GPTQQ8064",
    "GPTQResult",
    "Q4064Result",
    "Q4164Result",
    "Q8064Result",
    "dequantize_q4_0_64",
    "dequantize_q4_1_64",
    "dequantize_q8_0_64",
    "fixed_point_mask",
    "pack_q4_0_64",
    "pack_q4_1_64",
    "pack_q8_0_64",
    "quantize_q4_0_64",
    "quantize_q4_1_64",
    "quantize_q8_0_64",
    "run_gptq",
    "unpack_q4_0_64",
    "unpack_q4_1_64",
    "unpack_q8_0_64",
]

# === REEX BEGIN: isolate converter sidecar from datasets dependency ===
_MODULE_EXPORTS = {
    ".hessian": {"GPTQQ4064", "GPTQQ4164", "GPTQQ8064", "GPTQResult"},
    ".layer_runner": {"run_gptq"},
    ".q4_0_64": {
        "Q4064Result",
        "dequantize_q4_0_64",
        "fixed_point_mask",
        "pack_q4_0_64",
        "quantize_q4_0_64",
        "unpack_q4_0_64",
    },
    ".q4_1_64": {
        "Q4164Result",
        "dequantize_q4_1_64",
        "pack_q4_1_64",
        "quantize_q4_1_64",
        "unpack_q4_1_64",
    },
    ".q8_0_64": {
        "Q8064Result",
        "dequantize_q8_0_64",
        "pack_q8_0_64",
        "quantize_q8_0_64",
        "unpack_q8_0_64",
    },
}
_LAZY_EXPORTS = {
    export: module
    for module, exports in _MODULE_EXPORTS.items()
    for export in exports
}


def __getattr__(name: str) -> Any:
    try:
        module_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
# === REEX END: isolate converter sidecar from datasets dependency ===
