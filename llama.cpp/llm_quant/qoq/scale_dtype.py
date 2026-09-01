# === REEX_QOQ BEGIN: s0 storage dtype (fp16 / bf16) ===
"""Level-0 scale storage for scale.pt and QSERVE_G64 s0.

DeepCompressor's official yaml uses ``torch.float16`` for scale.0, but the
saved ``scale.pt`` is float32 (leaves are copied as computed). This module
casts ``*.scale.0`` to a 16-bit type and packs the same bits into GGUF.
"""

from __future__ import annotations

from typing import Any

import numpy as np

S0_DTYPES = ("bf16", "fp16")
DEFAULT_S0_DTYPE = "bf16"


def normalize_s0_dtype(name: str | None) -> str:
    if name is None:
        return DEFAULT_S0_DTYPE
    key = str(name).lower().replace("float", "").replace("torch.", "")
    if key in ("bf16", "bfloat16", "b16"):
        return "bf16"
    if key in ("fp16", "f16", "16"):
        return "fp16"
    raise ValueError(f"unsupported s0 dtype {name!r}; expected bf16 or fp16")


def detect_scale_s0_dtype(scale_dict: dict[str, Any], *, default: str = DEFAULT_S0_DTYPE) -> str:
    """Return bf16/fp16 from the first ``*.scale.0`` tensor; fp32 dumps use ``default``."""
    for key, value in scale_dict.items():
        if not str(key).endswith("scale.0") or not hasattr(value, "dtype"):
            continue
        dt = str(value.dtype)
        if "bfloat16" in dt:
            return "bf16"
        if dt in ("torch.float16", "float16", "np.float16"):
            return "fp16"
    return normalize_s0_dtype(default)


def fp32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even fp32 → bf16 bit patterns (little-endian uint16)."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    return ((bits + rounding) >> 16).astype(np.uint16)


def bf16_u16_to_fp32(bits: np.ndarray) -> np.ndarray:
    u16 = np.asarray(bits, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def s0_to_wire_u8(s0: np.ndarray, s0_dtype: str) -> np.ndarray:
    """``(N,)`` float → ``(N, 2)`` uint8 matching GGUF s0 storage."""
    s0_dtype = normalize_s0_dtype(s0_dtype)
    s0 = np.asarray(s0, dtype=np.float32).reshape(-1)
    if s0_dtype == "fp16":
        return s0.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return fp32_to_bf16_u16(s0).view(np.uint8).reshape(-1, 2)


def s0_from_wire_u8(blob: np.ndarray, s0_dtype: str) -> np.ndarray:
    """``(..., 2)`` uint8 → float32."""
    s0_dtype = normalize_s0_dtype(s0_dtype)
    raw = np.ascontiguousarray(blob, dtype=np.uint8)
    if s0_dtype == "fp16":
        return raw.reshape(-1, 2).view(np.float16).reshape(raw.shape[:-1]).astype(np.float32)
    u16 = raw.reshape(-1, 2).view(np.uint16).reshape(raw.shape[:-1])
    return bf16_u16_to_fp32(u16)


def cast_scale_state(scale_dict: dict[str, Any], s0_dtype: str) -> dict[str, Any]:
    """Cast every ``*.scale.0`` leaf to the requested 16-bit dtype; other keys unchanged."""
    s0_dtype = normalize_s0_dtype(s0_dtype)
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("error: PyTorch is required to cast scale.pt") from exc
    target = torch.bfloat16 if s0_dtype == "bf16" else torch.float16
    out: dict[str, Any] = {}
    for key, value in scale_dict.items():
        if str(key).endswith("scale.0") and hasattr(value, "to"):
            out[key] = value.detach().to(device="cpu", dtype=target)
        else:
            out[key] = value
    return out


def cast_scale_pt(path, s0_dtype: str = DEFAULT_S0_DTYPE):
    """Rewrite ``scale.pt`` so ``*.scale.0`` is bf16 (default) or fp16."""
    import torch

    path = path if hasattr(path, "read_bytes") else __import__("pathlib").Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"{path}: expected a dict scale.pt")
    casted = cast_scale_state(state, s0_dtype)
    torch.save(casted, path)
    return detect_scale_s0_dtype(casted)
# === REEX_QOQ END ===
