# === REEX_QOQ BEGIN: progressive W4 / W4A8 / KV4 reference ===
"""Portable QServe progressive W4A8 reference implementation.

The on-disk payload is intentionally independent of ggml's internal enum.  A
GGUF converter can put ``QServeW4Tensor.to_bytes()`` in an extension tensor and
attach the metadata keys documented in ``llm_quant/qoq/README.md``.
The implementation keeps the same logical row-major layout used by QServe:
one fp16 level-0 scale per output channel, followed by per-group metadata and
packed UINT4 codes.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np


MAGIC = b"QSV1"
VERSION = 1
MODE_G64 = 0
MODE_G128 = 1
MODE_CH = 2


def _as_matrix(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("weights must be a 2-D [out_features, in_features] matrix")
    if not np.isfinite(values).all():
        raise ValueError("weights contain NaN or infinity")
    return np.ascontiguousarray(values)


def _pack_u4(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.uint8).reshape(-1)
    if values.size % 2:
        raise ValueError("UINT4 payload must contain an even number of values")
    return values[0::2] | (values[1::2] << 4)


def _unpack_u4(packed: np.ndarray, count: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    values = np.empty(packed.size * 2, dtype=np.uint8)
    values[0::2] = packed & 0x0F
    values[1::2] = packed >> 4
    return values[:count]


def _z_scaled_i8(z_u4: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """OmniServe / ggml wire: int8 negated scaled zero, ``-z_u4 * s1`` clipped."""
    z = np.asarray(z_u4, dtype=np.int16).reshape(np.asarray(s1).shape)
    s = np.asarray(s1, dtype=np.int16)
    return np.clip(-z * s, -128, 127).astype(np.int32)

@dataclass
class QServeW4Tensor:
    """Packed progressive W4 tensor.

    ``group_size`` is 64 or 128 for QoQ progressive quantization, and -1 for
    the direct per-channel fallback.  Arrays are row-major and owned by this
    object; all integer metadata uses unsigned storage to match the wire
    format.  ``s0`` is fp16 storage even though calculations use fp32.
    """

    n: int
    k: int
    group_size: int
    s0: np.ndarray
    s1: np.ndarray
    z: np.ndarray
    qs: np.ndarray

    def __post_init__(self) -> None:
        if self.n <= 0 or self.k <= 0:
            raise ValueError("n and k must be positive")
        if self.group_size not in (64, 128, -1):
            raise ValueError("group_size must be 64, 128, or -1")
        if self.group_size > 0 and self.k % self.group_size:
            raise ValueError("k must be divisible by group_size")
        groups = self.k // self.group_size if self.group_size > 0 else 1
        if np.asarray(self.s0).size != self.n:
            raise ValueError("s0 must have one value per output channel")
        if np.asarray(self.s1).size != (self.n * groups if self.group_size > 0 else 0):
            raise ValueError("invalid s1 shape")
        if np.asarray(self.z).size != self.n * groups:
            raise ValueError("invalid zero-point shape")
        if np.asarray(self.qs).size != self.n * self.k // 2:
            raise ValueError("invalid packed UINT4 shape")
        self.s0 = np.asarray(self.s0, dtype=np.float16).reshape(self.n)
        self.s1 = np.asarray(self.s1, dtype=np.uint8).reshape(-1)
        self.z = np.asarray(self.z, dtype=np.uint8).reshape(-1)
        self.qs = np.asarray(self.qs, dtype=np.uint8).reshape(-1)
        if np.any(self.qs > 255) or np.any(self.z > 15):
            raise ValueError("packed values or zero-points out of range")

    @property
    def mode(self) -> str:
        return "ch" if self.group_size < 0 else f"g{self.group_size}"

    @property
    def bpw(self) -> float:
        """Physical bpw for the byte-aligned payload emitted by this module."""
        return self.nbytes * 8.0 / (self.n * self.k)

    @property
    def logical_bpw(self) -> float:
        """Ideal bpw when the u4 zero-point is bit-packed (before byte alignment)."""
        metadata = 4.0 + (0.0 if self.group_size < 0 else 12.0 / self.group_size)
        return metadata + 16.0 / self.k

    @property
    def nbytes(self) -> int:
        return self.s0.nbytes + self.s1.nbytes + self.z.nbytes + self.qs.nbytes

    def unpack_codes(self) -> np.ndarray:
        return _unpack_u4(self.qs, self.n * self.k).reshape(self.n, self.k)

    def dequantize(self) -> np.ndarray:
        codes = self.unpack_codes().astype(np.float32)
        if self.group_size < 0:
            # CH folds the affine group scale into s0 by definition.
            return (codes - self.z[:, None].astype(np.float32)) * self.s0[:, None].astype(np.float32)
        groups = self.k // self.group_size
        codes = codes.reshape(self.n, groups, self.group_size)
        s1 = self.s1.reshape(self.n, groups).astype(np.int32)[:, :, None]
        z_i8 = _z_scaled_i8(self.z.reshape(self.n, groups), self.s1.reshape(self.n, groups))[:, :, None]
        return ((codes * s1 + z_i8) * self.s0.astype(np.float32)[:, None, None]).reshape(self.n, self.k)

    def to_bytes(self) -> bytes:
        """Serialize a versioned, little-endian QServe extension payload."""
        mode = MODE_CH if self.group_size < 0 else (MODE_G64 if self.group_size == 64 else MODE_G128)
        header = struct.pack("<4sBBHII", MAGIC, VERSION, mode, 0, self.n, self.k)
        return header + self.s0.tobytes() + self.s1.tobytes() + self.z.tobytes() + self.qs.tobytes()

    @classmethod
    def from_bytes(cls, payload: bytes) -> "QServeW4Tensor":
        header_size = struct.calcsize("<4sBBHII")
        if len(payload) < header_size:
            raise ValueError("truncated QServe payload")
        magic, version, mode, reserved, n, k = struct.unpack_from("<4sBBHII", payload)
        if magic != MAGIC or version != VERSION or reserved != 0:
            raise ValueError("unsupported QServe payload header")
        group_size = (64, 128, -1)[mode] if mode in (0, 1, 2) else None
        if group_size is None:
            raise ValueError("unsupported QServe mode")
        groups = k // group_size if group_size > 0 else 1
        s1_count = n * groups if group_size > 0 else 0
        sizes = (2 * n, s1_count, n * groups, n * k // 2)
        expected = header_size + sum(sizes)
        if len(payload) != expected:
            raise ValueError(f"invalid QServe payload size: got {len(payload)}, expected {expected}")
        offset = header_size
        s0 = np.frombuffer(payload, dtype="<f2", count=n, offset=offset).copy(); offset += sizes[0]
        s1 = np.frombuffer(payload, dtype=np.uint8, count=s1_count, offset=offset).copy(); offset += sizes[1]
        z = np.frombuffer(payload, dtype=np.uint8, count=n * groups, offset=offset).copy(); offset += sizes[2]
        qs = np.frombuffer(payload, dtype=np.uint8, count=n * k // 2, offset=offset).copy()
        return cls(n, k, group_size, s0, s1, z, qs)


def quantize_w4(weights: np.ndarray, group_size: int = 64, *, protective_limit: int = 119) -> QServeW4Tensor:
    """Quantize a weight matrix with QoQ progressive INT8 -> UINT4.

    Level 0 uses one symmetric scale per output channel and the protected
    ``[-119, 119]`` range.  Level 1 uses an integer group scale (u8) and a u4
    zero point, so the reconstructed intermediate is always an int8 value.
    """
    values = _as_matrix(weights)
    if protective_limit != 119 or not 1 <= protective_limit <= 127:
        raise ValueError("protective_limit must be in [1, 127] and defaults to 119")
    n, k = values.shape
    if group_size not in (64, 128, -1):
        raise ValueError("group_size must be 64, 128, or -1")
    if group_size > 0 and k % group_size:
        raise ValueError("in_features must be divisible by group_size")

    if group_size < 0:
        row_min = values.min(axis=1)
        row_max = values.max(axis=1)
        scale = (row_max - row_min) / 15.0
        scale = np.where(scale > 0, scale, 1.0).astype(np.float16)
        zero = np.clip(np.rint(-row_min / scale), 0, 15).astype(np.uint8)
        codes = np.clip(np.rint(values / scale[:, None] + zero[:, None]), 0, 15).astype(np.uint8)
        return QServeW4Tensor(n, k, -1, scale, np.empty(0, dtype=np.uint8), zero, _pack_u4(codes))

    row_amax = np.max(np.abs(values), axis=1)
    s0 = np.where(row_amax > 0, row_amax / protective_limit, 1.0).astype(np.float32)
    q0 = np.clip(np.rint(values / s0[:, None]), -protective_limit, protective_limit).astype(np.int16)
    groups = k // group_size
    grouped = q0.reshape(n, groups, group_size)
    lo = grouped.min(axis=2).astype(np.int16)
    hi = grouped.max(axis=2).astype(np.int16)
    s1 = np.maximum(1, np.ceil((hi - lo) / 15.0)).astype(np.uint8)
    z = np.clip(np.rint(-lo / s1), 0, 15).astype(np.uint8)
    codes = np.rint(grouped / s1[:, :, None] + z[:, :, None]).astype(np.int16)
    # Keep the reconstructed Level-0 value inside the protected INT8 range.
    lower = np.ceil(-protective_limit / s1).astype(np.int16) + z
    upper = np.floor(protective_limit / s1).astype(np.int16) + z
    codes = np.clip(codes, lower[:, :, None], upper[:, :, None])
    codes = np.clip(codes, 0, 15).astype(np.uint8)
    return QServeW4Tensor(n, k, group_size, s0.astype(np.float16), s1.reshape(-1), z.reshape(-1), _pack_u4(codes))


@dataclass(frozen=True)
class QuantizedActivation:
    q: np.ndarray
    scale: np.ndarray


def quantize_activation(activation: np.ndarray) -> QuantizedActivation:
    """Online per-token symmetric INT8 activation quantization."""
    values = np.asarray(activation, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("activation must be finite [tokens, hidden]")
    amax = np.max(np.abs(values), axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(values / scale[:, None]), -127, 127).astype(np.int8)
    return QuantizedActivation(q, scale)


def matmul_w4a8(weight: QServeW4Tensor, activation: np.ndarray) -> np.ndarray:
    """Reference runtime path: UINT4 -> INT8 then integer GEMM and epilogue."""
    x = np.asarray(activation, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != weight.k:
        raise ValueError("activation must have shape [tokens, weight.k]")
    qa = quantize_activation(x)
    codes = weight.unpack_codes().astype(np.int32)
    if weight.group_size < 0:
        # CH has no second-level scale; the per-channel s0 is the affine scale.
        qw = codes - weight.z[:, None].astype(np.int32)
        acc = qa.q.astype(np.int32) @ qw.T
        return (acc * qa.scale[:, None] * weight.s0.astype(np.float32)[None, :]).astype(np.float32)
    groups = weight.k // weight.group_size
    s1 = weight.s1.reshape(weight.n, groups).astype(np.int32)
    z_i8 = _z_scaled_i8(weight.z.reshape(weight.n, groups), s1)
    qw = (codes.reshape(weight.n, groups, weight.group_size).astype(np.int32) * s1[:, :, None]
          + z_i8[:, :, None])
    qw = qw.reshape(weight.n, weight.k)
    acc = qa.q.astype(np.int32) @ qw.T
    return (acc * qa.scale[:, None] * weight.s0.astype(np.float32)[None, :]).astype(np.float32)


@dataclass(frozen=True)
class QuantizedKV4:
    codes: np.ndarray
    scale: np.ndarray
    zero: np.ndarray


def quantize_kv4(values: np.ndarray) -> QuantizedKV4:
    """Official PostScale per-head UINT4 KV quantization (runtime cache only)."""
    x = np.asarray(values, dtype=np.float32)
    if x.ndim < 2 or not np.isfinite(x).all():
        raise ValueError("KV values must be finite and have a head dimension")
    head_dim = x.shape[-1]
    if head_dim % 2:
        raise ValueError("head dimension must be even for packed UINT4")
    lo = x.min(axis=-1)
    hi = x.max(axis=-1)
    scale = np.where(hi > lo, (hi - lo) / 15.0, 1.0).astype(np.float16)
    zero = (-lo).astype(np.float16)
    codes = np.clip(
        np.rint((x + zero[..., None].astype(np.float32)) / scale[..., None].astype(np.float32)),
        0,
        15,
    ).astype(np.uint8)
    return QuantizedKV4(_pack_u4(codes), scale, zero)


def dequantize_kv4(page: QuantizedKV4, head_dim: int) -> np.ndarray:
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("head_dim must be a positive even number")
    count = page.codes.size * 2
    if count % head_dim:
        raise ValueError("packed page is not divisible by head_dim")
    codes = _unpack_u4(page.codes, count).reshape(*page.scale.shape, head_dim).astype(np.float32)
    return codes * page.scale[..., None].astype(np.float32) - page.zero[..., None].astype(np.float32)
# === REEX_QOQ END ===
