#!/usr/bin/env python3
# === REEX_QOQ BEGIN: F16 basic-quantization packer ===
"""Pack an F16 GGUF into native QServe progressive W4 group-64 blocks.

The tensors to quantize are taken from a Q4_0_64 manifest GGUF.  This makes
the QServe and Q4_0_64 comparison use exactly the same weight tensor set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gguf-py"))
sys.path.insert(0, str(REPO))

import gguf  # noqa: E402
from llm_quant.qoq.scale_dtype import (  # noqa: E402
    DEFAULT_S0_DTYPE,
    s0_from_wire_u8,
    s0_to_wire_u8,
)


QTYPE = gguf.GGMLQuantizationType.QSERVE_G64
MANIFEST_QTYPE = gguf.GGMLQuantizationType.Q4_0_64
GROUP = 64
BLOCK_BYTES = 36
DEFAULT_DC_SKIP_WGTS: tuple[str, ...] = ()


def is_dc_wgts_skipped(name: str, skips: tuple[str, ...]) -> bool:
    stem = name.removesuffix(".weight").split(".")[-1]
    return any(skip == name or skip == stem for skip in skips)


def should_quantize(name: str, keep_f16: tuple[str, ...] = ()) -> bool:
    if name in keep_f16 or not name.endswith(".weight"):
        return False
    return not name.endswith((
        "_norm.weight", ".attn_norm.weight", ".ffn_norm.weight",
        ".ssm_norm.weight", ".ssm_conv1d.weight",
        ".ssm_alpha.weight", ".ssm_beta.weight",
    ))


def matrix_to_f32(data: np.ndarray, tensor_type: gguf.GGMLQuantizationType) -> np.ndarray:
    if tensor_type == gguf.GGMLQuantizationType.F32:
        return np.asarray(data, dtype=np.float32)
    if tensor_type == gguf.GGMLQuantizationType.F16:
        return np.asarray(data, dtype=np.float32)
    if tensor_type == gguf.GGMLQuantizationType.BF16:
        from llm_quant.qoq.scale_dtype import bf16_u16_to_fp32

        raw = np.ascontiguousarray(data).reshape(-1)
        return bf16_u16_to_fp32(raw.view(np.uint16))
    raise TypeError(f"expected F32/F16/BF16 tensor, got {tensor_type.name}")


def pack_matrix(values: np.ndarray, *, group: int = GROUP) -> tuple[np.ndarray, dict[str, float]]:
    if group != GROUP:
        raise ValueError(f"QSERVE_G64 requires group 64, got {group}")
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] % GROUP:
        raise ValueError(f"incompatible matrix shape {matrix.shape}")
    return _pack_numpy(matrix, chunk_rows=4096)


def pack_qserve_g64_from_dc_group(
    s0: np.ndarray,
    s1: np.ndarray,
    scaled_zero: np.ndarray,
    codes: np.ndarray,
    *,
    calib_group: int,
    s0_dtype: str = DEFAULT_S0_DTYPE,
) -> np.ndarray:
    if calib_group <= 0 or calib_group % GROUP:
        raise ValueError(f"calibration group must be a multiple of 64, got {calib_group}")
    s0 = np.asarray(s0, dtype=np.float32).reshape(-1)
    s1 = np.asarray(s1, dtype=np.float32).reshape(s0.size, -1)
    scaled_zero = np.asarray(scaled_zero, dtype=np.float32).reshape(s0.size, -1)
    codes = np.asarray(codes).reshape(s0.size, s1.shape[1], calib_group)
    split = calib_group // GROUP
    codes = codes.reshape(s0.size, s1.shape[1], split, GROUP).reshape(s0.size, -1, GROUP)
    s1 = np.repeat(s1, split, axis=1)
    scaled_zero = np.repeat(scaled_zero, split, axis=1)
    if np.any((codes < 0) | (codes > 15)):
        raise ValueError("DC codes outside uint4 range")
    s1_i = np.rint(s1).astype(np.int16)
    zero_i = np.rint(-scaled_zero).astype(np.int16)
    if np.any((s1_i < 0) | (s1_i > 255)) or np.any((zero_i < -128) | (zero_i > 127)):
        raise ValueError("DC scale payload does not fit QSERVE block fields")
    packed = np.empty((s0.size, codes.shape[1], BLOCK_BYTES), dtype=np.uint8)
    packed[:, :, 0:2] = s0_to_wire_u8(s0, s0_dtype).reshape(s0.size, 1, 2)
    packed[:, :, 2] = s1_i.astype(np.uint8)
    packed[:, :, 3] = zero_i.astype(np.int8).view(np.uint8)
    codes_u8 = codes.astype(np.uint8)
    packed[:, :, 4:] = codes_u8[:, :, 0::2] | (codes_u8[:, :, 1::2] << 4)
    return packed


def dequant_qserve_g64_blocks(
    payload: np.ndarray, rows: int, cols: int, *, s0_dtype: str = DEFAULT_S0_DTYPE
) -> np.ndarray:
    blocks = np.asarray(payload, dtype=np.uint8).reshape(rows, cols // GROUP, BLOCK_BYTES)
    s0 = s0_from_wire_u8(blocks[:, :, 0:2], s0_dtype).reshape(rows, -1)
    s1 = blocks[:, :, 2].astype(np.float32)
    zero = blocks[:, :, 3].copy().view(np.int8).astype(np.float32)
    pairs = blocks[:, :, 4:]
    codes = np.empty((rows, cols // GROUP, GROUP), dtype=np.uint8)
    codes[:, :, 0::2] = pairs & 0x0F
    codes[:, :, 1::2] = pairs >> 4
    return ((codes.astype(np.float32) * s1[:, :, None] + zero[:, :, None]) * s0[:, :, None]).reshape(rows, cols)


def copy_metadata(
    reader: gguf.GGUFReader,
    writer: gguf.GGUFWriter,
    extra: dict[str, object] | None = None,
) -> None:
    extra = dict(extra or {})
    replacements = {
        "general.file_type": (61, gguf.GGUFValueType.UINT32),
        "general.description": (
            "QoQ progressive W4 group-64, tensor manifest matched to Q4_0_64",
            gguf.GGUFValueType.STRING,
        ),
    }
    if "general.file_type" in extra:
        replacements["general.file_type"] = (extra.pop("general.file_type"), gguf.GGUFValueType.UINT32)
    if "general.description" in extra:
        replacements["general.description"] = (extra.pop("general.description"), gguf.GGUFValueType.STRING)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        if field.name in replacements:
            continue
        vtype = field.types[0]
        subtype = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vtype, sub_type=subtype)
    for key, (value, vtype) in replacements.items():
        writer.add_key_value(key, value, vtype)
    metadata: dict[str, object] = {
        "qserve.version": 1,
        "qserve.group_size": GROUP,
        "qserve.level0_limit": 119,
        "qserve.layout": "block-qserve-g64-dup-s0",
        "qserve.zero_mode": "scaled-i8-neg",
        "qserve.source": "f16-progressive-basic-quantization",
    }
    metadata.update(extra)
    for key, value in metadata.items():
        if isinstance(value, bool):
            writer.add_bool(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        else:
            writer.add_string(key, str(value))


def _pack_torch(values: np.ndarray, chunk_rows: int) -> tuple[np.ndarray, dict[str, float]]:
    import torch

    rows, k = values.shape
    groups = k // GROUP
    packed = np.empty((rows, groups, BLOCK_BYTES), dtype=np.uint8)
    sum_err2 = 0.0
    sum_w2 = 0.0
    max_err = 0.0

    for begin in range(0, rows, chunk_rows):
        end = min(rows, begin + chunk_rows)
        w_np = np.asarray(values[begin:end], dtype=np.float32)
        w = torch.as_tensor(w_np, device="cuda", dtype=torch.float32)
        amax = w.abs().amax(dim=1)
        s0 = torch.where(amax > 0, amax / 119.0, torch.ones_like(amax))
        q0 = torch.round(w / s0[:, None]).clamp_(-119, 119).to(torch.int32)
        # H200 INT16 amin/amax can disagree at a group boundary.  INT32
        # reduction is bit-exact to the NumPy reference and still stays on GPU.
        qg = q0.reshape(end - begin, groups, GROUP)
        lo = qg.amin(dim=2)
        hi = qg.amax(dim=2)
        s1 = torch.div(hi - lo + 14, 15, rounding_mode="floor").clamp_(min=1)
        z = torch.round(-lo.to(torch.float32) / s1).clamp_(0, 15).to(torch.int32)
        codes = torch.round(qg.to(torch.float32) / s1[:, :, None] + z[:, :, None]).to(torch.int16)
        lower = torch.ceil(torch.full_like(s1, -119, dtype=torch.float32) / s1) + z
        upper = torch.floor(torch.full_like(s1, 119, dtype=torch.float32) / s1) + z
        codes = torch.maximum(codes, lower[:, :, None].to(torch.int32))
        codes = torch.minimum(codes, upper[:, :, None].to(torch.int32)).clamp_(0, 15)
        z_i8 = (-z * s1).clamp_(-128, 127).to(torch.int8)
        pairs = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).to(torch.uint8)

        block = torch.empty((end - begin, groups, BLOCK_BYTES), device="cuda", dtype=torch.uint8)
        s0_f16 = s0.to(torch.float16)
        block[:, :, 0:2] = s0_f16.view(torch.uint8).reshape(-1, 1, 2)
        block[:, :, 2] = s1.to(torch.uint8)
        block[:, :, 3] = z_i8.view(torch.uint8)
        block[:, :, 4:] = pairs
        packed[begin:end] = block.cpu().numpy()

        recon = ((codes.to(torch.float32) * s1[:, :, None] + z_i8.to(torch.float32)[:, :, None])
                 * s0_f16.to(torch.float32)[:, None, None]).reshape_as(w)
        err = recon - w
        sum_err2 += float(torch.sum(err * err).item())
        sum_w2 += float(torch.sum(w * w).item())
        max_err = max(max_err, float(err.abs().amax().item()))

    return packed, {
        "mse": sum_err2 / (rows * k),
        "relative_mse": sum_err2 / max(sum_w2, 1e-30),
        "max_abs_error": max_err,
    }


def _pack_numpy(values: np.ndarray, chunk_rows: int) -> tuple[np.ndarray, dict[str, float]]:
    rows, k = values.shape
    groups = k // GROUP
    packed = np.empty((rows, groups, BLOCK_BYTES), dtype=np.uint8)
    sum_err2 = 0.0
    sum_w2 = 0.0
    max_err = 0.0
    for begin in range(0, rows, chunk_rows):
        end = min(rows, begin + chunk_rows)
        w = np.asarray(values[begin:end], dtype=np.float32)
        amax = np.max(np.abs(w), axis=1)
        s0 = np.where(amax > 0, amax / 119.0, 1.0).astype(np.float32)
        q0 = np.clip(np.rint(w / s0[:, None]), -119, 119).astype(np.int16)
        qg = q0.reshape(end - begin, groups, GROUP)
        lo, hi = qg.min(axis=2), qg.max(axis=2)
        s1 = np.maximum(1, np.ceil((hi - lo) / 15.0)).astype(np.int16)
        z = np.clip(np.rint(-lo / s1), 0, 15).astype(np.int16)
        codes = np.rint(qg / s1[:, :, None] + z[:, :, None]).astype(np.int16)
        lower = np.ceil(-119 / s1).astype(np.int16) + z
        upper = np.floor(119 / s1).astype(np.int16) + z
        codes = np.clip(codes, lower[:, :, None], upper[:, :, None])
        codes = np.clip(codes, 0, 15).astype(np.uint8)
        z_i8 = np.clip(-z * s1, -128, 127).astype(np.int8)
        pairs = codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
        block = packed[begin:end]
        s0_f16 = s0.astype(np.float16)
        block[:, :, 0:2] = s0_f16.view(np.uint8).reshape(-1, 1, 2)
        block[:, :, 2] = s1.astype(np.uint8)
        block[:, :, 3] = z_i8.view(np.uint8)
        block[:, :, 4:] = pairs
        recon = ((codes.astype(np.float32) * s1[:, :, None] + z_i8[:, :, None])
                 * s0_f16.astype(np.float32)[:, None, None]).reshape(w.shape)
        err = recon - w
        sum_err2 += float(np.sum(err * err, dtype=np.float64))
        sum_w2 += float(np.sum(w * w, dtype=np.float64))
        max_err = max(max_err, float(np.max(np.abs(err))))
    return packed, {
        "mse": sum_err2 / (rows * k),
        "relative_mse": sum_err2 / max(sum_w2, 1e-30),
        "max_abs_error": max_err,
    }


def pack_model(f16_path: Path, manifest_path: Path, output: Path, *, device: str, chunk_rows: int) -> dict:
    t0 = time.time()
    f16 = gguf.GGUFReader(str(f16_path))
    manifest = gguf.GGUFReader(str(manifest_path))
    manifest_tensors = {tensor.name: tensor for tensor in manifest.tensors}
    quant_names = {
        name
        for name, tensor in manifest_tensors.items()
        if tensor.tensor_type == MANIFEST_QTYPE
        and name != "token_embd.weight"
        and not name.endswith((".ssm_alpha.weight", ".ssm_beta.weight"))
    }
    if not quant_names:
        raise RuntimeError(f"no {MANIFEST_QTYPE.name} tensors found in {manifest_path}")

    f16_names = {tensor.name for tensor in f16.tensors}
    missing = sorted(quant_names - f16_names)
    if missing:
        raise RuntimeError(f"manifest contains {len(missing)} tensors absent from F16: {missing[:8]}")
    arch_field = f16.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else "qwen2"
    writer = gguf.GGUFWriter(str(output), arch=arch, endianess=f16.endianess, use_temp_file=False)
    copy_metadata(f16, writer)

    plan = []
    for tensor in f16.tensors:
        data = np.asarray(tensor.data)
        if tensor.name in quant_names:
            if tensor.tensor_type not in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
                raise TypeError(f"{tensor.name}: expected F16/F32 source, got {tensor.tensor_type.name}")
            if data.ndim < 2 or data.shape[-1] % GROUP:
                raise ValueError(f"{tensor.name}: incompatible shape {data.shape}")
            rows, k = int(np.prod(data.shape[:-1])), int(data.shape[-1])
            byte_shape = tuple(data.shape[:-1]) + ((k // GROUP) * BLOCK_BYTES,)
            writer.add_tensor_info(tensor.name, byte_shape, np.dtype(np.uint8), rows * k * BLOCK_BYTES // GROUP, QTYPE)
            plan.append((tensor, True, rows, k))
        else:
            writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, tensor.tensor_type)
            plan.append((tensor, False, 0, 0))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    reports = []
    packer = _pack_torch if device == "cuda" else _pack_numpy
    for index, (tensor, do_quant, rows, k) in enumerate(plan, 1):
        if not do_quant:
            writer.write_tensor_data(tensor.data, tensor_endianess=f16.endianess)
            continue
        values = np.asarray(tensor.data).reshape(rows, k)
        packed, stats = packer(values, chunk_rows)
        writer.write_tensor_data(packed)
        stats.update({"tensor": tensor.name, "shape": list(tensor.data.shape)})
        reports.append(stats)
        print(f"[{index}/{len(plan)}] {tensor.name} {tuple(tensor.data.shape)} rel_mse={stats['relative_mse']:.6e}", flush=True)
    writer.close()

    report = {
        "input": str(f16_path),
        "manifest": str(manifest_path),
        "output": str(output),
        "device": device,
        "group_size": GROUP,
        "quantized_tensors": len(reports),
        "manifest_quantized_tensors": len(quant_names),
        "elapsed_s": time.time() - t0,
        "mean_relative_mse": float(np.mean([row["relative_mse"] for row in reports])),
        "tensors": reports,
    }
    output.with_suffix(output.suffix + ".pack-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "tensors"}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--f16-gguf", type=Path, required=True)
    parser.add_argument("--manifest-gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--chunk-rows", type=int, default=4096)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pack_model(args.f16_gguf, args.manifest_gguf, args.output, device=args.device, chunk_rows=args.chunk_rows)


if __name__ == "__main__":
    main()
# === REEX_QOQ END ===
