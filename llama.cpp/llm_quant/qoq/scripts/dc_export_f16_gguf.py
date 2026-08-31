#!/usr/bin/env python3
# === REEX_QOQ BEGIN: DC state to F16 GGUF ===
"""Export a transformed DeepCompressor state as an unquantized GGUF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np

try:
    import torch
except ImportError:
    torch = None

_SCRIPTS = Path(__file__).resolve().parent
_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "gguf-py"))
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_REPO))

import gguf  # noqa: E402
from qserve_pack_from_dc import _gguf_head_counts, _load_state, build_gguf_overlay  # noqa: E402


def undo_online_hadamard(values: np.ndarray) -> np.ndarray:
    """Undo DeepCompressor's down-projection weight transform.

    The online hook applies ``L X R`` to activations. The saved weight uses
    the same transform, so recovering the hook-free weight requires
    ``L.T Y R.T``. The 12288-wide Qwen FFN uses a non-symmetric 12x12 left
    factor, so applying the forward transform twice is not an inverse.
    """
    from deepcompressor.utils.math import HadamardMatrix

    shape = values.shape
    width = shape[-1]
    rhs, lhs, lhs_k = HadamardMatrix.get(width, scale=True, dtype=torch.float32)
    tensor = torch.from_numpy(np.asarray(values, dtype=np.float32)).reshape(
        -1, lhs_k, width // lhs_k
    )
    tensor = tensor @ rhs.T
    if lhs_k > 1:
        tensor = lhs.T @ tensor
    return tensor.reshape(shape).numpy()


def copy_metadata(reader: gguf.GGUFReader, writer: gguf.GGUFWriter, source: str) -> None:
    replacements = {"general.file_type", "general.description"}
    for field in reader.fields.values():
        if (
            field.name == gguf.Keys.General.ARCHITECTURE
            or field.name.startswith("GGUF.")
            or field.name.startswith("qserve.")
            or field.name in replacements
        ):
            continue
        value_type = field.types[0]
        subtype = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=subtype)
    writer.add_key_value("general.file_type", 1, gguf.GGUFValueType.UINT32)
    writer.add_key_value(
        "general.description",
        f"F16 DeepCompressor transformed state ({source})",
        gguf.GGUFValueType.STRING,
    )
    writer.add_string("deepcompressor.source", source)
    writer.add_bool("deepcompressor.transformed_state", True)


def export(
    base_path: Path,
    state_path: Path,
    output_path: Path,
    source: str,
    *,
    undo_hadamard: bool,
) -> dict[str, object]:
    if output_path.exists():
        raise FileExistsError(output_path)

    state = _load_state(state_path)
    reader = gguf.GGUFReader(str(base_path))
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else "qwen35"
    n_head, n_kv_head = _gguf_head_counts(reader)
    # The target is F16. Retaining the full FP32 overlay doubles peak memory
    # for 35B-class models without changing the serialized values.
    overlay = build_gguf_overlay(
        state, n_head=n_head, n_kv_head=n_kv_head, output_dtype=np.float16
    )
    undone_names: list[str] = []
    if undo_hadamard:
        for name, values in list(overlay.items()):
            if name.endswith(
                (".ffn_down.weight", ".ffn_down_exps.weight", ".ffn_down_shexp.weight")
            ):
                overlay[name] = undo_online_hadamard(values)
                undone_names.append(name)

    base_names = {tensor.name for tensor in reader.tensors}
    missing = sorted(base_names - overlay.keys())
    extra = sorted(overlay.keys() - base_names)
    if missing:
        raise RuntimeError(f"{len(missing)} base tensors missing from DC state: {missing[:8]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(
        str(output_path), arch=arch, endianess=reader.endianess, use_temp_file=False
    )
    copy_metadata(reader, writer, source)

    planned: list[tuple[str, np.ndarray]] = []
    for tensor in reader.tensors:
        base = np.asarray(tensor.data)
        values = np.asarray(overlay[tensor.name])
        if values.size != base.size:
            raise ValueError(
                f"{tensor.name}: DC shape {values.shape} has {values.size} elements, "
                f"base shape {base.shape} has {base.size}"
            )
        values = values.reshape(base.shape)
        if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
            values = values.astype(np.float32, copy=False)
            tensor_type = gguf.GGMLQuantizationType.F32
        elif tensor.tensor_type == gguf.GGMLQuantizationType.F16:
            values = values.astype(np.float16, copy=False)
            tensor_type = gguf.GGMLQuantizationType.F16
        else:
            raise TypeError(
                f"{tensor.name}: expected F16/F32 base tensor, got {tensor.tensor_type.name}"
            )
        writer.add_tensor_info(
            tensor.name, values.shape, values.dtype, values.nbytes, tensor_type
        )
        planned.append((tensor.name, values))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for index, (name, values) in enumerate(planned, 1):
        writer.write_tensor_data(values)
        if index % 32 == 0 or index == len(planned):
            print(f"wrote {index}/{len(planned)} tensors ({name})", flush=True)
    writer.close()

    report: dict[str, object] = {
        "base": str(base_path),
        "state": str(state_path),
        "output": str(output_path),
        "source": source,
        "tensor_count": len(planned),
        "missing_count": len(missing),
        "extra_overlay_count": len(extra),
        "extra_overlay_preview": extra[:16],
        "online_hadamard_undone": undo_hadamard,
        "online_hadamard_undone_count": len(undone_names),
        "online_hadamard_undone_names": undone_names,
    }
    output_path.with_suffix(".export-report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--undo-online-hadamard", action="store_true")
    args = parser.parse_args()
    if torch is None:
        raise SystemExit("error: PyTorch is required to export DeepCompressor state")
    export(
        args.base,
        args.state,
        args.output,
        args.source,
        undo_hadamard=args.undo_online_hadamard,
    )


if __name__ == "__main__":
    main()
# === REEX_QOQ END ===
