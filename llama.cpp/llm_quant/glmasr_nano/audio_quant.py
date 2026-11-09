"""Explicit Q8/Q4 audio export and readback from a checked BF16 GGUF pair."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import gguf
import numpy as np
import torch

from llm_quant.gptq.q8_0_64 import dequantize_q8_0_64, unpack_q8_0_64
from llm_quant.gptq.q4_0_64 import dequantize_q4_0_64, quantize_q4_0_64, unpack_q4_0_64
from vision_quant.q8_0_64 import pack_q8_0_64

from .audio_quant_plan import AudioQuantPlan, AudioTensorPlan, PREFIX, require_digest
from .contract import pair_metadata_keys, sha256_file, validate_pair_metadata
from .verify import VerificationError, _BoundedGGUFReader, read_checked_gguf


@dataclass(frozen=True)
class AudioTensorDescription:
    role: str
    shape: tuple[int, ...]
    quantize: bool


def metadata_values(reader: gguf.GGUFReader) -> dict[str, Any]:
    return {key: field.contents() for key, field in reader.fields.items() if not key.startswith("GGUF.")}


def describe_audio_tensors(metadata: dict[str, Any]) -> dict[str, AudioTensorDescription]:
    """Derive the architecture inventory from its declared dimensions and layers."""
    def dimension(key: str) -> int:
        value = metadata.get(key)
        if type(value) is not int or not 0 < value < (1 << 31):
            raise ValueError(f"invalid audio architecture dimension: {key}")
        return value

    if metadata.get("general.architecture") != "clip" or metadata.get("clip.has_vision_encoder") is not False or metadata.get("clip.has_audio_encoder") is not True:
        raise ValueError("audio quant export requires a pure audio clip architecture")
    if metadata.get("clip.audio.projector_type") != "glmasr_nano" or metadata.get("reex.glmasr.audio.schema_version") != 1:
        raise ValueError("unsupported modern audio architecture/schema")
    hidden = dimension("clip.audio.embedding_length")
    intermediate = dimension("clip.audio.feed_forward_length")
    mel = dimension("clip.audio.num_mel_bins")
    layers = dimension("clip.audio.block_count")
    projector_in = dimension("reex.glmasr.audio.projector.input_dimension")
    projector_hidden = dimension("reex.glmasr.audio.projector.hidden_dimension")
    projector_out = dimension("reex.glmasr.audio.projector.output_dimension")
    result: dict[str, AudioTensorDescription] = {}

    def add(name: str, role: str, shape: tuple[int, ...], quantize: bool = False) -> None:
        result[name] = AudioTensorDescription(role, shape, quantize)

    for index, inputs in ((1, mel), (2, hidden)):
        add(f"a.conv1d.{index}.weight", "convolution", (3, inputs, hidden))
        add(f"a.conv1d.{index}.bias", "bias", (hidden,))
    for suffix in ("weight", "bias"):
        add(f"a.post_ln.{suffix}", "normalization" if suffix == "weight" else "bias", (hidden,))
    projections = (
        ("attn_q", "encoder_attention_query", hidden, hidden, True),
        ("attn_k", "encoder_attention_key", hidden, hidden, False),
        ("attn_v", "encoder_attention_value", hidden, hidden, True),
        ("attn_out", "encoder_attention_output", hidden, hidden, True),
        ("ffn_up", "encoder_mlp_up", hidden, intermediate, True),
        ("ffn_down", "encoder_mlp_down", intermediate, hidden, True),
    )
    for index in range(layers):
        for norm in ("ln1", "ln2"):
            add(f"a.blk.{index}.{norm}.weight", "normalization", (hidden,))
            add(f"a.blk.{index}.{norm}.bias", "bias", (hidden,))
        for name, role, inputs, outputs, bias in projections:
            add(f"a.blk.{index}.{name}.weight", role, (inputs, outputs), True)
            if bias:
                add(f"a.blk.{index}.{name}.bias", "bias", (outputs,))
    for index, inputs, outputs in ((1, projector_in, projector_hidden), (2, projector_hidden, projector_out)):
        add(f"mm.a.mlp.{index}.weight", "projector_linear", (inputs, outputs), True)
        add(f"mm.a.mlp.{index}.bias", "bias", (outputs,))
    return result


class _AudioGGUFReader(_BoundedGGUFReader):
    """Bound every physical type/block payload before the shared reader maps it."""

    def _build_tensors(self, start_offs: int, fields: list[Any]) -> None:
        ranges: list[tuple[int, int]] = []
        names: set[str] = set()
        for field in fields:
            if field.name in names:
                raise VerificationError(f"duplicate audio GGUF tensor: {field.name}")
            names.add(field.name)
            dims, raw_type, raw_offset = field.parts[3:6]
            shape = tuple(int(dim) for dim in dims)
            if not shape or len(shape) > 4 or any(dim <= 0 for dim in shape):
                raise VerificationError(f"invalid audio GGUF shape: {field.name}")
            try:
                tensor_type = gguf.GGMLQuantizationType(int(raw_type[0]))
                block, block_bytes = gguf.GGML_QUANT_SIZES[tensor_type]
            except (ValueError, KeyError) as exc:
                raise VerificationError(f"unsupported audio tensor type: {field.name}") from exc
            if tensor_type not in (gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q8_0_64,
                                   gguf.GGMLQuantizationType.Q4_0_64) or shape[0] % block:
                raise VerificationError(f"invalid audio type/block alignment: {field.name}")
            offset = int(raw_offset[0])
            begin = start_offs + offset
            end = begin + math.prod(shape) // block * block_bytes
            if offset % self.alignment or end > self.data.nbytes:
                raise VerificationError(f"unaligned or truncated audio tensor: {field.name}")
            ranges.append((begin, end))
        cursor = start_offs
        for begin, end in sorted(ranges):
            if begin < cursor:
                raise VerificationError("overlapping audio GGUF tensor payloads")
            if begin != (cursor + self.alignment - 1) // self.alignment * self.alignment:
                raise VerificationError("unaccounted gap in audio GGUF payloads")
            cursor = end
        if not ranges or self.data.nbytes not in (cursor, (cursor + self.alignment - 1) // self.alignment * self.alignment):
            raise VerificationError("unaccounted or missing audio GGUF payloads")
        gguf.GGUFReader._build_tensors(self, start_offs, fields)


def read_audio_gguf(path: Path) -> gguf.GGUFReader:
    try:
        if path.stat().st_size < 24:
            raise VerificationError("truncated audio GGUF header")
        reader = _AudioGGUFReader(path)
        if reader.endianess != gguf.GGUFEndian.LITTLE:
            raise VerificationError("audio Q64 requires little endian")
        return reader
    except (OSError, ValueError, KeyError, IndexError, OverflowError, UnicodeError) as exc:
        raise VerificationError(f"invalid audio GGUF {path}: {exc}") from exc


def _payload_hash(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _bf16_values(tensor: Any) -> torch.Tensor:
    bits = np.array(tensor.data.view("<u2"), copy=True)
    return torch.from_numpy(bits).view(torch.bfloat16).reshape(tuple(reversed(tuple(int(dim) for dim in tensor.shape))))


def reference_q8_payload(source_bits: np.ndarray) -> np.ndarray:
    """Independent NumPy readback reference; export uses the existing Torch packer."""
    bits = np.asarray(source_bits, dtype=np.uint16)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(values).all() or values.shape[-1] % 64:
        raise ValueError("reference requires finite block64 source values")
    groups = values.reshape(*values.shape[:-1], -1, 64)
    scales = np.max(np.abs(groups), axis=-1) / np.float32(127)
    scale_bits = scales.view(np.uint32)
    bf16_bits = ((scale_bits + np.uint32(0x7fff) + ((scale_bits >> 16) & 1)) >> 16).astype("<u2")
    tiny = (scales != 0) & (np.abs(scales) <= np.float32(1 / np.finfo(np.float32).max))
    inverse = np.zeros_like(scales)
    np.divide(np.float32(1), scales, out=inverse, where=(scales != 0) & ~tiny)
    projected = np.zeros_like(groups)
    np.multiply(groups, inverse[..., None], out=projected, where=~tiny[..., None])
    np.divide(groups, scales[..., None], out=projected, where=tiny[..., None])
    codes = np.copysign(np.floor(np.abs(projected) + np.float32(0.5)), projected).clip(-127, 127).astype(np.int8)
    packed = np.empty((*scales.shape, 66), dtype=np.uint8)
    packed[..., :2] = bf16_bits[..., None].view(np.uint8).reshape(*scales.shape, 2)
    packed[..., 2:] = codes.view(np.uint8)
    return packed.reshape(*values.shape[:-1], -1)


def reference_q4_payload(source_bits: np.ndarray) -> np.ndarray:
    """Independent NumPy basic Q4 oracle, including unrounded-scale code search."""
    bits = np.asarray(source_bits, dtype=np.uint16)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(values).all() or values.shape[-1] % 64:
        raise ValueError("reference requires finite block64 source values")
    groups = values.reshape(*values.shape[:-1], -1, 64)
    maximum = np.take_along_axis(groups, np.abs(groups).argmax(axis=-1)[..., None], axis=-1)[..., 0]
    scales = maximum / np.float32(-8)
    scale_bits = scales.view(np.uint32)
    bf16_bits = ((scale_bits + np.uint32(0x7fff) + ((scale_bits >> 16) & 1)) >> 16).astype("<u2")
    inverse = np.zeros_like(scales)
    np.divide(np.float32(1), scales, out=inverse, where=scales != 0)
    projected = groups * inverse[..., None]
    if not np.isfinite(projected).all():
        raise ValueError("reference Q4 reciprocal is outside finite F32 capacity")
    codes = np.rint(projected).clip(-8, 7).astype(np.int8).view(np.uint8)
    packed = np.empty((*scales.shape, 34), dtype=np.uint8)
    packed[..., :2] = bf16_bits[..., None].view(np.uint8).reshape(*scales.shape, 2)
    packed[..., 2:] = (codes[..., :32] & 15) | ((codes[..., 32:] & 15) << 4)
    return packed.reshape(*values.shape[:-1], -1)


def _check_source_pair(source_audio: Path, source_text: Path, audio_sha: str, text_sha: str) -> tuple[Any, Any]:
    for path, digest in ((source_audio, audio_sha), (source_text, text_sha)):
        require_digest(digest)
        if sha256_file(path) != digest:
            raise ValueError(f"source BF16 file SHA256 mismatch: {path}")
    audio, text = read_checked_gguf(source_audio), read_checked_gguf(source_text)
    audio_metadata, text_metadata = metadata_values(audio), metadata_values(text)
    validate_pair_metadata(text_metadata, audio_metadata)
    if audio_metadata.get("general.file_type") != int(gguf.LlamaFileType.MOSTLY_BF16) or audio_metadata.get("reex.glmasr.audio.weight_storage") != "BF16":
        raise ValueError("source audio does not declare the original BF16 artifact contract")
    if any(key.startswith((PREFIX, "reex.vision.quant.")) for key in audio_metadata):
        raise ValueError("audio quant export rejects prequantized or vision-plan sources")
    expected = describe_audio_tensors(audio_metadata)
    actual = {tensor.name: tensor for tensor in audio.tensors}
    if len(actual) != len(audio.tensors) or set(actual) != set(expected):
        raise ValueError("source BF16 audio tensor inventory mismatch")
    for name, description in expected.items():
        if tuple(actual[name].shape) != description.shape:
            raise ValueError(f"source BF16 audio shape mismatch: {name}")
        if description.quantize and description.shape[0] % 64:
            raise ValueError(f"source audio target Linear K is not block64-aligned: {name}")
    return audio, text


def _write_metadata(writer: Any, metadata: dict[str, Any]) -> None:
    for key, value in metadata.items():
        if type(value) is bool:
            writer.add_bool(key, value)
        elif type(value) is int:
            writer.add_uint32(key, value)
        elif isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, list):
            writer.add_key_value(key, value, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
        else:
            raise ValueError(f"unsupported audio metadata value: {key}")


def validate_quantized_pair(text: Any, audio: Any, plan: AudioQuantPlan) -> None:
    text_meta, audio_meta = metadata_values(text), metadata_values(audio)
    target = plan.target_type
    if audio_meta.get("reex.glmasr.storage_dtype") != target.lower() or audio_meta.get("reex.glmasr.source_storage_dtype") != "bf16":
        raise ValueError("quantized audio must declare actual storage and the BF16 source contract")
    if audio_meta.get("reex.glmasr.audio.weight_storage") != target + "+BF16" or audio_meta.get("general.file_type") != int(getattr(gguf.LlamaFileType, "MOSTLY_" + target)):
        raise ValueError("quantized audio file type/storage mismatch")
    common_source = {key: audio_meta[key] for key in pair_metadata_keys()}
    common_source["reex.glmasr.storage_dtype"] = audio_meta["reex.glmasr.source_storage_dtype"]
    validate_pair_metadata(text_meta, common_source)
    if sha256_file(Path(text.data.filename)) != plan.source_bf16_text_sha256:
        raise ValueError("quantized audio is bound to a different source BF16 text")


def verify_audio_export(source_audio: Path, source_text: Path, artifact: Path, *, expected_audio_sha256: str, expected_text_sha256: str) -> dict[str, Any]:
    source, text = _check_source_pair(source_audio, source_text, expected_audio_sha256, expected_text_sha256)
    actual = read_audio_gguf(artifact)
    plan = AudioQuantPlan.from_metadata(metadata_values(actual))
    if plan.source_bf16_audio_sha256 != expected_audio_sha256 or plan.source_bf16_text_sha256 != expected_text_sha256:
        raise ValueError("audio plan is bound to a different source BF16 pair")
    validate_quantized_pair(text, actual, plan)
    original_metadata, current_metadata = metadata_values(source), metadata_values(actual)
    changed_fields = {"general.file_type", "reex.glmasr.storage_dtype", "reex.glmasr.audio.weight_storage"}
    expected_keys = set(original_metadata) | set(plan.to_metadata()) | {"reex.glmasr.source_storage_dtype"}
    if set(current_metadata) != expected_keys:
        raise ValueError("audio artifact metadata field set differs from the source and declared plan")
    for key, value in original_metadata.items():
        if key not in changed_fields and (current_metadata[key] != value or actual.fields[key].types != source.fields[key].types):
            raise ValueError(f"audio source semantic metadata changed: {key}")
    for key, value in plan.to_metadata().items():
        expected_type = ([gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING] if isinstance(value, list) else
                         [gguf.GGUFValueType.BOOL] if type(value) is bool else
                         [gguf.GGUFValueType.UINT32] if type(value) is int else [gguf.GGUFValueType.STRING])
        if actual.fields[key].types != expected_type:
            raise ValueError(f"audio plan metadata type mismatch: {key}")
    for key in changed_fields | {"reex.glmasr.source_storage_dtype"}:
        expected_type = [gguf.GGUFValueType.UINT32 if key == "general.file_type" else gguf.GGUFValueType.STRING]
        if actual.fields[key].types != expected_type:
            raise ValueError(f"audio artifact metadata type mismatch: {key}")
    descriptions = describe_audio_tensors(metadata_values(actual))
    source_tensors = {tensor.name: tensor for tensor in source.tensors}
    tensors = {tensor.name: tensor for tensor in actual.tensors}
    if set(tensors) != set(descriptions) or set(tensors) != {entry.name for entry in plan.tensors}:
        raise ValueError("audio artifact, architecture and complete plan inventory differ")
    results = []
    for entry in plan.tensors:
        tensor, original, description = tensors[entry.name], source_tensors[entry.name], descriptions[entry.name]
        if entry.role != description.role or entry.target_type != (plan.target_type if description.quantize else "BF16"):
            raise ValueError(f"audio plan semantic role/type mismatch: {entry.name}")
        if tuple(tensor.shape) != entry.stored_shape or entry.logical_shape != description.shape:
            raise ValueError(f"audio plan physical/logical shape mismatch: {entry.name}")
        if tensor.tensor_type.name != entry.target_type or tensor.n_bytes != entry.payload_bytes:
            raise ValueError(f"audio plan physical type/payload length mismatch: {entry.name}")
        if _payload_hash(original.data) != entry.source_payload_sha256 or _payload_hash(tensor.data) != entry.payload_sha256:
            raise ValueError(f"audio plan payload hash mismatch: {entry.name}")
        if description.quantize:
            q8 = plan.target_type == "Q8_0_64"
            reference = reference_q8_payload if q8 else reference_q4_payload
            unpack = unpack_q8_0_64 if q8 else unpack_q4_0_64
            dequantize = dequantize_q8_0_64 if q8 else dequantize_q4_0_64
            expected = reference(original.data.view("<u2"))
            if not np.array_equal(tensor.data, expected):
                raise ValueError(f"independent BF16-scale {plan.target_type} payload comparison failed: {entry.name}")
            packed = torch.from_numpy(np.array(tensor.data, copy=True))
            codes, scales = unpack(packed, scale_dtype="bf16")
            dequant = dequantize(codes, scales, scale_dtype="bf16")
            values = _bf16_values(original).to(torch.float32)
            error = (dequant - values).to(torch.float64)
            stats = {"max_abs_error": error.abs().max().item(), "mean_abs_error": error.abs().mean().item(),
                     "mean_squared_error": error.square().mean().item(),
                     "source_squared_norm": values.to(torch.float64).square().sum().item(),
                     "error_squared_norm": error.square().sum().item(), "elements": values.numel()}
        else:
            if not np.array_equal(tensor.data, original.data):
                raise ValueError(f"retained BF16 payload changed: {entry.name}")
            stats = {"exact_source_match": True}
        results.append(entry.to_dict() | stats | {"payload_offset": tensor.data_offset, "independent_payload_match": True})
    return {"schema": "reex-audio-" + ("q8" if plan.mode == "w8a8" else "q4") + "-export-verification-v1", "status": "passed",
            "scope": ("M5" if plan.mode == "w8a8" else "M7") + " format, direct-source identity and pack correctness; ASR quality unverified",
            "plan_sha256": plan.digest, "tensor_count": len(plan.tensors),
            "dtype_counts": dict(Counter(entry.target_type for entry in plan.tensors)),
            "source_audio": {"path": str(source_audio.resolve()), "sha256": expected_audio_sha256},
            "source_text": {"path": str(source_text.resolve()), "sha256": expected_text_sha256},
            "artifact": {"path": str(artifact.resolve()), "bytes": artifact.stat().st_size, "sha256": sha256_file(artifact)},
            "checks": {"complete_inventory": True, "actual_type_shape_payload": True, "direct_bf16_source": True,
                       "independent_numpy_pack_reference": True, "bf16_retained_exact": True, "source_pair": True},
            "tensors": results}


def _json_exclusive(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True)
        stream.write("\n")


def _imported_sources() -> list[dict[str, Any]]:
    records: dict[Path, dict[str, Any]] = {}
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name is not None and (path := Path(name).resolve()).is_file():
            records.setdefault(path, {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return [records[path] for path in sorted(records)]


def export_audio_quantized(source_audio: Path, source_text: Path, output_dir: Path, *, expected_audio_sha256: str,
                           expected_text_sha256: str, quantization: str = "q8_0_64") -> dict[str, Any]:
    if quantization not in ("q8_0_64", "q4_0_64"):
        raise ValueError("unsupported explicit audio quantization strategy")
    target_type = getattr(gguf.GGMLQuantizationType, quantization.upper())
    audio, _ = _check_source_pair(source_audio, source_text, expected_audio_sha256, expected_text_sha256)
    descriptions = describe_audio_tensors(metadata_values(audio))
    output_dir.mkdir(parents=True, exist_ok=False)
    destination = output_dir / ("glm-asr-nano-audio-" + quantization + ".gguf")
    temporary = destination.with_suffix(".gguf.partial")
    writer = gguf.GGUFWriter(temporary, "clip", use_temp_file=True)
    for key, field in audio.fields.items():
        if key.startswith("GGUF.") or key in {"general.architecture", "general.file_type", "reex.glmasr.storage_dtype", "reex.glmasr.audio.weight_storage"}:
            continue
        writer.add_key_value(key, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
    entries = []
    for tensor in sorted(audio.tensors, key=lambda value: value.name):
        description = descriptions[tensor.name]
        if description.quantize:
            values = _bf16_values(tensor)
            payload = (pack_q8_0_64(values, scale_dtype="bf16") if quantization == "q8_0_64" else
                       quantize_q4_0_64(values, scale_dtype="bf16").packed).cpu().numpy()
            tensor_type = target_type
        else:
            payload = tensor.data
            tensor_type = gguf.GGMLQuantizationType.BF16
        entry = AudioTensorPlan(tensor.name, description.role, "BF16", tensor_type.name, description.shape, description.shape,
                                "target-linear" if description.quantize else description.role, _payload_hash(tensor.data), _payload_hash(payload))
        entries.append(entry)
        writer.add_tensor(tensor.name, payload, raw_dtype=tensor_type)
    plan = AudioQuantPlan(expected_audio_sha256, expected_text_sha256, tuple(entries),
                          mode="w8a8" if quantization == "q8_0_64" else "w4a8")
    _write_metadata(writer, plan.to_metadata() | {
        "general.file_type": int(getattr(gguf.LlamaFileType, "MOSTLY_" + target_type.name)),
        "reex.glmasr.storage_dtype": quantization, "reex.glmasr.source_storage_dtype": "bf16",
        "reex.glmasr.audio.weight_storage": target_type.name + "+BF16",
    })
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    temporary.rename(destination)
    _json_exclusive(output_dir / "plan.json", {"schema": plan.schema, "plan_sha256": plan.digest,
                                              "metadata": plan.to_metadata(), "tensors": [entry.to_dict() for entry in plan.tensors]})
    report = verify_audio_export(source_audio, source_text, destination, expected_audio_sha256=expected_audio_sha256, expected_text_sha256=expected_text_sha256)
    _json_exclusive(output_dir / "verification.json", report)
    _json_exclusive(output_dir / "imported-python-modules.json", _imported_sources())
    return report


def export_audio_q8(source_audio: Path, source_text: Path, output_dir: Path, *, expected_audio_sha256: str, expected_text_sha256: str) -> dict[str, Any]:
    return export_audio_quantized(source_audio, source_text, output_dir, expected_audio_sha256=expected_audio_sha256,
                                  expected_text_sha256=expected_text_sha256)


def export_audio_q4(source_audio: Path, source_text: Path, output_dir: Path, *, expected_audio_sha256: str, expected_text_sha256: str) -> dict[str, Any]:
    return export_audio_quantized(source_audio, source_text, output_dir, expected_audio_sha256=expected_audio_sha256,
                                  expected_text_sha256=expected_text_sha256, quantization="q4_0_64")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audio", type=Path, required=True)
    parser.add_argument("--source-text", type=Path, required=True)
    parser.add_argument("--source-audio-sha256", required=True)
    parser.add_argument("--source-text-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quantization", choices=("q8_0_64", "q4_0_64"), default="q8_0_64")
    parser.add_argument("--verify-artifact", type=Path, help="read an existing Q64 artifact and write a fresh verification record")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.threads <= 0:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        if args.verify_artifact is None:
            report = export_audio_quantized(args.source_audio, args.source_text, args.output_dir,
                                            expected_audio_sha256=args.source_audio_sha256, expected_text_sha256=args.source_text_sha256,
                                            quantization=args.quantization)
        else:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            report = verify_audio_export(args.source_audio, args.source_text, args.verify_artifact,
                                         expected_audio_sha256=args.source_audio_sha256, expected_text_sha256=args.source_text_sha256)
            _json_exclusive(args.output_dir / "verification.json", report)
            _json_exclusive(args.output_dir / "imported-python-modules.json", _imported_sources())
    except (ValueError, OSError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), flush=True)
        return 1
    print(json.dumps({key: report[key] for key in ("status", "plan_sha256", "tensor_count", "dtype_counts", "artifact")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
