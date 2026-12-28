"""Read-only GLM-ASR audio tensor and Q64 block verification."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import gguf
import numpy as np

from .audio_quant_plan import AudioQuantPlan, PREFIX
from .verify import VerificationError, _BoundedGGUFReader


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
        raise ValueError("audio verification requires a pure audio clip architecture")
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


def reference_q8_payload(source_bits: np.ndarray) -> np.ndarray:
    """Independent NumPy reference for the BF16-scale Q8 block."""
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


def verify_audio_weights(source_audio: Path, artifact: Path) -> dict[str, int]:
    """Check actual types and every block against the BF16 source, including retained bytes."""
    source, current = read_audio_gguf(source_audio), read_audio_gguf(artifact)
    meta = metadata_values(current)
    original_meta = metadata_values(source)
    if original_meta.get("reex.glmasr.storage_dtype") != "bf16":
        raise ValueError("expected a BF16 audio source")
    target = meta.get("reex.glmasr.storage_dtype", "").upper()
    oracles = {"Q8_0_64": reference_q8_payload, "Q4_0_64": reference_q4_payload}
    if target not in oracles or meta.get("general.file_type") != int(gguf.LlamaFileType["MOSTLY_" + target]):
        raise ValueError("unsupported audio storage or file type")
    if meta.get("reex.glmasr.source_storage_dtype") != "bf16" or meta.get("reex.glmasr.audio.weight_storage") != target + "+BF16":
        raise ValueError("audio storage declarations disagree")
    for key in ("reex.glmasr.source_sha256", "reex.glmasr.pair_id"):
        if meta[key] != original_meta[key]:
            raise ValueError(f"mismatched source field: {key}")
    plan = AudioQuantPlan.from_metadata(meta) if any(key.startswith(PREFIX) for key in meta) else None
    legacy = plan is not None and plan.calibration_sha256 is None
    if meta.get("reex.glmasr.audio.weight_quantization") != ("gptq" if plan and not legacy else None):
        raise ValueError("audio GPTQ marker disagrees with the calibrated plan")
    if plan and plan.target_type != target:
        raise ValueError("audio plan disagrees with storage")
    if not legacy or "reex.glmasr.quant.scale_dtype" in meta:
        if meta.get("reex.glmasr.quant.scale_dtype") != "bf16":
            raise ValueError("unsupported audio scale dtype")
    if not legacy or "reex.glmasr.audio.payload_sha256" in meta:
        actual = hashlib.sha256(memoryview(current.data)[current.data_offset:]).hexdigest()
        if meta.get("reex.glmasr.audio.payload_sha256") != actual:
            raise ValueError("audio payload SHA256 mismatch")
    inventory = describe_audio_tensors(original_meta)
    originals = {t.name: t for t in source.tensors}
    calibrated = {t.name: t for t in plan.tensors} if plan and not legacy else {}
    if calibrated:
        from .contract import sha256_file
        if set(calibrated) != set(inventory) or sha256_file(source_audio) != plan.source_bf16_audio_sha256:
            raise ValueError("GPTQ plan does not match source audio")
    if set(inventory) != set(originals) or set(inventory) != {t.name for t in current.tensors}:
        raise ValueError("audio tensor inventory mismatch")
    counts = {target: 0, "BF16": 0}
    for tensor in current.tensors:
        spec = inventory[tensor.name]
        original = originals[tensor.name]
        expected = target if spec.quantize else "BF16"
        if tensor.tensor_type.name != expected or original.tensor_type.name != "BF16":
            raise ValueError(f"audio tensor type mismatch: {tensor.name}")
        if tuple(tensor.shape) != spec.shape or tuple(original.shape) != spec.shape:
            raise ValueError(f"audio tensor shape mismatch: {tensor.name}")
        if calibrated:
            record = calibrated[tensor.name]
            if (record.role != spec.role or record.target_type != expected or record.stored_shape != spec.shape
                    or record.source_payload_sha256 != hashlib.sha256(memoryview(original.data)).hexdigest()
                    or record.payload_sha256 != hashlib.sha256(memoryview(tensor.data)).hexdigest()):
                raise ValueError(f"GPTQ tensor record mismatch: {tensor.name}")
        if spec.quantize and calibrated:
            # GPTQ codes depend on the calibrated Hessian. Check the full emitted
            # payload and scales here, not a nearest-rounding oracle.
            blocks = tensor.data.reshape(-1, 34 if target == "Q4_0_64" else 66)
            if ((blocks[:, 1] & 127 == 127) & (blocks[:, 0] >= 128)).any():
                raise ValueError(f"nonfinite GPTQ scale: {tensor.name}")
        elif spec.quantize:
            bits = original.data.view("<u2").reshape(-1, spec.shape[0])
            packed = tensor.data.reshape(len(bits), -1)
            for start in range(0, len(bits), 128):
                if not np.array_equal(oracles[target](bits[start:start + 128]), packed[start:start + 128]):
                    raise ValueError(f"audio Q64 block mismatch: {tensor.name}, rows {start}:{start + 128}")
        elif not np.array_equal(original.data, tensor.data):
            raise ValueError(f"retained BF16 payload changed: {tensor.name}")
        counts[expected] += 1
    return counts
