"""Complete, source-bound audio precision plans, separate from vision plans."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re
from typing import Any


PREFIX = "reex.audio.quant."
HEADER = "reex-audio-quant-plan-v1\n"
POLICY = {
    "schema_version": 1,
    "modality": "audio",
    "mode": "w8a8",
    "block_size": 64,
    "scale_dtype": "bf16",
    "fallback_dtype": "bf16",
    "pad": False,
    "weight_quantization": "basic-quantization",
}
Q4_POLICY = POLICY | {"schema_version": 2, "mode": "w4a8"}
VO_ROTATION = "head-vo-h64-bias-v1"
LEARNED_VO_ROTATION = "head-vo-learned-bias-v1"
GPTQ_FIELDS = ("calibration_sha256", "rotation")
GLOBAL_ORDER = (
    "modality", "mode", "block_size", "scale_dtype", "fallback_dtype", "pad",
    "weight_quantization", "source_bf16_audio_sha256", "source_bf16_text_sha256",
)
ARRAY_FIELDS = (
    "tensor_names", "tensor_roles", "source_types", "tensor_types", "logical_shapes",
    "stored_shapes", "reasons", "source_payload_sha256", "payload_sha256",
)
TARGET_ROLES = {
    "encoder_attention_query", "encoder_attention_key", "encoder_attention_value",
    "encoder_attention_output", "encoder_mlp_up", "encoder_mlp_down", "projector_linear",
}
RETAINED_ROLES = {"convolution", "normalization", "bias"}


def require_digest(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected lowercase SHA256")
    return value


def shape_text(shape: tuple[int, ...]) -> str:
    if not shape or len(shape) > 4 or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError("audio tensor shape must contain one to four positive integers")
    return ",".join(str(dim) for dim in shape)


def parse_shape(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*){0,3}", value) is None:
        raise ValueError("invalid canonical audio tensor shape")
    shape = tuple(int(dim) for dim in value.split(","))
    if math.prod(shape) > (1 << 63) - 1:
        raise ValueError("audio tensor shape overflows the supported byte range")
    return shape


@dataclass(frozen=True)
class AudioTensorPlan:
    name: str
    role: str
    source_type: str
    target_type: str
    logical_shape: tuple[int, ...]
    stored_shape: tuple[int, ...]
    reason: str
    source_payload_sha256: str
    payload_sha256: str

    def __post_init__(self) -> None:
        if not self.name or any(not 32 <= ord(char) < 127 for char in self.name):
            raise ValueError("invalid audio plan tensor name")
        if self.source_type != "BF16":
            raise ValueError("audio quantization requires direct BF16 sources")
        shape_text(self.logical_shape)
        parse_shape(shape_text(self.stored_shape))
        if self.logical_shape != self.stored_shape:
            raise ValueError("audio v1 plan does not permit padding or shape changes")
        if self.target_type in ("Q8_0_64", "Q4_0_64"):
            if self.role not in TARGET_ROLES or self.reason != "target-linear":
                raise ValueError("Q64 audio tensor must be a declared target Linear")
            if len(self.stored_shape) != 2 or self.stored_shape[0] % 64 or self.stored_shape[1] <= 1:
                raise ValueError("audio target Linear requires rank two and block64-aligned K")
        elif self.target_type == "BF16":
            if self.role not in RETAINED_ROLES or self.reason != self.role:
                raise ValueError("BF16 audio retention must have an explicit semantic reason")
            if self.source_payload_sha256 != self.payload_sha256:
                raise ValueError("retained BF16 payload must equal its direct source")
            if (self.role == "convolution" and len(self.stored_shape) < 3) or (self.role != "convolution" and len(self.stored_shape) != 1):
                raise ValueError("audio retention role does not match its tensor rank")
        else:
            raise ValueError("unsupported audio plan tensor type")
        require_digest(self.source_payload_sha256)
        require_digest(self.payload_sha256)

    @property
    def payload_bytes(self) -> int:
        elements = math.prod(self.stored_shape)
        block_bytes = {"Q8_0_64": 66, "Q4_0_64": 34}.get(self.target_type)
        return elements // 64 * block_bytes if block_bytes is not None else elements * 2

    def canonical_fields(self) -> tuple[str, ...]:
        return (
            self.name, self.role, self.source_type, self.target_type,
            shape_text(self.logical_shape), shape_text(self.stored_shape), self.reason,
            self.source_payload_sha256, self.payload_sha256,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "logical_shape_order": "ggml", "source_dtype": self.source_type,
            "target_dtype": self.target_type, "block_size": 64 if self.target_type != "BF16" else 0,
            "scale_dtype": "bf16" if self.target_type != "BF16" else "none",
            "payload_bytes": self.payload_bytes,
        }


@dataclass(frozen=True)
class AudioQuantPlan:
    source_bf16_audio_sha256: str
    source_bf16_text_sha256: str
    tensors: tuple[AudioTensorPlan, ...]
    mode: str = "w8a8"
    calibration_sha256: str | None = None
    rotation: str = "none"

    def __post_init__(self) -> None:
        require_digest(self.source_bf16_audio_sha256)
        require_digest(self.source_bf16_text_sha256)
        if self.calibration_sha256 is not None:
            require_digest(self.calibration_sha256)
        if self.rotation != "none" and (self.calibration_sha256 is None or
                                        self.rotation not in (VO_ROTATION, LEARNED_VO_ROTATION)):
            raise ValueError("unsupported audio rotation policy")
        names = [tensor.name for tensor in self.tensors]
        if not names or names != sorted(set(names)):
            raise ValueError("audio plan requires nonempty, sorted, unique tensor names")
        target_type = self.target_type
        if not any(tensor.target_type == target_type for tensor in self.tensors):
            raise ValueError("audio quant plan must select target Linear weights")
        if any(tensor.target_type not in (target_type, "BF16") for tensor in self.tensors):
            raise ValueError("audio quant policy does not permit mixed target formats")

    @property
    def target_type(self) -> str:
        if self.mode not in ("w8a8", "w4a8"):
            raise ValueError("unsupported audio quant mode")
        return "Q8_0_64" if self.mode == "w8a8" else "Q4_0_64"

    @property
    def policy(self) -> dict[str, Any]:
        if self.calibration_sha256 is not None:
            return POLICY | {
                "schema_version": 3, "mode": self.mode, "weight_quantization": "gptq",
                "calibration_sha256": self.calibration_sha256, "rotation": self.rotation,
            }
        return POLICY if self.mode == "w8a8" else Q4_POLICY

    @property
    def schema(self) -> str:
        return f"reex-audio-quant-plan-v{self.policy['schema_version']}"

    def canonical_bytes(self) -> bytes:
        globals_ = self.policy | {
            "source_bf16_audio_sha256": self.source_bf16_audio_sha256,
            "source_bf16_text_sha256": self.source_bf16_text_sha256,
        }
        order = GLOBAL_ORDER + (GPTQ_FIELDS if self.calibration_sha256 is not None else ())
        lines = [str(int(globals_[key])) if type(globals_[key]) is bool else str(globals_[key]) for key in order]
        lines.extend("\t".join(tensor.canonical_fields()) for tensor in self.tensors)
        return (self.schema + "\n" + "\n".join(lines) + "\n").encode("ascii")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        values = self.policy | {
            "source_bf16_audio_sha256": self.source_bf16_audio_sha256,
            "source_bf16_text_sha256": self.source_bf16_text_sha256,
            "plan_sha256": self.digest,
        }
        values.update({key: [tensor.canonical_fields()[index] for tensor in self.tensors] for index, key in enumerate(ARRAY_FIELDS)})
        return {PREFIX + key: value for key, value in values.items()}

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> AudioQuantPlan:
        expected = set(POLICY) | set(ARRAY_FIELDS) | {"source_bf16_audio_sha256", "source_bf16_text_sha256", "plan_sha256"}
        values = {key[len(PREFIX):]: value for key, value in metadata.items() if key.startswith(PREFIX)}
        gptq = values.get("schema_version") == 3
        if gptq:
            expected.update(GPTQ_FIELDS)
        if set(values) != expected:
            raise ValueError("audio plan metadata field set mismatch")
        calibration = require_digest(values["calibration_sha256"]) if gptq else None
        arrays = [values[key] for key in ARRAY_FIELDS]
        if any(not isinstance(array, list) for array in arrays) or len({len(array) for array in arrays}) != 1:
            raise ValueError("audio plan metadata arrays have different lengths or types")
        tensors = tuple(AudioTensorPlan(name, role, source, target, parse_shape(logical), parse_shape(stored), reason, source_sha, sha)
                        for name, role, source, target, logical, stored, reason, source_sha, sha in zip(*arrays))
        plan = cls(values["source_bf16_audio_sha256"], values["source_bf16_text_sha256"], tensors, mode=values["mode"],
                   calibration_sha256=calibration, rotation=values.get("rotation", "none"))
        for key, expected_value in plan.policy.items():
            if type(values[key]) is not type(expected_value) or values[key] != expected_value:
                raise ValueError(f"incompatible audio quant policy: {key}")
        if values["plan_sha256"] != plan.digest:
            raise ValueError("audio plan digest mismatch")
        return plan
