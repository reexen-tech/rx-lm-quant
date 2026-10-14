"""Description-driven precision plans for vision quantization artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


PLAN_SCHEMA_VERSION = 1
VISION_QUANT_MODES = {"w8a8", "w8w4a8"}
VISION_SCALE_DTYPES = {"fp16", "bf16"}
VISION_FALLBACK_DTYPES = {"f16", "bf16", "f32"}
VISION_WEIGHT_QUANTIZATIONS = {"basic-quantization", "ptq4vit", "gptq"}
VISION_STORAGE_TYPES = {"Q8_0_64", "Q4_0_64", "F16", "BF16", "F32"}

PLAN_METADATA_PREFIX = "reex.vision.quant"


@dataclass(frozen=True)
class VisionQuantPolicy:
    mode: str
    scale_dtype: str
    fallback_dtype: str
    pad: bool
    weight_quantization: str
    block_size: int = 64

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in VISION_QUANT_MODES:
            raise ValueError(f"unsupported vision quant mode: {self.mode!r}")
        if (
            not isinstance(self.scale_dtype, str)
            or self.scale_dtype not in VISION_SCALE_DTYPES
        ):
            raise ValueError(
                f"unsupported vision scale dtype: {self.scale_dtype!r}"
            )
        if (
            not isinstance(self.fallback_dtype, str)
            or self.fallback_dtype not in VISION_FALLBACK_DTYPES
        ):
            raise ValueError(
                f"unsupported vision fallback dtype: {self.fallback_dtype!r}"
            )
        if (
            not isinstance(self.weight_quantization, str)
            or self.weight_quantization not in VISION_WEIGHT_QUANTIZATIONS
        ):
            raise ValueError(
                "unsupported vision weight quantization: "
                f"{self.weight_quantization!r}"
            )
        if type(self.pad) is not bool:
            raise ValueError("vision quant pad must be a bool")
        if type(self.block_size) is not int or self.block_size != 64:
            raise ValueError("vision quant block size must be 64")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> VisionQuantPolicy:
        expected = {
            "mode",
            "scale_dtype",
            "fallback_dtype",
            "pad",
            "weight_quantization",
            "block_size",
        }
        if set(value) != expected:
            raise ValueError(
                "vision quant policy fields mismatch: "
                f"expected={sorted(expected)} got={sorted(value)}"
            )
        return cls(**value)


@dataclass(frozen=True)
class VisionTensorPlan:
    name: str
    role: str
    storage_type: str
    logical_input_dim: int
    stored_input_dim: int

    def validate(self, policy: VisionQuantPolicy) -> None:
        if not self.name:
            raise ValueError("vision tensor plan name must not be empty")
        if not self.role:
            raise ValueError(f"vision tensor plan role must not be empty: {self.name}")
        if self.storage_type not in VISION_STORAGE_TYPES:
            raise ValueError(
                f"unsupported vision tensor storage type for {self.name}: "
                f"{self.storage_type!r}"
            )
        if self.logical_input_dim < 0 or self.stored_input_dim < 0:
            raise ValueError(f"negative vision tensor input dimension: {self.name}")
        if (self.logical_input_dim == 0) != (self.stored_input_dim == 0):
            raise ValueError(f"partial vision tensor input dimensions: {self.name}")
        quantized = self.storage_type in {"Q8_0_64", "Q4_0_64"}
        fallback_type = policy.fallback_dtype.upper()
        if self.storage_type == "Q4_0_64" and policy.mode == "w8a8":
            raise ValueError(f"Q4 tensor is not allowed in w8a8 mode: {self.name}")
        if not quantized and self.storage_type != fallback_type:
            raise ValueError(
                f"vision tensor fallback type mismatch for {self.name}: "
                f"{self.storage_type} != {fallback_type}"
            )
        if quantized and (
            self.stored_input_dim == 0
            or self.stored_input_dim % policy.block_size
        ):
            raise ValueError(
                f"quantized vision tensor is not block aligned: {self.name}"
            )
        if self.stored_input_dim < self.logical_input_dim:
            raise ValueError(f"vision tensor stored input shrinks data: {self.name}")
        if self.stored_input_dim > self.logical_input_dim:
            if not policy.pad:
                raise ValueError(
                    f"vision tensor padding is disabled by policy: {self.name}"
                )
            if not quantized:
                raise ValueError(
                    f"only quantized vision Linear weights may be padded: {self.name}"
                )
            if self.stored_input_dim % policy.block_size:
                raise ValueError(
                    f"padded vision tensor is not block aligned: {self.name}"
                )


@dataclass(frozen=True)
class ResolvedVisionQuantPlan:
    policy: VisionQuantPolicy
    tensors: tuple[VisionTensorPlan, ...]

    def __post_init__(self) -> None:
        names = [tensor.name for tensor in self.tensors]
        if not names:
            raise ValueError("vision quant plan must contain at least one tensor")
        if names != sorted(names):
            raise ValueError("vision quant plan tensors must be sorted by name")
        if len(names) != len(set(names)):
            raise ValueError("vision quant plan tensor names must be unique")
        for tensor in self.tensors:
            tensor.validate(self.policy)

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "schema_version": PLAN_SCHEMA_VERSION,
            "policy": self.policy.to_dict(),
            "tensors": [asdict(tensor) for tensor in self.tensors],
        }

    @property
    def digest(self) -> str:
        encoded = json.dumps(
            self._digest_payload(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        prefix = PLAN_METADATA_PREFIX
        return {
            f"{prefix}.schema_version": PLAN_SCHEMA_VERSION,
            f"{prefix}.mode": self.policy.mode,
            f"{prefix}.block_size": self.policy.block_size,
            f"{prefix}.scale_dtype": self.policy.scale_dtype,
            f"{prefix}.fallback_dtype": self.policy.fallback_dtype,
            f"{prefix}.pad": self.policy.pad,
            f"{prefix}.weight_quantization": self.policy.weight_quantization,
            f"{prefix}.tensor_names": [tensor.name for tensor in self.tensors],
            f"{prefix}.tensor_roles": [tensor.role for tensor in self.tensors],
            f"{prefix}.tensor_types": [
                tensor.storage_type for tensor in self.tensors
            ],
            f"{prefix}.logical_input_dims": [
                tensor.logical_input_dim for tensor in self.tensors
            ],
            f"{prefix}.stored_input_dims": [
                tensor.stored_input_dim for tensor in self.tensors
            ],
            f"{prefix}.plan_sha256": self.digest,
        }

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> ResolvedVisionQuantPlan:
        prefix = PLAN_METADATA_PREFIX
        if metadata.get(f"{prefix}.schema_version") != PLAN_SCHEMA_VERSION:
            raise ValueError("unsupported vision quant plan schema")
        policy = VisionQuantPolicy(
            mode=metadata[f"{prefix}.mode"],
            block_size=metadata[f"{prefix}.block_size"],
            scale_dtype=metadata[f"{prefix}.scale_dtype"],
            fallback_dtype=metadata[f"{prefix}.fallback_dtype"],
            pad=metadata[f"{prefix}.pad"],
            weight_quantization=metadata[f"{prefix}.weight_quantization"],
        )
        arrays = [
            metadata[f"{prefix}.tensor_names"],
            metadata[f"{prefix}.tensor_roles"],
            metadata[f"{prefix}.tensor_types"],
            metadata[f"{prefix}.logical_input_dims"],
            metadata[f"{prefix}.stored_input_dims"],
        ]
        lengths = {len(values) for values in arrays}
        if len(lengths) != 1:
            raise ValueError("vision quant plan metadata arrays have different lengths")
        tensors = tuple(
            VisionTensorPlan(name, role, storage_type, logical_dim, stored_dim)
            for name, role, storage_type, logical_dim, stored_dim in zip(*arrays)
        )
        plan = cls(policy=policy, tensors=tensors)
        if metadata.get(f"{prefix}.plan_sha256") != plan.digest:
            raise ValueError("vision quant plan digest mismatch")
        return plan
