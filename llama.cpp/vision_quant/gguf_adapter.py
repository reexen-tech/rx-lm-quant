"""Isolated vision-sidecar overlay for the HF-to-GGUF converter."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from llm_quant.gptq.q4_0_64 import pack_q4_0_64 as pack_q4_0_64_codes

from llm_quant.artifacts import build_source_signature, canonical_digest

from .q4_0_64 import fake_quantize_q4_0_64
from .q8_0_64 import fake_quantize_q8_0_64, pack_q8_0_64
from .plan import VisionQuantPolicy
from .sidecar import FORMAT_VISION_QUANT_PLAN, VisionSidecar, load_vision_sidecar

logger = logging.getLogger("hf-to-gguf")


class VisionQuantGGUFAdapter:
    def __init__(self, sidecar: VisionSidecar) -> None:
        self.sidecar = sidecar
        self._remaining = set(sidecar.weights)
        fmt = sidecar.manifest["format"]
        if fmt != FORMAT_VISION_QUANT_PLAN:
            raise ValueError(
                f"vision sidecar format {fmt!r} is not supported for GGUF export; "
                f"recalibrate with {FORMAT_VISION_QUANT_PLAN}"
            )
        self.policy = VisionQuantPolicy.from_dict(
            sidecar.manifest.get("vision_policy", {})
        )
        self.source_plan = sidecar.manifest["source_tensor_plan"]
        self._remaining_plan = set(self.source_plan)
        self.scale_dtype = self.policy.scale_dtype
        self.expected_outtype = "q8_0_64"

    @classmethod
    def load(
        cls,
        path: str | Path | None,
        model_dir: str | Path,
        *,
        expected_outtype: str | None = None,
    ) -> VisionQuantGGUFAdapter | None:
        if path is None:
            return None
        sidecar = load_vision_sidecar(path)
        actual_signature = build_source_signature(model_dir)
        if canonical_digest(actual_signature) != sidecar.manifest["source_digest"]:
            raise ValueError(
                "vision sidecar source checkpoint does not match converter input"
            )
        adapter = cls(sidecar)
        if expected_outtype is not None:
            adapter.require_outtype(expected_outtype)
        logger.info(
            "Loaded %d calibrated vision tensors from %s",
            len(sidecar.weights),
            sidecar.path,
        )
        return adapter

    def require_outtype(self, outtype: str) -> None:
        if outtype != self.expected_outtype:
            raise ValueError(
                f"vision sidecar format {self.sidecar.manifest['format']} "
                f"requires --outtype {self.expected_outtype}, got {outtype}"
            )

    def plan_entry(self, source_name: str) -> dict[str, object] | None:
        candidates = [source_name]
        if source_name.startswith("visual."):
            candidates.append(f"model.{source_name}")
        elif source_name.startswith("model.visual."):
            candidates.append(source_name.removeprefix("model."))
        plan_name = next(
            (candidate for candidate in candidates if candidate in self.source_plan),
            None,
        )
        if plan_name is None:
            return None
        self._remaining_plan.discard(plan_name)
        return self.source_plan[plan_name]

    def _resolve_sidecar_name(self, source_name: str) -> str | None:
        if source_name in self.sidecar.weights:
            return source_name
        if source_name.startswith("visual."):
            canonical = f"model.{source_name}"
            if canonical in self.sidecar.weights:
                return canonical
        if source_name.startswith("model.visual."):
            converter_name = source_name.removeprefix("model.")
            if converter_name in self.sidecar.weights:
                return converter_name
        return None

    def replace_if_present(
        self, source_name: str, source_weight: torch.Tensor
    ) -> torch.Tensor:
        sidecar_name = self._resolve_sidecar_name(source_name)
        if sidecar_name is None:
            return source_weight
        replacement = self.sidecar.weights[sidecar_name]
        plan_entry = self.source_plan[sidecar_name]
        expected_logical_shape = tuple(plan_entry["logical_shape"])
        if tuple(source_weight.shape) not in {
            expected_logical_shape,
            tuple(replacement.shape),
        }:
            raise ValueError(
                f"vision sidecar shape mismatch for {source_name}: "
                f"{tuple(replacement.shape)} != {tuple(source_weight.shape)}"
            )
        scales = self.sidecar.scales[sidecar_name]
        tensor_format = self.tensor_format(sidecar_name)
        fake_quantize = (
            fake_quantize_q4_0_64
            if tensor_format == "Q4_0_64"
            else fake_quantize_q8_0_64
        )
        reproduced = fake_quantize(replacement.float(), scales, scale_dtype=self.scale_dtype)
        if not torch.equal(reproduced.float(), replacement.float()):
            max_error = float((reproduced.float() - replacement.float()).abs().max())
            raise ValueError(
                f"vision sidecar tensor is not representable by its "
                f"{tensor_format} scales: "
                f"{source_name}, max_error={max_error}"
            )
        self._remaining.remove(sidecar_name)
        logger.info("Applying calibrated vision tensor %s", sidecar_name)
        return replacement.float()

    def pack_if_present(
        self, source_name: str, source_weight: torch.Tensor
    ) -> np.ndarray | None:
        sidecar_name = self._resolve_sidecar_name(source_name)
        if sidecar_name is None:
            return None
        replacement = self.sidecar.weights[sidecar_name]
        plan_entry = self.source_plan[sidecar_name]
        expected_source_shape = tuple(plan_entry["logical_shape"])
        if tuple(source_weight.shape) not in {
            tuple(expected_source_shape), tuple(replacement.shape)
        }:
            raise ValueError(
                f"vision sidecar packed shape mismatch for {source_name}: "
                f"{tuple(source_weight.shape)} != {tuple(replacement.shape)}"
            )
        scales = self.sidecar.scales[sidecar_name]
        tensor_format = self.tensor_format(sidecar_name)
        if tensor_format == "Q4_0_64":
            _dequant, codes, stored_scales = fake_quantize_q4_0_64(
                replacement.float(), scales, return_codes=True, scale_dtype=self.scale_dtype
            )
            packed = pack_q4_0_64_codes(
                codes, stored_scales, scale_dtype=self.scale_dtype
            )
        else:
            packed = pack_q8_0_64(
                replacement.float(), scales, scale_dtype=self.scale_dtype
            )
        return packed.cpu().numpy()

    def tensor_format(self, sidecar_name: str) -> str:
        return self.sidecar.manifest["tensors"][sidecar_name]["format"]

    def finish(self) -> None:
        if self._remaining:
            missing = ", ".join(sorted(self._remaining)[:8])
            raise ValueError(
                "vision sidecar tensors were not found in the HF model: "
                f"{missing}"
            )
        if self._remaining_plan:
            missing = ", ".join(sorted(self._remaining_plan)[:8])
            raise ValueError(
                "vision tensor plan entries were not found in the HF model: "
                f"{missing}"
            )
