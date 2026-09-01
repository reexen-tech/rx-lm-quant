"""Isolated vision-sidecar overlay for the HF-to-GGUF converter."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from llm_quant.artifacts import build_source_signature, canonical_digest

from .q8_0 import fake_quantize_q8_0
from .q8_0_64 import fake_quantize_q8_0_64
from .sidecar import (
    FORMAT_Q8_0,
    FORMAT_Q8_0_64,
    VisionSidecar,
    load_vision_sidecar,
)

logger = logging.getLogger("hf-to-gguf")

FORMAT_TO_OUTTYPE = {
    FORMAT_Q8_0: "q8_0",
    FORMAT_Q8_0_64: "q8_0_64",
}


class VisionQuantGGUFAdapter:
    def __init__(self, sidecar: VisionSidecar) -> None:
        self.sidecar = sidecar
        self._remaining = set(sidecar.weights)
        self._fake_quantize = (
            fake_quantize_q8_0_64
            if sidecar.manifest["format"] == FORMAT_Q8_0_64
            else fake_quantize_q8_0
        )
        self.expected_outtype = FORMAT_TO_OUTTYPE[sidecar.manifest["format"]]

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

    def replace_if_present(
        self, source_name: str, source_weight: torch.Tensor
    ) -> torch.Tensor:
        replacement = self.sidecar.weights.get(source_name)
        if replacement is None:
            return source_weight
        if tuple(replacement.shape) != tuple(source_weight.shape):
            raise ValueError(
                f"vision sidecar shape mismatch for {source_name}: "
                f"{tuple(replacement.shape)} != {tuple(source_weight.shape)}"
            )
        scales = self.sidecar.scales[source_name]
        reproduced = self._fake_quantize(replacement.float(), scales)
        if not torch.equal(reproduced.float(), replacement.float()):
            max_error = float((reproduced.float() - replacement.float()).abs().max())
            raise ValueError(
                f"vision sidecar tensor is not representable by its "
                f"{self.expected_outtype.upper()} scales: "
                f"{source_name}, max_error={max_error}"
            )
        self._remaining.remove(source_name)
        logger.info("Applying calibrated vision tensor %s", source_name)
        return replacement.float()

    def finish(self) -> None:
        if self._remaining:
            missing = ", ".join(sorted(self._remaining)[:8])
            raise ValueError(
                "vision sidecar tensors were not found in the HF model: "
                f"{missing}"
            )
