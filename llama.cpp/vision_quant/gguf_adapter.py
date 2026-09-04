"""Isolated vision-sidecar overlay for the HF-to-GGUF converter."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from llm_quant.artifacts import build_source_signature, canonical_digest

from .q8_0 import fake_quantize_q8_0
from .q8_0_64 import fake_quantize_q8_0_64, pack_q8_0_64
from .sidecar import (
    FORMAT_GPTQ_Q8_0_64_BF16,
    FORMAT_Q8_0,
    FORMAT_Q8_0_64,
    FORMAT_Q8_0_64_BF16,
    FORMAT_SCALE_DTYPES,
    VisionSidecar,
    load_vision_sidecar,
)

logger = logging.getLogger("hf-to-gguf")

FORMAT_TO_OUTTYPE = {
    FORMAT_Q8_0: "q8_0",
    FORMAT_Q8_0_64: "q8_0_64",
    FORMAT_Q8_0_64_BF16: "q8_0_64",
    FORMAT_GPTQ_Q8_0_64_BF16: "q8_0_64",
}

_BF16_Q8_0_64_FORMATS = {
    FORMAT_Q8_0_64_BF16,
    FORMAT_GPTQ_Q8_0_64_BF16,
}

# Known vision quant contracts.
CONTRACT_W8A8_BF16_V1 = "w8a8-bf16-v1"


def classify_contract(
    contract: str | None,
    sidecar: VisionSidecar | None,
) -> tuple[bool, bool, bool]:
    """Derive (rtn, ptq4vit, gptq) bools from a contract and optional sidecar.

    When *contract* is ``None`` the three algorithm bools are all ``False``,
    meaning no strict W8A8 contract is active.

    Raises ``ValueError`` if the combination is invalid.
    """
    if contract is None:
        return False, False, False

    if contract != CONTRACT_W8A8_BF16_V1:
        raise ValueError(f"unknown vision quant contract: {contract!r}")

    if sidecar is None:
        # No sidecar → RTN.
        return True, False, False

    fmt = sidecar.manifest["format"]
    if fmt == FORMAT_Q8_0_64_BF16:
        return False, True, False
    if fmt == FORMAT_GPTQ_Q8_0_64_BF16:
        return False, False, True

    # Any other sidecar format is incompatible with w8a8-bf16-v1.
    raise ValueError(
        f"vision quant contract {contract!r} does not support "
        f"sidecar format {fmt!r}"
    )


class VisionQuantGGUFAdapter:
    def __init__(self, sidecar: VisionSidecar) -> None:
        self.sidecar = sidecar
        self._remaining = set(sidecar.weights)
        fmt = sidecar.manifest["format"]
        if fmt not in FORMAT_TO_OUTTYPE:
            raise ValueError(
                f"vision sidecar format {fmt!r} is not supported for GGUF export; "
                "use a Q8_0_64 BF16 sidecar (vision-ptq4vit-q8_0_64-bf16 "
                "or vision-gptq-q8_0_64-bf16)"
            )
        self._fake_quantize = (
            fake_quantize_q8_0_64
            if fmt in {FORMAT_Q8_0_64, *_BF16_Q8_0_64_FORMATS}
            else fake_quantize_q8_0
        )
        self.scale_dtype = FORMAT_SCALE_DTYPES[fmt]
        self.expected_outtype = FORMAT_TO_OUTTYPE[fmt]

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

    def require_contract_requested(self, contract_active: bool) -> None:
        """Reject BF16-scale sidecars when no contract was requested."""
        fmt = self.sidecar.manifest["format"]
        if fmt in _BF16_Q8_0_64_FORMATS and not contract_active:
            raise ValueError(
                f"{fmt} sidecar requires --vision-quant-contract w8a8-bf16-v1"
            )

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
        if tuple(replacement.shape) != tuple(source_weight.shape):
            raise ValueError(
                f"vision sidecar shape mismatch for {source_name}: "
                f"{tuple(replacement.shape)} != {tuple(source_weight.shape)}"
            )
        scales = self.sidecar.scales[sidecar_name]
        reproduced = self._fake_quantize(
            replacement.float(), scales, scale_dtype=self.scale_dtype
        )
        if not torch.equal(reproduced.float(), replacement.float()):
            max_error = float((reproduced.float() - replacement.float()).abs().max())
            raise ValueError(
                f"vision sidecar tensor is not representable by its "
                f"{self.expected_outtype.upper()} scales: "
                f"{source_name}, max_error={max_error}"
            )
        self._remaining.remove(sidecar_name)
        logger.info("Applying calibrated vision tensor %s", sidecar_name)
        return replacement.float()

    def pack_if_present(
        self, source_name: str, source_weight: torch.Tensor
    ) -> np.ndarray | None:
        if self.sidecar.manifest["format"] not in _BF16_Q8_0_64_FORMATS:
            return None
        sidecar_name = self._resolve_sidecar_name(source_name)
        if sidecar_name is None:
            return None
        replacement = self.sidecar.weights[sidecar_name]
        if tuple(source_weight.shape) != tuple(replacement.shape):
            raise ValueError(
                f"vision sidecar packed shape mismatch for {source_name}: "
                f"{tuple(source_weight.shape)} != {tuple(replacement.shape)}"
            )
        scales = self.sidecar.scales[sidecar_name]
        packed = pack_q8_0_64(
            replacement.float(), scales, scale_dtype="bf16"
        )
        return packed.cpu().numpy()

    def finish(self) -> None:
        if self._remaining:
            missing = ", ".join(sorted(self._remaining)[:8])
            raise ValueError(
                "vision sidecar tensors were not found in the HF model: "
                f"{missing}"
            )
