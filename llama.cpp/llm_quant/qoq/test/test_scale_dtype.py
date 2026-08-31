#!/usr/bin/env python3
# === REEX_QOQ BEGIN ===
"""s0 bf16/fp16 wire helpers and DC packer dtype match."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "llm_quant" / "qoq" / "scripts"))

from llm_quant.qoq.scale_dtype import (  # noqa: E402
    DEFAULT_S0_DTYPE,
    detect_scale_s0_dtype,
    fp32_to_bf16_u16,
    normalize_s0_dtype,
    s0_from_wire_u8,
    s0_to_wire_u8,
)
from qserve_pack_native_gguf import (  # noqa: E402
    dequant_qserve_g64_blocks,
    pack_qserve_g64_from_dc_group,
)


class ScaleDtypeTests(unittest.TestCase):
    def test_default_is_bf16(self):
        self.assertEqual(DEFAULT_S0_DTYPE, "bf16")
        self.assertEqual(normalize_s0_dtype(None), "bf16")

    def test_detect_fp32_dump_defaults_bf16(self):
        class _T:
            dtype = "torch.float32"

        self.assertEqual(detect_scale_s0_dtype({"w.scale.0": _T()}), "bf16")

    def test_bf16_wire_roundtrip(self):
        x = np.array([0.0125, -0.25, 1.5, 0.0], dtype=np.float32)
        wire = s0_to_wire_u8(x, "bf16")
        y = s0_from_wire_u8(wire, "bf16")
        np.testing.assert_allclose(y, x, rtol=1e-2, atol=1e-2)
        self.assertFalse(np.array_equal(s0_to_wire_u8(x, "bf16"), s0_to_wire_u8(x, "fp16")))

    def test_fp16_wire_roundtrip(self):
        x = np.array([0.0125, -0.25, 1.5], dtype=np.float32)
        y = s0_from_wire_u8(s0_to_wire_u8(x, "fp16"), "fp16")
        np.testing.assert_allclose(y, x.astype(np.float16).astype(np.float32))

    def test_packer_matches_s0_dtype(self):
        rng = np.random.default_rng(0)
        rows, groups, gs = 4, 2, 64
        s0 = rng.uniform(0.01, 0.05, size=rows).astype(np.float32)
        s1 = np.full((rows, groups), 8.0, dtype=np.float32)
        zs = np.full((rows, groups), 4.0, dtype=np.float32)
        codes = rng.integers(0, 16, size=(rows, groups, gs), dtype=np.uint8)
        for dtype in ("bf16", "fp16"):
            packed = pack_qserve_g64_from_dc_group(
                s0, s1, zs, codes, calib_group=gs, s0_dtype=dtype
            )
            expect = s0_to_wire_u8(s0, dtype)
            np.testing.assert_array_equal(packed[:, 0, 0:2], expect)
            got = dequant_qserve_g64_blocks(packed, rows, groups * gs, s0_dtype=dtype)
            ref = ((codes.astype(np.float32) * s1[:, :, None] - zs[:, :, None]) * s0[:, None, None]).reshape(
                rows, groups * gs
            )
            # packer stores negated scaled-zero in the i8 field
            ref_pack = (
                (codes.astype(np.float32) * s1[:, :, None] + np.rint(-zs)[:, :, None]) * s0[:, None, None]
            ).reshape(rows, groups * gs)
            np.testing.assert_allclose(got, ref_pack, rtol=2e-2, atol=2e-2)

    def test_bf16_bits_match_high_fp32(self):
        x = np.array([1.0], dtype=np.float32)
        bits = fp32_to_bf16_u16(x)[0]
        self.assertEqual(int(bits), 0x3F80)


if __name__ == "__main__":
    unittest.main()
# === REEX_QOQ END ===
