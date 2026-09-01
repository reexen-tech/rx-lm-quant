# === REEX_QOQ BEGIN: packer bit-exact tests ===
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "llm_quant"))

from qoq import quantize_w4  # noqa: E402


PACKER_PATH = pathlib.Path(__file__).resolve().parents[1] / "scripts/qserve_pack_native_gguf.py"
SPEC = importlib.util.spec_from_file_location("qserve_pack_native_gguf", PACKER_PATH)
PACKER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(PACKER)


def _expected_blocks(weights: np.ndarray) -> np.ndarray:
    ref = quantize_w4(weights, 64)
    codes = ref.unpack_codes().reshape(weights.shape[0], 2, 64)
    expected = np.empty((weights.shape[0], 2, 36), dtype=np.uint8)
    expected[:, :, :2] = ref.s0.view(np.uint8).reshape(weights.shape[0], 1, 2)
    expected[:, :, 2] = ref.s1.reshape(weights.shape[0], 2)
    z_i8 = np.clip(
        -ref.z.reshape(weights.shape[0], 2).astype(np.int16)
        * ref.s1.reshape(weights.shape[0], 2).astype(np.int16),
        -128,
        127,
    ).astype(np.int8)
    expected[:, :, 3] = z_i8.view(np.uint8)
    expected[:, :, 4:] = codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
    return expected


class NativePackerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20260808)
        self.weights = rng.normal(0.0, 0.08, size=(9, 128)).astype(np.float32)
        self.weights[0] = 0

    def test_numpy_wire_matches_reference(self):
        got_cpu, stats = PACKER._pack_numpy(self.weights, chunk_rows=4)
        np.testing.assert_array_equal(got_cpu, _expected_blocks(self.weights))
        self.assertTrue(np.isfinite(stats["relative_mse"]))

    def test_cuda_wire_matches_numpy(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        got, stats = PACKER._pack_torch(self.weights, chunk_rows=4)
        got_cpu, _ = PACKER._pack_numpy(self.weights, chunk_rows=4)
        np.testing.assert_array_equal(got, got_cpu)
        self.assertTrue(np.isfinite(stats["relative_mse"]))


if __name__ == "__main__":
    unittest.main()
# === REEX_QOQ END ===
