# === REEX_QOQ BEGIN: QoQ numpy unit tests ===
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "llm_quant"))

from qoq import (  # noqa: E402
    QServeW4Tensor,
    clip_weights,
    compute_lambda,
    dequantize_kv4,
    expand_lambda_for_q,
    fuse_wq_wk,
    matmul_w4a8,
    quantize_activation,
    quantize_kv4,
    quantize_w4,
    read_smoothattn_stats,
    write_smoothattn_stats,
)
from qoq.calibrate import build_stats  # noqa: E402
from qoq.smooth_attention import apply_row_scales  # noqa: E402


class QServeQuantTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20260727)
        self.weights = self.rng.normal(0.0, 0.05, size=(7, 128)).astype(np.float32)

    def test_progressive_shapes_and_protection(self):
        for group in (64, 128):
            q = quantize_w4(self.weights, group)
            self.assertEqual(q.s0.shape, (7,))
            self.assertEqual(q.s1.shape, (7 * 128 // group,))
            self.assertEqual(q.z.shape, q.s1.shape)
            self.assertEqual(q.qs.shape, (7 * 128 // 2,))
            codes = q.unpack_codes().reshape(7, 128 // group, group)
            mid = (codes.astype(np.int32) - q.z.reshape(7, -1)[:, :, None]) * q.s1.reshape(7, -1)[:, :, None]
            self.assertLessEqual(int(np.abs(mid).max()), 119)
            self.assertTrue(np.isfinite(q.dequantize()).all())

    def test_pack_round_trip(self):
        for group in (64, 128, -1):
            q = quantize_w4(self.weights, group)
            restored = QServeW4Tensor.from_bytes(q.to_bytes())
            np.testing.assert_array_equal(restored.qs, q.qs)
            np.testing.assert_array_equal(restored.z, q.z)
            np.testing.assert_array_equal(restored.s1, q.s1)
            np.testing.assert_array_equal(restored.dequantize(), q.dequantize())

    def test_zero_and_asymmetric_rows(self):
        weights = np.vstack([
            np.zeros((1, 128), dtype=np.float32),
            np.full((1, 128), 0.25, dtype=np.float32),
            np.linspace(-0.4, 0.1, 128, dtype=np.float32),
        ])
        for group in (64, 128, -1):
            q = quantize_w4(weights, group)
            self.assertTrue(np.isfinite(q.dequantize()).all())
            self.assertLess(float(np.max(np.abs(q.dequantize()[0]))), 1e-6)

    def test_matmul_matches_dequant_reference(self):
        q = quantize_w4(self.weights, 64)
        activation = self.rng.normal(size=(3, 128)).astype(np.float32)
        got = matmul_w4a8(q, activation)
        qa = quantize_activation(activation)
        expected = (qa.q.astype(np.float32) * qa.scale[:, None]) @ q.dequantize().T
        np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)

    def test_activation_and_kv4(self):
        activation = self.rng.normal(size=(4, 128)).astype(np.float32)
        qa = quantize_activation(activation)
        self.assertEqual(qa.q.dtype, np.int8)
        self.assertLessEqual(int(np.abs(qa.q).max()), 127)
        kv = self.rng.normal(size=(2, 3, 128)).astype(np.float32)
        page = quantize_kv4(kv)
        restored = dequantize_kv4(page, 128)
        self.assertEqual(page.codes.size, kv.size // 2)
        self.assertEqual(page.scale.dtype, np.float16)
        self.assertEqual(page.zero.dtype, np.float16)
        self.assertLess(float(np.max(np.abs(restored - kv))), 0.2)
        with self.assertRaises(ValueError):
            quantize_kv4(np.zeros((1, 127), dtype=np.float32))


class SmoothAttentionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.head_dim = 64
        self.n_head_kv = 4
        self.n_head_q = 8
        self.n_embd_k = self.n_head_kv * self.head_dim
        self.n_embd_q = self.n_head_q * self.head_dim

    def test_rope_pair_constraint(self):
        key_amax = self.rng.uniform(0.1, 5.0, size=self.n_embd_k).astype(np.float32)
        lam = compute_lambda(key_amax, head_dim=self.head_dim, alpha=0.5)
        half = self.head_dim // 2
        for h in range(self.n_head_kv):
            base = h * self.head_dim
            np.testing.assert_allclose(lam[base:base + half], lam[base + half:base + self.head_dim])

    def test_fuse_preserves_qk_dot(self):
        key_amax = self.rng.uniform(0.2, 3.0, size=self.n_embd_k).astype(np.float32)
        lam = compute_lambda(key_amax, head_dim=self.head_dim)
        w_q = self.rng.normal(size=(self.n_embd_q, 32)).astype(np.float32)
        w_k = self.rng.normal(size=(self.n_embd_k, 32)).astype(np.float32)
        x = self.rng.normal(size=(5, 32)).astype(np.float32)
        q = x @ w_q.T
        k = x @ w_k.T
        w_q2, w_k2 = fuse_wq_wk(w_q, w_k, lam, head_dim=self.head_dim)
        q2 = x @ w_q2.T
        k2 = x @ w_k2.T
        # Per KV head, channel-wise λ / λ^{-1} preserves QK^T within that head's channels.
        for hk in range(self.n_head_kv):
            n_rep = self.n_head_q // self.n_head_kv
            for r in range(n_rep):
                hq = hk * n_rep + r
                qs = slice(hq * self.head_dim, (hq + 1) * self.head_dim)
                ks = slice(hk * self.head_dim, (hk + 1) * self.head_dim)
                s0 = q[:, qs] @ k[:, ks].T
                s1 = q2[:, qs] @ k2[:, ks].T
                np.testing.assert_allclose(s0, s1, rtol=1e-4, atol=1e-4)

    def test_gqa_expand(self):
        lam_k = compute_lambda(np.ones(self.n_embd_k, dtype=np.float32) * 4.0, head_dim=self.head_dim)
        lam_q = expand_lambda_for_q(lam_k, n_embd_q=self.n_embd_q, head_dim=self.head_dim)
        self.assertEqual(lam_q.shape, (self.n_embd_q,))
        n_rep = self.n_head_q // self.n_head_kv
        for hq in range(self.n_head_q):
            hk = hq // n_rep
            np.testing.assert_array_equal(
                lam_q[hq * self.head_dim:(hq + 1) * self.head_dim],
                lam_k[hk * self.head_dim:(hk + 1) * self.head_dim],
            )

    def test_stats_roundtrip_and_calibrate(self):
        key_amax = self.rng.uniform(0.5, 2.0, size=self.n_embd_k).astype(np.float32)
        layers = {"blk.0": {"key_amax": key_amax, "n_embd_q": self.n_embd_q}}
        stats = build_stats(self.head_dim, layers, alpha=0.5)
        self.assertIn("blk.0.attn_q.weight", stats)
        self.assertIn("blk.0.attn_k.weight", stats)
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "sa.stats"
            write_smoothattn_stats(str(path), stats)
            restored = read_smoothattn_stats(str(path))
            np.testing.assert_allclose(restored["blk.0.attn_q.weight"], stats["blk.0.attn_q.weight"])
            w = self.rng.normal(size=(self.n_embd_q, 16)).astype(np.float32)
            fused = apply_row_scales(w, restored["blk.0.attn_q.weight"])
            self.assertEqual(fused.shape, w.shape)


class WeightClipTest(unittest.TestCase):
    def test_clipping_does_not_increase_mse(self):
        rng = np.random.default_rng(3)
        w = rng.normal(0.0, 0.08, size=(16, 128)).astype(np.float32)
        # Inject a few outliers so clipping can help.
        w[0, 0] = 2.0
        w[3, 10] = -1.5
        base = quantize_w4(w, 64).dequantize()
        base_mse = float(np.mean((base - w) ** 2))
        clipped = clip_weights(w, group_size=64)
        clip_mse = float(np.mean((quantize_w4(clipped, 64).dequantize() - w) ** 2))
        self.assertLessEqual(clip_mse, base_mse + 1e-8)


class GgmlRowS0ContractTest(unittest.TestCase):
    """ggml CUDA W4A8 reads wrow[0].s0 as the channel scale; all groups must share it."""

    def test_python_quantize_uses_row_level_s0(self):
        rng = np.random.default_rng(11)
        # Make group 0 quiet and group 1 loud so per-group s0 would diverge.
        w = np.zeros((1, 128), dtype=np.float32)
        w[0, :64] = rng.normal(0.0, 0.01, size=64)
        w[0, 64:] = rng.normal(0.0, 0.2, size=64)
        q = quantize_w4(w, 64)
        self.assertEqual(q.s0.shape, (1,))
        # Physical ggml blocks duplicate the same fp16 s0; .qsv stores one s0.
        # Contract: Level-0 uses full-row amax, not per-group amax.
        amax_row = float(np.max(np.abs(w)))
        amax_g0 = float(np.max(np.abs(w[0, :64])))
        self.assertGreater(amax_row, amax_g0 * 5)
        expected_s0 = amax_row / 119.0
        self.assertAlmostEqual(float(q.s0[0]), expected_s0, places=3)


class GgmlW4A8GateTest(unittest.TestCase):
    """ggml block wire (z_i8) integer W4A8 must match dequant × reconstructed A8."""

    @staticmethod
    def _pack_ggml_g64_blocks(q: QServeW4Tensor) -> bytes:
        assert q.group_size == 64
        groups = q.k // 64
        z_i8 = np.clip(
            -q.z.astype(np.int16).reshape(q.n, groups) * q.s1.astype(np.int16).reshape(q.n, groups),
            -128,
            127,
        ).astype(np.int8)
        codes = q.unpack_codes().reshape(q.n, groups, 64)
        out = bytearray()
        for r in range(q.n):
            s0 = np.float16(q.s0[r]).tobytes()
            for g in range(groups):
                out += s0
                out += bytes([int(q.s1[r * groups + g]), int(z_i8[r, g]) & 0xFF])
                packed = bytearray(32)
                for j in range(0, 64, 2):
                    packed[j // 2] = int(codes[r, g, j]) | (int(codes[r, g, j + 1]) << 4)
                out += packed
        return bytes(out)

    @staticmethod
    def _w4a8_from_ggml_blocks(blob: bytes, n: int, k: int, activation: np.ndarray) -> np.ndarray:
        groups = k // 64
        block = 36  # 2+1+1+32
        assert len(blob) == n * groups * block
        qa = quantize_activation(activation)
        out = np.zeros((qa.q.shape[0], n), dtype=np.float32)
        for r in range(n):
            base = r * groups * block
            s0 = float(np.frombuffer(blob[base:base + 2], dtype=np.float16)[0])
            qw = np.empty(k, dtype=np.int32)
            for g in range(groups):
                off = base + g * block
                s1 = blob[off + 2]
                z = int(np.frombuffer(bytes([blob[off + 3]]), dtype=np.int8)[0])
                qs = np.frombuffer(blob[off + 4:off + 36], dtype=np.uint8)
                for j in range(64):
                    packed = qs[j >> 1]
                    q4 = (packed >> 4) if (j & 1) else (packed & 0x0F)
                    qw[g * 64 + j] = int(q4) * int(s1) + int(z)
            out[:, r] = (qa.q.astype(np.int32) @ qw) * qa.scale * s0
        return out

    def test_ggml_block_w4a8_matches_python_matmul(self):
        rng = np.random.default_rng(42)
        w = rng.normal(0.0, 0.05, size=(9, 128)).astype(np.float32)
        w[0] = 0.0
        w[1] = np.linspace(-0.3, 0.05, 128, dtype=np.float32)
        q = quantize_w4(w, 64)
        act = rng.normal(size=(4, 128)).astype(np.float32)
        blob = self._pack_ggml_g64_blocks(q)
        got = self._w4a8_from_ggml_blocks(blob, q.n, q.k, act)
        ref = matmul_w4a8(q, act)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
# === REEX_QOQ END ===
