"""Local rotations, channel pairing and quantization-grid checks."""

import unittest

import torch

from llm_quant.glmasr_nano.text_rotations import (
    gqa_blocks, q4_proxy, r4_blocks, rotate_columns, rotate_gram, rotate_vo, train_r2,
)
from llm_quant.gptq.q4_0_64 import quantize_q4_0_64


class TestTextR234(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(108)

    def test_gqa_per_kv_rotation(self):
        v, o = torch.randn(2 * 64, 64), torch.randn(64, 6 * 64)
        r = torch.linalg.qr(torch.randn(2, 64, 64))[0]
        vr, ort = rotate_vo(v, o, r)
        x = torch.randn(17, 64)
        p = torch.randn(6, 8, 17).softmax(-1)

        def output(value, out):
            z = (x @ value.T).reshape(17, 2, 64).transpose(0, 1)
            z = p @ z.repeat_interleave(3, 0)
            return z.transpose(0, 1).reshape(8, -1) @ out.T

        torch.testing.assert_close(output(v, o), output(vr, ort), atol=1e-4, rtol=1e-5)
        with self.assertRaises(ValueError):
            gqa_blocks(r, 5 * 64)

    def test_down_and_gram(self):
        x, w = torch.randn(64, 192), torch.randn(32, 192)
        r = r4_blocks(192, x.device, x.dtype)
        y = rotate_columns(x, r)
        expected = x.view(-1, 64)
        stride = 1
        while stride < 64:
            a, b = expected.reshape(-1, 2 * stride).chunk(2, -1)
            expected = torch.cat((a + b, a - b), -1)
            stride *= 2
        torch.testing.assert_close(y, expected.view_as(x) / 8, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(y @ rotate_columns(w, r).T, x @ w.T, atol=4e-5, rtol=1e-5)
        torch.testing.assert_close(rotate_gram(x.T @ x, r), y.T @ y, atol=4e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            r4_blocks(127, x.device, x.dtype)

    def test_nonsymmetric_gqa_gram(self):
        x = torch.randn(11, 4 * 64)
        r = torch.linalg.qr(torch.randn(2, 64, 64))[0]
        blocks = gqa_blocks(r, 4 * 64)
        y = rotate_columns(x, blocks)
        torch.testing.assert_close(rotate_gram(x.T @ x, blocks), y.T @ y, atol=2e-5, rtol=1e-5)

    def test_proxy_grid(self):
        w = torch.randn(10, 4 * 64)
        w[0] = 0
        ref = quantize_q4_0_64(w, scale_dtype="bf16").dequant
        torch.testing.assert_close(q4_proxy(w), ref, rtol=0, atol=0)

    def test_training(self):
        v, o = torch.randn(128, 64), torch.randn(64, 256)
        x, y = torch.randn(128, 64), torch.randn(128, 256)
        r, info = train_r2(v, o, x.T @ x, y.T @ y, heads=2, steps=8, lr=.0003)
        self.assertLess(info["history"][info["step"]], info["history"][0])
        torch.testing.assert_close(r.transpose(1, 2) @ r, torch.eye(64).expand_as(r),
                                   atol=3e-6, rtol=1e-6)
        with self.assertRaises(ValueError):
            train_r2(v, o, torch.zeros(64, 64), y.T @ y, heads=2, steps=8)


if __name__ == "__main__":
    unittest.main()
