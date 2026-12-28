"""Tests for calibrated GLM-ASR audio plans and bias-preserving head rotations."""

from __future__ import annotations

import unittest
import torch

from llm_quant.glmasr_nano.audio_gptq import head_rotations, rotate_vo, rotate_columns
from llm_quant.glmasr_nano.audio_quant_plan import (
    AudioQuantPlan, AudioTensorPlan, LEARNED_VO_ROTATION, PREFIX, VO_ROTATION,
)
from llm_quant.glmasr_nano.fit_audio_vo import cayley_rotation, fit_layer


class AudioCalibrationTests(unittest.TestCase):
    def test_gptq_plan_and_legacy_roundtrip(self):
        for bits in (4, 8):
            tensor = AudioTensorPlan("a.blk.0.attn_q.weight", "encoder_attention_query", "BF16", f"Q{bits}_0_64",
                                     (64, 128), (64, 128), "target-linear", "1"*64, "2"*64)
            basic = AudioQuantPlan("a"*64, "b"*64, (tensor,), mode=f"w{bits}a8")
            self.assertEqual(AudioQuantPlan.from_metadata(basic.to_metadata()), basic)
            self.assertEqual(basic.policy["schema_version"], 2 if bits == 4 else 1)
            for rotation in ("none", VO_ROTATION, LEARNED_VO_ROTATION):
                calibrated = AudioQuantPlan("a"*64, "b"*64, (tensor,), mode=f"w{bits}a8",
                                           calibration_sha256="c"*64, rotation=rotation)
                self.assertEqual(calibrated.policy["schema_version"], 3)
                meta = calibrated.to_metadata()
                self.assertEqual(AudioQuantPlan.from_metadata(meta), calibrated)
                for field, invalid in (("schema_version", 2), ("weight_quantization", "basic-quantization"),
                                       ("calibration_sha256", "d"*64), ("rotation", "unknown")):
                    with self.assertRaises(ValueError):
                        AudioQuantPlan.from_metadata(meta | {PREFIX+field: invalid})
                for field in ("calibration_sha256", "rotation"):
                    with self.assertRaises(ValueError):
                        AudioQuantPlan.from_metadata({k:v for k,v in meta.items() if k != PREFIX+field})

    def test_attention_output_and_gram(self):
        rng = torch.Generator().manual_seed(108)
        x = torch.randn(9, 128, generator=rng)
        wv = torch.randn(128, 128, generator=rng) / 12
        wo = torch.randn(128, 128, generator=rng) / 12
        bias = torch.randn(128, generator=rng)
        bias[:64] = 0
        p = torch.randn(2, 9, 9, generator=rng).softmax(-1)

        def attention(value):
            return (p @ value.view(9, 2, 64).transpose(0, 1)).transpose(0, 1).reshape(9, 128)

        original = attention(x @ wv.T + bias)
        v_new, v_gram = rotate_vo(wv, x.T @ x, bias, True)
        o_new, o_gram = rotate_vo(wo, original.T @ original, bias, False)
        changed = attention(x @ v_new.T + bias)
        torch.testing.assert_close(v_gram, x.T @ x)
        torch.testing.assert_close(changed, rotate_columns(original.double(), head_rotations(bias)).float())
        torch.testing.assert_close(changed @ o_new.T, original @ wo.T)
        torch.testing.assert_close(o_gram, changed.T @ changed)

    def test_learned_rotation(self):
        gen = torch.Generator().manual_seed(108)
        x = torch.randn(128, 128, generator=gen)
        bias = torch.randn(128, generator=gen)
        bias[64:] = 0
        wv = torch.randn(128, 128, generator=gen) / 12
        wo = torch.randn(128, 128, generator=gen) / 12
        p = torch.randn(2, 128, 128, generator=gen).softmax(-1)

        def attention(v):
            return (p @ v.view(128, 2, 64).transpose(0, 1)).transpose(0, 1).reshape(128, 128)

        original = attention(x @ wv.T + bias)
        hv, ho = x.T @ x, original.T @ original
        init = head_rotations(bias)
        torch.testing.assert_close(cayley_rotation(bias, torch.zeros_like(init)), init)
        r, report = fit_layer(wv, wo, hv, ho, bias, 12, 0.001)
        self.assertGreater(report["selected"]["step"], 0)
        self.assertLess(report["selected"]["objective"], report["initial"]["objective"])
        self.assertFalse(torch.equal(r, init))
        v, _ = rotate_vo(wv, hv, bias, True, r)
        o, h = rotate_vo(wo, ho, bias, False, r)
        new = attention(x @ v.T + bias)
        torch.testing.assert_close(new @ o.T, original @ wo.T)
        dense = torch.block_diag(*r)
        torch.testing.assert_close(h, (dense.T @ ho.double() @ dense).float())
        self.assertLess(((h - new.T @ new).norm() / h.norm()).item(), 1e-6)
        for invalid in (r[:1], r + 0.02, -r):
            with self.assertRaises(ValueError):
                rotate_vo(wv, hv, bias, True, invalid)
