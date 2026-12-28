"""Focused checks for GLM-ASR post-training quantization."""
import math
import unittest
from types import SimpleNamespace

import torch
from llm_quant.glmasr_nano.block_gptq import quantize
from llm_quant.glmasr_nano.export_text_q64 import check_inputs, rotate_tensor, norm_name, gram_key
from llm_quant.glmasr_nano.spin import encode, deserialize, WIDTH


def decode(q, bits):
    block = q.reshape(len(q), -1, 2 + 8*bits)
    d = block[:, :, :2].contiguous().view(torch.bfloat16).float()
    data = block[:, :, 2:]
    if bits == 4:
        signed = torch.cat((data % 16, data // 16), dim=2).to(torch.int8)
        signed[signed >= 8] -= 16
    else:
        signed = data.view(torch.int8)
    return (signed*d).flatten(1)


class TestTextOptimization(unittest.TestCase):
    def test_rotated_gram_uses_rms_and_target_positions(self):
        from llm_quant.glmasr_nano.capture_text import install_hooks
        def norm():
            layer = torch.nn.Identity()
            layer.variance_epsilon = 1e-5
            return layer
        def projection():
            return torch.nn.Identity()
        layer = SimpleNamespace(input_layernorm=norm(), post_attention_layernorm=norm(),
                                self_attn=SimpleNamespace(q_proj=projection(), o_proj=projection()),
                                mlp=SimpleNamespace(up_proj=projection(), down_proj=projection()))
        lm = SimpleNamespace(norm=norm(), layers=[layer])
        model = SimpleNamespace(model=SimpleNamespace(language_model=lm))
        lengths = []
        stats, handles = install_hooks(model, lengths)
        x = torch.arange(1, 25, dtype=torch.float32).view(6, 4)
        expected = x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        try:
            layer.input_layernorm(x)
            layer.post_attention_layernorm(x)
            for n in (1, 3):
                lengths.append(n)
                lm.norm(x)
        finally:
            for h in handles:
                h.remove()
        for key in ("0.q_norm", "0.up_norm"):
            torch.testing.assert_close(stats[key], expected.T @ expected)
        target = torch.cat((expected[-2:-1], expected[-4:-1]))
        torch.testing.assert_close(stats["head_norm"], target.T @ target)

    def test_reused_layout(self):
        tensors = [SimpleNamespace(name=k, shape=(2, 64)) for k in ("q", "v")]
        source = SimpleNamespace(tensors=tensors, fields={})
        template = SimpleNamespace(tensors=tensors[::-1], fields={})
        check_inputs(source, template)
        for key in ("spin.r1", "text.calibration"):
            template.fields = {"reex.glmasr." + key: "old"}
            with self.assertRaises(ValueError):
                check_inputs(source, template)
        template.fields = {}
        template.tensors = [tensors[0]] * 2
        with self.assertRaises(ValueError):
            check_inputs(source, template)

    def test_gptq_pack_and_input_preservation(self):
        g = torch.Generator().manual_seed(108)
        x = torch.randn(512, 192, generator=g)
        h = x.T @ x
        w = torch.randn(37, 192, generator=g).bfloat16()
        w0, h0 = w.clone(), h.clone()
        errors = {}
        for bits in (4, 8):
            packed = quantize(w, h, bits)
            self.assertEqual(packed.shape, (37, 3*(2+8*bits)))
            self.assertEqual(packed.dtype, torch.uint8)
            result = decode(packed, bits)
            errors[bits] = torch.linalg.vector_norm(w-result)
            self.assertTrue(torch.isfinite(result).all())
            self.assertFalse(torch.equal(packed, quantize(w, None, bits)))
        self.assertLess(errors[8], errors[4])
        self.assertTrue(torch.equal(w0,w))
        self.assertTrue(torch.equal(h0,h))

    def test_reject_invalid(self):
        for w,h in ((torch.ones(4,32),None), (torch.ones(4,64,dtype=torch.uint8),None),
                    (torch.ones(4,64),torch.zeros(64,64)),(torch.ones(4,64),torch.eye(65))):
            with self.assertRaises(ValueError):
                quantize(w,h)
        with self.assertRaises(ValueError):
            deserialize("H1"+"+"*2047+"!"+"0000"*1024,"cpu")

    def test_projector_matches_native_butterfly(self):
        g = torch.Generator().manual_seed(15)
        signs = torch.randint(0,2,(WIDTH,),generator=g)*2-1
        theta = torch.randn(WIDTH//2, generator=g)
        desc = encode(signs,theta)
        r = deserialize(desc, "cpu")
        x = torch.randn(8,WIDTH,generator=g)
        y = x*signs
        h = 1
        while h < WIDTH:
            a,b=y.view(8,-1,2*h).chunk(2,-1)
            y=torch.cat((a+b,a-b),-1)
            h*=2
        a,b=(y.reshape_as(x)/math.sqrt(WIDTH)).chunk(2,-1)
        angle = torch.tensor([int(desc[k:k+4],16) for k in range(2050,len(desc),4)])*(2*math.pi/65536)
        expected = torch.cat((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)
        torch.testing.assert_close(x@r, expected, atol=5e-6,rtol=1e-5)
        torch.testing.assert_close(x@r@r.T,x,atol=6e-6,rtol=1e-5)

    def test_qkv_and_down_inverse(self):
        torch.manual_seed(108)
        r,_=torch.linalg.qr(torch.randn(64,64))
        x=torch.randn(10,64)
        scale=torch.randn(64)
        w=torch.randn(128,64)
        y=rotate_tensor("blk.0.attn_k.weight",w,scale,r)
        torch.testing.assert_close((x@r)@y.T,(x*scale)@w.T,atol=2e-5,rtol=1e-5)
        down=rotate_tensor("blk.0.ffn_down.weight",w.T,None,r)
        intermediate = torch.randn(10,128)
        torch.testing.assert_close(intermediate@down.T,intermediate@w@r,atol=4e-5,rtol=1e-5)
        self.assertEqual(norm_name(gram_key("blk.7.attn_v.weight")), "blk.7.attn_norm.weight")
        self.assertEqual(gram_key("blk.7.ffn_gate.weight"),"7.up")
        self.assertIsNone(gram_key("token_embd.weight"))
        self.assertIsNone(norm_name(gram_key("blk.7.attn_output.weight")))


if __name__=="__main__":
    unittest.main()
