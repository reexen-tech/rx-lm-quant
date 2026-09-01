#!/usr/bin/env python3
# === REEX_QOQ BEGIN: Qwen3.5 importer checks ===
"""Synthetic exactness checks for Qwen3.5 DeepCompressor -> QSERVE import."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_ROOT / "gguf-py"))
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_ROOT))

from qserve_pack_from_dc import (  # noqa: E402
    _gguf_head_counts,
    _qwen35_layout,
    _qwen35_transform_weight,
    _qwen35_v_permutation,
    build_gguf_overlay,
    build_gguf_scale_overlay,
    dc_exact_dequant,
    pack_from_state_into_f16,
)
from qserve_pack_native_gguf import dequant_qserve_g64_blocks, pack_qserve_g64_from_dc_group
import gguf


PFX = "model.language_model.layers.0."
GROUP = 64


class _Field:
    def __init__(self, value):
        self.value = value

    def contents(self):
        return self.value


class _Reader:
    def __init__(self, fields):
        self.fields = fields

    def get_field(self, name):
        return self.fields.get(name)


def make_linear(rows: int, cols: int, seed: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    ng = cols // GROUP
    s0 = rng.uniform(0.01, 0.05, size=rows).astype(np.float32)
    s1 = rng.integers(1, 8, size=(rows, ng)).astype(np.float32)
    zs = rng.integers(0, 16, size=(rows, ng)).astype(np.float32) * s1
    codes = rng.integers(0, 16, size=(rows, ng, GROUP), dtype=np.uint8)
    w = dc_exact_dequant(s0, s1, zs, codes)
    return torch.from_numpy(w), {
        "scale.0": torch.from_numpy(s0),
        "scale.1": torch.from_numpy(s1[:, None, :, None]),
        "scaled_zero": torch.from_numpy(zs[:, None, :, None]),
    }


def add_scale(scales: dict[str, torch.Tensor], base: str, values: dict[str, torch.Tensor]) -> None:
    for suffix, tensor in values.items():
        scales[f"{base}.weight.{suffix}"] = tensor


def check_bundle(name: str, weight: np.ndarray, bundle: dict[str, np.ndarray]) -> None:
    shape = weight.shape
    rows, cols = int(np.prod(shape[:-1])), shape[-1]
    calib_group = bundle["codes"].shape[-1]
    payload = pack_qserve_g64_from_dc_group(
        bundle["s0"].reshape(rows),
        bundle["s1"].reshape(rows, -1),
        bundle["scaled_zero"].reshape(rows, -1),
        bundle["codes"].reshape(rows, -1, calib_group),
        calib_group=calib_group,
        s0_dtype="fp16",
    )
    got = dequant_qserve_g64_blocks(payload, rows, cols, s0_dtype="fp16").reshape(shape)
    # Historical QSERVE s0 is fp16. Use a tight tolerance around that expected cast.
    np.testing.assert_allclose(got, weight, rtol=8e-4, atol=8e-4, err_msg=name)


def main() -> None:
    reader = _Reader({
        "general.architecture": _Field("qwen35moe"),
        "qwen35moe.attention.head_count": _Field(16),
        "qwen35moe.attention.head_count_kv": _Field(2),
    })
    # Qwen3.5 uses NeoX ordering and must not take Llama's Q/K permutation.
    assert _gguf_head_counts(reader) == (None, None)

    state: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}

    # head_dim=64, 2 K heads, 4 V heads => q=128, k=128, v=256.
    q, qs = make_linear(128, 128, 1)
    k, ks = make_linear(128, 128, 2)
    v, vs = make_linear(256, 128, 3)
    state[PFX + "linear_attn.in_proj_qkv.weight"] = torch.cat((q, k, v), dim=0)
    state[PFX + "linear_attn.norm.weight"] = torch.ones(64)
    state[PFX + "linear_attn.in_proj_a.weight"] = torch.zeros(4, 128)
    # PyTorch keeps a singleton channel dimension that GGUF squeezes.
    conv = torch.arange(512 * 4, dtype=torch.float32).reshape(512, 1, 4)
    state[PFX + "linear_attn.conv1d.weight"] = conv
    state[PFX + "linear_attn.A_log"] = torch.log(torch.arange(1, 5, dtype=torch.float32))
    state[PFX + "linear_attn.dt_bias"] = torch.arange(4, dtype=torch.float32)
    # Qwen3.5 ordinary RMSNorms store zero-centered offsets, while the GDN
    # gated RMSNorm above stores its direct multiplicative weight.
    state["model.language_model.norm.weight"] = torch.zeros(128)
    state[PFX + "input_layernorm.weight"] = torch.zeros(128)
    state[PFX + "post_attention_layernorm.weight"] = torch.zeros(128)
    add_scale(scales, PFX + "linear_attn.q_proj", qs)
    add_scale(scales, PFX + "linear_attn.k_proj", ks)
    add_scale(scales, PFX + "linear_attn.v_proj", vs)

    z, zsc = make_linear(256, 128, 4)
    state[PFX + "linear_attn.in_proj_z.weight"] = z
    add_scale(scales, PFX + "linear_attn.in_proj_z", zsc)
    out_w, out_sc = make_linear(128, 256, 5)
    state[PFX + "linear_attn.out_proj.weight"] = out_w
    add_scale(scales, PFX + "linear_attn.out_proj", out_sc)

    # Two routed experts, intermediate=64, hidden=128.
    gate_up = []
    down = []
    for expert in range(2):
        gate, gate_sc = make_linear(64, 128, 10 + expert * 3)
        up, up_sc = make_linear(64, 128, 11 + expert * 3)
        dn, dn_sc = make_linear(128, 64, 12 + expert * 3)
        gate_up.append(torch.cat((gate, up), dim=0))
        down.append(dn)
        add_scale(scales, PFX + f"mlp.experts.{expert}.gate_proj", gate_sc)
        add_scale(scales, PFX + f"mlp.experts.{expert}.up_proj", up_sc)
        add_scale(scales, PFX + f"mlp.experts.{expert}.down_proj", dn_sc)
    state[PFX + "mlp.experts.gate_up_proj"] = torch.stack(gate_up)
    state[PFX + "mlp.experts.down_proj"] = torch.stack(down)

    for i, which in enumerate(("gate", "up", "down")):
        rows, cols = (64, 128) if which != "down" else (128, 64)
        w, sc = make_linear(rows, cols, 30 + i)
        state[PFX + f"mlp.shared_expert.{which}_proj.weight"] = w
        add_scale(scales, PFX + f"mlp.experts.2.{which}_proj", sc)

    router, router_sc = make_linear(2, 128, 40)
    state[PFX + "mlp.gate.weight"] = router
    add_scale(scales, PFX + "mlp.gate", router_sc)
    shared_gate, shared_gate_sc = make_linear(1, 128, 41)
    state[PFX + "mlp.shared_expert_gate.weight"] = shared_gate
    add_scale(scales, PFX + "mlp.shared_expert_gate", shared_gate_sc)

    # Full-attention Q/K stay in direct HF/GGUF NeoX order.
    for i, (which, rows) in enumerate((("q", 256), ("k", 64), ("v", 64), ("o", 128))):
        cols = 128 if which != "o" else 256
        w, sc = make_linear(rows, cols, 50 + i)
        state[f"model.language_model.layers.3.self_attn.{which}_proj.weight"] = w
        add_scale(scales, f"model.language_model.layers.3.self_attn.{which}_proj", sc)
    state["model.language_model.layers.3.self_attn.q_norm.weight"] = torch.zeros(64)
    state["model.language_model.layers.3.self_attn.k_norm.weight"] = torch.zeros(64)

    overlay = build_gguf_overlay(state)
    overlay_f16 = build_gguf_overlay(state, output_dtype=np.float16)
    scale_overlay = build_gguf_scale_overlay(state, scales)
    for name, values in overlay.items():
        np.testing.assert_array_equal(overlay_f16[name], values.astype(np.float16))
    np.testing.assert_array_equal(overlay["output_norm.weight"], np.ones(128))
    np.testing.assert_array_equal(overlay["blk.0.attn_norm.weight"], np.ones(128))
    np.testing.assert_array_equal(overlay["blk.0.post_attention_norm.weight"], np.ones(128))
    np.testing.assert_array_equal(overlay["blk.3.attn_q_norm.weight"], np.ones(64))
    np.testing.assert_array_equal(overlay["blk.3.attn_k_norm.weight"], np.ones(64))
    np.testing.assert_array_equal(overlay["blk.0.ssm_norm.weight"], np.ones(64))
    np.testing.assert_allclose(overlay["blk.0.ssm_a"], [-1.0, -3.0, -2.0, -4.0])
    np.testing.assert_array_equal(overlay["blk.0.ssm_dt.bias"], [0.0, 2.0, 1.0, 3.0])
    conv_expected = conv.squeeze(1).numpy()
    conv_expected[256:] = conv_expected[256:][_qwen35_v_permutation(_qwen35_layout(state))]
    np.testing.assert_array_equal(overlay["blk.0.ssm_conv1d.weight"], conv_expected)
    required = {
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
    }
    keep_f16 = {
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
    }
    quantized = required - keep_f16
    assert required <= overlay.keys(), required - overlay.keys()
    assert quantized <= scale_overlay.keys(), quantized - scale_overlay.keys()
    assert overlay["blk.0.ffn_gate_exps.weight"].shape == (2, 64, 128)
    assert overlay["blk.0.ffn_up_exps.weight"].shape == (2, 64, 128)
    assert overlay["blk.0.ffn_down_exps.weight"].shape == (2, 128, 64)
    assert not np.array_equal(overlay["blk.0.attn_qkv.weight"], state[PFX + "linear_attn.in_proj_qkv.weight"].numpy())
    q_hf = state["model.language_model.layers.3.self_attn.q_proj.weight"].numpy()
    k_hf = state["model.language_model.layers.3.self_attn.k_proj.weight"].numpy()
    np.testing.assert_array_equal(overlay["blk.3.attn_q.weight"], q_hf)
    np.testing.assert_array_equal(overlay["blk.3.attn_k.weight"], k_hf)

    for name in sorted(quantized):
        check_bundle(name, overlay[name], scale_overlay[name])

    # Exercise actual GGUF tensor-info and payload layout, especially 3D experts.
    with tempfile.TemporaryDirectory() as td:
        baseline = Path(td) / "baseline.gguf"
        packed_path = Path(td) / "packed.gguf"
        writer = gguf.GGUFWriter(str(baseline), arch="qwen35moe")
        for name in sorted(required):
            values = overlay[name]
            if name == "blk.0.ssm_conv1d.weight":
                values = values.reshape(512, 4)
            writer.add_tensor(name, values.astype(np.float16))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        report = pack_from_state_into_f16(
            baseline,
            state,
            packed_path,
            scale_dict=scales,
            skip_wgts=(),
        )
        assert report["n_pack"] == len(quantized), report
        assert report["n_f16_dc"] == len(keep_f16), report
        packed_reader = gguf.GGUFReader(str(packed_path))
        packed_tensors = {t.name: t for t in packed_reader.tensors}
        assert packed_tensors["blk.0.ssm_conv1d.weight"].data.shape == (512, 4)
        for name in sorted(quantized):
            tensor = packed_tensors[name]
            assert tensor.tensor_type == gguf.GGMLQuantizationType.QSERVE_G64
            shape = overlay[name].shape
            rows, cols = int(np.prod(shape[:-1])), shape[-1]
            got = dequant_qserve_g64_blocks(np.asarray(tensor.data), rows, cols).reshape(shape)
            np.testing.assert_allclose(got, overlay[name], rtol=8e-4, atol=8e-4, err_msg=name)

    print(
        f"PASS: {len(quantized)} Qwen3.5 W4 overlays + {len(keep_f16)} F32/F16 gates, "
        "exact scales/codes and GGUF 2D/3D round-trips"
    )


if __name__ == "__main__":
    main()
# === REEX_QOQ END ===
