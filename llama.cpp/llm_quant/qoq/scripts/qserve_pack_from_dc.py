#!/usr/bin/env python3
# === REEX_QOQ BEGIN: DC dump to QSERVE_G64 ===
"""Bridge DeepCompressor QoQ dumps into native QSERVE_G64 GGUF.

Pipeline (intended):
  DeepCompressor PTQ (rotate/reorder/smooth/GPTQ + progressive W4)
    → model.pt fake-quant floats (+ optional scale.pt)
    → this tool: encode DC floats **once** into block_qserve_g64
    → llama.cpp inference (W4A8 / KV4)

Important:
  * With ``--dc-state``, linear tensors are taken from DC only. The F16 GGUF
    baseline is structure + fallback for tensors absent from DC (never used to
    progressive-quantize a linear that DC already provides — that was the
    double-encode footgun).
  * With ``--dc-scale`` (scale.pt), codes/s0/s1/scaled_zero are imported and
    written with int8 negated scaled-zero (OmniServe convention). G128 calib
    groups are split into two G64 blocks sharing the same s1/zero.
  * ``--skip-wgts`` is optional ablation: DC ``qoq-g128.yaml`` skips ``attn_q``
    under ``opts`` (activation), not ``wgts`` — Q weights are still W4 in
    scale.pt. Default keeps packing Q as W4; pass ``attn_q`` to force F16.
  * Without ``--dc-scale``, DC floats are re-encoded with ``quantize_w4(g=64)``
    (legacy path; not bit-exact to DC GPTQ codes).
  * llama.cpp currently ships ``GGML_TYPE_QSERVE_G64`` only.
  * llama.cpp Llama GGUF stores ``attn_q`` / ``attn_k`` in RoPE/GQA permuted
    layout (same as ``convert_hf_to_gguf.LlamaModel.permute``). This tool
    applies that permute when overlaying HF/DC tensors (weights and scales).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # --help still works; packing needs torch
    torch = None

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "gguf-py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO))

import gguf  # noqa: E402
from qserve_pack_native_gguf import (  # noqa: E402
    DEFAULT_DC_SKIP_WGTS,
    copy_metadata,
    dequant_qserve_g64_blocks,
    is_dc_wgts_skipped,
    matrix_to_f32,
    pack_matrix,
    pack_qserve_g64_from_dc_group,
    should_quantize,
)
from llm_quant.qoq.scale_dtype import (  # noqa: E402
    DEFAULT_S0_DTYPE,
    detect_scale_s0_dtype,
    fp32_to_bf16_u16,
    normalize_s0_dtype,
)


KEEP_F16 = (
    "output.weight",
    "token_embd.weight",
    "output_norm.weight",
)
KEEP_SUFFIXES = (
    # The shared-expert sigmoid mixing gate is not a DC projection module; the
    # MoE router itself is included in the FFN struct and is W4-quantized.
    ".ffn_gate_inp_shexp.weight",
)


def should_pack_qserve(name: str) -> bool:
    return not any(name.endswith(suffix) for suffix in KEEP_SUFFIXES) and should_quantize(name, KEEP_F16)


def sampled_pack_error(
    packed: np.ndarray,
    matrix: np.ndarray,
    rows: int,
    cols: int,
    *,
    max_elements: int = 1_048_576,
    s0_dtype: str = DEFAULT_S0_DTYPE,
) -> dict[str, float | int]:
    """Measure error on deterministic rows without changing payload generation."""
    sample_rows = min(rows, max(1, max_elements // cols))
    indices = np.linspace(0, rows - 1, sample_rows, dtype=np.int64)
    reference = np.asarray(matrix, dtype=np.float32).reshape(rows, cols)[indices]
    reconstructed = dequant_qserve_g64_blocks(
        np.asarray(packed)[indices], sample_rows, cols, s0_dtype=s0_dtype
    )
    error = reconstructed - reference
    error_sq = np.sum(error * error, dtype=np.float64)
    reference_sq = np.sum(reference * reference, dtype=np.float64)
    return {
        "max_abs_error": float(np.max(np.abs(error))),
        "mse": float(error_sq / error.size),
        "relative_mse": float(error_sq / max(reference_sq, 1e-30)),
        "stats_elements": int(error.size),
    }


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in list(obj.values())[:8]):
        return obj  # type: ignore[return-value]
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError(f"unsupported checkpoint type: {type(obj)} from {path}")


def _strip_hf_prefix(name: str) -> str:
    n = name
    if n.endswith(".weight"):
        n = n[: -len(".weight")]
    for p in ("model.language_model.", "model.", "language_model."):
        if n.startswith(p):
            n = n[len(p) :]
            break
    return n


def hf_to_gguf_candidates(name: str) -> list[str]:
    """HF / DC state_dict name → GGUF tensor name candidates (Llama-3 + Qwen3.5)."""
    raw = name
    n = _strip_hf_prefix(name)
    cands: list[str] = []

    # --- Llama / Qwen dense ---
    if raw.endswith("embed_tokens.weight") or n == "embed_tokens":
        cands.append("token_embd.weight")
    if raw.endswith("lm_head.weight") or n == "lm_head":
        cands.append("output.weight")
    if n in ("norm", "model.norm") or raw.endswith("model.norm.weight"):
        cands.append("output_norm.weight")

    m = re.match(r"layers\.(\d+)\.self_attn\.(q|k|v|o)_proj$", n)
    if m:
        li, which = m.group(1), m.group(2)
        mapping = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output"}
        cands.append(f"blk.{li}.{mapping[which]}.weight")

    m = re.match(r"layers\.(\d+)\.mlp\.(gate|up|down)_proj$", n)
    if m:
        li, which = m.group(1), m.group(2)
        cands.append(f"blk.{li}.ffn_{which}.weight")

    m = re.match(r"layers\.(\d+)\.(input_layernorm|post_attention_layernorm)$", n)
    if m:
        li, which = m.group(1), m.group(2)
        cands.append(f"blk.{li}.{'attn_norm' if which == 'input_layernorm' else 'ffn_norm'}.weight")

    # --- Qwen3.5 MoE / linear attention ---
    m = re.match(r"layers\.(\d+)\.linear_attn\.(in_proj_qkv|out_proj|in_proj_z|in_proj_a|in_proj_b)$", n)
    if m:
        li, which = m.group(1), m.group(2)
        mapping = {
            "in_proj_qkv": "attn_qkv",
            "out_proj": "ssm_out",
            "in_proj_z": "attn_gate",
            "in_proj_a": "ssm_alpha",
            "in_proj_b": "ssm_beta",
        }
        if which in mapping:
            cands.append(f"blk.{li}.{mapping[which]}.weight")

    m = re.match(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", n)
    if m:
        li, which = m.group(1), m.group(2)
        if which == "gate_up_proj":
            cands += [f"blk.{li}.ffn_gate_exps.weight", f"blk.{li}.ffn_up_exps.weight"]
        else:
            cands.append(f"blk.{li}.ffn_down_exps.weight")

    m = re.match(r"layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj$", n)
    if m:
        li, which = m.group(1), m.group(2)
        cands.append(f"blk.{li}.ffn_{which}_shexp.weight")

    m = re.match(r"layers\.(\d+)\.mlp\.(gate|shared_expert_gate)$", n)
    if m:
        li, which = m.group(1), m.group(2)
        cands.append(f"blk.{li}.{'ffn_gate_inp' if which == 'gate' else 'ffn_gate_inp_shexp'}.weight")

    m = re.match(r"layers\.(\d+)\.self_attn\.(q|k)_norm$", n)
    if m:
        li, which = m.group(1), m.group(2)
        cands.append(f"blk.{li}.attn_{which}_norm.weight")

    m = re.match(r"layers\.(\d+)\.linear_attn\.(norm|conv1d|A_log|dt_bias)$", n)
    if m:
        li, which = m.group(1), m.group(2)
        mapping = {"norm": "ssm_norm.weight", "conv1d": "ssm_conv1d.weight", "A_log": "ssm_a", "dt_bias": "ssm_dt.bias"}
        cands.append(f"blk.{li}.{mapping[which]}")

    return cands


def _scale_bundle(
    weight: np.ndarray, scales: dict[str, torch.Tensor], base: str
) -> dict[str, np.ndarray] | None:
    """Recover one DC linear's progressive-W4 payload from scale.pt."""
    k0, k1, kz = f"{base}.weight.scale.0", f"{base}.weight.scale.1", f"{base}.weight.scaled_zero"
    if k0 not in scales or k1 not in scales or kz not in scales:
        return None
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"{base}: expected a 2D linear, got {w.shape}")
    s0 = scales[k0].detach().float().cpu().numpy().reshape(-1)
    s1 = scales[k1].detach().float().cpu().numpy().reshape(w.shape[0], -1)
    zs = scales[kz].detach().float().cpu().numpy().reshape(w.shape[0], -1)
    if s0.shape[0] != w.shape[0]:
        raise ValueError(f"{base}: scale.0 rows {s0.shape[0]} != weight rows {w.shape[0]}")
    return {"s0": s0, "s1": s1, "scaled_zero": zs, "codes": recover_dc_codes(w, s0, s1, zs)}


def _qwen35_layout(state: dict[str, torch.Tensor]) -> dict[str, int] | None:
    """Infer the GDN grouped-to-tiled V-head layout from model tensors."""
    for name, tensor in state.items():
        if not name.endswith(".linear_attn.in_proj_qkv.weight"):
            continue
        prefix = name[: -len("in_proj_qkv.weight")]
        norm = state.get(prefix + "norm.weight")
        alpha = state.get(prefix + "in_proj_a.weight")
        if norm is None or alpha is None:
            raise ValueError(f"{prefix}: cannot infer Qwen3.5 GDN layout without norm/in_proj_a")
        head_dim = int(norm.numel())
        num_v_heads = int(alpha.shape[0])
        value_rows = num_v_heads * head_dim
        qk_rows = int(tensor.shape[0]) - value_rows
        if qk_rows <= 0 or qk_rows % (2 * head_dim):
            raise ValueError(f"{name}: invalid qkv shape {tuple(tensor.shape)} for head_dim={head_dim}")
        num_k_heads = qk_rows // (2 * head_dim)
        if num_v_heads % num_k_heads:
            raise ValueError(f"{name}: value heads {num_v_heads} not divisible by key heads {num_k_heads}")
        return {
            "head_dim": head_dim,
            "num_k_heads": num_k_heads,
            "num_v_heads": num_v_heads,
            "q_rows": num_k_heads * head_dim,
            "k_rows": num_k_heads * head_dim,
            "v_rows": value_rows,
        }
    return None


def _qwen35_v_permutation(layout: dict[str, int], *, head_dim: int | None = None) -> np.ndarray:
    nk = layout["num_k_heads"]
    nv = layout["num_v_heads"]
    hd = layout["head_dim"] if head_dim is None else head_dim
    ratio = nv // nk
    return np.arange(nv * hd).reshape(nk, ratio, hd).transpose(1, 0, 2).reshape(-1)


def _qwen35_transform_weight(name: str, weight: np.ndarray, layout: dict[str, int] | None) -> np.ndarray:
    """Mirror convert_hf_to_gguf._LinearAttentionVReorderBase."""
    if layout is None or ".linear_attn." not in name:
        return weight
    w = np.asarray(weight)
    if name.endswith(".in_proj_qkv.weight"):
        qn, kn = layout["q_rows"], layout["k_rows"]
        return np.concatenate((w[:qn], w[qn : qn + kn], w[qn + kn :][_qwen35_v_permutation(layout)]), axis=0)
    if name.endswith(".in_proj_z.weight"):
        return w[_qwen35_v_permutation(layout)]
    if name.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
        return w[_qwen35_v_permutation(layout, head_dim=1)]
    if name.endswith(".out_proj.weight"):
        return w[:, _qwen35_v_permutation(layout)]
    if name.endswith((".A_log", ".dt_bias")):
        w = w[_qwen35_v_permutation(layout, head_dim=1)]
        if name.endswith(".A_log"):
            w = -np.exp(w.astype(np.float32))
        return w
    if name.endswith(".conv1d.weight"):
        w = np.squeeze(w)
        qn, kn = layout["q_rows"], layout["k_rows"]
        if w.ndim != 2 or w.shape[0] != qn + kn + layout["v_rows"]:
            raise ValueError(f"{name}: invalid conv1d shape {w.shape} for Qwen3.5 layout {layout}")
        return np.concatenate((w[: qn + kn], w[qn + kn :][_qwen35_v_permutation(layout)]), axis=0)
    return w


def _qwen35_transform_bundle(
    name: str, bundle: dict[str, np.ndarray], layout: dict[str, int] | None
) -> dict[str, np.ndarray]:
    if layout is None or ".linear_attn." not in name:
        return bundle
    out = {k: np.asarray(v) for k, v in bundle.items()}
    if name.endswith(".in_proj_qkv.weight"):
        qn, kn = layout["q_rows"], layout["k_rows"]
        perm = np.concatenate((np.arange(qn + kn), qn + kn + _qwen35_v_permutation(layout)))
        for key in out:
            out[key] = out[key][perm]
    elif name.endswith(".in_proj_z.weight"):
        perm = _qwen35_v_permutation(layout)
        for key in out:
            out[key] = out[key][perm]
    elif name.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
        perm = _qwen35_v_permutation(layout, head_dim=1)
        for key in out:
            out[key] = out[key][perm]
    elif name.endswith(".out_proj.weight"):
        codes = out["codes"]
        rows, ng, group = codes.shape
        col_perm = _qwen35_v_permutation(layout)
        grouped = col_perm.reshape(-1, group)
        starts = grouped[:, 0]
        if not np.array_equal(grouped, starts[:, None] + np.arange(group)[None, :]) or np.any(starts % group):
            raise ValueError(f"{name}: V-head permutation crosses DC calibration-group boundaries (g={group})")
        group_perm = starts // group
        out["codes"] = codes.reshape(rows, -1)[:, col_perm].reshape(rows, ng, group)
        out["s1"] = out["s1"][:, group_perm]
        out["scaled_zero"] = out["scaled_zero"][:, group_perm]
    return out


def llama_permute(weights: np.ndarray, n_head: int, n_head_kv: int | None = None) -> np.ndarray:
    """Match convert_hf_to_gguf.LlamaModel.permute (RoPE/GQA layout for attn_q/k)."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (
        weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
        .swapaxes(1, 2)
        .reshape(weights.shape)
    )


def recover_dc_codes(w: np.ndarray, s0: np.ndarray, s1: np.ndarray, scaled_zero: np.ndarray) -> np.ndarray:
    """Recover UINT4 codes from DC fake-quant floats + scale.pt (PostScale)."""
    w = np.asarray(w, dtype=np.float32)
    s0 = np.asarray(s0, dtype=np.float32).reshape(-1)
    s1 = np.asarray(s1, dtype=np.float32)
    zs = np.asarray(scaled_zero, dtype=np.float32)
    oc, ic = w.shape
    if s1.ndim == 1:
        s1 = s1.reshape(oc, -1)
    if zs.ndim == 1:
        zs = zs.reshape(oc, -1)
    ng = s1.shape[1]
    gs = ic // ng
    if ng * gs != ic:
        raise ValueError(f"ic={ic} not divisible by ng={ng}")
    w_g = w.reshape(oc, ng, gs)
    q0 = np.rint(w_g / s0[:, None, None])
    q4 = np.clip(np.rint((q0 + zs[:, :, None]) / s1[:, :, None]), 0, 15).astype(np.uint8)
    return q4


def dc_exact_dequant(s0: np.ndarray, s1: np.ndarray, scaled_zero: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Official-style dequant: (q*s1 - scaled_zero)*s0."""
    s0 = np.asarray(s0, dtype=np.float32).reshape(-1)
    s1 = np.asarray(s1, dtype=np.float32)
    zs = np.asarray(scaled_zero, dtype=np.float32)
    codes = np.asarray(codes, dtype=np.float32)
    oc = s0.shape[0]
    if s1.ndim == 1:
        s1 = s1.reshape(oc, -1)
    if zs.ndim == 1:
        zs = zs.reshape(oc, -1)
    ng, gs = s1.shape[1], codes.shape[-1]
    return ((codes * s1[:, :, None] - zs[:, :, None]) * s0[:, None, None]).reshape(oc, ng * gs)


def build_gguf_scale_overlay(
    state: dict[str, torch.Tensor],
    scales: dict[str, torch.Tensor],
    *,
    n_head: int | None = None,
    n_kv_head: int | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Map HF scale.pt tensors onto GGUF linear names (with Q/K row permute)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    layout = _qwen35_layout(state)
    for hf_name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or not hf_name.endswith(".weight"):
            continue
        base = hf_name[: -len(".weight")]
        n = _strip_hf_prefix(hf_name)
        # These parent parameters are quantized through DC's linked/sliced Linears.
        if re.match(r"layers\.\d+\.linear_attn\.in_proj_qkv$", n):
            continue
        if re.match(r"layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$", n):
            continue
        w = tensor.detach().float().cpu().numpy()
        bundle = _scale_bundle(w, scales, base)
        if bundle is None:
            continue
        bundle = _qwen35_transform_bundle(hf_name, bundle, layout)
        for gname in hf_to_gguf_candidates(hf_name):
            s0_u, s1_u = bundle["s0"], bundle["s1"]
            zs_u, c_u = bundle["scaled_zero"], bundle["codes"]
            if n_head is not None and gname.endswith("attn_q.weight"):
                s0_u = llama_permute(s0_u[:, None], n_head, n_head)[:, 0]
                s1_u = llama_permute(s1_u, n_head, n_head)
                zs_u = llama_permute(zs_u, n_head, n_head)
                c_u = llama_permute(c_u, n_head, n_head)
            elif n_head is not None and n_kv_head is not None and gname.endswith("attn_k.weight"):
                s0_u = llama_permute(s0_u[:, None], n_head, n_kv_head)[:, 0]
                s1_u = llama_permute(s1_u, n_head, n_kv_head)
                zs_u = llama_permute(zs_u, n_head, n_kv_head)
                c_u = llama_permute(c_u, n_head, n_kv_head)
            out[gname] = {"s0": s0_u, "s1": s1_u, "scaled_zero": zs_u, "codes": c_u}

    # GDN Q/K/V are separate DC modules backed by one fused state tensor.
    for hf_name, tensor in state.items():
        if not hf_name.endswith(".linear_attn.in_proj_qkv.weight"):
            continue
        if layout is None:
            raise ValueError(f"{hf_name}: missing Qwen3.5 layout")
        base = hf_name[: -len("in_proj_qkv.weight")]
        w = tensor.detach().float().cpu().numpy()
        qn, kn = layout["q_rows"], layout["k_rows"]
        pieces = (
            ("q_proj", w[:qn]),
            ("k_proj", w[qn : qn + kn]),
            ("v_proj", w[qn + kn :]),
        )
        bundles = []
        for child, child_w in pieces:
            b = _scale_bundle(child_w, scales, base + child)
            if b is None:
                bundles = []
                break
            bundles.append(b)
        if bundles:
            fused = {key: np.concatenate([b[key] for b in bundles], axis=0) for key in bundles[0]}
            fused = _qwen35_transform_bundle(hf_name, fused, layout)
            out[hf_to_gguf_candidates(hf_name)[0]] = fused

    # Routed experts use per-expert DC modules backed by two 3D state parameters.
    for hf_name, tensor in state.items():
        n = _strip_hf_prefix(hf_name)
        m = re.match(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", n)
        if not m:
            continue
        li, which = m.group(1), m.group(2)
        w3 = tensor.detach().float().cpu().numpy()
        state_prefix = hf_name[: hf_name.index("mlp.experts.")] + "mlp.experts."
        if which == "gate_up_proj":
            intermediate = w3.shape[1] // 2
            targets = (("gate_proj", w3[:, :intermediate], f"blk.{li}.ffn_gate_exps.weight"),
                       ("up_proj", w3[:, intermediate:], f"blk.{li}.ffn_up_exps.weight"))
        else:
            targets = (("down_proj", w3, f"blk.{li}.ffn_down_exps.weight"),)
        for child, weights, gname in targets:
            bundles = []
            for expert in range(weights.shape[0]):
                b = _scale_bundle(weights[expert], scales, f"{state_prefix}{expert}.{child}")
                if b is None:
                    bundles = []
                    break
                bundles.append(b)
            if bundles:
                out[gname] = {key: np.stack([b[key] for b in bundles], axis=0) for key in bundles[0]}

    # The shared expert is exposed to DC as experts.<num_routed>, but remains
    # shared_expert.* in the serialized model state.
    for hf_name, tensor in state.items():
        n = _strip_hf_prefix(hf_name)
        m = re.match(r"layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj$", n)
        if not m:
            continue
        li, which = m.group(1), m.group(2)
        state_prefix = hf_name[: hf_name.index("mlp.shared_expert.")]
        routed = next(
            (int(t.shape[0]) for k, t in state.items()
             if _strip_hf_prefix(k) == f"layers.{li}.mlp.experts.gate_up_proj"),
            None,
        )
        if routed is None:
            continue
        b = _scale_bundle(tensor.detach().float().cpu().numpy(), scales,
                          f"{state_prefix}mlp.experts.{routed}.{which}_proj")
        if b is not None:
            out[f"blk.{li}.ffn_{which}_shexp.weight"] = b
    return out


def build_gguf_overlay(
    state: dict[str, torch.Tensor],
    *,
    n_head: int | None = None,
    n_kv_head: int | None = None,
    output_dtype: np.dtype | type | None = None,
) -> dict[str, np.ndarray]:
    by_gguf: dict[str, np.ndarray] = {}
    layout = _qwen35_layout(state)

    def store(values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=output_dtype) if output_dtype is not None else values

    for hf_name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        arr = tensor.detach().to(dtype=torch.float32).cpu().numpy()
        n = _strip_hf_prefix(hf_name)
        if layout is not None:
            # Qwen3.5 stores ordinary RMSNorm parameters as an offset and
            # evaluates them as (1 + weight). GGUF/ggml expects the effective
            # multiplicative weight. The GDN gated norm is the sole exception.
            if n.endswith("norm") and not n.endswith("linear_attn.norm"):
                arr = arr + 1.0
            post_norm = re.match(r"layers\.(\d+)\.post_attention_layernorm$", n)
            if post_norm:
                by_gguf[f"blk.{post_norm.group(1)}.post_attention_norm.weight"] = store(arr)
                continue
        expert = re.match(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", n)
        if expert:
            li, which = expert.group(1), expert.group(2)
            if which == "gate_up_proj":
                intermediate = arr.shape[1] // 2
                by_gguf[f"blk.{li}.ffn_gate_exps.weight"] = store(arr[:, :intermediate])
                by_gguf[f"blk.{li}.ffn_up_exps.weight"] = store(arr[:, intermediate:])
            else:
                by_gguf[f"blk.{li}.ffn_down_exps.weight"] = store(arr)
            continue
        arr = _qwen35_transform_weight(hf_name, arr, layout)
        for gname in hf_to_gguf_candidates(hf_name):
            # Llama GGUF stores Q/K in permuted layout; HF/DC dumps do not.
            if n_head is not None and gname.endswith("attn_q.weight"):
                arr_use = llama_permute(arr, n_head, n_head)
            elif n_head is not None and n_kv_head is not None and gname.endswith("attn_k.weight"):
                arr_use = llama_permute(arr, n_head, n_kv_head)
            else:
                arr_use = arr
            if gname in by_gguf and by_gguf[gname].shape != arr_use.shape:
                raise ValueError(
                    f"conflicting overlay for {gname}: {by_gguf[gname].shape} vs {arr_use.shape} from {hf_name}"
                )
            by_gguf[gname] = store(arr_use)
    return by_gguf


def _gguf_head_counts(reader: gguf.GGUFReader) -> tuple[int | None, int | None]:
    def _get(key: str) -> int | None:
        f = reader.get_field(key)
        if f is None:
            return None
        v = f.contents()
        return int(v) if v is not None else None

    n_head = (
        _get("llama.attention.head_count")
        or _get("qwen2.attention.head_count")
        or _get("general.attention.head_count")
    )
    n_kv = (
        _get("llama.attention.head_count_kv")
        or _get("qwen2.attention.head_count_kv")
        or _get("general.attention.head_count_kv")
    )
    return n_head, n_kv


def pack_from_state_into_f16(
    f16_gguf: Path,
    state: dict[str, torch.Tensor],
    output: Path,
    *,
    group: int = 64,
    source_tag: str = "deepcompressor-qoq-encode-once",
    dc_group_meta: int | None = None,
    scale_dict: dict[str, torch.Tensor] | None = None,
    skip_wgts: tuple[str, ...] = DEFAULT_DC_SKIP_WGTS,
    allow_f16_fallback_linears: bool = False,
    allow_encode_once_fallback: bool = False,
    verbose: bool = False,
    s0_dtype: str = "auto",
) -> dict:
    if group != 64:
        raise ValueError("GGML QSERVE_G64 pack requires group=64")

    reader = gguf.GGUFReader(str(f16_gguf))
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else "llama"
    n_head, n_kv = _gguf_head_counts(reader)
    if verbose:
        print(f"gguf heads: n_head={n_head} n_kv={n_kv}", flush=True)
    if arch in ("llama", "qwen2") and (n_head is None or n_kv is None):
        raise RuntimeError(f"{arch} GGUF missing attention.head_count(_kv); cannot permute Q/K")

    by_gguf = build_gguf_overlay(state, n_head=n_head, n_kv_head=n_kv)
    by_scale = (
        build_gguf_scale_overlay(state, scale_dict, n_head=n_head, n_kv_head=n_kv)
        if scale_dict is not None
        else {}
    )
    if scale_dict is not None and not by_scale:
        raise RuntimeError("dc-scale provided but no matching weight.scale.0/1/scaled_zero entries")
    if by_scale and dc_group_meta is None:
        sample = next(iter(by_scale.values()))
        dc_group_meta = int(sample["codes"].shape[-1])
    use_scale = bool(by_scale)
    if s0_dtype == "auto":
        resolved_s0 = (
            detect_scale_s0_dtype(scale_dict)
            if scale_dict is not None
            else DEFAULT_S0_DTYPE
        )
    else:
        resolved_s0 = normalize_s0_dtype(s0_dtype)
    t0 = time.time()
    report_rows: list[dict] = []
    n_pack = 0
    n_f16_dc = 0
    n_f16_base = 0
    missing_linears: list[str] = []
    missing_scales: list[str] = []

    extra = {
        "qserve.version": 2 if use_scale else 1,
        "qserve.group_size": 64,
        "qserve.level0_limit": 119,
        "qserve.layout": "block-qserve-g64-dup-s0",
        "qserve.zero_mode": "scaled_i8_neg",
        "qserve.kv4": True,
        "qserve.source": source_tag,
        "qserve.input": str(f16_gguf),
        "qserve.dc_state": True,
        "qserve.dc_scale_import": use_scale,
        "qserve.s0_dtype": resolved_s0,
        "general.file_type": int(gguf.LlamaFileType.MOSTLY_QSERVE_G64)
        if hasattr(gguf, "LlamaFileType") and hasattr(gguf.LlamaFileType, "MOSTLY_QSERVE_G64")
        else int(getattr(gguf.GGMLQuantizationType, "QSERVE_G64", 61)),
        "general.description": f"QSERVE_G64 from DeepCompressor ({source_tag})",
    }
    if dc_group_meta is not None:
        extra["qserve.dc_calib_group"] = int(dc_group_meta)
    if skip_wgts:
        extra["qserve.dc_skip_wgts"] = ",".join(skip_wgts)

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Preflight: refuse F16-baseline re-encode of DC-covered linears' gaps.
    for tensor in reader.tensors:
        name = tensor.name
        if (
            should_pack_qserve(name)
            and not is_dc_wgts_skipped(name, skip_wgts)
            and name not in by_gguf
        ):
            missing_linears.append(name)
    if missing_linears and not allow_f16_fallback_linears:
        preview = ", ".join(missing_linears[:8])
        raise RuntimeError(
            f"{len(missing_linears)} linear tensors missing from DC state "
            f"(refusing F16 baseline re-encode). e.g. {preview}"
        )
    if use_scale and not allow_encode_once_fallback:
        missing_scales = [
            tensor.name
            for tensor in reader.tensors
            if should_pack_qserve(tensor.name)
            and not is_dc_wgts_skipped(tensor.name, skip_wgts)
            and tensor.name in by_gguf
            and tensor.name not in by_scale
        ]
        if missing_scales:
            preview = ", ".join(missing_scales[:8])
            raise RuntimeError(
                f"{len(missing_scales)} DC-covered linear tensors missing scale.pt payload "
                f"(refusing encode-once fallback). e.g. {preview}"
            )

    writer = gguf.GGUFWriter(str(output), arch=arch, endianess=reader.endianess, use_temp_file=False)
    copy_metadata(reader, writer, extra)

    def qserve_nbytes(rows: int, k: int) -> int:
        return rows * k * 36 // 64

    def quant_shape(matrix: np.ndarray) -> tuple[tuple[int, ...], int, int]:
        if matrix.ndim not in (2, 3):
            raise ValueError(f"expected 2D/3D linear tensor, got {matrix.shape}")
        k = int(matrix.shape[-1])
        rows = int(np.prod(matrix.shape[:-1]))
        return tuple(matrix.shape[:-1]) + ((k // 64) * 36,), rows, k

    def _logical_shape(t) -> tuple[int, ...]:
        # GGUF stores dims reversed vs numpy.
        return tuple(int(x) for x in reversed(list(t.shape)))

    # Pass 1: tensor infos (logical QSERVE shape = [n, (k/64)*36] uint8).
    planned: list[tuple[str, str, object]] = []  # (name, kind, payload_meta)
    for tensor in reader.tensors:
        name = tensor.name
        data = np.asarray(tensor.data)
        ttype = tensor.tensor_type
        want_q = should_pack_qserve(name) and not is_dc_wgts_skipped(name, skip_wgts)

        if name in by_gguf:
            matrix = np.asarray(by_gguf[name], dtype=np.float32)
            if want_q:
                byte_shape, rows, k = quant_shape(matrix)
                if k % group:
                    raise ValueError(f"{name}: in_features {k} not divisible by {group}")
                writer.add_tensor_info(
                    name,
                    byte_shape,
                    np.dtype(np.uint8),
                    qserve_nbytes(rows, k),
                    gguf.GGMLQuantizationType.QSERVE_G64,
                )
                planned.append((name, "dc-q", (matrix.shape, rows, k)))
            else:
                # Keep the baseline GGUF dtype (F32 norms, F16 or BF16 weights).
                # Casting everything to F16 used to smash a BF16 skeleton.
                # DC/PyTorch may retain singleton dimensions that the HF->GGUF
                # converter squeezes (Qwen3.5 conv1d is [8192, 1, 4] in DC but
                # [8192, 4] in GGUF). Preserve DC values while using the base
                # GGUF logical shape expected by llama.cpp operators.
                logical = _logical_shape(tensor)
                if matrix.size != int(tensor.n_elements):
                    raise ValueError(
                        f"{name}: DC tensor shape {matrix.shape} has {matrix.size} elements, "
                        f"base GGUF logical shape {logical} has {int(tensor.n_elements)}"
                    )
                matrix = matrix.reshape(logical)
                if ttype == gguf.GGMLQuantizationType.F32:
                    arr = matrix.astype(np.float32)
                    raw = gguf.GGMLQuantizationType.F32
                elif ttype == gguf.GGMLQuantizationType.BF16:
                    arr = fp32_to_bf16_u16(matrix.reshape(-1)).reshape(matrix.shape)
                    raw = gguf.GGMLQuantizationType.BF16
                else:
                    arr = matrix.astype(np.float16)
                    raw = gguf.GGMLQuantizationType.F16
                writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, raw)
                planned.append((name, "dc-f16", arr))
            continue

        if want_q:
            values = matrix_to_f32(data, ttype)
            if values.ndim == 1:
                values = values.reshape(_logical_shape(tensor))
            byte_shape, rows, k = quant_shape(values)
            writer.add_tensor_info(
                name,
                byte_shape,
                np.dtype(np.uint8),
                qserve_nbytes(rows, k),
                gguf.GGMLQuantizationType.QSERVE_G64,
            )
            planned.append((name, "f16-q", (values, rows, k)))
        else:
            writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ttype)
            planned.append((name, "base", data))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # Pass 2: encode + write payload bytes.
    for name, kind, meta in planned:
        if kind == "dc-q":
            original_shape, rows, k = meta  # type: ignore[misc]
            matrix = np.asarray(by_gguf[name], dtype=np.float32).reshape(rows, k)
            if name in by_scale:
                sc = by_scale[name]
                calib_g = int(sc["codes"].shape[-1])
                packed = pack_qserve_g64_from_dc_group(
                    sc["s0"].reshape(rows),
                    sc["s1"].reshape(rows, -1),
                    sc["scaled_zero"].reshape(rows, -1),
                    sc["codes"].reshape(rows, -1, calib_g),
                    calib_group=calib_g,
                    s0_dtype=resolved_s0,
                )
                stats = sampled_pack_error(packed, matrix, rows, k, s0_dtype=resolved_s0)
                stats.update({
                    "tensor": name,
                    "shape": list(original_shape),
                    "source": "dc-scale-import",
                    "dc_calib_group": calib_g,
                })
            else:
                if use_scale and not allow_encode_once_fallback:
                    raise RuntimeError(
                        f"{name}: missing scale.pt entry (refusing encode-once). "
                        f"Add scales, --allow-encode-once-fallback, or --skip-wgts."
                    )
                packed, stats = pack_matrix(matrix, group=group)
                stats.update({"tensor": name, "shape": list(original_shape), "source": "dc-encode-once"})
            report_rows.append(stats)
            writer.write_tensor_data(packed)
            n_pack += 1
            if verbose:
                print(
                    f"pack DC {name} {original_shape} src={stats.get('source')} "
                    f"relmse={stats['relative_mse']:.4e}",
                    flush=True,
                )
        elif kind == "dc-f16":
            writer.write_tensor_data(meta)  # type: ignore[arg-type]
            n_f16_dc += 1
            if verbose:
                print(f"f16 DC {name} {getattr(meta, 'shape', None)}", flush=True)
        elif kind == "f16-q":
            values, rows, k = meta  # type: ignore[misc]
            packed, stats = pack_matrix(np.asarray(values).reshape(rows, k), group=group)
            stats.update({"tensor": name, "shape": list(values.shape), "source": "f16-baseline-fallback"})
            report_rows.append(stats)
            writer.write_tensor_data(packed)
            n_pack += 1
        else:
            writer.write_tensor_data(meta)  # type: ignore[arg-type]
            n_f16_base += 1

    writer.close()

    report = {
        "f16_gguf": str(f16_gguf),
        "output": str(output),
        "source": source_tag,
        "group": 64,
        "dc_calib_group": dc_group_meta,
        "s0_dtype": resolved_s0,
        "n_pack": n_pack,
        "n_f16_dc": n_f16_dc,
        "n_f16_base": n_f16_base,
        "elapsed_s": time.time() - t0,
        "mean_relative_mse": float(np.mean([r["relative_mse"] for r in report_rows])) if report_rows else None,
        "tensors": report_rows,
    }
    report_path = output.with_suffix(".pack-report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(
        f"wrote {output} packed={n_pack} f16_dc={n_f16_dc} f16_base={n_f16_base} "
        f"mean_rel_mse={100 * (report['mean_relative_mse'] or 0):.4f}%"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--f16-gguf",
        "--base-gguf",
        type=Path,
        required=True,
        help="Baseline GGUF skeleton (F16 or BF16; DC-covered linears are not re-quantized from it)",
    )
    ap.add_argument("--dc-state", type=Path, default=None, help="DeepCompressor model.pt / state_dict")
    ap.add_argument(
        "--dc-scale",
        type=Path,
        default=None,
        help="DeepCompressor scale.pt: import exact s0/s1/scaled_zero/codes (G128→split G64)",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--source-tag", default="deepcompressor-qoq-encode-once")
    ap.add_argument("--dc-calib-group", type=int, default=None, help="DC recipe group (e.g. 128) for metadata")
    ap.add_argument(
        "--allow-f16-fallback-linears",
        action="store_true",
        help="Unsafe: progressive-encode missing linears from F16 baseline",
    )
    ap.add_argument(
        "--skip-wgts",
        default=",".join(DEFAULT_DC_SKIP_WGTS),
        help="Comma-separated GGUF linears to keep F16 (ablation; default empty). "
        "Note: DC opts.skips attn_q is activation-side, not weight-side.",
    )
    ap.add_argument(
        "--allow-encode-once-fallback",
        action="store_true",
        help="With --dc-scale: re-encode linears missing from scale.pt",
    )
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument(
        "--s0-dtype",
        default="auto",
        choices=("auto", "bf16", "fp16"),
        help="QSERVE_G64 s0 storage. auto: follow scale.pt scale.0 (fp32 dumps default bf16)",
    )
    args = ap.parse_args()

    if args.dc_state is None:
        raise SystemExit(
            "error: --dc-state is required.\n"
            "F16 basic-quantization pack (no DeepCompressor dump):\n"
            "  python llm_quant/qoq/scripts/qserve_pack_native_gguf.py \\\n"
            "    --f16-gguf <model-f16.gguf> --manifest-gguf <model-q4_0_64.gguf> "
            "--output <out.gguf>"
        )
    if torch is None:
        raise SystemExit("error: PyTorch is required to import DeepCompressor dumps")

    state = _load_state(args.dc_state)
    dc_group = args.dc_calib_group
    scale_dict = None
    if args.dc_scale is not None and args.dc_scale.is_file():
        scale_dict = torch.load(args.dc_scale, map_location="cpu", weights_only=True)
        for k, v in scale_dict.items():
            if k.endswith("scale.1") and hasattr(v, "shape") and len(v.shape) >= 3:
                wkey = k[: -len(".scale.1")]
                if wkey in state:
                    k_in = int(state[wkey].shape[-1])
                    g = int(v.shape[2]) if v.ndim >= 3 else int(v.shape[-1])
                    # scale.1 is [N,1,ng,1] → ng; calib group = K/ng
                    ng = int(v.reshape(v.shape[0], -1).shape[1])
                    dc_group = k_in // ng
                    print(f"inferred dc_calib_group={dc_group} from {k} (ng={ng})")
                    break
        args.source_tag = args.source_tag.replace("encode-once", "scale-import")
        if "scale-import" not in args.source_tag:
            args.source_tag = args.source_tag + "-scale-import"

    skip_wgts = tuple(s.strip() for s in args.skip_wgts.split(",") if s.strip())

    pack_from_state_into_f16(
        args.f16_gguf,
        state,
        args.output,
        source_tag=args.source_tag,
        dc_group_meta=dc_group,
        scale_dict=scale_dict,
        skip_wgts=skip_wgts,
        allow_f16_fallback_linears=args.allow_f16_fallback_linears,
        allow_encode_once_fallback=args.allow_encode_once_fallback,
        verbose=args.verbose,
        s0_dtype=args.s0_dtype,
    )


if __name__ == "__main__":
    main()
# === REEX_QOQ END ===
