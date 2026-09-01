"""Forward-pass activation distribution probe for W4A8 clipping assessment.

Loads a Qwen3.5-35B-A3B HF model (eager attention, BF16) and runs one prefill over
pileval sequences. Captures key activations across GAQ / GDN / MoE via monkey-patched
forward methods, then reports per-op distribution stats plus a Q8_0_64 clipping
simulation (per-group=64 absmax int8 quantize -> dequantize relative error).

Static-weight dtype is already covered by 模型结构拆分.md §4; this fills in the
*dynamic* (activation) side so the two together form a complete precision picture.
"""

from __future__ import annotations

import sys
from pathlib import Path

# This script lives in <repo>/llama.cpp/llm_quant/probe/. Make the parent
# <repo>/llama.cpp importable so `import llm_quant...` works from any cwd.
_LLAMA_CPP = Path(__file__).resolve().parents[2]
if str(_LLAMA_CPP) not in sys.path:
    sys.path.insert(0, str(_LLAMA_CPP))

import argparse  # noqa: E402
import gc
import json
import math
import os
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as _mod

# qwen3_5_moe is a registered transformers model. These classes are patch targets;
# patching them affects the model instance loaded below (same class objects).
Qwen3_5MoeGatedDeltaNet = _mod.Qwen3_5MoeGatedDeltaNet
Qwen3_5MoeAttention = _mod.Qwen3_5MoeAttention
Qwen3_5MoeSparseMoeBlock = _mod.Qwen3_5MoeSparseMoeBlock
Qwen3_5MoeDecoderLayer = _mod.Qwen3_5MoeDecoderLayer

from llm_quant.awq.utils.calib_data import get_calib_dataset  # noqa: E402

GROUP_SIZE = 64  # Q8_0_64 activation quantization group size


# --------------------------------------------------------------------------- #
# stats
# --------------------------------------------------------------------------- #
def _stats(x: torch.Tensor) -> dict[str, float]:
    """Distribution stats computed in float32 on the flattened tensor."""
    xf = x.detach().to(torch.float32).flatten()
    n = xf.numel()
    if n == 0:
        return {"n": 0}
    abs_x = xf.abs()
    mean = xf.mean().item()
    std = xf.std().item() if n > 1 else 0.0
    return {
        "n": n,
        "min": xf.min().item(),
        "max": xf.max().item(),
        "abs_mean": abs_x.mean().item(),
        "abs_max": abs_x.max().item(),
        "abs_p50": torch.quantile(abs_x, 0.5).item(),
        "abs_p99": torch.quantile(abs_x, 0.99).item(),
        "abs_p999": torch.quantile(abs_x, 0.999).item(),
        "mean": mean,
        "std": std,
        "outlier_ratio_3sigma": (abs_x > (abs(mean) + 3 * std)).to(torch.float32).mean().item()
        if std > 0
        else 0.0,
    }


def _q8_relerr(x: torch.Tensor, group_size: int = GROUP_SIZE) -> float:
    """Simulate per-group symmetric int8 (Q8_0-style) activation quantization and
    return relative L2 error ||x - dequant|| / ||x||. Last dim grouped by group_size.
    """
    xf = x.detach().to(torch.float32)
    if xf.numel() < 2:
        return 0.0
    orig_shape = xf.shape
    last = orig_shape[-1]
    if last % group_size != 0:
        # Q8_0_64 requires last dim divisible by group size; pad-trunc sim is not
        # meaningful, so fall back to per-tensor scale for the estimate.
        scale = xf.abs().max().clamp(min=1e-8) / 127.0
        q = torch.round(xf / scale).clamp(-127, 127)
        dq = q * scale
        return float(torch.norm(xf - dq).item() / (torch.norm(xf).item() + 1e-12))
    xf = xf.reshape(-1, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.round(xf / scale).clamp(-127, 127)
    dq = (q * scale).reshape(orig_shape)
    xf = xf.reshape(orig_shape)
    return float(torch.norm(xf - dq).item() / (torch.norm(xf).item() + 1e-12))


def _record(store: dict, key: str, x: torch.Tensor) -> None:
    """Record stats for a tensor under key (only if not already recorded this pass)."""
    if key in store:
        return
    if not torch.is_tensor(x) or x.numel() == 0:
        return
    s = _stats(x)
    s["q8_relerr"] = _q8_relerr(x)
    store[key] = s


# --------------------------------------------------------------------------- #
# capture: monkey-patch forward methods of the 4 layer classes
# --------------------------------------------------------------------------- #
@dataclass
class Capture:
    """Holds the latest per-layer activation dict during a forward pass."""
    by_layer: dict[int, dict[str, Any]] = field(default_factory=dict)
    global_: dict[str, Any] = field(default_factory=dict)
    current_layer: int | None = None


class Probe:
    def __init__(self) -> None:
        self.cap = Capture()
        self._handles: list[Any] = []
        self._saved: dict[str, Any] = {}  # saved original forwards

    # -- helpers ------------------------------------------------------------
    def _layer_store(self, idx: int | None) -> dict[str, Any]:
        if idx is None:
            return self.cap.global_
        if idx not in self.cap.by_layer:
            self.cap.by_layer[idx] = {}
        return self.cap.by_layer[idx]

    # -- patching -----------------------------------------------------------
    def attach(self, model: torch.nn.Module) -> None:
        for name, mod in model.named_modules():
            if isinstance(mod, Qwen3_5MoeDecoderLayer):
                idx = getattr(mod, "layer_idx", None)
                if idx is None:
                    for part in name.split("."):
                        if part.isdecimal():
                            idx = int(part)
                            break
                mod._probe_idx = idx  # type: ignore[attr-defined]

        probe = self
        saved_dec = Qwen3_5MoeDecoderLayer.forward
        saved_attn = Qwen3_5MoeAttention.forward
        saved_gdn = Qwen3_5MoeGatedDeltaNet.forward
        saved_moe = Qwen3_5MoeSparseMoeBlock.forward
        probe._saved["dec"] = saved_dec
        probe._saved["attn"] = saved_attn
        probe._saved["gdn"] = saved_gdn
        probe._saved["moe"] = saved_moe

        # All wrappers are plain functions (closures over `probe`), NOT bound
        # methods of Probe. This is essential: assigning a plain function to a
        # class attribute makes the descriptor protocol bind the *layer instance*
        # as `self`, so the original forward signature still works.

        def dec_forward(self_dec, hidden_states, *args, **kwargs):
            idx = getattr(self_dec, "_probe_idx", None)
            prev = probe.cap.current_layer
            probe.cap.current_layer = idx
            try:
                store = probe._layer_store(idx)
                _record(store, "dec_in_hidden", hidden_states)
                out = saved_dec(self_dec, hidden_states, *args, **kwargs)
                _record(store, "dec_out_hidden", out)
                return out
            finally:
                probe.cap.current_layer = prev

        def attn_forward(self_attn, hidden_states, *args, **kwargs):
            idx = getattr(self_attn, "_probe_idx", None) or probe.cap.current_layer
            store = probe._layer_store(idx)
            hh = [
                self_attn.q_proj.register_forward_hook(lambda m, i, o: _record(store, "gaq_qproj_out", o)),
                self_attn.k_proj.register_forward_hook(lambda m, i, o: _record(store, "gaq_kproj_out", o)),
                self_attn.v_proj.register_forward_hook(lambda m, i, o: _record(store, "gaq_vproj_out", o)),
                self_attn.o_proj.register_forward_pre_hook(lambda m, inp: _record(store, "gaq_oproj_in", inp[0])),
            ]
            try:
                return saved_attn(self_attn, hidden_states, *args, **kwargs)
            finally:
                for h in hh:
                    h.remove()

        def gdn_forward(gdn, hidden_states, *args, **kwargs):
            idx = getattr(gdn, "_probe_idx", None) or probe.cap.current_layer
            store = probe._layer_store(idx)
            hh = [
                gdn.in_proj_qkv.register_forward_hook(lambda m, i, o: _record(store, "gdn_inproj_qkv_out", o)),
                gdn.in_proj_z.register_forward_hook(lambda m, i, o: _record(store, "gdn_inproj_z_out", o)),
                gdn.in_proj_a.register_forward_hook(lambda m, i, o: _record(store, "gdn_inproj_a_out", o)),
                gdn.in_proj_b.register_forward_hook(lambda m, i, o: _record(store, "gdn_inproj_b_out", o)),
                gdn.out_proj.register_forward_pre_hook(lambda m, inp: _record(store, "gdn_outproj_in", inp[0])),
            ]
            orig_chunk = gdn.chunk_gated_delta_rule
            orig_rec = gdn.recurrent_gated_delta_rule

            def wrap_delta(orig):
                def w(*a, **kw):
                    # Force final-state computation so we can observe recurrent
                    # state magnitude (stability check); the GDN forward passes
                    # output_final_state=False when use_cache=False, which would
                    # return state=None.
                    kw["output_final_state"] = True
                    out, state = orig(*a, **kw)
                    _record(store, "gdn_recurrent_state", state)
                    _record(store, "gdn_core_attn_out", out)
                    return out, state
                return w

            gdn.chunk_gated_delta_rule = wrap_delta(orig_chunk)
            gdn.recurrent_gated_delta_rule = wrap_delta(orig_rec)
            try:
                return saved_gdn(gdn, hidden_states, *args, **kwargs)
            finally:
                for h in hh:
                    h.remove()
                gdn.chunk_gated_delta_rule = orig_chunk
                gdn.recurrent_gated_delta_rule = orig_rec

        def moe_forward(moe, hidden_states, *args, **kwargs):
            idx = getattr(moe, "_probe_idx", None) or probe.cap.current_layer
            store = probe._layer_store(idx)
            h_router = moe.gate.register_forward_hook(lambda m, i, o: _record(store, "moe_router_logits", o[0]))
            h_shared = moe.shared_expert.register_forward_hook(lambda m, i, o: _record(store, "moe_shared_expert_out", o))
            try:
                out = saved_moe(moe, hidden_states, *args, **kwargs)
                _record(store, "moe_out", out)
                return out
            finally:
                h_router.remove()
                h_shared.remove()

        Qwen3_5MoeDecoderLayer.forward = dec_forward  # type: ignore[assignment]
        Qwen3_5MoeAttention.forward = attn_forward  # type: ignore[assignment]
        Qwen3_5MoeGatedDeltaNet.forward = gdn_forward  # type: ignore[assignment]
        Qwen3_5MoeSparseMoeBlock.forward = moe_forward  # type: ignore[assignment]

        # embed_tokens output via hook
        for name, mod in model.named_modules():
            if name.endswith("embed_tokens"):
                self._handles.append(mod.register_forward_hook(self._embed_hook))
                break

    def _embed_hook(self, module, inputs, output):
        _record(self.cap.global_, "embed_tokens_out", output)

    def detach(self) -> None:
        Qwen3_5MoeDecoderLayer.forward = self._saved["dec"]
        Qwen3_5MoeAttention.forward = self._saved["attn"]
        Qwen3_5MoeGatedDeltaNet.forward = self._saved["gdn"]
        Qwen3_5MoeSparseMoeBlock.forward = self._saved["moe"]
        for h in self._handles:
            h.remove()
        self._handles.clear()


# --------------------------------------------------------------------------- #
# aggregation across samples
# --------------------------------------------------------------------------- #
def aggregate(per_pass: list[dict]) -> dict:
    """Merge a list of {layer_idx: {op: stats}} dicts by taking max/mean of scalars.

    For distribution stats we keep the worst-case (max) of abs_max, q8_relerr,
    outlier ratio across samples — those are the clipping-relevant extremes — and
    mean of abs_mean. We also report the layer/op it came from.
    """
    keys_worst = {
        "abs_max", "abs_p99", "abs_p999", "q8_relerr", "outlier_ratio_3sigma", "std"
    }
    merged_layers: dict[int, dict[str, dict[str, float]]] = {}

    # collect: layer -> op -> list of stat dicts across passes
    bucket: dict[tuple[Any, str], list[dict]] = defaultdict(list)
    layer_ids: set = set()
    for p in per_pass:
        for lid, ops in p.items():
            layer_ids.add(lid)
            for op, st in ops.items():
                bucket[(lid, op)].append(st)

    for lid in sorted(layer_ids, key=lambda x: (not isinstance(x, int), x)):
        merged_layers[lid] = {}
        for (plid, op), sts in bucket.items():
            if plid != lid:
                continue
            agg: dict[str, float] = {}
            for k in sts[0]:
                vals = [s.get(k, 0.0) for s in sts if isinstance(s.get(k, 0.0), (int, float))]
                if not vals:
                    continue
                if k in keys_worst:
                    agg[k] = max(vals)
                elif k == "n":
                    agg[k] = max(vals)
                else:
                    agg[k] = sum(vals) / len(vals)
            merged_layers[lid][op] = agg
    return merged_layers


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def load_model(model_path: str, device: str):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    # use the text-only causal LM loader like export_gptq_hf
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    is_qwen35 = str(config.model_type).startswith("qwen3_5")
    auto = AutoModelForImageTextToText if is_qwen35 else AutoModelForCausalLM
    dtype = torch.bfloat16 if is_qwen35 else torch.float16
    model = auto.from_pretrained(
        model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        attn_implementation="eager",
    )
    model.eval()
    model.to(device)
    return model, config


def run(
    model_path: str,
    out_dir: str,
    *,
    device: str = "cuda:4",
    n_samples: int = 8,
    max_layers: int | None = None,
) -> str:
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"* Loading model from {model_path} on {device} ...")
    model, config = load_model(model_path, device)
    n_layers = config.text_config.num_hidden_layers if hasattr(config, "text_config") else config.num_hidden_layers
    layer_types = (
        config.text_config.layer_types if hasattr(config, "text_config") else config.layer_types
    )

    probe = Probe()
    probe.attach(model)
    print("* Probes attached. Loading pileval calibration data ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    samples = get_calib_dataset(
        data="pileval", tokenizer=tokenizer, n_samples=n_samples, block_size=512, exact_blocks=True
    )
    samples = samples[:n_samples]
    print(f"* Running forward on {len(samples)} sequences (seqlen=512) ...")

    per_pass: list[dict] = []
    for i, s in enumerate(samples):
        probe.cap.by_layer.clear()
        probe.cap.global_.clear()
        ids = s.to(device)
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        # snapshot this pass: deep-ish copy of scalar dicts
        snap = {
            lid: {op: dict(st) for op, st in ops.items()}
            for lid, ops in probe.cap.by_layer.items()
        }
        if max_layers is not None:
            snap = {lid: ops for lid, ops in snap.items() if isinstance(lid, int) and lid < max_layers}
        snap["__global__"] = {op: dict(st) for op, st in probe.cap.global_.items()}
        per_pass.append(snap)
        gc.collect()
        torch.cuda.empty_cache()
        if (i + 1) % 2 == 0 or i == len(samples) - 1:
            print(f"  [{i+1}/{len(samples)}] done")

    probe.detach()

    # split global vs per-layer
    global_passes = [p.pop("__global__", {}) for p in per_pass]
    merged = aggregate(per_pass)
    merged_global = {}
    all_keys = set()
    for g in global_passes:
        all_keys.update(g.keys())
    for k in sorted(all_keys):
        sts = [g[k] for g in global_passes if k in g]
        agg: dict[str, float] = {}
        keys_worst = {"abs_max", "abs_p99", "abs_p999", "q8_relerr", "outlier_ratio_3sigma", "std"}
        for kk in sts[0]:
            vals = [s.get(kk, 0.0) for s in sts if isinstance(s.get(kk, 0.0), (int, float))]
            if not vals:
                continue
            agg[kk] = max(vals) if kk in keys_worst else (max(vals) if kk == "n" else sum(vals)/len(vals))
        merged_global[k] = agg

    result = {
        "model_path": model_path,
        "device": device,
        "n_samples": len(samples),
        "seqlen": 512,
        "num_hidden_layers": n_layers,
        "layer_types": layer_types,
        "global": merged_global,
        "layers": {str(k): v for k, v in merged.items()},
    }
    json_path = out / "activation_stats.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"* Wrote {json_path}")
    return os.fspath(json_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Activation distribution probe")
    p.add_argument("--model_path", default="/mnt/data2/models/Qwen3.5-35B-A3B")
    p.add_argument(
        "--out_dir",
        default=str(_LLAMA_CPP / "results" / "2026-08-10_Qwen3.5-35B-A3B_Benchmark" / "activation_stats"),
    )
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--max_layers", type=int, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(
        args.model_path,
        args.out_dir,
        device=args.device,
        n_samples=args.n_samples,
        max_layers=args.max_layers,
    )


if __name__ == "__main__":
    main()
