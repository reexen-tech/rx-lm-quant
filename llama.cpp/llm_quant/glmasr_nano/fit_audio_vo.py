"""Fit per-head bias-preserving V/O rotations to calibrated Q4 reconstruction error."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .audio_gptq import as_float, head_rotations, rotate_columns, rotate_vo
from .audio_quant_plan import LEARNED_VO_ROTATION
from .contract import sha256_file
from .verify_audio_quant import read_audio_gguf


def cayley_rotation(bias, params):
    """Rotate only the orthogonal complement of each head's V bias."""
    initial = head_rotations(bias)
    unit = torch.nn.functional.normalize(bias.double().reshape(-1, 64, 1), dim=1, eps=1e-30)
    eye = torch.eye(64, device=unit.device, dtype=unit.dtype)
    project = eye - unit @ unit.mT
    skew = project @ (params.double() - params.double().mT) @ project
    return initial @ torch.linalg.solve(eye + skew, eye - skew)


def energy(w, h):
    # trace(W H W^T), equivalent to squared response norm over all valid frames.
    return ((w @ h) * w).sum()


def q4_proxy(w):
    # Freeze the current grid while solving for the continuous rotation.
    # Recompute the grid after each update. The regularizer estimates the
    # mean quantization noise of a uniform bin and discourages large scales.
    groups = w.reshape(w.shape[0], -1, 64)
    d = groups.gather(-1, groups.detach().abs().argmax(-1, keepdim=True)) / -8
    saved = d.detach().bfloat16().float()
    inv = torch.where(saved == 0, 0., saved.reciprocal())
    q = (groups.detach() * inv).round().clamp(-8, 7) * saved
    return q.reshape_as(w), d.squeeze(-1).square().mean()


def fit_layer(wv, wo, hv, ho, bias, steps, lr):
    if steps < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("expected positive learning rate and number of steps")
    params = torch.nn.Parameter(torch.zeros_like(head_rotations(bias)))
    optim = torch.optim.Adam([params], lr=lr)
    norm_v, norm_o = energy(wv, hv), energy(wo, ho)
    noise_v = hv.trace() * wv.shape[0] / 12
    noise_o = ho.trace() * wo.shape[0] / 12
    best = None
    for i in range(steps + 1):
        r = cayley_rotation(bias, params)
        rot = r.float()
        vr = rotate_columns(wv.T, rot).T
        out = rotate_columns(wo, rot)
        qv, dv = q4_proxy(vr)
        qo, do = q4_proxy(out)
        # Undo the rotation on the quantized projections to measure error in
        # the original basis of the two cached Grams.
        err_v = energy(rotate_columns(qv.T, rot.mT).T - wv, hv) / norm_v
        err_o = energy(rotate_columns(qo, rot.mT) - wo, ho) / norm_o
        loss = err_v + err_o + dv * noise_v / norm_v + do * noise_o / norm_o
        if not torch.isfinite(loss):
            raise ValueError("invalid rotation loss")
        metrics = {"step": i, "objective": loss.item(), "v": err_v.item(), "o": err_o.item()}
        if i == 0:
            first = metrics
        if best is None or metrics["objective"] < best["objective"]:
            best, rotation = metrics, r.detach()
        if i != steps:
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.param_groups[0]["lr"] = lr * (1 + math.cos(math.pi * i / steps)) / 2
            optim.step()
    return rotation, {"initial": first, "selected": best}


def fit(audio, hessian_dir, manifest, output, steps=64, lr=0.001, device="cuda"):
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    torch.set_float32_matmul_precision("highest")
    source = read_audio_gguf(audio)
    if source.get_field("reex.glmasr.storage_dtype").contents() != "bf16":
        raise ValueError("expected unquantized audio GGUF")
    by_name = {t.name: t for t in source.tensors}
    info = json.loads((hessian_dir / "manifest.json").read_text())
    grams = hessian_dir / "grams.safetensors"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if (info["schema"] != 1 or info["count"] != len(rows) or not rows
            or sha256_file(manifest) != info["calibration_sha256"] or sha256_file(grams) != info["grams_sha256"]
            or any(r.get("source_split") not in ("train", "calibration") for r in rows)):
        raise ValueError("unexpected calibration source")
    metadata = {"policy": LEARNED_VO_ROTATION, "source_sha256": sha256_file(audio),
                "grams_sha256": info["grams_sha256"], "calibration_sha256": info["calibration_sha256"]}
    report = {"metadata": metadata, "steps": steps, "lr": lr, "layers": {}, "count": len(rows)}
    tensors = {}
    with safe_open(grams, framework="pt", device="cpu") as reader:
        for idx in range(source.get_field("clip.audio.block_count").contents()):
            name = f"a.blk.{idx}"
            bias = as_float(by_name[name+".attn_v.bias"], device)
            wv = as_float(by_name[name+".attn_v.weight"], device)
            wo = as_float(by_name[name+".attn_out.weight"], device)
            hv = reader.get_tensor(name+".attn_q.weight").to(device)
            ho = reader.get_tensor(name+".attn_out.weight").to(device)
            r, record = fit_layer(wv, wo, hv, ho, bias, steps, lr)
            rotate_vo(wv, hv, bias, True, r)
            tensors[name] = r.cpu().contiguous()
            report["layers"][name] = record
            print(name, record, flush=True)
    if not any(rec["selected"]["step"] for rec in report["layers"].values()):
        raise RuntimeError("no rotation improved on the initial solution")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata=metadata)
    report["sha256"] = sha256_file(output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("audio", "hessian-dir", "manifest", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cuda")
    fit(**vars(parser.parse_args()))
