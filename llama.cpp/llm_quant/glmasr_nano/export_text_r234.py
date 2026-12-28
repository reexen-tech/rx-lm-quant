"""Train R2 on calibration Grams, then emit R12, R123, R1234 Q4 GPTQ ablations.

The R1 Q4 checkpoint supplies the unchanged tensors verbatim. All changed
matrices are recomputed from original BF16, and quantized exactly once.
"""

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import torch
from safetensors.torch import load_file, save_file

from llm_quant.gptq.q4_0_64 import unpack_q4_0_64, dequantize_q4_0_64
from llm_quant.spinquant.hadamard import fixed_hadamard_matrix
from .block_gptq import quantize
from .contract import sha256_file
from .export_text_q64 import check_grams, compose, source_tensor
from .spin import deserialize
from .text_rotations import energy, gqa_blocks, r4_blocks, rotate_columns, rotate_gram, rotate_vo, train_r2


def verify_pair(source, base, meta, grams):
    def field(reader, key):
        return reader.get_field("reex.glmasr." + key).contents()

    if any(field(source, k) != field(base, k) for k in ("role", "source_sha256", "pair_id")):
        raise ValueError("different models")
    if (field(source, "role") != "text" or field(source, "storage_dtype") != "bf16"
            or field(base, "storage_dtype") != "q4_0_64" or field(base, "text.method") != "gptq"
            or any(k.startswith("reex.glmasr.spin.") for k in source.fields)
            or any(k.startswith("reex.glmasr.spin.") and k != "reex.glmasr.spin.r1"
                   for k in base.fields)):
        raise ValueError("expected unrotated BF16 and R1-only Q4 GPTQ")
    calibration = check_grams(grams, field(source, "source_sha256"))
    if (field(base, "text.grams_sha256") != sha256_file(grams / "manifest.json")
            or field(base, "text.calibration") != calibration["sha256"]):
        raise ValueError("inconsistent calibration")
    if meta["bits"] != 4 or any(base.get_field(k).contents() != v for k, v in meta["method"].items()):
        raise ValueError("R1 description mismatch")
    shapes = {t.name: tuple(t.shape) for t in source.tensors}
    if len(shapes) != 255 or len(source.tensors) != 255 or len(base.tensors) != 255:
        raise ValueError("expected a GLM-ASR Nano text model")
    if (any(t.tensor_type.name != "BF16" for t in source.tensors)
            or shapes != {t.name: tuple(t.shape) for t in base.tensors}):
        raise ValueError("inconsistent source shapes")
    for t in base.tensors:
        expected = "Q4_0_64" if len(t.shape) == 2 else "BF16"
        if (t.tensor_type.name != expected
                or hashlib.sha256(t.data).hexdigest() != meta["tensors"][t.name]):
            raise ValueError("changed base tensor " + t.name)
    return field(base, "spin.r1")


def decode(data, device):
    codes, scales = unpack_q4_0_64(torch.from_numpy(data.copy()), scale_dtype="bf16")
    return dequantize_q4_0_64(codes.to(device), scales.to(device), scale_dtype="bf16")


def relative_energy(delta, w, h):
    return float(energy(delta, h) / energy(w, h))


def fp_check(v, o, down, r2, r4):
    # Probe batched GQA using actual layer weights. Q and K stand for post-RoPE
    # activations. Check the same normalized R3 on both, with repeated KV heads.
    hidden = torch.randn((11, 2048), device=v.device)
    q = torch.randn((16, 11, 128), device=v.device)
    k = torch.randn((4, 11, 128), device=v.device)
    r3 = fixed_hadamard_matrix(128, device=v.device, dtype=v.dtype)

    def attention(v, o, q, k):
        x = (hidden @ v.T).reshape(11, 4, 128).transpose(0, 1)
        scores = q @ k.repeat_interleave(4, dim=0).transpose(1, 2)
        y = torch.softmax(scores / (128 ** 0.5), dim=-1) @ x.repeat_interleave(4, dim=0)
        return y.transpose(0, 1).reshape(11, 2048) @ o.T

    def relative(a, b):
        value = float((a - b).norm() / a.norm())
        if not value < 1e-5:
            raise ValueError("failed FP32 equivalence")
        return value

    vr, ort = rotate_vo(v, o, r2)
    y = attention(v, o, q, k)
    ff = torch.randn((11, down.size(1)), device=v.device)
    return {
        "r2": relative(y, attention(vr, ort, q, k)),
        "r23": relative(y, attention(vr, ort, q @ r3, k @ r3)),
        "r4": relative(ff @ down.T, rotate_columns(ff, r4) @ rotate_columns(down, r4).T),
    }


def export(args):
    torch.manual_seed(108)
    torch.set_float32_matmul_precision("highest")
    device = args.device
    src = gguf.GGUFReader(args.bf16)
    base = gguf.GGUFReader(args.base)
    meta = json.loads(args.base.with_suffix(".json").read_text())
    r1 = deserialize(verify_pair(src, base, meta, args.grams), device)
    damp = meta["damping"]
    tensors = {t.name: t for t in src.tensors}
    payload = {t.name: t.data for t in base.tensors}
    r4 = r4_blocks(6144, r1.device, r1.dtype)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name in ("r12", "r123", "r1234", "r2"):
        if any(out.glob(name + ".*")):
            raise FileExistsError(out / name)
    rotations, down_payload, stats = {}, {}, []
    for i in range(28):
        h = load_file(str(args.grams / f"h{i}.safetensors"), device=device)
        prefix = f"blk.{i}."
        v_key, o_key, down_key = [prefix + role + ".weight"
                                  for role in ("attn_v", "attn_output", "ffn_down")]
        norm = source_tensor(tensors[prefix + "attn_norm.weight"], device)
        v = (source_tensor(tensors[v_key], device) * norm) @ r1
        o = r1.T @ source_tensor(tensors[o_key], device)
        down = r1.T @ source_tensor(tensors[down_key], device)
        hv = r1.T @ h[f"{i}.q_norm"] @ r1
        hv = (hv + hv.T) * 0.5
        ho, hd = h[f"{i}.o"], h[f"{i}.down"]
        r2, info = train_r2(v, o, hv, ho, steps=args.steps, lr=args.lr)
        info["layer"] = i
        info["fp32_relative"] = fp_check(v, o, down, r2, r4)
        rotations[f"{i}.r2"] = r2.cpu().contiguous()
        vr, ort = rotate_vo(v, o, r2)
        hor = rotate_gram(ho, gqa_blocks(r2, o.size(1)))
        dr = rotate_columns(down, r4)
        hdr = rotate_gram(hd, r4)
        for key, label, w, gram, target, target_gram in (
                (v_key, "v", v, hv, vr, hv), (o_key, "o", o, ho, ort, hor),
                (down_key, "down", down, hd, dr, hdr)):
            packed = quantize(target.contiguous(), target_gram, 4, damp).cpu().numpy()
            info[label] = {
                "baseline_error": relative_energy(decode(payload[key], device) - w, w, gram),
                "rotated_error": relative_energy(decode(packed, device) - target, target, target_gram),
            }
            if key == down_key:
                down_payload[key] = packed
            else:
                payload[key] = packed
        print(i, info["step"], info["fp32_relative"], info["v"], info["o"], info["down"], flush=True)
        stats.append(info)

    save_file(rotations, str(out / "r2.safetensors"))
    r2_sha = sha256_file(out / "r2.safetensors")
    report = dict(steps=args.steps, lr=args.lr, seed=108, bits=4, damping=damp,
                  base_sha256=sha256_file(args.base), bf16_sha256=sha256_file(args.bf16),
                  grams_sha256=sha256_file(args.grams / "manifest.json"),
                  r2_sha256=r2_sha, layers=stats)
    (out / "r2.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    extra = {"reex.glmasr.spin.r2": "learned-vo-128-v1", "reex.glmasr.spin.r2_sha256": r2_sha}
    for variant in ("r12", "r123", "r1234"):
        if variant == "r123":
            extra["reex.glmasr.spin.r3"] = "hadamard-128-v1"
        if variant == "r1234":
            extra["reex.glmasr.spin.r4"] = "hadamard-64-v1"
            payload.update(down_payload)
        tmp = out / (variant + ".pending.gguf")
        digests = compose(base, payload, extra, tmp)
        reader = gguf.GGUFReader(tmp)
        method = {**meta["method"], **extra}
        if any(reader.get_field(k).contents() != v for k, v in method.items()):
            raise ValueError("export metadata mismatch")
        dest = out / (variant + ".gguf")
        tmp.rename(dest)
        data = dict(method=method, bits=4, damping=damp, source=str(args.bf16),
                    base_sha256=report["base_sha256"], embedding=meta["embedding"],
                    artifact_sha256=sha256_file(dest), tensors=digests)
        dest.with_suffix(".json").write_text(json.dumps(data, indent=2))
        print(dest, data["artifact_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bf16", "base", "grams", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0003)
    export(p.parse_args())
