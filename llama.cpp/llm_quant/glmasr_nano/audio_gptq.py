"""Export original BF16 GLM-ASR audio with calibrated Q64 GPTQ and optional local V/O rotation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import gguf
import numpy as np
import torch
from safetensors import safe_open

from .audio_calibrate import gram_key
from .audio_quant_plan import AudioQuantPlan, AudioTensorPlan, LEARNED_VO_ROTATION, VO_ROTATION
from .block_gptq import quantize
from .contract import build_source_identity, sha256_file, validate_current_pair_metadata
from .verify_audio_quant import describe_audio_tensors, metadata_values, read_audio_gguf, verify_audio_weights


def head_rotations(bias: torch.Tensor) -> torch.Tensor:
    """Orthogonal R per head with b R = b. V and O are fused offline, all biases stay BF16."""
    b = bias.to(torch.float64).view(-1, 64)
    h = b.new_ones(1, 1)
    for _ in range(6):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    h = h / 8
    # Reflect bH onto b. A zero difference needs no reflection.
    delta = b @ h - b
    v = torch.nn.functional.normalize(delta, dim=1, eps=1e-30)
    return h - 2 * (v @ h.T).unsqueeze(2) * v.unsqueeze(1)


def rotate_columns(weight: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """Right multiplication by the block-diagonal matrix of per-head rotations."""
    heads = weight.reshape(weight.shape[0], -1, 64).transpose(0, 1)
    return (heads @ rotations).transpose(0, 1).reshape_as(weight)


def rotate_vo(weight: torch.Tensor, gram: torch.Tensor, bias: torch.Tensor, value: bool, rotations=None):
    r = head_rotations(bias) if rotations is None else rotations.double()
    if r.shape != (bias.numel() // 64, 64, 64):
        raise ValueError("incorrect V/O rotation shape")
    ident = torch.eye(64, dtype=r.dtype, device=r.device)
    if not torch.allclose(r.transpose(1, 2) @ r, ident, atol=1e-10, rtol=0):
        raise ValueError("non-orthogonal V/O rotation")
    b = bias.double().view(-1, 1, 64)
    if not torch.allclose(b @ r, b, atol=1e-10, rtol=0):
        raise ValueError("V/O rotation did not preserve the original V bias")
    if value:
        return rotate_columns(weight.T.double(), r).T.float().contiguous(), gram
    # X' = X R, hence the calibrated input Gram for O becomes R^T H R.
    g = rotate_columns(rotate_columns(gram.double(), r).T, r).T
    return rotate_columns(weight.double(), r).float(), ((g + g.T) / 2).float()


def tensor_sha(array):
    return hashlib.sha256(memoryview(array)).hexdigest()


def as_float(tensor, device):
    return torch.from_numpy(tensor.data.copy()).view(torch.bfloat16).to(device, dtype=torch.float32)


@torch.no_grad()
def export_audio(model_dir, audio, text, hessian_dir, output, bits=4, damp=0.01, rotate=False, device="cuda",
                 learned=None):
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    source = read_audio_gguf(audio)
    metadata = metadata_values(source)
    source_id = build_source_identity(model_dir)
    original_text = metadata_values(gguf.GGUFReader(text))
    pair = validate_current_pair_metadata(original_text, metadata, source_id["source_sha256"])
    if pair != {"text": "bf16", "audio": "bf16"}:
        raise ValueError("expected an original BF16 pair")
    inventory = describe_audio_tensors(metadata)
    by_name = {t.name: t for t in source.tensors}
    if set(inventory) != set(by_name):
        raise ValueError("unexpected source inventory")
    info = json.loads((hessian_dir / "manifest.json").read_text())
    grams = hessian_dir / "grams.safetensors"
    hf_weight = next(item for item in source_id["files"] if item["path"] == "model.safetensors")
    if (info["schema"] != 1 or info["hf_weights_sha256"] != hf_weight["sha256"]
            or sha256_file(grams) != info["grams_sha256"]):
        raise ValueError("calibration cache does not match the source")
    target = f"Q{bits}_0_64"
    if bits not in (4, 8):
        raise ValueError("expected Q4 or Q8")
    rotations = {}
    if learned is not None:
        if rotate or bits != 4:
            raise ValueError("learned V/O requires Q4 and excludes fixed rotation")
        with safe_open(learned, framework="pt", device=device) as reader:
            if reader.metadata() != {"policy": LEARNED_VO_ROTATION, "source_sha256": sha256_file(audio),
                                     "grams_sha256": info["grams_sha256"],
                                     "calibration_sha256": info["calibration_sha256"]}:
                raise ValueError("learned rotations do not match calibration or BF16 source")
            rotations = {k: reader.get_tensor(k) for k in reader.keys()}
        if set(rotations) != {name.rsplit(".", 2)[0] for name in inventory if name.endswith(".attn_v.weight")}:
            raise ValueError("missing or unexpected audio layer rotation")
    output.parent.mkdir(exist_ok=True, parents=True)
    writer = gguf.GGUFWriter(output, "clip")
    payload = hashlib.sha256()
    records = []
    count = 0
    with safe_open(grams, framework="pt", device="cpu") as reader:
        if set(reader.keys()) != {gram_key(name) for name, spec in inventory.items() if spec.quantize}:
            raise ValueError("calibration Gram inventory mismatch")
        for tensor in source.tensors:
            name = tensor.name
            spec = inventory[name]
            if tuple(tensor.shape) != spec.shape or tensor.tensor_type.name != "BF16":
                raise ValueError(f"invalid BF16 source: {name}")
            if spec.quantize:
                weight = as_float(tensor, device)
                gram = reader.get_tensor(gram_key(name)).to(device)
                if (rotate or rotations) and name.endswith((".attn_v.weight", ".attn_out.weight")):
                    layer = name.rsplit(".", 2)[0]
                    bias = as_float(by_name[layer+".attn_v.bias"], device)
                    weight, gram = rotate_vo(weight, gram, bias, name.endswith(".attn_v.weight"),
                                             rotations.get(layer))
                data = quantize(weight, gram, bits, damp).contiguous().cpu().numpy()
                if data.dtype != np.uint8 or data.shape != (spec.shape[1], spec.shape[0] // 64 * (2 + 8 * bits)):
                    raise ValueError(f"unexpected packed shape: {name}")
                count += 1
                if count % 16 == 0:
                    print(f"quantized {count} matrices", flush=True)
            else:
                data = tensor.data
            dtype = target if spec.quantize else "BF16"
            writer.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType[dtype])
            records.append(AudioTensorPlan(name, spec.role, "BF16", dtype, spec.shape, spec.shape,
                                           "target-linear" if spec.quantize else spec.role,
                                           tensor_sha(tensor.data), tensor_sha(data)))
            payload.update(memoryview(data))
            payload.update(bytes(-data.nbytes % 32))
    rotation = LEARNED_VO_ROTATION if rotations else VO_ROTATION if rotate else "none"
    plan = AudioQuantPlan(sha256_file(audio), sha256_file(text), tuple(sorted(records, key=lambda t: t.name)),
                          mode=f"w{bits}a8", calibration_sha256=info["calibration_sha256"],
                          rotation=rotation)
    updates = {
        "general.file_type": int(gguf.LlamaFileType["MOSTLY_" + target]),
        "reex.glmasr.storage_dtype": target.lower(),
        "reex.glmasr.audio.weight_storage": target + "+BF16",
        "reex.glmasr.source_storage_dtype": "bf16",
        "reex.glmasr.audio.weight_quantization": "gptq",
        "reex.glmasr.quant.scale_dtype": "bf16",
        "reex.glmasr.audio.payload_sha256": payload.hexdigest(),
    } | plan.to_metadata()
    for k, v in metadata.items():
        if k not in updates and k != "general.architecture":
            writer.add_key_value(k, v, *source.fields[k].types)
    for k, v in updates.items():
        {str: writer.add_string, int: writer.add_uint32, bool: writer.add_bool, list: writer.add_array}[type(v)](k, v)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        part = Path(tmp) / "candidate.gguf"
        writer.write_header_to_file(part)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        counts = verify_audio_weights(audio, part)
        validate_current_pair_metadata(original_text, metadata_values(read_audio_gguf(part)))
        report = {"source": source_id["source_sha256"], "plan": plan.digest, "rotation": plan.rotation,
                  "bits": bits, "damp": damp, "quantizer": "gptq", "counts": counts,
                  "artifact_sha256": sha256_file(part), "calibration": info}
        if learned is not None:
            report["learned_sha256"] = sha256_file(learned)
        output.hardlink_to(part)
        output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "audio", "text", "hessian-dir", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p.add_argument("--damp", type=float, default=0.01)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--rotate", action="store_true")
    variant.add_argument("--learned", type=Path)
    p.add_argument("--device", default="cuda")
    export_audio(**vars(p.parse_args()))
