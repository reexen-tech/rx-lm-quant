"""Export GLM-ASR decoder Q64 directly from the paired BF16 weights."""

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import load_file

from .block_gptq import quantize
from .contract import sha256_file


def check_inputs(src, template):
    for reader in (src, template):
        if any(k.startswith(("reex.glmasr.spin.", "reex.glmasr.text.")) for k in reader.fields):
            raise ValueError("expected original BF16 and unmodified --pure layouts")
    # llama-quantize may reorder tensors when writing a pure layout.
    shapes = {t.name: tuple(t.shape) for t in src.tensors}
    layout = {t.name: tuple(t.shape) for t in template.tensors}
    if len(shapes) != len(src.tensors) or len(layout) != len(template.tensors) or shapes != layout:
        raise ValueError("layout tensor mismatch")


def check_grams(folder, source):
    meta = json.loads((folder / "manifest.json").read_text())
    if meta.get("schema") != "glm-asr-text-grams-v2" or meta.get("source_sha256") != source:
        raise ValueError("incompatible source or Gram schema, run capture_text again")
    for stem in ["head", *(f"h{i}" for i in range(28))]:
        f = folder / (stem + ".safetensors")
        if meta["files"].get(f.name) != sha256_file(f):
            raise ValueError(f"changed calibration matrix {f.name}")
    return meta


def source_tensor(tensor, device):
    return torch.from_numpy(tensor.data.view(np.uint16).copy()).view(torch.bfloat16).float().to(device)


def rotate_tensor(name, weight, norm, rotation):
    if rotation is None:
        return weight
    if weight.ndim == 1:
        if not name.endswith("_norm.weight"):
            raise ValueError(name)
        return torch.ones_like(weight)
    if name.endswith(("attn_output.weight", "ffn_down.weight")):
        return rotation.T @ weight
    if name == "token_embd.weight":
        return weight @ rotation
    return (weight * norm) @ rotation


def gram_key(name):
    if name == "output.weight":
        return "head"
    if name == "token_embd.weight" or name.endswith("_norm.weight"):
        return None
    _, layer, role, _ = name.split(".")
    which = {"attn_q":"q", "attn_k":"q", "attn_v":"q", "attn_output":"o",
             "ffn_gate":"up", "ffn_up":"up", "ffn_down":"down"}
    return layer + "." + which[role]


def norm_name(key):
    if key is None:
        return None
    if key == "head":
        return "output_norm.weight"
    idx, target = key.split(".")
    if target in ("o", "down"):
        return None
    return f"blk.{idx}." + ("attn_norm.weight" if target == "q" else "ffn_norm.weight")


def build_matrix(name, tensor, norms, rotation, gram, bits, device, damp):
    key = gram_key(name)
    norm = norm_name(key)
    w = rotate_tensor(name, source_tensor(tensor, device), norms.get(norm), rotation)
    if w.ndim == 1 or bits == 16:
        return w.bfloat16().cpu().contiguous().view(torch.uint8).numpy()
    h = None
    if gram is not None and key is not None:
        if rotation is not None and norm is not None:
            h = rotation.T @ gram[key + "_norm"] @ rotation
            h = (h + h.T) * 0.5
        else:
            h = gram[key]
    return quantize(w.contiguous(), h, bits, damp).cpu().numpy()


def compose(template, tensors, extra, destination):
    out = gguf.GGUFWriter(destination, "llama")
    for key, field in template.fields.items():
        if key.startswith("GGUF.") or key in ("general.architecture", *extra):
            continue
        out.add_key_value(key, field.contents(), field.types[0], sub_type=field.types[-1])
    for key, value in extra.items():
        out.add_string(key, value)
    digests = {}
    for t in template.tensors:
        payload = np.ascontiguousarray(tensors[t.name])
        if payload.nbytes != t.data.nbytes:
            raise ValueError(f"payload length mismatch {t.name}")
        out.add_tensor(t.name, payload, raw_dtype=t.tensor_type)
        digests[t.name] = hashlib.sha256(payload).hexdigest()
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    result = gguf.GGUFReader(destination)
    if len(result.tensors) != len(template.tensors):
        raise ValueError("missing output tensors")
    for a,b in zip(result.tensors, template.tensors, strict=True):
        if (a.name != b.name or tuple(a.shape) != tuple(b.shape) or a.tensor_type != b.tensor_type
                or hashlib.sha256(a.data).hexdigest() != digests[b.name]):
            raise ValueError(f"output validation failed {a.name}")
    return digests


@torch.no_grad()
def export(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    torch.set_float32_matmul_precision("highest")
    src = gguf.GGUFReader(args.bf16)
    template = gguf.GGUFReader(args.layout)
    check_inputs(src, template)
    for tag in ("source_sha256", "pair_id", "role"):
        if src.get_field("reex.glmasr."+tag).contents() != template.get_field("reex.glmasr."+tag).contents():
            raise ValueError("different source or role")
    storage = "bf16" if args.bits == 16 else f"q{args.bits}_0_64"
    if (src.get_field("reex.glmasr.role").contents() != "text"
            or src.get_field("reex.glmasr.storage_dtype").contents() != "bf16"
            or template.get_field("reex.glmasr.storage_dtype").contents() != storage
            or len(src.tensors) != 255):
        raise ValueError("expected matching modern GLM-ASR text GGUF pair")
    if args.bits == 16 and args.grams:
        raise ValueError("cannot use GPTQ on a floating output")
    extra = {"reex.glmasr.text.method": "gptq" if args.grams else "basic-quantization"}
    rotation = None
    if args.rotation:
        from .spin import deserialize
        descriptor = args.rotation.read_text().strip()
        extra["reex.glmasr.spin.r1"] = descriptor
        rotation = deserialize(descriptor, args.device)
    if args.grams:
        meta = check_grams(args.grams, src.get_field("reex.glmasr.source_sha256").contents())
        extra["reex.glmasr.text.calibration"] = meta["sha256"]
        extra["reex.glmasr.text.grams_sha256"] = sha256_file(args.grams / "manifest.json")
    norms = {t.name:source_tensor(t, args.device) for t in src.tensors if len(t.shape)==1}
    out = {}
    previous = None
    gram = None
    for t in src.tensors:
        if t.tensor_type.name != 'BF16':
            raise ValueError("re-quantization is not permitted")
        key = gram_key(t.name)
        if args.grams and key is not None:
            layer = "head" if key=="head" else "h"+key.split(".")[0]
            if layer != previous:
                gram = load_file(str(args.grams/(layer+".safetensors")), device=args.device)
                previous = layer
        print(t.name,flush=True)
        out[t.name] = build_matrix(t.name,t,norms,rotation,gram,args.bits,args.device,args.damp)
    dest = args.out.with_suffix(".pending.gguf")
    if dest.exists():
        raise FileExistsError(dest)
    digests = compose(template,out,extra,dest)
    dest.rename(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        method=extra, bits=args.bits, source=str(args.bf16), damping=args.damp,
        embedding="basic-quantization" if args.bits!=16 else "bf16",
        tensors=digests), indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("bf16","layout","out","grams","rotation"):
        p.add_argument("--"+item, type=Path, required=item in ("bf16","layout","out"))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--bits",type=int,choices=(4,8,16),default=4)
    p.add_argument("--damp",type=float,default=0.01)
    export(p.parse_args())
