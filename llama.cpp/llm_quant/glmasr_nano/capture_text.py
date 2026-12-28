"""Capture GLM-ASR's true projected speech + prompt + reference calibration inputs."""
import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoProcessor, GlmAsrForConditionalGeneration

from .contract import build_source_identity, sha256_file


def load_source(path, device):
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = GlmAsrForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).eval()
    lm = model.model.language_model
    # Some Transformers versions tie two physically distinct source parameters.
    with safe_open(str(path / "model.safetensors"), framework="pt") as source:
        for target, key in ((lm.embed_tokens, "language_model.model.embed_tokens.weight"),
                            (model.lm_head, "language_model.lm_head.weight")):
            target.weight = torch.nn.Parameter(source.get_tensor(key).clone(), requires_grad=False)
        for name, param in lm.named_parameters():
            if not torch.equal(param, source.get_tensor("language_model.model." + name)):
                raise ValueError(f"source mismatch for {name}")
    return processor, model.to(device).requires_grad_(False)


def utterance(processor, row, base):
    wav = base / row["audio"]
    if hashlib.sha256(wav.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"changed audio {row['id']}")
    with wave.open(str(wav)) as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError("expected mono 16k PCM16")
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768
    parts = [{"type":"audio", "audio":audio},
             {"type":"text", "text":processor.default_transcription_prompt}]
    x = processor.apply_chat_template([{"role":"user","content":parts}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    y = processor.tokenizer.encode(row["text"], add_special_tokens=False)
    if not y or len(x["input_ids"][0]) + len(y) >= 8192:
        raise ValueError("invalid reference or context limit")
    return x, y


@torch.no_grad()
def prepare(processor, model, source, records, batch):
    for offset in range(0, len(records), batch):
        raw = [utterance(processor, item, source.parent) for item in records[offset:offset+batch]]
        mels = torch.cat([r["input_features"] for r, _ in raw]).to(model.device, dtype=model.dtype)
        masks = torch.cat([r["input_features_mask"] for r, _ in raw]).to(model.device)
        speech = model.model.get_audio_features(mels, masks, return_dict=True).pooler_output
        cursor = 0
        for prompt, target in raw:
            tokens = torch.cat([prompt["input_ids"][0], torch.tensor(target)]).to(model.device)
            pos = tokens == model.config.audio_token_id
            length = int(pos.sum())
            embeds = model.model.language_model.embed_tokens(tokens)
            embeds[pos] = speech[cursor:cursor+length]
            cursor += length
            yield tokens, embeds, len(target)
        if cursor != len(speech):
            raise RuntimeError("audio and prompt lengths do not match")


def install_hooks(model, target_lengths):
    # Capture each shared input once. Keep a separate Gram for the residual
    # stream before norm scales are folded into the rotated linear weights.
    stats, handles = {}, []
    def attach(mod, key):
        def capture(_, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            if key == "head_norm":
                x = x[-target_lengths[-1]-1:-1]
            if key.endswith("_norm"):
                x = x * torch.rsqrt(x.square().mean(-1,keepdim=True) + mod.variance_epsilon)
            if key not in stats:
                stats[key] = torch.zeros((x.shape[1], x.shape[1]),device=x.device)
            stats[key].addmm_(x.T, x)
        handles.append(mod.register_forward_pre_hook(capture))
    lm = model.model.language_model
    for i, layer in enumerate(lm.layers):
        attach(layer.input_layernorm, f"{i}.q_norm")
        attach(layer.self_attn.q_proj, f"{i}.q")
        attach(layer.self_attn.o_proj, f"{i}.o")
        attach(layer.post_attention_layernorm, f"{i}.up_norm")
        attach(layer.mlp.up_proj, f"{i}.up")
        attach(layer.mlp.down_proj, f"{i}.down")
    attach(lm.norm, "head_norm")
    return stats, handles


@torch.no_grad()
def capture(args):
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("batch size and limit must be positive")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate data")
    args.out.mkdir(parents=True, exist_ok=False)
    proc, model = load_source(args.hf, "cuda")
    torch.set_float32_matmul_precision("highest")
    saved = {}
    sizes = []
    stats, handles = install_hooks(model, sizes) if not args.inputs_only else ({}, [])
    try:
        for i, (ids, embeds, n) in enumerate(prepare(proc, model, args.manifest, rows, args.batch)):
            saved[f"{i}.tokens"] = ids.cpu()
            saved[f"{i}.embeds"] = embeds.cpu()
            sizes.append(n)
            if not args.inputs_only:
                z = model.model.language_model(inputs_embeds=embeds[None],use_cache=False).last_hidden_state[0]
                x = z[-n-1:-1].float()
                if "head" not in stats:
                    stats["head"] = torch.zeros((x.shape[1],x.shape[1]),device=x.device)
                stats["head"].addmm_(x.T,x)
            if i % 32 == 0:
                print(i, len(rows), len(ids), n, flush=True)
    finally:
        for h in handles:
            h.remove()
    save_file(saved, str(args.out / "inputs.safetensors"))
    if stats:
        for i in range(28):
            block = {k:v.cpu() for k,v in stats.items() if k.startswith(f"{i}.")}
            save_file(block, str(args.out / f"h{i}.safetensors"))
        save_file({k:v.cpu() for k,v in stats.items() if k.startswith("head")},
                  str(args.out / "head.safetensors"))
    selected = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    meta = dict(rows=len(rows), ids=[r["id"] for r in rows], target_lengths=sizes,
                source_sha256=build_source_identity(args.hf)["source_sha256"],
                manifest_sha256=sha256_file(args.manifest),
                sha256=hashlib.sha256(selected).hexdigest(), schema="glm-asr-text-grams-v2",
                files={p.name: sha256_file(p) for p in sorted(args.out.glob("*.safetensors"))})
    (args.out / "manifest.json").write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("hf", "manifest", "out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--limit",type=int)
    p.add_argument("--inputs-only",action="store_true")
    capture(p.parse_args())
