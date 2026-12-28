"""Collect GLM-ASR-Nano encoder/projector GPTQ Grams from real calibration audio."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import hashlib
import wave

import numpy as np
import torch
from safetensors.torch import save_file

from .contract import sha256_file


def waveform(row: dict, root: Path) -> np.ndarray:
    if row.get("source_split") not in {"train", "calibration"}:
        raise ValueError("audio calibration requires an explicit training or calibration split")
    data = (root / row["audio"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"changed calibration WAV: {row['id']}")
    with wave.open(io.BytesIO(data)) as wav:
        n = wav.getnframes()
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000) or not 1600 <= n <= 480000:
            raise ValueError("audio calibration requires mono PCM16 16 kHz clips between 0.1 and 30 seconds")
        raw = wav.readframes(n)
    if len(raw) != n * 2:
        raise ValueError("truncated calibration recording")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def gram_key(name: str) -> str:
    # Q, K and V see the same normalized input.
    return name.replace(".attn_k.", ".attn_q.").replace(".attn_v.", ".attn_q.")


@torch.no_grad()
def collect(model_dir: Path, manifest: Path, output: Path, batch_size: int, device: str) -> None:
    from transformers import GlmAsrForConditionalGeneration, WhisperFeatureExtractor

    digest = sha256_file(manifest)
    rows = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    if (not rows or batch_size < 1 or len(set(r["id"] for r in rows)) != len(rows)
            or len(set(r["sha256"] for r in rows)) != len(rows)):
        raise ValueError("expected a nonempty unique calibration set and a positive batch size")
    output.mkdir(parents=True, exist_ok=False)
    source = sha256_file(model_dir / "model.safetensors")
    model = GlmAsrForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16,
    ).eval().model
    tower = model.audio_tower.to(device)
    projector = model.multi_modal_projector.to(device)
    del model
    spec = json.loads((model_dir / "processor_config.json").read_text())["feature_extractor"]
    processor = WhisperFeatureExtractor.from_dict(spec)
    if len(tower.layers) != 32 or processor.feature_size != 128 or processor.hop_length != 160:
        raise ValueError("unexpected encoder or processor configuration")
    grams: dict[str, torch.Tensor] = {}
    handles = []
    masks = {}

    def hook(layer, name, stage):
        def record(_, args):
            x = args[0][masks[stage]].float()
            grams[name].addmm_(x.T, x)
        grams[name] = torch.zeros((layer.in_features, layer.in_features), dtype=torch.float32, device=device)
        handles.append(layer.register_forward_pre_hook(record))

    for i, layer in enumerate(tower.layers):
        for name, linear in (("attn_q", layer.self_attn.q_proj), ("attn_out", layer.self_attn.o_proj),
                             ("ffn_up", layer.mlp.fc1), ("ffn_down", layer.mlp.fc2)):
            hook(linear, f"a.blk.{i}.{name}.weight", "encoder")
    hook(projector.linear_1, "mm.a.mlp.1.weight", "projector")
    hook(projector.linear_2, "mm.a.mlp.2.weight", "projector")

    frames = {"encoder": 0, "projector": 0}
    try:
        for start in range(0, len(rows), batch_size):
            waves = [waveform(r, manifest.parent) for r in rows[start:start + batch_size]]
            batch = processor(waves, sampling_rate=16000, return_tensors="pt", padding="max_length")
            features = batch.input_features.to(device, dtype=torch.bfloat16)
            # Match the HF 160-sample hop, stride-two conv2 and floor-four stack.
            valid = torch.tensor([(len(x) + 319) // 320 for x in waves], device=device)
            masks["encoder"] = torch.arange(1500, device=device)[None, :] < valid[:, None]
            masks["projector"] = torch.arange(375, device=device)[None, :] < valid[:, None] // 4
            for name, mask in masks.items():
                frames[name] += int(mask.sum())
            hidden = tower(features).last_hidden_state
            projector(hidden.reshape(len(waves), 375, 5120))
            if start % 64 == 0:
                print(f"calibration {start+len(waves)}/{len(rows)}", frames, flush=True)
    finally:
        for handle in handles:
            handle.remove()
    if sha256_file(manifest) != digest or sha256_file(model_dir / "model.safetensors") != source:
        raise ValueError("calibration manifest or HF source changed")
    if not all(torch.isfinite(g).all() and g.diagonal().max() > 0 for g in grams.values()):
        raise ValueError("invalid audio activation Gram")
    gram_file = output / "grams.safetensors"
    save_file({k: v.cpu() for k, v in grams.items()}, str(gram_file))
    info = {"schema": 1, "hf_weights_sha256": source, "calibration_sha256": digest, "count": len(rows),
            "frames": frames, "tensors": len(grams), "grams_sha256": sha256_file(gram_file)}
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--batch-size", type=int, default=8)
    args = cli.parse_args()
    collect(args.model, args.manifest, args.output, args.batch_size, args.device)
