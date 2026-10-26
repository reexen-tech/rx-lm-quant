"""Bounded-memory Qwen4Exp checkpoint access for SpinQuant and GPTQ."""

from __future__ import annotations

import bisect
import json
import os
import re
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from llm_quant.artifacts import build_source_signature, canonical_digest
from llm_quant.spinquant.hadamard import random_permutation_matrix
from llm_quant.spinquant.rotate import _qwen4exp_r1_indices


class CheckpointIndex:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        index = self.root / "model.safetensors.index.json"
        if index.is_file():
            self.payload = json.loads(index.read_text())
            self.weight_map = self.payload["weight_map"]
        else:
            files = sorted(self.root.glob("*.safetensors"))
            if len(files) != 1:
                raise FileNotFoundError(f"expected one safetensors file or index in {self.root}")
            with safe_open(files[0], framework="pt", device="cpu") as handle:
                self.weight_map = {key: files[0].name for key in handle.keys()}
            self.payload = None
        self.by_file: dict[str, list[str]] = {}
        for key, filename in self.weight_map.items():
            self.by_file.setdefault(filename, []).append(key)
        for filename in self.by_file:
            if not (self.root / filename).is_file():
                raise FileNotFoundError(self.root / filename)

    def tensor(self, key: str) -> torch.Tensor:
        with safe_open(self.root / self.weight_map[key], framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)

    def copy_support_files(self, destination: Path, *, links: bool = False) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        for path in self.root.iterdir():
            if not path.is_file() or path.suffix == ".safetensors":
                continue
            if path.name in {"spinquant_export_meta.json", "gptq_export_meta.json"}:
                continue
            target = destination / path.name
            if target.exists() or target.is_symlink():
                continue
            if links:
                target.symlink_to(path)
            else:
                shutil.copy2(path, target)

    def link_weights(self, destination: Path) -> None:
        self.copy_support_files(destination, links=True)
        for filename in self.by_file:
            target = destination / filename
            if not target.exists():
                target.symlink_to(self.root / filename)


def _rotation_for_key(key: str) -> tuple[int, bool, bool] | None:
    """(dimension, use signs, repeat over hyper-connection streams)."""
    prefix = "model.language_model."
    if key in {"lm_head.weight", prefix + "embed_tokens.weight"}:
        return 1, True, False
    name = key.removeprefix(prefix)
    if name.startswith("hyper_connection_mixer.") and key.startswith(prefix):
        suffix = name.removeprefix("hyper_connection_mixer.")
    elif name.startswith("layers.") and key.startswith(prefix):
        parts = name.split(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            return None
        suffix = parts[2]
    else:
        return None

    if suffix == "hc_norm.weight":
        return 0, False, True
    for branch in ("attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."):
        if suffix.startswith(branch):
            suffix = suffix[len(branch):]
            break
    if suffix in {"hc_norm.weight"}:
        return 0, False, True
    if suffix in {"input_mix_weight_down.weight", "block_inject_weight.weight"}:
        return 1, True, True
    if suffix in {"input_mix_weight_up.weight", "input_mix_weight_up.bias"}:
        return 0, False, True
    if suffix == "mlp.gate.weight" or suffix == "mlp.shared_expert_gate.weight":
        return 1, True, False
    if suffix == "mlp.experts.gate_up_proj":
        return 2, True, False
    if suffix == "mlp.experts.down_proj":
        return 1, True, False
    if re.fullmatch(r"mlp\.experts\.\d+\.(gate_proj|up_proj|gate_up_proj)\.weight", suffix):
        return 1, True, False
    if re.fullmatch(r"mlp\.experts\.\d+\.down_proj\.weight", suffix):
        return 0, True, False
    input_paths = (
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.indexer.index_qk_proj", "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
    )
    output_paths = ("self_attn.o_proj", "linear_attn.out_proj", "mlp.shared_expert.down_proj")
    for path in input_paths:
        if suffix == path + ".weight":
            return 1, True, False
    for path in output_paths:
        if suffix in {path + ".weight", path + ".bias"}:
            return 0, True, False
    if suffix == "ple.key_proj.weight" or suffix == "ple.key_proj.bias":
        return 0, True, True
    if suffix in {"ple.value_proj.weight", "ple.value_proj.bias"}:
        return 0, True, False
    if suffix in {"ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight", "ple.conv1d.weight"}:
        return 0, False, True
    if suffix == "ple.conv1d.bias":
        return 0, True, True
    return None


def _rotate_tensor(tensor: torch.Tensor, spec: tuple[int, bool, bool], indices: torch.Tensor,
                   signs: torch.Tensor, hc_count: int) -> torch.Tensor:
    dim, signed, hyper = spec
    if hyper:
        count = torch.arange(hc_count, dtype=torch.long)
        idx = (indices[None, :] + count[:, None] * len(indices)).flatten()
        sgn = signs.repeat(hc_count)
    else:
        idx, sgn = indices, signs
    if tensor.shape[dim] != idx.numel():
        raise ValueError(f"rotation dimension {tensor.shape[dim]} != {idx.numel()}")
    result = tensor.index_select(dim, idx)
    if signed:
        shape = [1] * result.ndim
        shape[dim] = -1
        result = result * sgn.to(result.dtype).reshape(shape)
    return result.contiguous()


def export_spinquant_shards(source: Path, destination: Path, *, seed: int,
                            r1_path: str | None, save_r1_path: str | None,
                            resume: bool) -> dict:
    index = CheckpointIndex(source)
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "qwen4_exp":
        raise ValueError("streaming SpinQuant currently supports qwen4_exp only")
    hidden = int(config["text_config"]["hidden_size"])
    hc_count = int(config["text_config"]["hc_count"])
    r1 = (torch.load(r1_path, map_location="cpu", weights_only=True) if r1_path
          else random_permutation_matrix(hidden, seed=seed))
    indices, signs = _qwen4exp_r1_indices(r1)
    signature = canonical_digest({"source": build_source_signature(source), "seed": seed,
                                  "r1": canonical_digest({"indices": indices.tolist(), "signs": signs.tolist()})})
    destination.mkdir(parents=True, exist_ok=True)
    progress_path = destination / "spinquant_shards_progress.json"
    if progress_path.exists():
        previous = json.loads(progress_path.read_text())
        if previous.get("signature") != signature:
            raise ValueError("SpinQuant checkpoint changed; use a clean output directory")
    elif any(destination.glob("*.safetensors")):
        raise ValueError("SpinQuant output shards exist without progress metadata")
    progress_path.write_text(json.dumps({"signature": signature}))
    if save_r1_path:
        torch.save(r1.cpu(), save_r1_path)
    index.copy_support_files(destination)
    transformed = sum(_rotation_for_key(key) is not None for key in index.weight_map)
    for number, (filename, keys) in enumerate(sorted(index.by_file.items()), 1):
        target = destination / filename
        if target.is_file():
            if not resume:
                raise FileExistsError(f"existing SpinQuant shard requires --resume: {target}")
            with safe_open(target, framework="pt", device="cpu") as existing:
                if set(existing.keys()) != set(keys):
                    raise ValueError(f"incomplete SpinQuant shard: {target}")
            print(f"* SpinQuant shard {number}/{len(index.by_file)} reused: {filename}", flush=True)
            continue
        selected = [key for key in keys if _rotation_for_key(key) is not None]
        if not selected:
            # Checkpoints may belong to another user; protected_hardlinks=1
            # rejects hard links even when the tensors are readable.
            target.symlink_to(index.root / filename)
        else:
            with safe_open(index.root / filename, framework="pt", device="cpu") as handle:
                tensors = {}
                for key in keys:
                    value = handle.get_tensor(key)
                    spec = _rotation_for_key(key)
                    tensors[key] = (_rotate_tensor(value, spec, indices, signs, hc_count)
                                    if spec else value)
            tmp = destination / (filename + ".tmp")
            save_file(tensors, tmp, metadata={"format": "pt"})
            os.replace(tmp, target)
        print(f"* SpinQuant shard {number}/{len(index.by_file)} saved: {filename}", flush=True)
    return {"model_family": "qwen4exp", "hidden_size": hidden, "seed": seed,
            "r1_orthogonality_error": 0.0, "apply_r2": False, "apply_r4": False,
            "streaming": True, "rotated_tensors": transformed,
            "r1_scheme": "unsigned_permutation"}


class ShardedNgramEmbedding(nn.Module):
    """Read selected PLE rows from HF's 128 source shards without concatenation."""

    def __init__(self, index: CheckpointIndex, key_prefix: str):
        super().__init__()
        self.register_buffer("_weight_marker", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        shards = []
        offset = 0
        for number in range(10000):
            key = f"{key_prefix}.shard_{number}.weight"
            if key not in index.weight_map:
                break
            path = index.root / index.weight_map[key]
            with safe_open(path, framework="pt", device="cpu") as handle:
                rows, width = handle.get_slice(key).get_shape()
            shards.append((offset, offset + rows, path, key, width))
            offset += rows
        if not shards:
            raise ValueError(f"missing n-gram shards for {key_prefix}")
        self.shards = shards
        self.ends = [item[1] for item in shards]

    @property
    def weight(self) -> torch.Tensor:
        return self._weight_marker

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu()
        result = torch.empty((flat.numel(), self.shards[0][4]), dtype=torch.bfloat16)
        grouped: dict[int, list[tuple[int, int]]] = {}
        for position, value in enumerate(flat.tolist()):
            shard = bisect.bisect_right(self.ends, value)
            if shard >= len(self.shards) or value < 0:
                raise IndexError(f"n-gram row {value} out of range")
            grouped.setdefault(shard, []).append((position, value - self.shards[shard][0]))
        for shard, rows in grouped.items():
            _, _, path, key, _ = self.shards[shard]
            with safe_open(path, framework="pt", device="cpu") as handle:
                table = handle.get_tensor(key)
                positions = torch.tensor([item[0] for item in rows], dtype=torch.long)
                local_ids = torch.tensor([item[1] for item in rows], dtype=torch.long)
                result.index_copy_(0, positions, table.index_select(0, local_ids))
        return result.reshape(*ids.shape, -1).to(ids.device)


def build_gptq_streaming_model(index: CheckpointIndex, config):
    """Create a meta skeleton, hydrating only text inputs for calibration."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpTextRotaryEmbedding,
    )

    with torch.device("meta"):
        model = Qwen4ExpForConditionalGeneration(config)
    text = model.model.language_model
    weight = index.tensor("model.language_model.embed_tokens.weight")
    text.embed_tokens = nn.Embedding.from_pretrained(
        weight, freeze=True, padding_idx=config.text_config.pad_token_id,
    )
    text.rotary_emb = Qwen4ExpTextRotaryEmbedding(config.text_config)
    model.eval()
    return model


def load_gptq_layer(index: CheckpointIndex, config, layer_index: int) -> nn.Module:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer

    with torch.device("meta"):
        layer = Qwen4ExpTextDecoderLayer(config.text_config, layer_index)
    prefix = f"model.language_model.layers.{layer_index}."
    if layer.ple is not None:
        table_prefix = prefix + "ple.ple_embedding.ngram_embedding"
        if table_prefix + ".shard_0.weight" in index.weight_map:
            layer.ple.ple_embedding.ngram_embedding = ShardedNgramEmbedding(index, table_prefix)
    expected = set(layer.state_dict())
    state = {}
    for name in expected:
        key = prefix + name
        if key in index.weight_map:
            state[name] = index.tensor(key)
        elif name in {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}:
            part = name.rsplit(".", 1)[-1]
            count = int(config.text_config.num_experts)
            if part == "gate_up_proj":
                keys = [
                    (prefix + f"mlp.experts.{i}.gate_proj.weight",
                     prefix + f"mlp.experts.{i}.up_proj.weight")
                    for i in range(count)
                ]
                if any(item not in index.weight_map for pair in keys for item in pair):
                    raise KeyError(f"missing Qwen4Exp layer tensor {key}")
                state[name] = torch.stack([
                    torch.cat((index.tensor(gate), index.tensor(up)), dim=0)
                    for gate, up in keys
                ])
            else:
                keys = [prefix + f"mlp.experts.{i}.{part}.weight" for i in range(count)]
                if any(item not in index.weight_map for item in keys):
                    raise KeyError(f"missing Qwen4Exp layer tensor {key}")
                state[name] = torch.stack([index.tensor(item) for item in keys])
        else:
            raise KeyError(f"missing Qwen4Exp layer tensor {key}")
    incompatible = layer.load_state_dict(state, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f"Qwen4Exp layer {layer_index} did not load exactly: {incompatible}")
    for name, parameter in layer.named_parameters():
        if parameter.device.type == "meta":
            raise ValueError(f"unloaded parameter in layer {layer_index}: {name}")
    for name, buffer in layer.named_buffers():
        if buffer.device.type == "meta":
            raise ValueError(f"unloaded buffer in layer {layer_index}: {name}")
    return layer.eval()
