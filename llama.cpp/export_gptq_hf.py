#!/usr/bin/env python3
"""Export physical Q64 GPTQ artifacts for supported model families."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from llm_quant.adapters import needs_trust_remote_code, resolve_model_adapter
from llm_quant.artifacts import build_source_signature
from llm_quant.models.kimi_linear import ensure_kimi_remote_code
from llm_quant.gptq.formats import format_for_bits, format_for_name
from llm_quant.gptq.layer_runner import run_gptq
from llm_quant.gptq.metadata import fixed_gptq_config
from llm_quant.gptq.scale import DEFAULT_SCALE_DTYPE, ScaleDTypeName
from llm_quant.gptq.sidecar import SidecarShardWriter
from llm_quant.qwen4exp_streaming import (
    CheckpointIndex, build_gptq_streaming_model, load_gptq_layer,
)


def _export_family_label(adapter, source: Path) -> str:
    name = source.name
    if adapter.model_family == "kimi_linear":
        return name
    if adapter.model_type == "qwen3_5":
        lowered = name.lower()
        if "3.8" in name or name.startswith("Qwen3.8") or "27b" in lowered:
            return "Qwen3.8-27B"
        if "35b" in lowered:
            return "Qwen3.5-35B-A3B"
        if "9b" in lowered:
            return "Qwen3.5-9B"
    return {
        "qwen4_exp": "Qwen3.8-Flash-Next",
        "qwen3_5_moe": "Qwen3.5-35B-A3B",
        "qwen3_5": "Qwen3.5-9B",
        "qwen3": "Qwen3-8B",
    }.get(adapter.model_type, name)


def export_gptq_hf(
    model_path: str,
    output_dir: str,
    *,
    device: str = "cuda",
    resume: bool = False,
    max_layers: int | None = None,
    expert_hessian_weighting: str = "route_squared",
    bits: int = 4,
    format_name: str | None = None,
    scale_dtype: ScaleDTypeName = DEFAULT_SCALE_DTYPE,
    calib_data: str = "pileval",
    n_samples: int = 128,
    seq_len: int = 512,
    streaming: bool = False,
) -> str:
    """Quantize in place and save fake HF plus an exact Q64 sidecar."""

    source = Path(model_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if source == destination:
        raise ValueError("output_dir must differ from model_path")
    if expert_hessian_weighting not in {"none", "route_squared"}:
        raise ValueError(
            f"unsupported expert Hessian weighting: "
            f"{expert_hessian_weighting}"
        )
    block_format = (
        format_for_name(format_name, scale_dtype=scale_dtype)
        if format_name
        else format_for_bits(bits, scale_dtype=scale_dtype)
    )
    if block_format.bits != bits:
        raise ValueError(f"{block_format.name} requires --bits {block_format.bits}")
    destination.mkdir(parents=True, exist_ok=True)

    raw_config = (
        json.loads((source / "config.json").read_text())
        if (source / "config.json").is_file()
        else {}
    )
    trust_remote_code = needs_trust_remote_code(raw_config)
    if trust_remote_code:
        ensure_kimi_remote_code(source)
    config = AutoConfig.from_pretrained(
        source,
        trust_remote_code=trust_remote_code,
    )
    adapter = resolve_model_adapter(source, config=config)
    dtype = adapter.dtype
    family = _export_family_label(adapter, source)
    metadata = fixed_gptq_config(
        model_family=family,
        fake_quant_dtype=(
            "bfloat16" if dtype == torch.bfloat16 else "float16"
        ),
        format_name=block_format.name,
        expert_hessian_weighting=expert_hessian_weighting,
        bits=bits,
        scale_dtype=block_format.scale_dtype,
    )
    quantization_config = {
        **metadata,
        "max_layers": max_layers,
    }
    if adapter.model_family == "qwen4exp":
        metadata["indexer_qk_mode"] = "gptq"
        metadata["indexer_qk_format"] = "Q8_0_64"
        quantization_config["indexer_qk_mode"] = "gptq"
        quantization_config["indexer_qk_format"] = "Q8_0_64"
        text_config = adapter.text_config(config=config)
        quantization_config.update(
            indexer_q_rows=text_config.indexer_n_heads * text_config.indexer_head_dim,
            indexer_k_rows=text_config.indexer_kv_heads * text_config.indexer_head_dim,
        )
    source_signature = build_source_signature(source)
    source_signature = {
        **source_signature,
        "gptq_n_samples": n_samples,
        "gptq_seq_len": seq_len,
        "gptq_calib_data": calib_data,
    }
    if adapter.model_family == "qwen4exp":
        source_signature["indexer_qk_mode"] = metadata["indexer_qk_mode"]
        source_signature["indexer_qk_format"] = metadata["indexer_qk_format"]
    trust_remote_code = needs_trust_remote_code(config)
    tokenizer = AutoTokenizer.from_pretrained(
        source, use_fast=False, trust_remote_code=trust_remote_code
    )
    checkpoint = None
    if streaming:
        if adapter.model_family != "qwen4exp":
            raise ValueError("streaming GPTQ currently supports qwen4_exp only")
        checkpoint = CheckpointIndex(source)
        checkpoint.link_weights(destination)
        model = build_gptq_streaming_model(checkpoint, config)
    else:
        model = adapter.auto_model_cls.from_pretrained(
            source,
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        # Transformers may ignore dtype=. Match the declared staging dtype so
        # the basic-quantization requant path remains faithful.
        try:
            loaded_dtype = next(model.parameters()).dtype
        except (StopIteration, AttributeError):
            loaded_dtype = dtype
        if loaded_dtype != dtype:
            model.to(dtype)
        model.eval()
    shard_writer = SidecarShardWriter(
        destination,
        source_model=str(source),
        source_signature=source_signature,
        quantization_config=quantization_config,
        resume=resume,
        format_name=block_format.name,
        scale_dtype=block_format.scale_dtype,
    )

    print(
        f"* Running fixed GPTQ configuration: {family} "
        f"W{bits}A8, {block_format.name} G64, "
        f"{block_format.scale_dtype.upper()} scales"
    )
    result = run_gptq(
        model,
        tokenizer,
        device=device,
        packed_only=True,
        sidecar_writer=shard_writer,
        keep_tensor_data=False,
        max_layers=max_layers,
        expert_hessian_weighting=expert_hessian_weighting,
        bits=bits,
        format_name=block_format.name,
        scale_dtype=block_format.scale_dtype,
        calib_data=calib_data,
        n_samples=n_samples,
        seq_len=seq_len,
        layer_loader=(
            (lambda layer_index: load_gptq_layer(checkpoint, config, layer_index))
            if checkpoint is not None else None
        ),
    )

    if not streaming:
        model.cpu()
        model.save_pretrained(destination, safe_serialization=True)
        tokenizer.save_pretrained(destination)

    sidecar_path = shard_writer.finish()
    metadata.update(
        {
            "source_model": str(source),
            "calibration_sequences": result.calibration_sequences,
            "fixed_point_ok": result.fixed_point_ok,
            "gguf_export_path": f"direct_{block_format.name.lower()}_sidecar",
            "sidecar": sidecar_path.name,
            "max_layers": max_layers,
            "layer_stats": result.layer_stats,
            "note": (
                ("HF shards link to the rotated source. " if streaming else
                 "HF text weights contain dequantized GPTQ values for inspection. ")
                + "Exact production blocks are in the sidecar; "
                + "convert_hf_to_gguf.py consumes it directly."
            ),
        }
    )
    with open(destination / "gptq_export_meta.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    if streaming:
        print(f"* Linked rotated HF checkpoint and saved GPTQ sidecar to {destination}")
    else:
        print(f"* Saved fake-quant HF model to {destination}")
    print(f"* Saved exact {block_format.name} sidecar to {sidecar_path}")
    return os.fspath(destination)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export fixed GPTQ W4A8 or W8A8/G64 artifacts"
    )
    parser.add_argument("--model_path", required=True, help="Supported HF model path")
    parser.add_argument("--output_dir", required=True, help="Output HF directory")
    parser.add_argument(
        "--device",
        default="cuda",
        help="Quantization device (default: cuda)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse compatible completed sidecar shards",
    )
    parser.add_argument("--streaming", action="store_true", help="Qwen4Exp: load and quantize one layer at a time")
    parser.add_argument(
        "--max_layers",
        type=int,
        default=None,
        help="Quantize only the first N layers for a pilot run",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(4, 8),
        default=4,
        help="Weight bit width (default: 4)",
    )
    parser.add_argument(
        "--format",
        dest="format_name",
        choices=("Q4_0_64", "Q4_1_64", "Q8_0_64"),
        default=None,
        help="Physical weight format (default: selected from --bits)",
    )
    parser.add_argument(
        "--scale-dtype",
        choices=("bf16", "fp16"),
        default=DEFAULT_SCALE_DTYPE,
        help="Packed Q64 scale storage (default: bf16)",
    )
    parser.add_argument(
        "--expert-hessian-weighting",
        choices=("none", "route_squared"),
        default="route_squared",
        help="Routed-expert Hessian weighting (default: route_squared)",
    )
    parser.add_argument(
        "--calib_data",
        default="pileval",
        help="Calibration jsonl path, or pileval (default: pileval; "
        "pileval also honors GPTQ_PILEVAL_PATH)",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=128,
        help="GPTQ calibration sample count (default: 128)",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=512,
        help="GPTQ calibration sequence length (default: 512)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = export_gptq_hf(
        args.model_path,
        args.output_dir,
        device=args.device,
        resume=args.resume,
        max_layers=args.max_layers,
        expert_hessian_weighting=args.expert_hessian_weighting,
        bits=args.bits,
        format_name=args.format_name,
        scale_dtype=args.scale_dtype,
        calib_data=args.calib_data,
        n_samples=args.n_samples,
        seq_len=args.seq_len,
        streaming=args.streaming,
    )
    print("Next (all non-GPTQ tensors as BF16):")
    output_format = args.format_name or format_for_bits(
        args.bits, scale_dtype=args.scale_dtype
    ).name
    indexer_mode = json.loads(
        (Path(output_dir) / "gptq_export_meta.json").read_text()
    ).get("indexer_qk_mode")
    indexer_suffix = "-indexer-q8-gptq" if indexer_mode else ""
    print(
        f"  python convert_hf_to_gguf.py {output_dir} --outtype bf16 "
        f"--reex-outtype-all --no-mtp "
        f"--outfile model-gptq-{output_format}{indexer_suffix}.gguf"
    )
    print("Legacy fallback (F16 plus converter-forced F32):")
    print(
        f"  python convert_hf_to_gguf.py {output_dir} --outtype f16 --no-mtp "
        f"--outfile model-gptq-{output_format}.gguf"
    )


if __name__ == "__main__":
    main()
