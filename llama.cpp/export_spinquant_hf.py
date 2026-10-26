#!/usr/bin/env python3
"""SpinQuant R1+R2(+optional R4) preprocess (+ optional GPTQ) for supported Qwen.

Applies residual-stream R1 and per-head V/O R2 (full-attention layers only;
Qwen3.5 linear-attention / DeltaNet layers skip R2). Optional R4 absorbs a
fixed Hadamard into FFN ``down_proj`` and installs online Hadamard for
in-process GPTQ. R3 is not applied. After rotation, quantization reuses
``llm_quant.gptq.run_gptq``.

Qwen4Exp uses an unsigned permutation R1 because its channel-wise hyper-connection
gates cannot absorb a dense R1 and PLE SiLU cannot absorb sign flips. R2 and R4
are disabled for Qwen4Exp exports.

Examples (from llama.cpp repo root):

  # Learn R1 (Cayley SGDG) then rotate-only export
  python optimize_spinquant_r1.py \\
    --model_path /path/to/Qwen3.5-35B-A3B \\
    --save_r1_path /path/to/R1_learned.pt \\
    --max_steps 100 --lr 1.5 --w_bits 4

  python export_spinquant_hf.py \\
    --model_path /path/to/Qwen3.5-35B-A3B \\
    --output_dir /path/to/qwen35-spinquant-rot \\
    --r1_path /path/to/R1_learned.pt --no-apply_r2 --rotate_only

  # Or learn inline during export
  python export_spinquant_hf.py \\
    --model_path /path/to/Qwen3.5-35B-A3B \\
    --output_dir /path/to/qwen35-spinquant-rot \\
    --learn_r1 --save_r1_path /path/to/R1_learned.pt \\
    --no-apply_r2 --rotate_only

  # Rotate + GPTQ Q4_0_64 (recommended production path)
  python export_spinquant_hf.py \\
    --model_path /path/to/Qwen3.5-35B-A3B \\
    --output_dir /path/to/qwen35-spinquant-gptq \\
    --bits 4 --expert-hessian-weighting route_squared
"""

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
from llm_quant.spinquant import run_spinquant
from llm_quant.spinquant.learn_r1 import learn_r1
from llm_quant.spinquant.rotate import _qwen4exp_r1_indices
from llm_quant.qwen4exp_streaming import export_spinquant_shards


def _load_model(source: Path):
    raw_config: dict = {}
    config_path = source / "config.json"
    if config_path.is_file():
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    trust_remote_code = needs_trust_remote_code(raw_config)
    if trust_remote_code:
        ensure_kimi_remote_code(source)
    config = AutoConfig.from_pretrained(
        source, trust_remote_code=trust_remote_code
    )
    adapter = resolve_model_adapter(source, config=config)
    dtype = adapter.dtype
    model = adapter.auto_model_cls.from_pretrained(
        source,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    # transformers silently ignores dtype= for some checkpoints (seen with
    # Qwen3.5-9B on transformers 5.6.0): weights arrive in the checkpoint's
    # native bf16 even when fp16 was requested.  Force it here — the staging
    # dtype must match the requested one or the basic-quantization requant path (staging ->
    # F16 GGUF -> llama-quantize) loses GPTQ's block scales to bf16 mantissa
    # truncation (~73% of blocks re-quantized differently).
    try:
        loaded_dtype = next(model.parameters()).dtype
    except (StopIteration, AttributeError):
        loaded_dtype = dtype
    if loaded_dtype != dtype:
        model.to(dtype)
    model.eval()
    is_multimodal = adapter.is_multimodal
    use_bfloat16 = dtype == torch.bfloat16
    return model, config, is_multimodal, use_bfloat16


def export_spinquant_hf(
    model_path: str,
    output_dir: str,
    *,
    rotate_only: bool = False,
    seed: int = 0,
    r1_path: str | None = None,
    save_r1_path: str | None = None,
    learn_r1_flag: bool = False,
    learn_r1_steps: int = 100,
    learn_r1_lr: float = 1.5,
    learn_r1_seq_len: int = 2048,
    learn_r1_w_bits: int = 4,
    learn_r1_groupsize: int = 64,
    apply_r2: bool | None = None,
    online_r2: bool = True,
    r2_path: str | None = None,
    save_r2_path: str | None = None,
    apply_r4: bool = False,
    r4_path: str | None = None,
    save_r4_path: str | None = None,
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
    source = Path(model_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if source == destination:
        raise ValueError("output_dir must differ from model_path")
    config_path = source / "config.json"
    if (
        config_path.is_file()
        and json.loads(config_path.read_text()).get("model_type") == "qwen4_exp"
    ):
        if learn_r1_flag:
            raise ValueError("Qwen4Exp does not support dense Cayley R1 learning")
        if apply_r2 or apply_r4:
            raise ValueError("Qwen4Exp HF export requires R2 and R4 disabled")
        if r1_path:
            _qwen4exp_r1_indices(
                torch.load(r1_path, map_location="cpu", weights_only=True)
            )
    destination.mkdir(parents=True, exist_ok=True)

    if streaming:
        if not rotate_only or learn_r1_flag or apply_r2 or apply_r4:
            raise ValueError("streaming Qwen4Exp export requires rotate_only R1")
        spin_meta = export_spinquant_shards(
            source, destination, seed=seed, r1_path=r1_path,
            save_r1_path=save_r1_path, resume=resume,
        )
        metadata = {
            "source_model": str(source), "spinquant": spin_meta,
            "rotate_only": True, "learn_r1": None,
            "note": "Qwen4Exp R1 exported shard by shard; R2 and R4 disabled.",
        }
        (destination / "spinquant_export_meta.json").write_text(
            json.dumps(metadata, indent=2)
        )
        return os.fspath(destination)

    model, config, _is_multimodal, use_bfloat16 = _load_model(source)
    trust_remote_code = needs_trust_remote_code(config)
    tokenizer = AutoTokenizer.from_pretrained(
        source, use_fast=False, trust_remote_code=trust_remote_code
    )

    r1 = None
    skip_fuse = False
    learn_meta = None
    if learn_r1_flag and r1_path:
        raise ValueError("use either --learn_r1 or --r1_path, not both")
    if r1_path:
        r1 = torch.load(r1_path, map_location="cpu", weights_only=True)
        print(f"* Loaded R1 from {r1_path}")
    elif learn_r1_flag:
        print(
            f"* Learning R1 (Cayley SGDG): steps={learn_r1_steps} lr={learn_r1_lr} "
            f"seq_len={learn_r1_seq_len} w_bits={learn_r1_w_bits} "
            f"groupsize={learn_r1_groupsize}"
        )
        learned = learn_r1(
            model,
            tokenizer,
            seed=seed,
            device=device,
            max_steps=learn_r1_steps,
            lr=learn_r1_lr,
            seq_len=learn_r1_seq_len,
            w_bits=learn_r1_w_bits,
            groupsize=learn_r1_groupsize,
            fuse_norms=True,
        )
        r1 = learned.r1
        skip_fuse = True
        learn_meta = learned.to_dict()
        if save_r1_path:
            torch.save(r1, save_r1_path)
            print(f"* Saved learned R1 to {save_r1_path}")
        print(
            f"* learn_r1 done: loss={learned.final_loss:.4f} "
            f"orth_err={learned.orthogonality_error:.2e}"
        )

    r2_per_layer = None
    if r2_path:
        raw = torch.load(r2_path, map_location="cpu", weights_only=True)
        # Accept either {layer_idx: tensor} or {"layer.{i}.R2": tensor}.
        r2_per_layer = {}
        for key, value in raw.items():
            if isinstance(key, int):
                r2_per_layer[key] = value
            else:
                # "layer.3.R2" or "model.layers.3.self_attn.R2"
                parts = str(key).split(".")
                idxs = [int(p) for p in parts if p.isdigit()]
                if not idxs:
                    raise ValueError(f"cannot parse layer index from R2 key {key!r}")
                r2_per_layer[idxs[0]] = value
        print(f"* Loaded {len(r2_per_layer)} R2 matrices from {r2_path}")

    r4_by_size = None
    if r4_path:
        raw = torch.load(r4_path, map_location="cpu", weights_only=True)
        r4_by_size = {}
        for key, value in raw.items():
            if isinstance(key, int):
                r4_by_size[key] = value
            else:
                # "R4.512" or bare size string
                parts = str(key).split(".")
                idxs = [int(p) for p in parts if p.isdigit()]
                if not idxs:
                    raise ValueError(f"cannot parse R4 size from key {key!r}")
                r4_by_size[idxs[-1]] = value
        print(f"* Loaded {len(r4_by_size)} R4 matrices from {r4_path}")

    print("* Running SpinQuant R1(+R2/+R4) weight transforms...")
    spin = run_spinquant(
        model,
        seed=seed,
        r1=r1,
        save_r1_path=None if (learn_r1_flag and save_r1_path) else save_r1_path,
        apply_r2=apply_r2,
        online_r2=online_r2,
        r2_per_layer=r2_per_layer,
        save_r2_path=save_r2_path,
        apply_r4=apply_r4,
        r4_by_size=r4_by_size,
        save_r4_path=save_r4_path,
        skip_fuse=skip_fuse,
    )
    apply_r2 = spin.apply_r2
    print(
        f"* SpinQuant done: family={spin.model_family} "
        f"fuse_linears={spin.fuse.fused_linears} "
        f"rotate_in={spin.rotate.input_side} rotate_out={spin.rotate.output_side} "
        f"experts={spin.rotate.expert_tensors} "
        f"r2_layers={spin.r2_layers} online_r2={spin.online_r2} "
        f"r2_online={spin.r2_online_layers} "
        f"r4_linears={spin.r4_linears} r4_experts={spin.r4_expert_modules} "
        f"head_dim={spin.head_dim} "
        f"R1_orth_err={spin.r1_orthogonality_error:.2e}"
    )

    meta: dict = {
        "source_model": str(source),
        "spinquant": spin.to_dict(),
        "rotate_only": rotate_only,
        "learn_r1": learn_meta,
    }

    if rotate_only:
        model.cpu()
        model.save_pretrained(destination, safe_serialization=True)
        tokenizer.save_pretrained(destination)
        meta["note"] = (
            "FP/BF16 weights with SpinQuant R1(+optional R2/R4) fused offline. "
            "If apply_r4 was enabled, online Hadamard hooks are NOT saved to HF; "
            "use in-process eval or a runtime that applies R4 before down_proj. "
            "Next: convert_hf_to_gguf.py then llama-quantize, "
            "or re-run this script without --rotate_only to apply GPTQ."
        )
        with open(destination / "spinquant_export_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"* Saved rotated HF model to {destination}")
        return os.fspath(destination)

    if expert_hessian_weighting not in {"none", "route_squared"}:
        raise ValueError(
            f"unsupported expert Hessian weighting: {expert_hessian_weighting}"
        )
    block_format = (
        format_for_name(format_name, scale_dtype=scale_dtype)
        if format_name
        else format_for_bits(bits, scale_dtype=scale_dtype)
    )
    if block_format.bits != bits:
        raise ValueError(f"{block_format.name} requires --bits {block_format.bits}")

    adapter = resolve_model_adapter(source, config=config)
    if adapter.model_family == "kimi_linear":
        family = source.name
    elif adapter.model_type == "qwen4_exp":
        family = "Qwen3.8-Flash-Next"
    elif adapter.model_type == "qwen3_5_moe":
        family = "Qwen3.5-35B-A3B"
    elif config.model_type == "qwen3":
        family = "Qwen3-8B"
    else:
        family = source.name

    metadata = fixed_gptq_config(
        model_family=family,
        fake_quant_dtype="bfloat16" if use_bfloat16 else "float16",
        format_name=block_format.name,
        expert_hessian_weighting=expert_hessian_weighting,
        bits=bits,
        scale_dtype=block_format.scale_dtype,
    )
    quantization_config = {**metadata, "max_layers": max_layers}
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
    # Fingerprint includes SpinQuant so resume cannot mix rotated/unrotated.
    source_signature = {
        **source_signature,
        # v2 separates tied embeddings before norm fusion and R1.
        "spinquant_preprocessing_version": 2,
        "spinquant_seed": seed,
        "spinquant_r1_path": r1_path,
        "spinquant_r2_path": r2_path,
        "spinquant_apply_r2": apply_r2,
        "spinquant_online_r2": online_r2,
        "spinquant_apply_r4": apply_r4,
        "spinquant_r4_path": r4_path,
        "spinquant_family": spin.model_family,
        "gptq_n_samples": n_samples,
        "gptq_seq_len": seq_len,
    }
    if adapter.model_family == "qwen4exp":
        source_signature["indexer_qk_mode"] = metadata["indexer_qk_mode"]
        source_signature["indexer_qk_format"] = metadata["indexer_qk_format"]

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
        f"* Running GPTQ after SpinQuant: {family} "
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
    )

    model.cpu()
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    sidecar_path = shard_writer.finish()

    metadata.update(
        {
            "source_model": str(source),
            "spinquant": spin.to_dict(),
            "calibration_sequences": result.calibration_sequences,
            "fixed_point_ok": result.fixed_point_ok,
            "gguf_export_path": f"direct_{block_format.name.lower()}_sidecar",
            "sidecar": sidecar_path.name,
            "max_layers": max_layers,
            "layer_stats": result.layer_stats,
            "note": (
                "SpinQuant R1 fused, then GPTQ. HF weights are dequantized for "
                "inspection; exact Q64 blocks are in the sidecar."
            ),
        }
    )
    with open(destination / "spinquant_export_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(destination / "gptq_export_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"* Saved SpinQuant+GPTQ HF model to {destination}")
    print(f"* Saved exact {block_format.name} sidecar to {sidecar_path}")
    return os.fspath(destination)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SpinQuant R1 (+ optional GPTQ) export for supported Qwen models"
    )
    parser.add_argument("--model_path", required=True, help="Supported Qwen HF path")
    parser.add_argument("--output_dir", required=True, help="Output HF directory")
    parser.add_argument(
        "--rotate_only",
        action="store_true",
        help="Only fuse norms + absorb R1; skip GPTQ",
    )
    parser.add_argument("--seed", type=int, default=0, help="R1 random seed")
    parser.add_argument(
        "--r1_path",
        default=None,
        help="Optional path to a saved R1 (.pt float64 [H,H])",
    )
    parser.add_argument(
        "--save_r1_path",
        default=None,
        help="Optional path to save the R1 used for this run",
    )
    parser.add_argument(
        "--learn_r1",
        dest="learn_r1_flag",
        action="store_true",
        help=(
            "Learn R1 with Cayley SGDG on WikiText-2 under weight fake-quant "
            "(SpinQuant-style). Mutually exclusive with --r1_path."
        ),
    )
    parser.add_argument("--learn_r1_steps", type=int, default=100)
    parser.add_argument("--learn_r1_lr", type=float, default=1.5)
    parser.add_argument("--learn_r1_seq_len", type=int, default=2048)
    parser.add_argument(
        "--learn_r1_w_bits",
        type=int,
        default=4,
        help="Fake weight bits during R1 learning (must be <16)",
    )
    parser.add_argument("--learn_r1_groupsize", type=int, default=64)
    parser.add_argument(
        "--apply_r2",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Absorb per-layer R2 into full-attention v_proj/o_proj (default: on, except Qwen4Exp)",
    )
    parser.add_argument(
        "--online_r2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "With --apply_r2: install online R2^T→gate→R2 sandwich for Qwen3.5 "
            "gated attention (default: True). Required for exact invariance."
        ),
    )
    parser.add_argument(
        "--r2_path",
        default=None,
        help="Optional path to a saved R2 dict (.pt)",
    )
    parser.add_argument(
        "--save_r2_path",
        default=None,
        help="Optional path to save per-layer R2 matrices",
    )
    parser.add_argument(
        "--apply_r4",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Absorb FFN intermediate R4 into down_proj + online Hadamard "
            "(default: False; needed for SpinQuant-faithful GPTQ, but HF/GGUF "
            "export lacks runtime online R4 unless the runtime adds it)"
        ),
    )
    parser.add_argument(
        "--r4_path",
        default=None,
        help="Optional path to saved R4 dict (.pt), keys like R4.512",
    )
    parser.add_argument(
        "--save_r4_path",
        default=None,
        help="Optional path to save R4 matrices keyed by intermediate size",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--streaming", action="store_true", help="Qwen4Exp: rotate checkpoint shards without loading the full model")
    parser.add_argument("--max_layers", type=int, default=None)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--format",
        dest="format_name",
        choices=("Q4_0_64", "Q4_1_64", "Q8_0_64"),
        default=None,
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
    )
    parser.add_argument(
        "--calib_data",
        default="pileval",
        help="Calibration jsonl path, or pileval (default: pileval)",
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
    output_dir = export_spinquant_hf(
        args.model_path,
        args.output_dir,
        rotate_only=args.rotate_only,
        seed=args.seed,
        r1_path=args.r1_path,
        save_r1_path=args.save_r1_path,
        learn_r1_flag=args.learn_r1_flag,
        learn_r1_steps=args.learn_r1_steps,
        learn_r1_lr=args.learn_r1_lr,
        learn_r1_seq_len=args.learn_r1_seq_len,
        learn_r1_w_bits=args.learn_r1_w_bits,
        learn_r1_groupsize=args.learn_r1_groupsize,
        apply_r2=args.apply_r2,
        online_r2=args.online_r2,
        r2_path=args.r2_path,
        save_r2_path=args.save_r2_path,
        apply_r4=args.apply_r4,
        r4_path=args.r4_path,
        save_r4_path=args.save_r4_path,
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
    if args.rotate_only:
        print("Next (basic-quantization path):")
        print(
            f"  python convert_hf_to_gguf.py {output_dir} --outtype f16 "
            f"--outfile model-spinquant-f16.gguf"
        )
        print(
            "  ./build_cuda_q64_noreex/bin/llama-quantize --pure "
            "model-spinquant-f16.gguf model-Q4_0_64.gguf Q4_0_64"
        )
    else:
        output_format = args.format_name or format_for_bits(
            args.bits, scale_dtype=args.scale_dtype
        ).name
        indexer_mode = json.loads(
            (Path(output_dir) / "gptq_export_meta.json").read_text()
        ).get("indexer_qk_mode")
        indexer_suffix = "-indexer-q8-gptq" if indexer_mode else ""
        convert_args = (
            "--outtype bf16 --reex-outtype-all --no-mtp"
            if indexer_mode else "--outtype f16"
        )
        print("Next:")
        print(
            f"  python convert_hf_to_gguf.py {output_dir} {convert_args} "
            f"--outfile model-spinquant-gptq-{output_format}{indexer_suffix}.gguf"
        )


if __name__ == "__main__":
    main()
