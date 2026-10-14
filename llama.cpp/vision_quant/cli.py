"""Command-line entry points for Qwen3.5 vision calibration."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from llm_quant.artifacts import build_source_signature

from .benchmark import compare_weight_sets
from .basic_quantization_block_compare import compare_basic_quantization_q8_blocks
from .calibration import (
    DecoderCalibrationRunner,
    FeatureCalibrationRunner,
    load_calibration_manifest,
)
from .config import CalibrationConfig, PTQ4ViTWeightConfig
from .gptq import VisionGPTQConfig, VisionGPTQRunner
from .methods.ptq4vit import PTQ4ViTWeightMethod
from .qwen3vl import (
    DEFAULT_DECODER_PROMPT,
    FrozenQwen35Decoder,
    attach_decoder_inputs,
    load_qwen35_vision_model,
    prepare_calibration_batches,
)
from .plan import VisionQuantPolicy
from .sidecar import (
    FORMAT_GPTQ_Q4_0_64_BF16,
    FORMAT_VISION_QUANT_PLAN,
    load_vision_sidecar,
    write_vision_sidecar,
)


def _dtype(value: str) -> torch.dtype:
    mapping = {
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "f32": torch.float32,
    }
    try:
        return mapping[value]
    except KeyError as error:
        raise argparse.ArgumentTypeError(f"unsupported dtype: {value}") from error


def _vision_quant_pad(args: argparse.Namespace) -> bool:
    return bool(args.vision_quant_pad)


def _calibrated_sidecar_format(config: PTQ4ViTWeightConfig) -> str:
    del config
    return FORMAT_VISION_QUANT_PLAN


def _seed_everything(seed: int) -> None:
    import os
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def _calibrate(args: argparse.Namespace) -> None:
    _seed_everything(args.seed)
    policy = VisionQuantPolicy(
        mode=args.vision_quant_mode,
        scale_dtype=args.vision_scale_dtype,
        fallback_dtype=args.vision_fallback_dtype,
        pad=_vision_quant_pad(args),
        weight_quantization="ptq4vit",
    )
    calibration_config = CalibrationConfig(
        max_samples=args.max_samples,
        max_tokens_per_module=args.max_tokens,
        cosine_weight=args.cosine_weight,
        relative_mse_weight=args.relative_mse_weight,
        seed=args.seed,
        simulate_dynamic_act=getattr(args, "simulate_dynamic_act", False),
    )
    method_config = PTQ4ViTWeightConfig(
        metric=args.metric,
        eq_alpha=args.eq_alpha,
        eq_beta=args.eq_beta,
        eq_n=args.eq_n,
        candidate_chunk_size=args.candidate_chunk_size,
        row_chunk_size=args.row_chunk_size,
        block_size=policy.block_size,
        scale_dtype=policy.scale_dtype,
        mode=policy.mode,
        fallback_dtype=policy.fallback_dtype,
        pad=policy.pad,
    )
    records = load_calibration_manifest(
        args.manifest, max_samples=calibration_config.max_samples
    )
    batches, sample_metadata = prepare_calibration_batches(args.model, records)
    vision_device = "cuda:2" if args.objective == "decoder" else args.device
    model = load_qwen35_vision_model(
        args.model, device=vision_device, dtype=args.dtype
    )
    method = PTQ4ViTWeightMethod(method_config)
    if args.objective == "decoder":
        decoder = FrozenQwen35Decoder(
            args.model,
            device=args.device,
            dtype=args.dtype,
            device_map="auto",
            max_memory={0: "80GiB", 1: "80GiB"},
        )
        batches, sample_metadata = attach_decoder_inputs(
            decoder, records, batches, sample_metadata, args.prompt
        )
        runner = DecoderCalibrationRunner(
            model,
            method,
            calibration_config,
            decoder_forward=decoder,
            temperature=args.temperature,
        )
    else:
        runner = FeatureCalibrationRunner(model, method, calibration_config)
    result = runner.calibrate(batches)
    metrics = asdict(result.objective_metrics)
    manifest_path = write_vision_sidecar(
        args.output,
        weights=result.weights,
        scales=result.scales,
        source_signature=build_source_signature(args.model),
        quantization_config={
            "method": {
                **method_config.to_dict(),
                "hessian_mode": "per_weight_diagonal",
            },
            "vision_policy": policy.to_dict(),
            "calibration": calibration_config.to_dict(),
            "objective": args.objective,
            "deployment": {
                "format": (
                    "mixed Q8_0_64/Q4_0_64"
                    if method_config.mode == "w8w4a8"
                    else "Q8_0_64" if method_config.block_size == 64 else "Q8_0"
                ),
                "activation_dtype": "floating-point",
                "block_size": method_config.block_size,
                "weight_scale_dtype": method_config.scale_dtype,
            },
        },
        calibration_samples=sample_metadata,
        tensor_stats=result.tensor_stats,
        skipped_tensors=result.skipped_tensors,
        feature_metrics=metrics,
        format=_calibrated_sidecar_format(method_config),
        tensor_formats=result.formats,
    )
    print(json.dumps({"sidecar": str(manifest_path), "metrics": metrics}, indent=2))


def _gptq_calibrate(args: argparse.Namespace) -> None:
    records = load_calibration_manifest(
        args.manifest, max_samples=args.max_samples
    )
    batches, sample_metadata = prepare_calibration_batches(args.model, records)
    model = load_qwen35_vision_model(
        args.model, device=args.device, dtype=args.dtype
    )
    config = VisionGPTQConfig(
        format_name=args.format,
        lazy_block_size=args.lazy_block_size,
        damp_percent=args.damp_percent,
        max_tokens_per_image=args.max_tokens_per_image,
        hessian_input=args.hessian_input,
        normalize_per_image=not args.no_normalize_per_image,
        scale_dtype=args.vision_scale_dtype,
        fallback_dtype=args.vision_fallback_dtype,
        pad=args.vision_quant_pad,
    )
    result = VisionGPTQRunner(model, config).calibrate(batches)
    metrics = asdict(result.objective_metrics)
    deployable_q8 = config.format_name == "Q8_0_64"
    policy = VisionQuantPolicy(
        mode="w8a8",
        scale_dtype=config.scale_dtype,
        fallback_dtype=config.fallback_dtype,
        pad=config.pad,
        weight_quantization="gptq",
    )
    sidecar_output_format = (
        FORMAT_VISION_QUANT_PLAN if deployable_q8 else FORMAT_GPTQ_Q4_0_64_BF16
    )
    manifest_path = write_vision_sidecar(
        args.output,
        weights=result.weights,
        scales=result.scales,
        source_signature=build_source_signature(args.model),
        quantization_config={
            "method": {
                "algorithm": "gptq",
                "format": config.format_name,
                "group_size": 64,
                "scale_dtype": config.scale_dtype,
                **config.to_dict(),
            },
            **({"vision_policy": policy.to_dict()} if deployable_q8 else {}),
            "calibration": {
                "max_samples": args.max_samples,
                "sample_weighting": (
                    "equal_image" if config.normalize_per_image else "token"
                ),
            },
            "objective": "feature",
            "deployment": {
                "weight_quantization": "gptq",
                "weight_format": config.format_name,
                "weight_group_size": 64,
                "weight_scale_dtype": config.scale_dtype,
                "activation_quantization": "dynamic_symmetric_int8",
                "activation_group_size": 64,
                "activation_scale_dtype": config.scale_dtype,
            },
        },
        calibration_samples=sample_metadata,
        tensor_stats=result.tensor_stats,
        skipped_tensors=result.skipped_tensors,
        feature_metrics=metrics,
        format=sidecar_output_format,
        tensor_formats=result.formats if deployable_q8 else None,
    )
    print(json.dumps({"sidecar": str(manifest_path), "metrics": metrics}, indent=2))


def _inspect(args: argparse.Namespace) -> None:
    sidecar = load_vision_sidecar(args.sidecar)
    summary = {
        "path": str(sidecar.path),
        "method": sidecar.manifest["method"],
        "tensor_count": len(sidecar.weights),
        "feature_metrics": sidecar.manifest["feature_metrics"],
        "source_digest": sidecar.manifest["source_digest"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


def _compare(args: argparse.Namespace) -> None:
    records = load_calibration_manifest(
        args.manifest, max_samples=args.max_samples
    )
    batches, _ = prepare_calibration_batches(args.model, records)
    model = load_qwen35_vision_model(
        args.model, device=args.device, dtype=args.dtype
    )
    sidecar = load_vision_sidecar(args.sidecar)
    policy_data = sidecar.manifest.get("vision_policy")
    if policy_data is not None and VisionQuantPolicy.from_dict(policy_data).mode == "w8w4a8":
        raise ValueError("compare does not support mixed Q8/Q4 vision sidecars")
    method_config = sidecar.manifest.get("quantization_config", {}).get("method", {})
    calibrated_label = (
        "gptq"
        if sidecar.manifest.get("method", "").startswith("gptq-")
        else "ptq"
    )
    results = compare_weight_sets(
        model,
        PTQ4ViTWeightMethod(
            PTQ4ViTWeightConfig(
                metric="mse",
                block_size=int(
                    method_config.get(
                        "block_size", method_config.get("group_size", 32)
                    )
                ),
                scale_dtype=str(method_config.get("scale_dtype", "fp16")),
                fallback_dtype=str(method_config.get("fallback_dtype", "bf16")),
                pad=(
                    VisionQuantPolicy.from_dict(policy_data).pad
                    if policy_data is not None
                    else False
                ),
            )
        ),
        batches,
        sidecar.weights,
        latency_repeats=args.latency_repeats,
        calibrated_label=calibrated_label,
    )
    encoded = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"refusing to overwrite benchmark: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


def _compare_basic_quantization_blocks(args: argparse.Namespace) -> None:
    records = load_calibration_manifest(
        args.manifest, max_samples=args.max_samples
    )
    batches, _ = prepare_calibration_batches(args.model, records)
    model = load_qwen35_vision_model(
        args.model, device=args.device, dtype=args.dtype
    )
    results = compare_basic_quantization_q8_blocks(
        model,
        PTQ4ViTWeightMethod(
            PTQ4ViTWeightConfig(metric="mse", pad=False)
        ),
        batches,
        latency_repeats=args.latency_repeats,
    )
    encoded = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"refusing to overwrite benchmark: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


def _make_manifest(args: argparse.Namespace) -> None:
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite calibration manifest: {output}")
    images = [Path(value).expanduser().resolve() for value in args.images]
    missing = [path for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"calibration image does not exist: {missing[0]}")
    import hashlib

    rows = []
    for index, image in enumerate(images):
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        rows.append(
            json.dumps(
                {"id": f"image-{index:04d}", "image": str(image), "sha256": digest},
                sort_keys=True,
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    calibrate = subparsers.add_parser(
        "calibrate", help="calibrate Qwen3.5 visual weights"
    )
    calibrate.add_argument("--model", type=Path, required=True)
    calibrate.add_argument("--manifest", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--device", default="cuda")
    calibrate.add_argument("--dtype", type=_dtype, default=torch.bfloat16)
    calibrate.add_argument("--max-samples", type=int, default=32)
    calibrate.add_argument("--max-tokens", type=int, default=131_072)
    calibrate.add_argument(
        "--metric", choices=["hessian", "mse", "joint"], default="hessian"
    )
    calibrate.add_argument(
        "--simulate-dynamic-act",
        action="store_true",
        default=False,
        help="simulate dynamic INT8 activation quantization during calibration",
    )
    calibrate.add_argument("--eq-alpha", type=float, default=0.01)
    calibrate.add_argument("--eq-beta", type=float, default=1.2)
    calibrate.add_argument("--eq-n", type=int, default=100)
    calibrate.add_argument("--candidate-chunk-size", type=int, default=10)
    calibrate.add_argument("--row-chunk-size", type=int, default=128)
    calibrate.add_argument(
        "--vision-scale-dtype", choices=["fp16", "bf16"], default="fp16"
    )
    calibrate.add_argument(
        "--vision-quant-mode",
        choices=["w8a8", "w8w4a8"],
        default="w8a8",
        help="vision weight strategy: w8a8 (default) or w8w4a8",
    )
    calibrate.add_argument(
        "--vision-fallback-dtype",
        choices=["f16", "bf16", "f32"],
        default="bf16",
        help="storage dtype for vision tensors not selected for Q4/Q8 (default: bf16)",
    )
    calibrate.add_argument(
        "--vision-quant-pad",
        dest="vision_quant_pad",
        action="store_true",
        help=(
            "pad non-aligned inputs selected by the vision quantization adapter "
            "to the block size; disabled by default"
        ),
    )
    calibrate.add_argument("--cosine-weight", type=float, default=1.0)
    calibrate.add_argument("--relative-mse-weight", type=float, default=1.0)
    calibrate.add_argument("--seed", type=int, default=0)
    calibrate.add_argument(
        "--objective", choices=["feature", "decoder"], default="feature"
    )
    calibrate.add_argument("--prompt", default=DEFAULT_DECODER_PROMPT)
    calibrate.add_argument("--temperature", type=float, default=1.0)
    calibrate.set_defaults(handler=_calibrate)

    gptq = subparsers.add_parser(
        "gptq-calibrate",
        help="run layer-sequential GPTQ for strict Q8_0_64/BF16 Vision weights",
    )
    gptq.add_argument("--model", type=Path, required=True)
    gptq.add_argument("--manifest", type=Path, required=True)
    gptq.add_argument("--output", type=Path, required=True)
    gptq.add_argument("--device", default="cuda")
    gptq.add_argument("--dtype", type=_dtype, default=torch.bfloat16)
    gptq.add_argument("--max-samples", type=int, default=32)
    gptq.add_argument(
        "--format", choices=["Q4_0_64", "Q8_0_64"], default="Q8_0_64"
    )
    gptq.add_argument(
        "--vision-scale-dtype", choices=["fp16", "bf16"], default="fp16"
    )
    gptq.add_argument(
        "--vision-fallback-dtype",
        choices=["f16", "bf16", "f32"],
        default="bf16",
    )
    gptq.add_argument(
        "--vision-quant-pad",
        action="store_true",
        help="pad unaligned GPTQ Linear inputs to the Q64 block size",
    )
    gptq.add_argument("--max-tokens-per-image", type=int, default=4096)
    gptq.add_argument("--lazy-block-size", type=int, default=128)
    gptq.add_argument("--damp-percent", type=float, default=0.01)
    gptq.add_argument(
        "--hessian-input", choices=["bf16", "a8"], default="a8"
    )
    gptq.add_argument("--no-normalize-per-image", action="store_true")
    gptq.set_defaults(handler=_gptq_calibrate)

    inspect = subparsers.add_parser("inspect", help="validate and summarize a sidecar")
    inspect.add_argument("sidecar", type=Path)
    inspect.set_defaults(handler=_inspect)

    compare = subparsers.add_parser(
        "compare", help="compare FP, basic-quantization and calibrated Q8 features"
    )
    compare.add_argument("--model", type=Path, required=True)
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--sidecar", type=Path, required=True)
    compare.add_argument("--output", type=Path)
    compare.add_argument("--device", default="cuda")
    compare.add_argument("--dtype", type=_dtype, default=torch.bfloat16)
    compare.add_argument("--max-samples", type=int, default=32)
    compare.add_argument("--latency-repeats", type=int, default=3)
    compare.set_defaults(handler=_compare)

    compare_blocks = subparsers.add_parser(
        "compare-basic-quantization-blocks",
        help="compare FP, basic-quantization Q8_0 and basic-quantization Q8_0_64 features without a sidecar",
    )
    compare_blocks.add_argument("--model", type=Path, required=True)
    compare_blocks.add_argument("--manifest", type=Path, required=True)
    compare_blocks.add_argument("--output", type=Path)
    compare_blocks.add_argument("--device", default="cuda")
    compare_blocks.add_argument("--dtype", type=_dtype, default=torch.bfloat16)
    compare_blocks.add_argument("--max-samples", type=int, default=32)
    compare_blocks.add_argument("--latency-repeats", type=int, default=1)
    compare_blocks.set_defaults(handler=_compare_basic_quantization_blocks)

    make_manifest = subparsers.add_parser(
        "make-manifest", help="create a hashed JSONL calibration manifest"
    )
    make_manifest.add_argument("--output", type=Path, required=True)
    make_manifest.add_argument("images", nargs="+")
    make_manifest.set_defaults(handler=_make_manifest)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
