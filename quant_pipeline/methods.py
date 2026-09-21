"""Quantization method adapters used by the outer pipeline."""

from __future__ import annotations

import json
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal

from .schema import quantized_path


Finalizer = Literal["rtn", "packed_converter"]


@dataclass(frozen=True)
class MethodStage:
    name: str
    command: list[str]
    artifact: Path


@dataclass(frozen=True)
class MethodPlan:
    method: str
    finalizer: Finalizer
    prepared_hf: Path | None = None
    preprocessing: MethodStage | None = None


class QuantizationMethod(ABC):
    name: str

    @abstractmethod
    def plan(self, config: Dict[str, Any], *, force: bool = False) -> MethodPlan:
        raise NotImplementedError


class RTNMethod(QuantizationMethod):
    name = "rtn"

    def plan(self, config: Dict[str, Any], *, force: bool = False) -> MethodPlan:
        return MethodPlan(method=self.name, finalizer="rtn")


class GPTQMethod(QuantizationMethod):
    name = "gptq"

    def plan(self, config: Dict[str, Any], *, force: bool = False) -> MethodPlan:
        quantization = config["quantization"]
        options = quantization["method_config"]
        calibration = options["calibration"]
        output_dir = Path(config["experiment"]["output_dir"]).resolve()
        prepared_hf = output_dir / "gptq-hf"
        marker = prepared_hf / "gptq_export_meta.json"
        format_name = quantization["default_type"]
        bits = "8" if format_name == "Q8_0_64" else "4"
        command = [
            sys.executable,
            config["binaries"]["export_gptq_hf"],
            "--model_path",
            config["model"]["hf_path"],
            "--output_dir",
            str(prepared_hf),
            "--device",
            options["device"],
            "--bits",
            bits,
            "--format",
            format_name,
            "--scale-dtype",
            options["scale_dtype"],
            "--expert-hessian-weighting",
            options["expert_hessian_weighting"],
            "--calib_data",
            calibration["dataset"],
            "--n_samples",
            str(calibration["samples"]),
            "--seq_len",
            str(calibration["sequence_length"]),
        ]
        if options["resume"] and not force:
            command.append("--resume")
        return MethodPlan(
            method=self.name,
            finalizer="packed_converter",
            prepared_hf=prepared_hf,
            preprocessing=MethodStage("gptq", command, marker),
        )


class AWQMethod(QuantizationMethod):
    name = "awq"

    def plan(self, config: Dict[str, Any], *, force: bool = False) -> MethodPlan:
        quantization = config["quantization"]
        options = quantization["method_config"]
        calibration = options["calibration"]
        prepared_hf = (
            Path(config["experiment"]["output_dir"]).resolve() / "awq-hf"
        )
        command = [
            sys.executable,
            config["binaries"]["export_awq_hf"],
            "--model_path",
            config["model"]["hf_path"],
            "--output_dir",
            str(prepared_hf),
            "--dtype",
            options["dtype"],
            "--w_bit",
            "4",
            "--q_group_size",
            "64",
            "--n_samples",
            str(calibration["samples"]),
            "--seqlen",
            str(calibration["sequence_length"]),
            "--calib_data",
            calibration["dataset"],
        ]
        if quantization["default_type"] == "Q4_0_64":
            command.append("--no_zero_point")
        if options.get("calibration_batch_size") is not None:
            command.extend(
                ["--calib_batch_size", str(options["calibration_batch_size"])]
            )
        if options.get("scale_max_sequences") is not None:
            command.extend(
                ["--awq_scale_max_seqs", str(options["scale_max_sequences"])]
            )
        return MethodPlan(
            method=self.name,
            finalizer="rtn",
            prepared_hf=prepared_hf,
            preprocessing=MethodStage(
                "awq", command, prepared_hf / "awq_export_meta.json"
            ),
        )


class SmoothQuantMethod(QuantizationMethod):
    name = "smoothquant"

    def plan(self, config: Dict[str, Any], *, force: bool = False) -> MethodPlan:
        options = config["quantization"]["method_config"]
        calibration = options["calibration"]
        prepared_hf = (
            Path(config["experiment"]["output_dir"]).resolve()
            / "smoothquant-hf"
        )
        act_scales = prepared_hf.parent / "smoothquant-act-scales.pt"
        command = [
            sys.executable,
            config["binaries"]["export_smoothquant_hf"],
            "--model_path",
            config["model"]["hf_path"],
            "--output_dir",
            str(prepared_hf),
            "--n_samples",
            str(calibration["samples"]),
            "--seqlen",
            str(calibration["sequence_length"]),
            "--calib_data",
            calibration["dataset"],
            "--device",
            options["device"],
            "--calibration-mode",
            options["calibration_mode"],
            "--act_scales_cache",
            str(act_scales),
        ]
        if options.get("dtype") is not None:
            command.extend(["--dtype", options["dtype"]])
        if options.get("alpha") is not None:
            command.extend(["--alpha", str(options["alpha"])])
        if options["resume"] and not force:
            command.append("--resume_act_scales")
        return MethodPlan(
            method=self.name,
            finalizer="rtn",
            prepared_hf=prepared_hf,
            preprocessing=MethodStage(
                "smoothquant",
                command,
                prepared_hf / "smoothquant_export_meta.json",
            ),
        )


class SpinQuantMethod(QuantizationMethod):
    name = "spinquant"

    def plan(self, config: Dict[str, Any], *, force: bool = False) -> MethodPlan:
        quantization = config["quantization"]
        options = quantization["method_config"]
        calibration = options["calibration"]
        prepared_hf = (
            Path(config["experiment"]["output_dir"]).resolve()
            / "spinquant-hf"
        )
        format_name = quantization["default_type"]
        bits = "8" if format_name == "Q8_0_64" else "4"
        command = [
            sys.executable,
            config["binaries"]["export_spinquant_hf"],
            "--model_path",
            config["model"]["hf_path"],
            "--output_dir",
            str(prepared_hf),
            "--seed",
            str(options["seed"]),
            "--no-apply_r2",
            "--no-apply_r4",
            "--device",
            options["device"],
            "--bits",
            bits,
            "--format",
            format_name,
            "--scale-dtype",
            options["scale_dtype"],
            "--expert-hessian-weighting",
            options["expert_hessian_weighting"],
            "--calib_data",
            calibration["dataset"],
            "--n_samples",
            str(calibration["samples"]),
            "--seq_len",
            str(calibration["sequence_length"]),
        ]
        if options["resume"] and not force:
            command.append("--resume")
        return MethodPlan(
            method=self.name,
            finalizer="packed_converter",
            prepared_hf=prepared_hf,
            preprocessing=MethodStage(
                self.name,
                command,
                prepared_hf / "spinquant_export_meta.json",
            ),
        )


_METHODS: Dict[str, QuantizationMethod] = {
    method.name: method
    for method in (
        RTNMethod(),
        GPTQMethod(),
        AWQMethod(),
        SmoothQuantMethod(),
        SpinQuantMethod(),
    )
}


def plan_quantization_method(
    config: Dict[str, Any], *, force: bool = False
) -> MethodPlan:
    method = config["quantization"].get("method", "rtn")
    return _METHODS[method].plan(config, force=force)


def build_packed_conversion_command(
    config: Dict[str, Any], plan: MethodPlan
) -> list[str]:
    if plan.prepared_hf is None:
        raise ValueError("packed conversion requires a prepared HF directory")
    command = [
        sys.executable,
        config["binaries"]["convert_hf_to_gguf"],
        str(plan.prepared_hf),
        "--outtype",
        config["conversion"]["outtype"],
        "--reex-outtype-all",
    ]
    source_config = Path(config["model"]["hf_path"]) / "config.json"
    try:
        model_type = json.loads(source_config.read_text(encoding="utf-8")).get(
            "model_type"
        )
    except (OSError, ValueError):
        model_type = None
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        command.append("--no-mtp")
    command.extend(["--outfile", str(quantized_path(config))])
    return command


def build_gptq_validation_command(
    config: Dict[str, Any], plan: MethodPlan
) -> list[str]:
    if plan.method not in {"gptq", "spinquant"} or plan.prepared_hf is None:
        raise ValueError("GPTQ validation requires a GPTQ method plan")
    format_name = config["quantization"]["default_type"].lower()
    sidecar = plan.prepared_hf / f"gptq_{format_name}.pt"
    return [
        sys.executable,
        config["binaries"]["validate_gptq_gguf"],
        "--sidecar",
        str(sidecar),
        "--gguf",
        str(quantized_path(config)),
    ]


def prepared_output_ready(config: Dict[str, Any], plan: MethodPlan) -> bool:
    if plan.preprocessing is None or not plan.preprocessing.artifact.is_file():
        return False
    if plan.method in {"gptq", "spinquant"}:
        if plan.prepared_hf is None:
            return False
        format_name = config["quantization"]["default_type"].lower()
        return (
            (plan.prepared_hf / f"gptq_{format_name}.pt").is_file()
            and any(plan.prepared_hf.glob("*.safetensors"))
        )
    if plan.prepared_hf is None:
        return False
    return any(plan.prepared_hf.glob("*.safetensors"))
