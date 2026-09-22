"""JSON schema, defaults and validation for quant_pipeline configs.

User-facing config (v1) is minimal::

    {"model": "/path/to/hf_model_dir", "quant": "Q4_0_64"}

Resolved pipeline config expands defaults, injects binary paths, and is
written to ``resolved_config.json`` for audit.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional


SCHEMA_VERSION = "1"


SUPPORTED_QUANT_TYPES = {
    "Q4_0_64", "Q5_0_64", "Q8_0_64", "Q8_1_64",
    "Q4_1_64", "Q5_1_64",
}
SUPPORTED_QUANT_METHODS = {
    "rtn",
    "gptq",
    "awq",
    "smoothquant",
    "spinquant",
}
GPTQ_QUANT_TYPES = {"Q4_0_64", "Q4_1_64", "Q8_0_64"}
AWQ_QUANT_TYPES = {"Q4_0_64", "Q4_1_64"}

VALID_INTERMEDIATE_GGUF_TYPES = {"bf16", "f16", "f32"}
INTERMEDIATE_GGUF_TYPE_ALIASES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "f16": "f16",
    "fp16": "f16",
    "float16": "f16",
    "f32": "f32",
    "fp32": "f32",
    "float32": "f32",
}

def _pipeline_defaults() -> Dict[str, Any]:
    n_threads = os.cpu_count() or 8
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": {
            "name": "unnamed_experiment",
            "description": "",
            "output_dir": "./runs/unnamed",
        },
        "binaries": {},
        "model": {
            "hf_path": None,
            "gguf_path": None,
        },
        "conversion": {
            "outtype": "bf16",
        },
        "calibration": {
            "enabled": False,
            "dataset_file": None,
            "imatrix_output": "imatrix.gguf",
            "output_format": "gguf",
            "n_chunks": 100,
            "from_chunk": 0,
            "context_length": 512,
            "n_gpu_layers": 99,
            "process_output": False,
            "no_ppl": True,
            "output_frequency": 10,
            "save_frequency": 0,
            "parse_special": False,
            "reuse_imatrix": None,
            "in_files": [],
        },
        "quantization": {
            "method": "rtn",
            "method_config": {},
            "default_type": "Q4_0_64",
            "output_quantized": "model.quantized.gguf",
            "output_tensor_type": None,
            "token_embedding_type": None,
            "use_imatrix": False,
            "n_threads": n_threads,
            "tensor_type_overrides": [],
        },
        "evaluation": {
            "enabled": False,
            "perplexity": {
                "dataset_file": None,
                "context_length": 512,
                "n_gpu_layers": 99,
                "flash_attn": True,
                "parallel": 1,
                "chunks": 8,
            },
        },
        "report": {
            "write_markdown": True,
            "markdown_name": "experiment_report.md",
            "save_resolved_config": True,
            "save_manifest": True,
        },
    }


DEFAULT_CONFIG = _pipeline_defaults()


class ConfigError(ValueError):
    """Raised when a quant_pipeline config is invalid."""


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _model_stem(path: Path) -> str:
    if path.is_dir():
        return path.name
    return path.stem


def normalize_user_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the strict user-facing v1 recipe to an internal config."""
    if not isinstance(raw, dict):
        raise ConfigError("config root must be an object")
    allowed_root = {
        "schema_version",
        "model",
        "quant",
        "output",
        "eval",
        "mixed_precision",
        "advanced",
    }
    unknown_root = set(raw) - allowed_root
    if unknown_root:
        if "calib" in unknown_root:
            raise ConfigError(
                "top-level 'calib' was removed; use 'quant.calibration'"
            )
        raise ConfigError(f"unknown top-level fields: {sorted(unknown_root)}")

    version = raw.get("schema_version", SCHEMA_VERSION)
    if version not in {1, "1", "v1"}:
        raise ConfigError("schema_version must be '1' (or omitted)")

    if "model" not in raw:
        raise ConfigError("'model' is required (HF model directory or GGUF file path)")
    if "quant" not in raw:
        raise ConfigError("'quant' is required (e.g. Q4_0_64)")

    model_in = raw["model"]
    if not isinstance(model_in, str):
        raise ConfigError("'model' must be a string path")

    advanced = raw.get("advanced") or {}
    if not isinstance(advanced, dict):
        raise ConfigError("'advanced' must be an object")
    allowed_advanced = {
        "intermediate_gguf_type",
        "calibration_samples",
        "calibration_sequence_length",
        "imatrix_chunks",
        "smoothquant_alpha",
        "output_tensor_type",
        "token_embedding_type",
    }
    unknown_advanced = set(advanced) - allowed_advanced
    if unknown_advanced:
        raise ConfigError(f"unknown advanced fields: {sorted(unknown_advanced)}")

    quant_spec = raw["quant"]
    if isinstance(quant_spec, str):
        quant_method = "rtn"
        quant = quant_spec
        method_config: Dict[str, Any] = {}
        calibration_dataset = None
    elif isinstance(quant_spec, dict):
        allowed_quant = {"method", "format", "calibration"}
        unknown_quant = set(quant_spec) - allowed_quant
        if unknown_quant:
            raise ConfigError(f"unknown quant fields: {sorted(unknown_quant)}")
        quant_method = str(quant_spec.get("method", "rtn")).lower()
        quant = quant_spec.get("format")
        if not isinstance(quant, str):
            raise ConfigError("'quant.format' must be a string")
        calibration_dataset = quant_spec.get("calibration")
        if calibration_dataset is not None and not isinstance(
            calibration_dataset, str
        ):
            raise ConfigError("'quant.calibration' must be a string path")
        method_config = _normalize_method_config(
            quant_method,
            calibration_dataset,
            advanced,
        )
    else:
        raise ConfigError("'quant' must be a string or object")

    for field in (
        "calibration_samples",
        "calibration_sequence_length",
        "imatrix_chunks",
    ):
        value = advanced.get(field)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            raise ConfigError(f"advanced.{field} must be a positive integer")
    if quant_method == "rtn" and (
        "calibration_samples" in advanced
        or "calibration_sequence_length" in advanced
    ):
        raise ConfigError(
            "advanced calibration sample settings apply only to non-RTN methods"
        )
    if quant_method != "rtn" and "imatrix_chunks" in advanced:
        raise ConfigError("advanced.imatrix_chunks applies only to RTN")
    if quant_method != "smoothquant" and "smoothquant_alpha" in advanced:
        raise ConfigError(
            "advanced.smoothquant_alpha applies only to SmoothQuant"
        )

    model_path = Path(model_in)
    hf_path: Optional[str] = None
    gguf_path: Optional[str] = None

    if model_path.suffix.lower() == ".gguf":
        gguf_path = str(model_path)
    else:
        hf_path = str(model_path)

    stem = _model_stem(model_path)
    run_name = quant if quant_method == "rtn" else f"{quant_method}-{quant}"
    output_dir = raw.get("output") or f"./runs/{stem}-{run_name}"
    if not isinstance(output_dir, str):
        raise ConfigError("'output' must be a string path")
    output_quantized = f"{stem}-{quant}.gguf"

    eval_raw = raw.get("eval")
    if eval_raw is None:
        eval_cfg: Dict[str, Any] = {}
    elif isinstance(eval_raw, str):
        eval_cfg = {"dataset": eval_raw}
    elif isinstance(eval_raw, dict):
        allowed_eval = {"dataset", "context", "chunks"}
        unknown_eval = set(eval_raw) - allowed_eval
        if unknown_eval:
            raise ConfigError(f"unknown eval fields: {sorted(unknown_eval)}")
        eval_cfg = eval_raw
    else:
        raise ConfigError("'eval' must be a dataset path string or object")
    eval_dataset = eval_cfg.get("dataset")

    mixed = raw.get("mixed_precision") or []
    if not isinstance(mixed, list):
        raise ConfigError("'mixed_precision' must be a list")

    intermediate_type = advanced.get("intermediate_gguf_type", "bf16")
    if isinstance(intermediate_type, str):
        normalized_type = intermediate_type.lower()
        intermediate_type = INTERMEDIATE_GGUF_TYPE_ALIASES.get(
            normalized_type, normalized_type
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": {
            "name": f"{stem}-{run_name}",
            "output_dir": output_dir,
        },
        "model": {
            "hf_path": hf_path,
            "gguf_path": gguf_path,
        },
        "conversion": {
            "outtype": intermediate_type,
        },
        "calibration": {
            "enabled": quant_method == "rtn" and bool(calibration_dataset),
            "dataset_file": (
                calibration_dataset if quant_method == "rtn" else None
            ),
            "n_chunks": advanced.get("imatrix_chunks", 100),
        },
        "quantization": {
            "method": quant_method,
            "method_config": method_config,
            "default_type": quant.upper(),
            "output_quantized": output_quantized,
            "use_imatrix": quant_method == "rtn" and bool(calibration_dataset),
            "tensor_type_overrides": mixed,
            "output_tensor_type": advanced.get("output_tensor_type"),
            "token_embedding_type": advanced.get("token_embedding_type"),
        },
        "evaluation": {
            "enabled": bool(eval_dataset),
            "perplexity": {
                "dataset_file": eval_dataset,
                "context_length": eval_cfg.get("context", 512),
                "chunks": eval_cfg.get("chunks", 8),
            },
        },
    }


def _normalize_method_config(
    method: str,
    calibration_dataset: Optional[str],
    advanced: Dict[str, Any],
) -> Dict[str, Any]:
    if method not in SUPPORTED_QUANT_METHODS:
        raise ConfigError(
            f"quant.method={method!r} is unsupported; "
            f"choose from {sorted(SUPPORTED_QUANT_METHODS)}"
        )
    if method == "rtn":
        return {}
    if not calibration_dataset:
        raise ConfigError(f"quant.calibration is required for {method}")

    common = {
        "device": "cuda" if method != "smoothquant" else "auto",
        "calibration": {
            "dataset": calibration_dataset,
            "samples": advanced.get(
                "calibration_samples",
                512 if method == "smoothquant" else 128,
            ),
            "sequence_length": advanced.get(
                "calibration_sequence_length", 512
            ),
        },
    }
    if method in {"gptq", "spinquant"}:
        result = {
            **common,
            "resume": True,
            "scale_dtype": "bf16",
            "expert_hessian_weighting": "route_squared",
        }
        if method == "spinquant":
            result["seed"] = 0
        return result
    if method == "awq":
        return {
            **common,
            "dtype": "auto",
            "calibration_batch_size": None,
            "scale_max_sequences": None,
        }
    return {
        **common,
        "resume": True,
        "dtype": None,
        "alpha": advanced.get("smoothquant_alpha"),
        "calibration_mode": "fixed",
    }


def _inject_binaries(cfg: Dict[str, Any]) -> None:
    from .paths import resolve_binaries

    paths = resolve_binaries()
    cfg["binaries"] = {
        "llama_quantize": paths["llama_quantize"],
        "llama_imatrix": paths["llama_imatrix"],
        "llama_perplexity": paths["llama_perplexity"],
        "convert_hf_to_gguf": paths["convert_hf_to_gguf"],
        "export_awq_hf": paths["export_awq_hf"],
        "export_gptq_hf": paths["export_gptq_hf"],
        "export_smoothquant_hf": paths["export_smoothquant_hf"],
        "export_spinquant_hf": paths["export_spinquant_hf"],
        "validate_gptq_gguf": paths["validate_gptq_gguf"],
        "llm_quant_root": paths["llm_quant_root"],
        "ld_library_path": paths["ld_library_path"],
    }
def resolve_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_user_config(raw)
    merged = _deep_merge(_pipeline_defaults(), normalized)
    validate_config(merged)
    _inject_binaries(merged)
    return merged


def _check_quant_type(value: Optional[str], field: str) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise ConfigError(f"{field} must be a string, got {type(value).__name__}")
    if value.upper() not in SUPPORTED_QUANT_TYPES:
        raise ConfigError(
            f"{field}={value!r} is not a supported hardware block-64 type. "
            f"Supported types: {sorted(SUPPORTED_QUANT_TYPES)}"
        )


def _check_tensor_overrides(overrides: Any) -> None:
    if not isinstance(overrides, list):
        raise ConfigError("mixed_precision / tensor_type_overrides must be a list")
    for i, item in enumerate(overrides):
        if not isinstance(item, dict):
            raise ConfigError(f"mixed_precision[{i}] must be an object")
        if "pattern" not in item or "type" not in item:
            raise ConfigError(f"mixed_precision[{i}] must have 'pattern' and 'type' keys")
        try:
            re.compile(item["pattern"])
        except re.error as exc:
            raise ConfigError(f"mixed_precision[{i}].pattern invalid regex: {exc}") from exc
        _check_quant_type(item["type"], f"mixed_precision[{i}].type")


def _check_path(value: Optional[str], field: str, must_exist: bool) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise ConfigError(f"{field} must be a string path")
    if must_exist and not Path(value).exists():
        raise ConfigError(f"{field}: path does not exist: {value}")


def validate_config(cfg: Dict[str, Any]) -> None:
    gguf_in = cfg["model"].get("gguf_path")
    hf_path = cfg["model"].get("hf_path")
    if not gguf_in and not hf_path:
        raise ConfigError("'model' must be a HuggingFace directory or GGUF file path")
    if gguf_in:
        _check_path(gguf_in, "model", must_exist=True)
    if hf_path:
        p = Path(hf_path)
        if not p.is_dir():
            raise ConfigError(f"model: HuggingFace path is not a directory: {hf_path}")
        if not (p / "config.json").is_file():
            raise ConfigError(
                f"model: directory missing config.json (not a HF model dir?): {hf_path}"
            )

    outtype = cfg["conversion"].get("outtype")
    if not isinstance(outtype, str) or outtype not in VALID_INTERMEDIATE_GGUF_TYPES:
        raise ConfigError(
            "advanced.intermediate_gguf_type must be one of: "
            + ", ".join(sorted(VALID_INTERMEDIATE_GGUF_TYPES))
        )

    q = cfg["quantization"]
    method = q.get("method", "rtn")
    if method not in SUPPORTED_QUANT_METHODS:
        raise ConfigError(f"unsupported quantization method: {method}")
    _check_quant_type(q["default_type"], "quant")
    _check_quant_type(q.get("output_tensor_type"), "quant.output_tensor_type")
    _check_quant_type(q.get("token_embedding_type"), "quant.token_embedding_type")
    _check_tensor_overrides(q["tensor_type_overrides"])

    if method != "rtn":
        if not hf_path:
            raise ConfigError(f"{method} requires a HuggingFace model directory")
        method_config = q["method_config"]
        if "resume" in method_config and not isinstance(
            method_config.get("resume"), bool
        ):
            raise ConfigError(f"{method} resume must be a boolean")
        if not isinstance(method_config.get("device"), str):
            raise ConfigError(f"{method} device must be a string")
        calibration = method_config["calibration"]
        _check_path(
            calibration.get("dataset"),
            "quant.calibration",
            must_exist=True,
        )
        calibration_path = Path(calibration["dataset"])
        if not calibration_path.is_file():
            raise ConfigError("quant.calibration must be a local file")
        if calibration_path.suffix.lower() != ".jsonl":
            raise ConfigError("quant.calibration must be a local .jsonl file")
        for field in ("samples", "sequence_length"):
            value = calibration.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"quant.calibration.{field} must be a positive integer")

    if method in {"gptq", "spinquant"}:
        if cfg["calibration"]["enabled"]:
            raise ConfigError(
                f"{method} cannot be combined with imatrix calibration"
            )
        if q["default_type"] not in GPTQ_QUANT_TYPES:
            raise ConfigError(
                f"{method} format must be one of: {sorted(GPTQ_QUANT_TYPES)}"
            )
        if q["tensor_type_overrides"] or q.get("output_tensor_type") or q.get(
            "token_embedding_type"
        ):
            raise ConfigError(
                f"{method} does not support RTN tensor type overrides"
            )
        method_config = q["method_config"]
        if method_config.get("scale_dtype") != "bf16":
            raise ConfigError(f"{method} scale dtype must match hardware BF16")
        if method_config.get("expert_hessian_weighting") not in {
            "none",
            "route_squared",
        }:
            raise ConfigError(
                f"{method} expert_hessian_weighting must be none or route_squared"
            )
        if method == "spinquant":
            seed = method_config.get("seed")
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ConfigError("SpinQuant seed must be a non-negative integer")
    elif method == "awq":
        if q["default_type"] not in AWQ_QUANT_TYPES:
            raise ConfigError(f"AWQ format must be one of: {sorted(AWQ_QUANT_TYPES)}")
        method_config = q["method_config"]
        if method_config.get("dtype") not in {"auto", "float16", "bfloat16"}:
            raise ConfigError("AWQ dtype must be auto, float16, or bfloat16")
        for field in ("calibration_batch_size", "scale_max_sequences"):
            value = method_config.get(field)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ConfigError(f"AWQ {field} must be a positive integer")
    elif method == "smoothquant":
        method_config = q["method_config"]
        if method_config.get("dtype") not in {
            None,
            "float16",
            "bfloat16",
            "float32",
        }:
            raise ConfigError(
                "SmoothQuant dtype must be float16, bfloat16, or float32"
            )
        alpha = method_config.get("alpha")
        if alpha is not None and (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not 0.0 <= float(alpha) <= 1.0
        ):
            raise ConfigError("SmoothQuant alpha must be between 0 and 1")
        if method_config.get("calibration_mode") not in {
            "fixed",
            "smoke",
            "formal",
        }:
            raise ConfigError(
                "SmoothQuant calibration_mode must be fixed, smoke, or formal"
            )

    cal = cfg["calibration"]
    if cal["enabled"]:
        if not cal.get("reuse_imatrix") and not cal.get("dataset_file"):
            raise ConfigError("quant.calibration is required when imatrix runs")
        if cal.get("dataset_file"):
            _check_path(
                cal["dataset_file"], "quant.calibration", must_exist=True
            )
        if cal.get("reuse_imatrix"):
            _check_path(cal["reuse_imatrix"], "calib.reuse_imatrix", must_exist=True)

    ev = cfg["evaluation"]
    if ev["enabled"]:
        ppl_cfg = ev.get("perplexity", {})
        ppl_ds = ppl_cfg.get("dataset_file")
        if not ppl_ds:
            raise ConfigError("eval.dataset required when evaluation runs")
        _check_path(ppl_ds, "eval.dataset", must_exist=True)

def imatrix_path(cfg: Dict[str, Any]) -> Optional[Path]:
    cal = cfg["calibration"]
    if not cal["enabled"]:
        return None
    if cal.get("reuse_imatrix"):
        return Path(cal["reuse_imatrix"]).resolve()
    out_dir = Path(cfg["experiment"]["output_dir"]).resolve()
    return out_dir / cal["imatrix_output"]


def quantized_path(cfg: Dict[str, Any]) -> Path:
    out_dir = Path(cfg["experiment"]["output_dir"]).resolve()
    return out_dir / cfg["quantization"]["output_quantized"]


def hf_intermediate_gguf_path(cfg: Dict[str, Any]) -> Path:
    """GGUF produced from HF conversion inside output_dir."""
    out_dir = Path(cfg["experiment"]["output_dir"]).resolve()
    stem = Path(cfg["model"]["hf_path"]).name if cfg["model"].get("hf_path") else "model"
    return out_dir / f"{stem}-{cfg['conversion']['outtype']}.gguf"
