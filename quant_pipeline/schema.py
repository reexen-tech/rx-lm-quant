"""JSON schema, defaults and validation for quant_pipeline configs.

User-facing config (v2) is minimal::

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
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "2.0"
LEGACY_SCHEMA_VERSION = "1.0"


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

VALID_KV_CACHE_TYPES = {
    "f32", "f16", "bf16",
    "q8_0",
    "q4_0", "q4_1",
    "q5_0", "q5_1",
    "iq4_nl",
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
            "imatrix_include_weights": [],
            "imatrix_exclude_weights": [],
            "allow_requantize": False,
            "leave_output_tensor": False,
            "pure": True,
            "keep_split": False,
            "n_threads": n_threads,
            "tensor_type_overrides": [],
            "prune_layers": [],
            "override_kv": [],
            "dry_run": False,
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
                "cache_type_k": None,
                "cache_type_v": None,
                "reex_psum_bits": None,
                "extra_args": [],
            },
        },
        "hw_export": {
            "enabled": False,
            "binary": "",
            "ld_library_path": None,
            "input_gguf": None,
            "output_gguf": None,
            "patterns": [],
            "only_tensor": None,
            "dump_dir": None,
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


def is_legacy_v1(raw: Dict[str, Any]) -> bool:
    return raw.get("schema_version") == LEGACY_SCHEMA_VERSION or (
        isinstance(raw.get("experiment"), dict)
        and "quant" not in raw
        and isinstance(raw.get("model"), dict)
    )


def _model_stem(path: Path) -> str:
    if path.is_dir():
        return path.name
    return path.stem


def normalize_user_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert user-facing v2 JSON to pipeline-shaped dict (pre-defaults)."""
    if "model" not in raw:
        raise ConfigError("'model' is required (HF model directory or GGUF file path)")
    if "quant" not in raw:
        raise ConfigError("'quant' is required (e.g. Q4_0_64)")

    model_in = raw["model"]
    if not isinstance(model_in, str):
        raise ConfigError("'model' must be a string path")

    quant_spec = raw["quant"]
    if isinstance(quant_spec, str):
        quant_method = "rtn"
        quant = quant_spec
        method_config: Dict[str, Any] = {}
    elif isinstance(quant_spec, dict):
        quant_method = str(quant_spec.get("method", "")).lower()
        quant = quant_spec.get("format")
        if not isinstance(quant, str):
            raise ConfigError("'quant.format' must be a string")
        method_config = _normalize_method_config(quant_method, quant_spec)
    else:
        raise ConfigError("'quant' must be a string or object")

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
    output_quantized = f"{stem}-{quant}.gguf"

    calib = raw.get("calib") or {}
    eval_cfg = raw.get("eval") or {}

    calib_dataset = calib.get("dataset")
    reuse_imatrix = calib.get("reuse_imatrix")
    eval_dataset = eval_cfg.get("dataset")

    mixed = raw.get("mixed_precision") or []
    if not isinstance(mixed, list):
        raise ConfigError("'mixed_precision' must be a list")

    hw_raw = raw.get("hw_export", False)
    if isinstance(hw_raw, bool):
        hw_export: Dict[str, Any] = {"enabled": hw_raw}
    elif isinstance(hw_raw, dict):
        hw_export = {"enabled": True, **hw_raw}
    else:
        raise ConfigError("'hw_export' must be a boolean or object")

    advanced = raw.get("advanced") or {}
    if not isinstance(advanced, dict):
        raise ConfigError("'advanced' must be an object")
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
            "enabled": bool(calib_dataset or reuse_imatrix),
            "dataset_file": calib_dataset,
            "n_chunks": calib.get("chunks", 100),
            "reuse_imatrix": reuse_imatrix,
        },
        "quantization": {
            "method": quant_method,
            "method_config": method_config,
            "default_type": quant.upper(),
            "output_quantized": output_quantized,
            "use_imatrix": bool(calib_dataset or reuse_imatrix),
            "tensor_type_overrides": mixed,
            "output_tensor_type": advanced.get("output_tensor_type"),
            "token_embedding_type": advanced.get("token_embedding_type"),
            "prune_layers": advanced.get("prune_layers") or [],
            "override_kv": advanced.get("override_kv") or [],
        },
        "evaluation": {
            "enabled": bool(eval_dataset),
            "perplexity": {
                "dataset_file": eval_dataset,
                "context_length": eval_cfg.get("context", 512),
                "chunks": eval_cfg.get("chunks", 8),
                "cache_type_k": eval_cfg.get("cache_type_k"),
                "cache_type_v": eval_cfg.get("cache_type_v"),
            },
        },
        "hw_export": hw_export,
    }


def _normalize_method_config(method: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    if method not in SUPPORTED_QUANT_METHODS:
        raise ConfigError(
            f"quant.method={method!r} is unsupported; "
            f"choose from {sorted(SUPPORTED_QUANT_METHODS)}"
        )
    if method == "rtn":
        unknown = set(spec) - {"method", "format"}
        if unknown:
            raise ConfigError(f"unknown RTN quant fields: {sorted(unknown)}")
        return {}

    common_fields = {"method", "format", "calibration", "device"}
    method_fields = {
        "gptq": {"resume", "scale_dtype", "expert_hessian_weighting"},
        "awq": {"dtype", "calibration_batch_size", "scale_max_sequences"},
        "smoothquant": {"resume", "dtype", "alpha", "calibration_mode"},
        "spinquant": {
            "resume",
            "scale_dtype",
            "expert_hessian_weighting",
            "seed",
        },
    }
    unknown = set(spec) - common_fields - method_fields[method]
    if unknown:
        raise ConfigError(f"unknown {method} quant fields: {sorted(unknown)}")

    calibration = spec.get("calibration")
    if not isinstance(calibration, dict):
        raise ConfigError(f"quant.calibration must be an object for {method}")
    unknown_calibration = set(calibration) - {
        "dataset",
        "samples",
        "sequence_length",
    }
    if unknown_calibration:
        raise ConfigError(
            "unknown quant.calibration fields: "
            f"{sorted(unknown_calibration)}"
        )
    dataset = calibration.get("dataset")
    if not isinstance(dataset, str) or not dataset:
        raise ConfigError(f"quant.calibration.dataset is required for {method}")

    common = {
        "device": spec.get("device", "cuda" if method != "smoothquant" else "auto"),
        "calibration": {
            "dataset": dataset,
            "samples": calibration.get(
                "samples", 512 if method == "smoothquant" else 128
            ),
            "sequence_length": calibration.get("sequence_length", 512),
        },
    }
    if method in {"gptq", "spinquant"}:
        result = {
            **common,
            "resume": spec.get("resume", True),
            "scale_dtype": str(spec.get("scale_dtype", "bf16")).lower(),
            "expert_hessian_weighting": spec.get(
                "expert_hessian_weighting", "route_squared"
            ),
        }
        if method == "spinquant":
            result["seed"] = spec.get("seed", 0)
        return result
    if method == "awq":
        return {
            **common,
            "dtype": str(spec.get("dtype", "auto")).lower(),
            "calibration_batch_size": spec.get("calibration_batch_size"),
            "scale_max_sequences": spec.get("scale_max_sequences"),
        }
    return {
        **common,
        "resume": spec.get("resume", True),
        "dtype": (
            None if spec.get("dtype") is None else str(spec["dtype"]).lower()
        ),
        "alpha": spec.get("alpha"),
        "calibration_mode": spec.get("calibration_mode", "fixed"),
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
    if cfg.get("hw_export", {}).get("enabled"):
        cfg["hw_export"]["binary"] = paths["hw_export"]
        cfg["hw_export"].setdefault("ld_library_path", paths["ld_library_path"])


def resolve_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    if is_legacy_v1(raw):
        merged = _deep_merge(_pipeline_defaults(), raw)
        legacy_gguf = merged["model"].pop("gguf_fp16_path", None)
        if legacy_gguf and not merged["model"].get("gguf_path"):
            merged["model"]["gguf_path"] = legacy_gguf
    else:
        normalized = normalize_user_config(raw)
        merged = _deep_merge(_pipeline_defaults(), normalized)

    _inject_binaries(merged)
    validate_config(merged)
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


def _check_kv_cache_type(value: Optional[str], field: str) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise ConfigError(f"{field} must be a string")
    if value.lower() not in VALID_KV_CACHE_TYPES:
        raise ConfigError(f"{field}={value!r} is not a recognised KV-cache type")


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
            "quant.calibration.dataset",
            must_exist=True,
        )
        calibration_path = Path(calibration["dataset"])
        if not calibration_path.is_file():
            raise ConfigError("quant.calibration.dataset must be a local file")
        if calibration_path.suffix.lower() != ".jsonl":
            raise ConfigError("quant.calibration.dataset must be a local .jsonl file")
        for field in ("samples", "sequence_length"):
            value = calibration.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"quant.calibration.{field} must be a positive integer")

    if method in {"gptq", "spinquant"}:
        if cfg["calibration"]["enabled"]:
            raise ConfigError(
                f"{method} cannot be combined with top-level calib/imatrix"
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
        if method_config.get("scale_dtype") not in {"bf16", "fp16"}:
            raise ConfigError(f"{method} scale_dtype must be bf16 or fp16")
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

    inc = q.get("imatrix_include_weights") or []
    exc = q.get("imatrix_exclude_weights") or []
    if inc and exc:
        raise ConfigError("imatrix include/exclude weights are mutually exclusive")

    cal = cfg["calibration"]
    if cal["enabled"]:
        if not cal.get("reuse_imatrix") and not cal.get("dataset_file"):
            raise ConfigError("calib.dataset required when calibration runs")
        if cal.get("dataset_file"):
            _check_path(cal["dataset_file"], "calib.dataset", must_exist=True)
        if cal.get("reuse_imatrix"):
            _check_path(cal["reuse_imatrix"], "calib.reuse_imatrix", must_exist=True)

    ev = cfg["evaluation"]
    if ev["enabled"]:
        ppl_cfg = ev.get("perplexity", {})
        ppl_ds = ppl_cfg.get("dataset_file")
        if not ppl_ds:
            raise ConfigError("eval.dataset required when evaluation runs")
        _check_path(ppl_ds, "eval.dataset", must_exist=True)
        _check_kv_cache_type(ppl_cfg.get("cache_type_k"), "eval.cache_type_k")
        _check_kv_cache_type(ppl_cfg.get("cache_type_v"), "eval.cache_type_v")

    he = cfg.get("hw_export", {})
    if he.get("enabled"):
        if not he.get("binary"):
            raise ConfigError("hw_export binary not resolved")
        pats = he.get("patterns", [])
        if not isinstance(pats, list):
            raise ConfigError("hw_export.patterns must be a list")
        for i, pat in enumerate(pats):
            if not isinstance(pat, str):
                raise ConfigError(f"hw_export.patterns[{i}] must be a string")
            try:
                re.compile(pat)
            except re.error as exc:
                raise ConfigError(f"hw_export.patterns[{i}] invalid regex: {exc}") from exc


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


def hw_export_input(cfg: Dict[str, Any]) -> Path:
    ig = cfg.get("hw_export", {}).get("input_gguf")
    return Path(ig).resolve() if ig else quantized_path(cfg)


def hw_export_output_gguf(cfg: Dict[str, Any]) -> Path:
    og = cfg.get("hw_export", {}).get("output_gguf")
    if og:
        p = Path(og)
        if not p.is_absolute():
            p = Path(cfg["experiment"]["output_dir"]).resolve() / og
        return p
    q = quantized_path(cfg)
    return q.with_name(q.stem + "-hw" + q.suffix)
