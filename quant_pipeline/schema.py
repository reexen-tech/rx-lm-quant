"""JSON schema, defaults and validation for quant_pipeline configs.

User-facing config (v1) is minimal::

    {"model": "/path/to/hf_model_dir", "quant": "Q4_0_64"}

Resolved pipeline config expands defaults, injects binary paths, and is
written to ``reports/resolved_config.json`` for audit.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from .artifacts import OutputLayout


RESOLVED_CONFIG_SCHEMA_VERSION = "1"


SUPPORTED_QUANT_TYPES = {
    "Q4_0_64", "Q5_0_64", "Q8_0_64", "Q8_1_64",
    "Q4_1_64", "Q5_1_64",
}
QUANTIZATION_RECIPE_IDS = {
    "basic-quantization": "basic-quantization",
    "gptq": "gptq",
    "awq": "awq-block64",
    "smoothquant": "smoothquant-block64",
    "spinquant": "spinquant-gptq",
}
SUPPORTED_QUANT_METHODS = set(QUANTIZATION_RECIPE_IDS)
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
        "schema_version": RESOLVED_CONFIG_SCHEMA_VERSION,
        "experiment": {
            "name": "unnamed_experiment",
            "description": "",
            "output_dir": "./runs/unnamed",
        },
        "binaries": {},
        "model": {
            "name": None,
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
            "method": "basic-quantization",
            "recipe": "basic-quantization",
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
        raise FileNotFoundError(f"找不到配置文件：{path}")
    with path.open("r", encoding="utf-8") as fh:
        try:
            return json.load(fh)
        except json.JSONDecodeError as exc:
            raise ConfigError(
                f"JSON 配置格式错误：第 {exc.lineno} 行、第 {exc.colno} 列附近"
                "不是有效的 JSON"
            ) from exc


def _model_stem(path: Path) -> str:
    if path.is_dir():
        return path.name
    return path.stem


def normalize_user_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the strict user-facing v1 recipe to an internal config."""
    if not isinstance(raw, dict):
        raise ConfigError("配置文件根节点必须是 JSON 对象")
    allowed_root = {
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
                "顶层字段 'calib' 已移除，请改用 'quant.calibration'"
            )
        raise ConfigError(f"存在未知的顶层字段：{sorted(unknown_root)}")

    if "model" not in raw:
        raise ConfigError("缺少必填字段 'model'（HF 模型目录或 GGUF 文件路径）")
    if "quant" not in raw:
        raise ConfigError("缺少必填字段 'quant'（例如 Q4_0_64）")

    model_in = raw["model"]
    if not isinstance(model_in, str):
        raise ConfigError("'model' 必须是字符串路径")

    advanced = raw.get("advanced") or {}
    if not isinstance(advanced, dict):
        raise ConfigError("'advanced' 必须是 JSON 对象")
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
        raise ConfigError(f"'advanced' 中存在未知字段：{sorted(unknown_advanced)}")

    quant_spec = raw["quant"]
    if isinstance(quant_spec, str):
        quant_method = "basic-quantization"
        quant = quant_spec
        method_config: Dict[str, Any] = {}
        calibration_dataset = None
    elif isinstance(quant_spec, dict):
        allowed_quant = {"method", "format", "calibration"}
        unknown_quant = set(quant_spec) - allowed_quant
        if unknown_quant:
            raise ConfigError(f"'quant' 中存在未知字段：{sorted(unknown_quant)}")
        quant_method = str(quant_spec.get("method", "basic-quantization")).lower()
        quant = quant_spec.get("format")
        if not isinstance(quant, str):
            raise ConfigError("'quant.format' 必须是字符串")
        calibration_dataset = quant_spec.get("calibration")
        if calibration_dataset is not None and not isinstance(
            calibration_dataset, str
        ):
            raise ConfigError("'quant.calibration' 必须是字符串路径")
        method_config = _normalize_method_config(
            quant_method,
            calibration_dataset,
            advanced,
        )
    else:
        raise ConfigError("'quant' 必须是字符串或 JSON 对象")

    for field in (
        "calibration_samples",
        "calibration_sequence_length",
        "imatrix_chunks",
    ):
        value = advanced.get(field)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            raise ConfigError(f"advanced.{field} 必须是正整数")
    if quant_method == "basic-quantization" and (
        "calibration_samples" in advanced
        or "calibration_sequence_length" in advanced
    ):
        raise ConfigError(
            "advanced 中的校准采样设置仅适用于非 basic-quantization 方法"
        )
    if quant_method != "basic-quantization" and "imatrix_chunks" in advanced:
        raise ConfigError("advanced.imatrix_chunks 仅适用于 basic-quantization")
    if quant_method != "smoothquant" and "smoothquant_alpha" in advanced:
        raise ConfigError(
            "advanced.smoothquant_alpha 仅适用于 SmoothQuant"
        )

    model_path = Path(model_in)
    hf_path: Optional[str] = None
    gguf_path: Optional[str] = None

    if model_path.suffix.lower() == ".gguf":
        gguf_path = str(model_path)
    else:
        hf_path = str(model_path)

    stem = _model_stem(model_path)
    quant = quant.upper()
    recipe = QUANTIZATION_RECIPE_IDS[quant_method]
    run_name = f"{quant}-{recipe}"
    output_dir = raw.get("output") or f"./runs/{stem}/{quant}/{recipe}"
    if not isinstance(output_dir, str):
        raise ConfigError("'output' 必须是字符串路径")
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
            raise ConfigError(f"'eval' 中存在未知字段：{sorted(unknown_eval)}")
        eval_cfg = eval_raw
    else:
        raise ConfigError("'eval' 必须是数据集路径字符串或 JSON 对象")
    eval_dataset = eval_cfg.get("dataset")

    mixed = raw.get("mixed_precision") or []
    if not isinstance(mixed, list):
        raise ConfigError("'mixed_precision' 必须是数组")

    intermediate_type = advanced.get("intermediate_gguf_type", "bf16")
    if isinstance(intermediate_type, str):
        normalized_type = intermediate_type.lower()
        intermediate_type = INTERMEDIATE_GGUF_TYPE_ALIASES.get(
            normalized_type, normalized_type
        )

    return {
        "schema_version": RESOLVED_CONFIG_SCHEMA_VERSION,
        "experiment": {
            "name": f"{stem}-{run_name}",
            "output_dir": output_dir,
        },
        "model": {
            "name": stem,
            "hf_path": hf_path,
            "gguf_path": gguf_path,
        },
        "conversion": {
            "outtype": intermediate_type,
        },
        "calibration": {
            "enabled": quant_method == "basic-quantization" and bool(calibration_dataset),
            "dataset_file": (
                calibration_dataset if quant_method == "basic-quantization" else None
            ),
            "n_chunks": advanced.get("imatrix_chunks", 100),
        },
        "quantization": {
            "method": quant_method,
            "recipe": recipe,
            "method_config": method_config,
            "default_type": quant,
            "output_quantized": output_quantized,
            "use_imatrix": quant_method == "basic-quantization" and bool(calibration_dataset),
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
            f"不支持 quant.method={method!r}；"
            f"可选值为 {sorted(SUPPORTED_QUANT_METHODS)}"
        )
    if method == "basic-quantization":
        return {}
    if not calibration_dataset:
        raise ConfigError(f"使用 {method} 时必须设置 quant.calibration")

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
        raise ConfigError(f"{field} 必须是字符串，实际类型为 {type(value).__name__}")
    if value.upper() not in SUPPORTED_QUANT_TYPES:
        raise ConfigError(
            f"{field}={value!r} 不是硬件支持的 block-64 类型。"
            f"支持的类型：{sorted(SUPPORTED_QUANT_TYPES)}"
        )


def _check_tensor_overrides(overrides: Any) -> None:
    if not isinstance(overrides, list):
        raise ConfigError("mixed_precision / tensor_type_overrides 必须是数组")
    for i, item in enumerate(overrides):
        if not isinstance(item, dict):
            raise ConfigError(f"mixed_precision[{i}] 必须是 JSON 对象")
        if "pattern" not in item or "type" not in item:
            raise ConfigError(
                f"mixed_precision[{i}] 必须包含 'pattern' 和 'type' 字段"
            )
        try:
            re.compile(item["pattern"])
        except re.error as exc:
            raise ConfigError(
                f"mixed_precision[{i}].pattern 不是有效的正则表达式：{exc}"
            ) from exc
        _check_quant_type(item["type"], f"mixed_precision[{i}].type")


def _check_path(value: Optional[str], field: str, must_exist: bool) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise ConfigError(f"{field} 必须是字符串路径")
    if must_exist and not Path(value).exists():
        raise ConfigError(f"{field} 路径不存在：{value}")


def validate_config(cfg: Dict[str, Any]) -> None:
    gguf_in = cfg["model"].get("gguf_path")
    hf_path = cfg["model"].get("hf_path")
    if not gguf_in and not hf_path:
        raise ConfigError("'model' 必须是 HuggingFace 模型目录或 GGUF 文件路径")
    if gguf_in:
        _check_path(gguf_in, "model", must_exist=True)
    if hf_path:
        p = Path(hf_path)
        if not p.is_dir():
            raise ConfigError(f"model 指定的 HuggingFace 路径不是目录：{hf_path}")
        if not (p / "config.json").is_file():
            raise ConfigError(
                f"model 目录缺少 config.json，可能不是 HuggingFace 模型目录：{hf_path}"
            )

    outtype = cfg["conversion"].get("outtype")
    if not isinstance(outtype, str) or outtype not in VALID_INTERMEDIATE_GGUF_TYPES:
        raise ConfigError(
            "advanced.intermediate_gguf_type 必须是以下值之一："
            + ", ".join(sorted(VALID_INTERMEDIATE_GGUF_TYPES))
        )

    q = cfg["quantization"]
    method = q.get("method", "basic-quantization")
    if method not in SUPPORTED_QUANT_METHODS:
        raise ConfigError(f"不支持的量化方法：{method}")
    _check_quant_type(q["default_type"], "quant")
    _check_quant_type(q.get("output_tensor_type"), "quant.output_tensor_type")
    _check_quant_type(q.get("token_embedding_type"), "quant.token_embedding_type")
    _check_tensor_overrides(q["tensor_type_overrides"])

    if method != "basic-quantization":
        if not hf_path:
            raise ConfigError(f"{method} 要求 model 指向 HuggingFace 模型目录")
        method_config = q["method_config"]
        if "resume" in method_config and not isinstance(
            method_config.get("resume"), bool
        ):
            raise ConfigError(f"{method} 的 resume 必须是布尔值")
        if not isinstance(method_config.get("device"), str):
            raise ConfigError(f"{method} 的 device 必须是字符串")
        calibration = method_config["calibration"]
        _check_path(
            calibration.get("dataset"),
            "quant.calibration",
            must_exist=True,
        )
        calibration_path = Path(calibration["dataset"])
        if not calibration_path.is_file():
            raise ConfigError("quant.calibration 必须是本地文件")
        if calibration_path.suffix.lower() != ".jsonl":
            raise ConfigError("quant.calibration 必须是本地 .jsonl 文件")
        for field in ("samples", "sequence_length"):
            value = calibration.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"quant.calibration.{field} 必须是正整数")

    if method in {"gptq", "spinquant"}:
        if cfg["calibration"]["enabled"]:
            raise ConfigError(
                f"{method} 不能与 imatrix 校准同时使用"
            )
        if q["default_type"] not in GPTQ_QUANT_TYPES:
            raise ConfigError(
                f"{method} 的 format 必须是以下值之一：{sorted(GPTQ_QUANT_TYPES)}"
            )
        if q["tensor_type_overrides"] or q.get("output_tensor_type") or q.get(
            "token_embedding_type"
        ):
            raise ConfigError(
                f"{method} 不支持 basic-quantization 的张量类型覆盖设置"
            )
        method_config = q["method_config"]
        if method_config.get("scale_dtype") != "bf16":
            raise ConfigError(f"{method} 的 scale dtype 必须使用硬件要求的 BF16")
        if method_config.get("expert_hessian_weighting") not in {
            "none",
            "route_squared",
        }:
            raise ConfigError(
                f"{method} 的 expert_hessian_weighting 必须是 none 或 route_squared"
            )
        if method == "spinquant":
            seed = method_config.get("seed")
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ConfigError("SpinQuant 的 seed 必须是非负整数")
    elif method == "awq":
        if q["default_type"] not in AWQ_QUANT_TYPES:
            raise ConfigError(f"AWQ 的 format 必须是以下值之一：{sorted(AWQ_QUANT_TYPES)}")
        method_config = q["method_config"]
        if method_config.get("dtype") not in {"auto", "float16", "bfloat16"}:
            raise ConfigError("AWQ 的 dtype 必须是 auto、float16 或 bfloat16")
        for field in ("calibration_batch_size", "scale_max_sequences"):
            value = method_config.get(field)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ConfigError(f"AWQ 的 {field} 必须是正整数")
    elif method == "smoothquant":
        method_config = q["method_config"]
        if method_config.get("dtype") not in {
            None,
            "float16",
            "bfloat16",
            "float32",
        }:
            raise ConfigError(
                "SmoothQuant 的 dtype 必须是 float16、bfloat16 或 float32"
            )
        alpha = method_config.get("alpha")
        if alpha is not None and (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not 0.0 <= float(alpha) <= 1.0
        ):
            raise ConfigError("SmoothQuant 的 alpha 必须在 0 到 1 之间")
        if method_config.get("calibration_mode") not in {
            "fixed",
            "smoke",
            "formal",
        }:
            raise ConfigError(
                "SmoothQuant 的 calibration_mode 必须是 fixed、smoke 或 formal"
            )

    cal = cfg["calibration"]
    if cal["enabled"]:
        if not cal.get("reuse_imatrix") and not cal.get("dataset_file"):
            raise ConfigError("运行 imatrix 时必须设置 quant.calibration")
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
            raise ConfigError("运行评测时必须设置 eval.dataset")
        _check_path(ppl_ds, "eval.dataset", must_exist=True)

def imatrix_path(cfg: Dict[str, Any]) -> Optional[Path]:
    cal = cfg["calibration"]
    if not cal["enabled"]:
        return None
    if cal.get("reuse_imatrix"):
        return Path(cal["reuse_imatrix"]).resolve()
    return OutputLayout.from_config(cfg).calibration / cal["imatrix_output"]


def quantized_path(cfg: Dict[str, Any]) -> Path:
    return (
        OutputLayout.from_config(cfg).gguf
        / cfg["quantization"]["output_quantized"]
    )


def hf_intermediate_gguf_path(cfg: Dict[str, Any]) -> Path:
    """GGUF produced from HF conversion inside the run's GGUF directory."""
    stem = cfg["model"].get("name") or "model"
    filename = f"{stem}-{cfg['conversion']['outtype']}.gguf"
    return OutputLayout.from_config(cfg).gguf / filename
