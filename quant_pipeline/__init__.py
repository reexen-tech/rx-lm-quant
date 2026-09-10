"""quant_pipeline: JSON-driven LLM quantization pipeline for rx-lm-quant."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_source_version = Path(__file__).resolve().parents[1] / "VERSION"
if _source_version.is_file():
    __version__ = _source_version.read_text(encoding="utf-8").strip()
else:
    try:
        __version__ = version("rx-lm-quant")
    except PackageNotFoundError:
        __version__ = "0+unknown"

from .schema import (
    DEFAULT_CONFIG,
    load_config,
    normalize_user_config,
    resolve_config,
    validate_config,
)
from .cli import (
    build_quantize_cmd,
    build_imatrix_cmd,
    build_perplexity_cmd,
)
from .pipeline import LLMQuantPipeline

__all__ = [
    "LLMQuantPipeline",
    "DEFAULT_CONFIG",
    "load_config",
    "normalize_user_config",
    "resolve_config",
    "validate_config",
    "build_quantize_cmd",
    "build_imatrix_cmd",
    "build_perplexity_cmd",
]
