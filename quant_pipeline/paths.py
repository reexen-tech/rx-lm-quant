"""Resolve llama.cpp binary paths at **usage** time (after install).

Install layout (``$RX_LM_QUANT_HOME``, default ``/opt/rx-lm-quant``)::

    $RX_LM_QUANT_HOME/bin/    llama-quantize, llama-imatrix, ...
    $RX_LM_QUANT_HOME/lib/     libggml*.so

Release packaging uses a separate ``native/*.tar.gz`` artifact; that tarball
expands directly into ``bin/`` + ``lib/`` under ``$PREFIX`` — there is no
``native/`` directory on the installed system.

Development fallback: ``<repo>/llama.cpp/build_cuda/bin/``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict


class NativeBinaryError(RuntimeError):
    """Raised when prebuilt llama.cpp binaries cannot be located."""


_REPO_ROOT = Path(__file__).resolve().parents[1]
_LLAMA_CPP_ROOT = _REPO_ROOT / "llama.cpp"


def _bin_dir_ready(bin_dir: Path) -> bool:
    required = ("llama-quantize", "llama-imatrix", "llama-perplexity")
    return all((bin_dir / name).is_file() for name in required)


def resolve_install_root() -> Path:
    """Return rx-lm-quant install prefix (contains ``bin/`` and ``lib/``)."""
    candidates: list[Path] = []

    rx_home = os.environ.get("RX_LM_QUANT_HOME")
    if rx_home:
        candidates.append(Path(rx_home))

    candidates.append(Path("/opt/rx-lm-quant"))

    for build_name in ("build_cuda", "build_cuda_q64", "build_cpu"):
        candidates.append(_LLAMA_CPP_ROOT / build_name)

    for root in candidates:
        bin_dir = root / "bin"
        if _bin_dir_ready(bin_dir):
            return root

    raise NativeBinaryError(
        "llama.cpp binaries not found. Install rx-lm-quant, set "
        "RX_LM_QUANT_HOME, or build llama.cpp under "
        f"{_LLAMA_CPP_ROOT} (see llama.cpp/docs/reex/REEX_Q64_USAGE.md)."
    )


def _tool_path(bin_dir: Path, name: str) -> str:
    path = bin_dir / name
    if path.is_file():
        return str(path.resolve())
    found = shutil.which(name)
    if found:
        return found
    raise NativeBinaryError(f"Required tool not found: {bin_dir / name}")


def resolve_convert_hf_script(bin_dir: Path) -> str:
    for cand in (
        bin_dir / "convert_hf_to_gguf.py",
        _LLAMA_CPP_ROOT / "convert_hf_to_gguf.py",
    ):
        if cand.is_file():
            return str(cand.resolve())
    raise NativeBinaryError(
        "convert_hf_to_gguf.py not found; expected under install bin/ "
        "or llama.cpp source root."
    )


def resolve_python_tool(bin_dir: Path, name: str) -> str:
    candidates = [bin_dir / name, _LLAMA_CPP_ROOT / name]
    if name == "export_smoothquant_hf.py":
        candidates.append(
            _LLAMA_CPP_ROOT
            / "llm_quant"
            / "smoothquant"
            / "scripts"
            / name
        )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise NativeBinaryError(f"Python tool not found: {name}")


def resolve_llm_quant_root(bin_dir: Path) -> str:
    for candidate in (bin_dir / "llm_quant", _LLAMA_CPP_ROOT / "llm_quant"):
        if candidate.is_dir():
            return str(candidate.resolve())
    raise NativeBinaryError("llm_quant package directory not found")


def resolve_hw_export_binary(bin_dir: Path) -> str:
    for cand in (
        bin_dir / "reex-hw-convert",
        _LLAMA_CPP_ROOT / "build_cpu_wconvert" / "bin" / "reex-hw-convert",
    ):
        if cand.is_file():
            return str(cand.resolve())
    return _tool_path(bin_dir, "reex-hw-convert")


def resolve_binaries() -> Dict[str, str]:
    """Paths injected into resolved pipeline config (not user JSON)."""
    root = resolve_install_root()
    bin_dir = root / "bin"
    lib_dir = root / "lib"

    ld_parts = [str(bin_dir.resolve())]
    if lib_dir.is_dir():
        ld_parts.insert(0, str(lib_dir.resolve()))

    return {
        "llama_quantize": _tool_path(bin_dir, "llama-quantize"),
        "llama_imatrix": _tool_path(bin_dir, "llama-imatrix"),
        "llama_perplexity": _tool_path(bin_dir, "llama-perplexity"),
        "convert_hf_to_gguf": resolve_convert_hf_script(bin_dir),
        "export_awq_hf": resolve_python_tool(bin_dir, "export_awq_hf.py"),
        "export_gptq_hf": resolve_python_tool(bin_dir, "export_gptq_hf.py"),
        "export_smoothquant_hf": resolve_python_tool(
            bin_dir, "export_smoothquant_hf.py"
        ),
        "export_spinquant_hf": resolve_python_tool(
            bin_dir, "export_spinquant_hf.py"
        ),
        "validate_gptq_gguf": resolve_python_tool(bin_dir, "validate_gptq_gguf.py"),
        "llm_quant_root": resolve_llm_quant_root(bin_dir),
        "ld_library_path": ":".join(ld_parts),
        "hw_export": resolve_hw_export_binary(bin_dir),
    }
