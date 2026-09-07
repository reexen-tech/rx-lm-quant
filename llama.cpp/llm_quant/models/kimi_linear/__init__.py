"""Vendored Kimi-Linear remote-code modules for transformers >= 5.16."""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

from transformers.utils import HF_MODULES_CACHE

VENDOR_DIR = Path(__file__).resolve().parent

REMOTE_CODE_FILES = (
    "configuration_kimi.py",
    "modeling_kimi.py",
    "tokenization_kimi.py",
)

_PATCHED = False


def _install_vendor_file(rel_path: str) -> None:
    module_name = Path(rel_path).name
    if module_name not in REMOTE_CODE_FILES:
        return
    vendor_file = VENDOR_DIR / module_name
    if not vendor_file.is_file():
        raise FileNotFoundError(f"missing vendored Kimi module: {vendor_file}")
    dest = Path(HF_MODULES_CACHE) / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vendor_file, dest)


def _patch_get_cached_module_file() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import transformers.dynamic_module_utils as dynamic_module_utils

    original = dynamic_module_utils.get_cached_module_file

    def get_cached_module_file(*args, **kwargs):
        rel_path = original(*args, **kwargs)
        _install_vendor_file(rel_path)
        importlib.invalidate_caches()
        return rel_path

    dynamic_module_utils.get_cached_module_file = get_cached_module_file
    _PATCHED = True


def ensure_kimi_remote_code(model_path: str | Path) -> None:
    """Install vendored Kimi remote-code into HuggingFace dynamic-module cache.

    Kimi checkpoints ship custom Python via ``config.json`` ``auto_map`` (not
    built into transformers). Upstream ``modeling_kimi.py`` imports
    ``OutputRecorder`` from ``transformers.utils.generic``; transformers 5.16
    moved it to ``transformers.utils.output_capturing``.

    HuggingFace re-syncs remote-code from the checkpoint directory on every
    load when the cache differs, so we patch ``get_cached_module_file`` to
    overwrite the cache with our vendored copies immediately after sync.
    """

    _ = Path(model_path).expanduser().resolve()
    _patch_get_cached_module_file()
