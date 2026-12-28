"""Export and structurally verify a new, all-BF16 GLM-ASR GGUF pair."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

from .contract import ARCHITECTURE, add_pair_metadata, build_source_identity, sha256_file


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True)
        stream.write("\n")


def _implementation_sources() -> list[dict[str, str]]:
    repo = Path(__file__).resolve().parents[2]
    paths = set()
    for directory in (repo / "conversion", repo / "gguf-py/gguf", repo / "llm_quant/gptq", repo / "vision_quant"):
        paths.update(directory.rglob("*.py"))
    paths.update(Path(__file__).parent / name for name in (
        "__init__.py", "contract.py", "converter.py", "export.py", "verify.py",
        "tokenizer_validation.py", "model_semantics.py",
    ))
    return [{"path": str(path), "sha256": sha256_file(path)} for path in sorted(paths)]


def export_pair(model_dir: Path, output_dir: Path) -> dict[str, Any]:
    model_dir = model_dir.resolve(strict=True)
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(model_dir):
        raise ValueError("The output directory must be outside the read-only source model")
    if output_dir.exists():
        raise ValueError("The output directory already exists; select a new directory")
    source = build_source_identity(model_dir)
    implementation = _implementation_sources()

    # Import conversion first so its repository-local GGUF routing also applies here.
    from conversion import get_model_class
    from conversion.base import gguf
    from conversion.llama import LlamaModel
    from .verify import expected_tensors

    expected_tensors(json.loads((model_dir / "config.json").read_text(encoding="utf-8")))

    class PairedGlmAsrTextModel(LlamaModel):
        model_arch = gguf.MODEL_ARCH.LLAMA

        def set_vocab(self):
            super().set_vocab()
            # The modern source bypasses BPE merges and has three generation stop IDs.
            self.gguf_writer.add_tokenizer_pre("glm4")
            self.gguf_writer.add_eom_token_id(59255)

        def set_gguf_parameters(self):
            super().set_gguf_parameters()
            add_pair_metadata(self.gguf_writer, self.dir_model, "text")

    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        text_path = output_dir / "glm-asr-nano-text-bf16.gguf"
        audio_path = output_dir / "glm-asr-nano-audio-bf16.gguf"
        # Validate the modern audio/config contract before writing either large file.
        audio_class = get_model_class(ARCHITECTURE, mmproj=True)
        audio = audio_class(model_dir, gguf.LlamaFileType.MOSTLY_BF16, audio_path)
        text = PairedGlmAsrTextModel(
            model_dir, gguf.LlamaFileType.MOSTLY_BF16, text_path, reex_outtype_all=True,
        )
        if text._gptq_adapter is not None or text.vision_quant_active:
            raise ValueError("BF16 pair export requires the unquantized source without sidecars")
        _write_json(output_dir / "source-identity.json", source)
        _write_json(output_dir / "implementation-source-manifest.json", implementation)
        text.write()
        audio.write()
        from .verify import verify_pair
        verification = verify_pair(model_dir, text_path, audio_path)
        _write_json(output_dir / "verification.json", verification)
        final_source = build_source_identity(model_dir)
        if final_source != source:
            raise ValueError("The source model changed during export; do not use this pair")
        if _implementation_sources() != implementation:
            raise ValueError("Conversion implementation changed during export; do not use this pair")
        imported_sources = []
        for name, module in sorted(sys.modules.items()):
            location = getattr(module, "__file__", None)
            if location and location.endswith(".py") and Path(location).is_file():
                imported_sources.append({"module": name, "path": location, "sha256": sha256_file(Path(location))})
        _write_json(output_dir / "imported-python-modules.json", imported_sources)
        result = {
            "schema": "reex-glmasr-bf16-export-v1",
            "status": "M1_STRUCTURAL_VALIDATION_ONLY",
            "source_sha256": source["source_sha256"],
            "storage_dtype": "BF16",
            "source_unchanged": True,
            "implementation_unchanged": True,
            "native_graph_implemented": False,
            "asr_accuracy_evaluated": False,
            "thresholds_approved": False,
            "elapsed_seconds": time.perf_counter() - started,
            "python": sys.version,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "numpy", "safetensors",
            )},
            "files": [{"role": role, "path": str(path), "bytes": path.stat().st_size,
                       "sha256": sha256_file(path)} for role, path in (("text", text_path), ("audio", audio_path))],
            "verification": {"path": str(output_dir / "verification.json"),
                             "sha256": sha256_file(output_dir / "verification.json")},
        }
        _write_json(output_dir / "manifest.json", result)
        return result
    except Exception as error:
        _write_json(output_dir / "export-failure.json", {
            "status": "FAILED_DO_NOT_USE", "error_type": type(error).__name__, "error": str(error),
        })
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New exclusive output directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    try:
        import torch
        torch.set_num_threads(4)
        result = export_pair(args.model, args.output_dir)
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
