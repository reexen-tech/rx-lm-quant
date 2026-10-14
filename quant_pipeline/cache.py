"""Versioned artifact reuse for conversion, calibration, and quantization."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .artifacts import OutputLayout


CACHE_SCHEMA_VERSION = 1
_HASHED_ARTIFACT_STAGES = {"preprocess", "imatrix", "quantize"}
_SUPPORTED_STAGES = {"preprocess", "hf_convert", "imatrix", "quantize"}
_SAGE_RUNTIME_ENV_VARS = (
    "LLAMA_REEX_SAGE_A8W8",
    "LLAMA_REEX_SAGE_GROUP",
    "LLAMA_REEX_SAGE_F16_KV",
    "LLAMA_REEX_SAGE_FUSED_PREFILL",
    "LLAMA_REEX_SAGE_TC",
    "LLAMA_REEX_SAGE_V_PER_CHANNEL",
    "LLAMA_REEX_SAGE_V_SCALE_POLICY",
)


def installed_manifest() -> Dict[str, Any]:
    root = Path(os.environ.get("RX_LM_QUANT_HOME", "/opt/rx-lm-quant"))
    path = root / "manifest.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def sage_runtime_settings() -> Dict[str, Optional[str]]:
    defaults = installed_manifest().get("runtime_defaults", {})
    return {name: os.environ.get(name, defaults.get(name)) for name in _SAGE_RUNTIME_ENV_VARS}


@dataclass(frozen=True)
class CacheDecision:
    hit: bool
    reason: str
    sidecar: Path
    metadata: Optional[Dict[str, Any]] = None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: str | Path, *, hash_content: bool) -> Dict[str, Any]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    identity: Dict[str, Any] = {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if hash_content:
        identity["sha256"] = _sha256_file(resolved)
    return identity


def _directory_identity(path: str | Path) -> Dict[str, Any]:
    root = Path(path).resolve()
    entries = []
    total_size = 0
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        stat = candidate.stat()
        size = stat.st_size
        total_size += size
        entries.append(
            {
                "path": candidate.relative_to(root).as_posix(),
                "size_bytes": size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {
        "path": str(root),
        "file_count": len(entries),
        "total_size_bytes": total_size,
        "tree_sha256": _sha256_bytes(_canonical_json(entries).encode("utf-8")),
    }


def _read_image_metadata() -> Dict[str, str]:
    candidates = []
    install_root = os.environ.get("RX_LM_QUANT_HOME")
    if install_root:
        candidates.append(Path(install_root) / "metadata" / "image.env")
    candidates.append(Path("/opt/rx-lm-quant/metadata/image.env"))

    for path in candidates:
        if not path.is_file():
            continue
        metadata: Dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                metadata[key] = value
        return metadata
    return {}


def _python_source_digest() -> str:
    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package_root.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class PipelineCache:
    """Own stage signatures and sidecar validation behind one interface."""

    def __init__(
        self,
        config: Dict[str, Any],
        *,
        version: str,
        force: bool = False,
    ) -> None:
        self.config = config
        self.force = force
        metadata = _read_image_metadata()
        bundle = installed_manifest()
        self.product_identity = {
            "version": version,
            "application_source_sha256": bundle.get("wheel_source_sha256"),
            "native_sha256": bundle.get("native", {}).get("sha256"),
            "runtime_image_id": bundle.get("runtime", {}).get("image_id"),
            "environment_config_sha256": bundle.get("runtime", {}).get("config_sha256"),
            "source_revision": bundle.get("source_revision") or metadata.get(
                "source_revision",
                os.environ.get("RX_LM_QUANT_SOURCE_REVISION", "source"),
            ),
            "variant": bundle.get("variant") or metadata.get(
                "cuda_variant",
                metadata.get(
                    "platform_variant",
                    os.environ.get("CUDA_VARIANT", "source"),
                ),
            ),
            "python_source_sha256": _python_source_digest(),
        }

    @staticmethod
    def sidecar_path(artifact: str | Path) -> Path:
        return Path(f"{Path(artifact)}.rx-cache.json")

    def lookup(self, stage: str, artifact: str | Path) -> CacheDecision:
        artifact_path = Path(artifact).resolve()
        sidecar = self.sidecar_path(artifact_path)
        if self.force:
            return CacheDecision(False, "forced rebuild", sidecar)
        if not artifact_path.is_file():
            return CacheDecision(False, "artifact is missing", sidecar)
        if not sidecar.is_file():
            return CacheDecision(False, "cache sidecar is missing", sidecar)

        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return CacheDecision(False, "cache sidecar is unreadable", sidecar)
        if metadata.get("schema_version") != CACHE_SCHEMA_VERSION:
            return CacheDecision(False, "cache schema changed", sidecar)

        signature = self._signature(stage)
        signature_sha256 = _sha256_bytes(_canonical_json(signature).encode("utf-8"))
        if metadata.get("signature_sha256") != signature_sha256:
            return CacheDecision(False, "stage inputs or settings changed", sidecar)

        stat = artifact_path.stat()
        artifact_metadata = metadata.get("artifact", {})
        if (
            artifact_metadata.get("size_bytes") != stat.st_size
            or artifact_metadata.get("mtime_ns") != stat.st_mtime_ns
        ):
            return CacheDecision(False, "artifact changed after it was cached", sidecar)
        return CacheDecision(
            True,
            "matching version, inputs, and settings",
            sidecar,
            metadata,
        )

    def record(self, stage: str, artifact: str | Path) -> Dict[str, Any]:
        artifact_path = Path(artifact).resolve()
        if not artifact_path.is_file():
            raise FileNotFoundError(f"cannot cache missing artifact: {artifact_path}")

        signature = self._signature(stage)
        stat = artifact_path.stat()
        artifact_metadata: Dict[str, Any] = {
            "path": str(artifact_path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if stage in _HASHED_ARTIFACT_STAGES:
            artifact_metadata["sha256"] = _sha256_file(artifact_path)

        metadata = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "stage": stage,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "signature_sha256": _sha256_bytes(
                _canonical_json(signature).encode("utf-8")
            ),
            "signature": signature,
            "artifact": artifact_metadata,
        }
        sidecar = self.sidecar_path(artifact_path)
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        temporary = sidecar.with_name(f".{sidecar.name}.tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, sidecar)
        return metadata

    def _signature(self, stage: str) -> Dict[str, Any]:
        if stage not in _SUPPORTED_STAGES:
            raise ValueError(f"unsupported cache stage: {stage}")
        if stage == "preprocess":
            details = self._preprocess_signature()
        elif stage == "hf_convert":
            details = self._conversion_signature()
        elif stage == "imatrix":
            details = self._imatrix_signature()
        else:
            details = self._quantization_signature()
        return {
            "stage": stage,
            "product": self.product_identity,
            **details,
        }

    def _preprocess_signature(self) -> Dict[str, Any]:
        cfg = self.config
        quantization = cfg["quantization"]
        method = quantization["method"]
        options = quantization["method_config"]
        calibration = options["calibration"]
        exporter_key = f"export_{method}_hf"
        return {
            "inputs": {
                "hf_model": _directory_identity(cfg["model"]["hf_path"]),
                "calibration_dataset": _file_identity(
                    calibration["dataset"], hash_content=True
                ),
            },
            "settings": {
                "method": method,
                "format": quantization["default_type"],
                "options": options,
            },
            "tools": {
                "exporter": _file_identity(
                    cfg["binaries"][exporter_key], hash_content=True
                ),
                "llm_quant": _directory_identity(
                    cfg["binaries"]["llm_quant_root"]
                ),
            },
        }

    def _conversion_signature(self) -> Dict[str, Any]:
        cfg = self.config
        return {
            "inputs": {
                "hf_model": _directory_identity(cfg["model"]["hf_path"]),
            },
            "settings": {
                "outtype": cfg["conversion"]["outtype"],
                "reex_outtype_all": True,
            },
            "tools": {
                "converter": _file_identity(
                    cfg["binaries"]["convert_hf_to_gguf"], hash_content=True
                ),
            },
        }

    def _imatrix_signature(self) -> Dict[str, Any]:
        cfg = self.config
        calibration = cfg["calibration"]
        settings = {
            key: calibration.get(key)
            for key in (
                "output_format",
                "n_chunks",
                "from_chunk",
                "context_length",
                "n_gpu_layers",
                "process_output",
                "no_ppl",
                "output_frequency",
                "save_frequency",
                "parse_special",
            )
        }
        settings["sage_runtime"] = sage_runtime_settings()
        return {
            "inputs": {
                "model": self._artifact_dependency(cfg["model"]["gguf_path"]),
                "dataset": _file_identity(
                    calibration["dataset_file"], hash_content=True
                ),
                "in_files": [
                    _file_identity(path, hash_content=True)
                    for path in calibration.get("in_files", [])
                ],
            },
            "settings": settings,
            "tools": {
                "llama_imatrix": _file_identity(
                    cfg["binaries"]["llama_imatrix"], hash_content=True
                ),
            },
        }

    def _quantization_signature(self) -> Dict[str, Any]:
        cfg = self.config
        quantization = cfg["quantization"]
        if quantization.get("method", "basic-quantization") in {"gptq", "spinquant"}:
            method = quantization["method"]
            marker = OutputLayout.from_config(cfg).method_staging(method) / (
                "gptq_export_meta.json"
                if method == "gptq"
                else "spinquant_export_meta.json"
            )
            return {
                "inputs": {
                    "prepared_hf": self._artifact_dependency(marker),
                },
                "settings": {
                    "method": method,
                    "format": quantization["default_type"],
                    "options": quantization["method_config"],
                    "conversion": cfg["conversion"],
                },
                "tools": {
                    "converter": _file_identity(
                        cfg["binaries"]["convert_hf_to_gguf"],
                        hash_content=True,
                    ),
                    "validator": _file_identity(
                        cfg["binaries"]["validate_gptq_gguf"],
                        hash_content=True,
                    ),
                    "llm_quant": _directory_identity(
                        cfg["binaries"]["llm_quant_root"]
                    ),
                },
            }
        settings = {
            key: quantization.get(key)
            for key in (
                "default_type",
                "output_tensor_type",
                "token_embedding_type",
                "use_imatrix",
                "n_threads",
                "tensor_type_overrides",
            )
        }
        imatrix = None
        if quantization.get("use_imatrix"):
            from .schema import imatrix_path

            path = imatrix_path(cfg)
            if path is not None:
                imatrix = self._artifact_dependency(path)
        return {
            "inputs": {
                "model": self._artifact_dependency(cfg["model"]["gguf_path"]),
                "imatrix": imatrix,
            },
            "settings": settings,
            "tools": {
                "llama_quantize": _file_identity(
                    cfg["binaries"]["llama_quantize"], hash_content=True
                ),
            },
        }

    def _artifact_dependency(self, artifact: str | Path) -> Dict[str, Any]:
        path = Path(artifact).resolve()
        if not path.is_file():
            return {"path": str(path), "missing": True}
        sidecar = self.sidecar_path(path)
        if sidecar.is_file():
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                stat = path.stat()
                cached_artifact = metadata.get("artifact", {})
                if (
                    metadata.get("schema_version") == CACHE_SCHEMA_VERSION
                    and cached_artifact.get("size_bytes") == stat.st_size
                    and cached_artifact.get("mtime_ns") == stat.st_mtime_ns
                ):
                    return {
                        "path": str(path),
                        "cache_signature_sha256": metadata.get("signature_sha256"),
                        "size_bytes": stat.st_size,
                        "sha256": cached_artifact.get("sha256"),
                    }
            except (OSError, ValueError):
                pass
        return _file_identity(path, hash_content=False)
