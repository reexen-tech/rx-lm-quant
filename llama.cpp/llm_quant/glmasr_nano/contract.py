"""Source-content and BF16 pair identities, independent of native inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ARCHITECTURE = "GlmAsrForConditionalGeneration"
CONTRACT_VERSION = 1
PREFIX = "reex.glmasr."
REQUIRED_RUNTIME = "REEX_GLM_ASR_NANO"
REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_source_identity(model_dir: Path) -> dict[str, Any]:
    model_dir = Path(model_dir)
    for name in REQUIRED_FILES:
        if not (model_dir / name).is_file():
            raise ValueError(f"GLM-ASR source is missing required file: {name}")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != [ARCHITECTURE] or config.get("model_type") != "glmasr":
        raise ValueError("Expected exact modern GlmAsrForConditionalGeneration source architecture")
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weights = sorted(set(index.get("weight_map", {}).values()))
        if not weights:
            raise ValueError("Empty source safetensors weight map")
        for name in weights:
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid safetensors shard name: {name!r}")
        expected_files = set(weights)
        actual_files = {path.name for path in model_dir.glob("*.safetensors")}
        if expected_files != actual_files:
            raise ValueError("Safetensors shards do not exactly match the source index")
    else:
        weights = ["model.safetensors"]
        if {path.name for path in model_dir.glob("*.safetensors")} != set(weights):
            raise ValueError("Expected a single model.safetensors or an explicit sharded index")
    names = set(REQUIRED_FILES) | set(weights)
    if index_path.is_file():
        names.add(index_path.name)
    for optional in ("preprocessor_config.json", "README.md"):
        if (model_dir / optional).is_file():
            names.add(optional)
    files = []
    for name in sorted(names):
        path = model_dir / name
        if not path.is_file():
            raise ValueError(f"GLM-ASR source is missing input file: {name}")
        files.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return {
        "schema": "reex-glmasr-source-v1",
        "files": files,
        "source_sha256": _digest({"schema": "reex-glmasr-source-v1", "files": files}),
        "weights_sha256": _digest([item for item in files if item["path"] in weights]),
    }


def pair_metadata(model_dir: Path, role: str) -> dict[str, Any]:
    if role not in {"text", "audio"}:
        raise ValueError(f"Unknown GLM-ASR pair role: {role!r}")
    identity = build_source_identity(model_dir)
    by_name = {item["path"]: item["sha256"] for item in identity["files"]}
    pair_contract = {
        "contract_version": CONTRACT_VERSION,
        "architecture": ARCHITECTURE,
        "source_sha256": identity["source_sha256"],
        "storage_dtype": "bf16",
        "required_runtime": REQUIRED_RUNTIME,
    }
    values = {
        **pair_contract,
        "weights_sha256": identity["weights_sha256"],
        "pair_id": _digest(pair_contract),
        "role": role,
        "config_sha256": by_name["config.json"],
        "tokenizer_sha256": by_name["tokenizer.json"],
        "tokenizer_config_sha256": by_name["tokenizer_config.json"],
        "processor_sha256": by_name["processor_config.json"],
        "chat_template_sha256": by_name["chat_template.jinja"],
        "generation_config_sha256": by_name["generation_config.json"],
    }
    return {PREFIX + key: value for key, value in values.items()}


def add_pair_metadata(writer: Any, model_dir: Path, role: str) -> dict[str, Any]:
    values = pair_metadata(model_dir, role)
    for key, value in values.items():
        if isinstance(value, int):
            writer.add_uint32(key, value)
        else:
            writer.add_string(key, value)
    return values


def validate_pair_metadata(
    text: dict[str, Any], audio: dict[str, Any], expected_source: str | None = None,
) -> None:
    required = set(pair_metadata_keys())
    for role, metadata in (("text", text), ("audio", audio)):
        missing = required - metadata.keys()
        if missing:
            raise ValueError(f"{role} GGUF missing pair metadata: {sorted(missing)}")
        if type(metadata[PREFIX + "contract_version"]) is not int or metadata[PREFIX + "contract_version"] != CONTRACT_VERSION:
            raise ValueError(f"Unsupported {role} GLM-ASR pair contract version")
        if metadata[PREFIX + "role"] != role:
            raise ValueError(f"Incorrect {role} GGUF pair role")
        if metadata[PREFIX + "architecture"] != ARCHITECTURE:
            raise ValueError(f"Unsupported {role} source architecture")
        if metadata[PREFIX + "storage_dtype"] != "bf16" or metadata[PREFIX + "required_runtime"] != REQUIRED_RUNTIME:
            raise ValueError(f"Incompatible {role} storage/runtime contract")
        for name in required - {PREFIX + field for field in (
            "contract_version", "architecture", "role", "storage_dtype", "required_runtime",
        )}:
            value = metadata[name]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid {role} SHA256 field: {name}")
    for key in required - {PREFIX + "role"}:
        if text[key] != audio[key]:
            raise ValueError(f"Mismatched GLM-ASR pair field: {key}")
    if expected_source is not None and text[PREFIX + "source_sha256"] != expected_source:
        raise ValueError("GLM-ASR pair does not match the expected source identity")
    pair_contract = {field: text[PREFIX + field] for field in (
        "contract_version", "architecture", "source_sha256", "storage_dtype", "required_runtime",
    )}
    if text[PREFIX + "pair_id"] != _digest(pair_contract):
        raise ValueError("GLM-ASR pair ID does not match its declared contract")


def pair_metadata_keys() -> tuple[str, ...]:
    return tuple(PREFIX + name for name in (
        "contract_version", "architecture", "source_sha256", "storage_dtype", "required_runtime",
        "weights_sha256", "pair_id", "role", "config_sha256", "tokenizer_sha256",
        "tokenizer_config_sha256", "processor_sha256", "chat_template_sha256", "generation_config_sha256",
    ))


def validate_current_pair_metadata(
    text: dict[str, Any], audio: dict[str, Any], expected_source: str | None = None,
) -> dict[str, str]:
    """Validate current BF16/Q64 metadata against the common BF16 origin.

    This opt-in metadata check does not verify tensor payloads. Callers must
    separately read and validate each artifact's actual types, shapes and bytes.
    The original BF16-only source/export API above remains unchanged.
    """
    required = set(pair_metadata_keys())
    current: dict[str, str] = {}
    for role, metadata in (("text", text), ("audio", audio)):
        missing = required - metadata.keys()
        if missing:
            raise ValueError(f"{role} GGUF missing pair metadata: {sorted(missing)}")
        if type(metadata[PREFIX + "contract_version"]) is not int or metadata[PREFIX + "contract_version"] != CONTRACT_VERSION:
            raise ValueError(f"Unsupported {role} GLM-ASR pair contract version")
        if metadata[PREFIX + "role"] != role or metadata[PREFIX + "architecture"] != ARCHITECTURE:
            raise ValueError(f"Incorrect {role} role or source architecture")
        storage = metadata[PREFIX + "storage_dtype"]
        if not isinstance(storage, str) or storage not in {"bf16", "q8_0_64", "q4_0_64"} or metadata[PREFIX + "required_runtime"] != REQUIRED_RUNTIME:
            raise ValueError(f"Unsupported {role} current storage/runtime contract")
        if storage != "bf16" and metadata.get(PREFIX + "source_storage_dtype") != "bf16":
            raise ValueError(f"Quantized {role} artifact requires an explicit BF16 source storage")
        current[role] = storage
        for name in required - {PREFIX + field for field in (
            "contract_version", "architecture", "role", "storage_dtype", "required_runtime",
        )}:
            value = metadata[name]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid {role} SHA256 field: {name}")
    for key in required - {PREFIX + "role", PREFIX + "storage_dtype"}:
        if text[key] != audio[key]:
            raise ValueError(f"Mismatched GLM-ASR source pair field: {key}")
    if expected_source is not None and text[PREFIX + "source_sha256"] != expected_source:
        raise ValueError("GLM-ASR pair does not match the expected source identity")
    origin = {field: text[PREFIX + field] for field in (
        "contract_version", "architecture", "source_sha256", "required_runtime",
    )} | {"storage_dtype": "bf16"}
    if text[PREFIX + "pair_id"] != _digest(origin):
        raise ValueError("GLM-ASR source pair ID does not match its BF16 origin contract")
    has_plan = any(key.startswith("reex.audio.quant.") for key in audio)
    calibrated = False
    if has_plan:
        from .audio_quant_plan import AudioQuantPlan

        plan = AudioQuantPlan.from_metadata(audio)
        calibrated = plan.calibration_sha256 is not None
        if current["audio"] != plan.target_type.lower():
            raise ValueError("Current audio storage disagrees with its validated quant plan")
    from gguf import LlamaFileType

    for role, metadata in (("audio", audio), ("text", text)):
        storage = current[role]
        if metadata.get("general.file_type") != int(LlamaFileType["MOSTLY_" + storage.upper()]):
            raise ValueError(f"Current {role} file type disagrees with its storage")
        scale = metadata.get(PREFIX + "quant.scale_dtype")
        if scale is not None and (storage == "bf16" or scale != "bf16"):
            raise ValueError(f"Incompatible {role} Q64 scale dtype")
    if audio.get(PREFIX + "audio.weight_quantization") != ("gptq" if calibrated else None):
        raise ValueError("audio GPTQ marker disagrees with the calibrated plan")
    if current["audio"] != "bf16" and (not has_plan or calibrated):
        if audio.get(PREFIX + "quant.scale_dtype") != "bf16":
            raise ValueError("Missing or incompatible audio Q64 scale dtype")
        digest = audio.get(PREFIX + "audio.payload_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid audio payload SHA256")
    return current
