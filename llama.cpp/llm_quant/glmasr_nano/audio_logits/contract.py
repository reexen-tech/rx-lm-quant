"""Variable-length audio serving input and complete next-token target contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from llm_quant.logits_precision.dataset import (identity, imported_sources, sha_file,
                                               vocabulary_digest, write_json)
from llm_quant.logits_precision.profiles import (is_product_profile,
    validate_product_profile, validate_reference_execution)

PROFILE_ID = "audio-serving-structure-bf16kv-v1"
REFERENCE_SCHEMA = "reex.audio-logits-reference.v1"
OUTPUT_SCHEMA = "reex.audio-logits-f32-output.v1"
VOCABULARY = {"size": 59264, "algorithm": "sha256-json-utf8-token-id-order-v1",
              "sha256": "06863d0c7f868974e264f8d5605b6698084cf563a16359cc404c8f3255e97a5f"}
EOG = (59246, 59253, 59255)
PROMPT_BEFORE_AUDIO = (59253, 10, 59261)
PROMPT_AFTER_AUDIO = (59262, 59253, 10, 14215, 1700, 8091, 643, 14812, 1636, 2815, 59254, 10)


class ContractError(ValueError):
    pass


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ContractError(reason)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            require(key not in result, "duplicate JSON field: " + key)
            result[key] = value
        return result
    def constant(value: str) -> None:
        raise ContractError("nonfinite JSON constant: " + value)
    return json.loads(path.read_bytes(), object_pairs_hook=pairs, parse_constant=constant)


def check_sha(value: Any, field: str) -> str:
    require(isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value), "invalid SHA256: " + field)
    return value


def same(actual: Any, expected: Any, field: str) -> None:
    require(canonical(actual) == canonical(expected), "identity differs: " + field)


def validate_profile(profile: Any) -> dict[str, Any]:
    require(isinstance(profile, dict), "audio profile must be an object")
    require(not is_product_profile(profile, "text"),
            "identity differs: audio profile profile_id: text product profile is not valid for audio logits")
    if is_product_profile(profile, "audio"):
        validate_product_profile(profile, "audio", ContractError)
        fixed = {"max_new_tokens": 500}
    else:
        fixed = {"profile_id": PROFILE_ID, "execution": "serving", "kv_type": "bf16",
                 "max_new_tokens": 500, "flash_attention": False, "lut": False,
                 "bf16_pipeline": False, "sage": False, "tf32": False,
                 "cuda_graphs": False, "a16w4": False, "psum_bits": None}
    for key, value in fixed.items():
        same(profile.get(key), value, "audio profile " + key)
    for key in ("context_length", "n_batch", "n_ubatch", "threads"):
        require(type(profile.get(key)) is int and profile[key] > 0, "positive integer profile " + key + " required")
    require(profile["context_length"] <= 8192, "audio context exceeds model capacity8192")
    require(profile["n_ubatch"] <= profile["n_batch"], "audio ubatch exceeds batch")
    return profile


def validate_selection(document: Any) -> list[dict[str, Any]]:
    require(isinstance(document, dict) and document.get("mode") in ("dev", "probe"),
            "audio selection forbids formal/holdout/test mode")
    rows = document.get("samples")
    require(isinstance(rows, list) and bool(rows), "nonempty audio sample selection required")
    seen: set[str] = set()
    for row in rows:
        require(isinstance(row, dict), "invalid audio sample")
        name = row.get("id")
        require(isinstance(name, str) and bool(name) and name not in (".", "..") and
                all(c.isascii() and (c.isalnum() or c in "-_.") for c in name), "unsafe audio sample ID")
        require(name not in seen, "duplicate audio sample ID: " + name)
        seen.add(name)
        allowed = ("dev", "development", "dev-clean") if document["mode"] == "dev" else ("probe", "development-probe")
        require(row.get("split") in allowed and row.get("holdout", False) is False,
                "audio sample split is forbidden: " + name)
        require(type(row.get("samples")) is int and row["samples"] > 0, "empty/noninteger PCM sample count")
        same(row.get("sampling_rate"), 16000, "PCM sampling_rate")
        same(row.get("channels"), 1, "PCM channels")
        require(isinstance(row.get("pcm_f32"), str), "canonical PCM path required")
        check_sha(row.get("pcm_sha256"), "PCM")
        if "audio_file" in row:
            check_sha(row.get("audio_sha256"), "source audio")
        frozen = row.get("data_identity", {}).get("sample")
        if frozen is not None:
            for key in ("id", "split", "samples", "sampling_rate", "channels", "language", "reference"):
                if key in frozen:
                    same(row.get(key), frozen[key], "frozen source sample " + key)
            require(frozen.get("holdout", False) is False, "frozen holdout audio sample forbidden")
            official = frozen.get("source", {}).get("official_split")
            require(official is None or official in ("dev", "dev-clean", "probe", "development-probe"),
                    "frozen source official split forbidden")
            if "decoded_pcm_f32le_sha256" in frozen:
                same(row["pcm_sha256"], frozen["decoded_pcm_f32le_sha256"], "source PCM SHA")
    return rows


def resolve(path: str | Path, base: Path) -> Path:
    result = Path(path)
    return result if result.is_absolute() else base / result


def validate_pcm(sample: dict[str, Any], base: Path) -> Path:
    import numpy as np
    path = resolve(sample["pcm_f32"], base)
    require(path.is_file() and path.stat().st_size == sample["samples"] * 4,
            "canonical PCM byte count differs: " + sample["id"])
    require(sha_file(path) == sample["pcm_sha256"], "canonical PCM SHA differs: " + sample["id"])
    require(bool(np.isfinite(np.fromfile(path, dtype="<f4")).all()), "canonical PCM contains NaN/Inf")
    return path


def target_identity(reference: dict[str, Any]) -> dict[str, Any]:
    result = {key: reference[key] for key in ("id", "input_ids", "teacher_prefix", "target_ids",
        "score_mask", "rows", "pcm_sha256", "samples", "audio_positions", "front_end",
        "comparison_profile", "vocabulary")}
    if is_product_profile(reference.get("comparison_profile")):
        result["reference_execution_profile"] = reference["reference_execution_profile"]
    return result


def audio_windows(samples: int) -> list[dict[str, int]]:
    require(type(samples) is int and 0 < samples <= 21 * 480000, "audio effective sample count exceeds window capacity")
    result = []
    for index, offset in enumerate(range(0, samples, 480000)):
        valid = min(480000, samples - offset)
        mel = (valid + 159) // 160
        result.append({"index": index, "sample_offset": offset, "valid_samples": valid,
                       "valid_mel_frames": mel, "valid_projector_frames": ((mel + 1) // 2) // 4})
    return result


def validate_reference(reference: Any, sample: dict[str, Any], profile: dict[str, Any],
                       directory: Path | None = None) -> dict[str, Any]:
    require(isinstance(reference, dict) and reference.get("schema") == REFERENCE_SCHEMA,
            "complete audio reference schema required")
    for key in ("id", "pcm_sha256", "samples"):
        same(reference.get(key), sample[key], "audio reference " + key)
    same(reference.get("comparison_profile"), profile, "audio reference profile")
    validate_reference_execution(reference, profile, ContractError)
    same(reference.get("vocabulary"), VOCABULARY, "audio reference vocabulary order")
    ids, targets, prefix = (reference.get(key) for key in ("input_ids", "target_ids", "teacher_prefix"))
    for values, field in ((ids, "prompt"), (targets, "targets"), (prefix, "prefix")):
        require(isinstance(values, list) and (bool(values) or field == "prefix") and
                all(type(t) is int and 0 <= t < VOCABULARY["size"] for t in values), "invalid audio " + field)
    require(targets[-1] in EOG and all(t not in EOG for t in targets[:-1]),
            "audio targets must contain first natural EOG only at the end")
    same(prefix, targets[:-1], "complete audio teacher prefix")
    same(reference.get("score_mask"), [1] * len(targets), "complete body+EOG audio score mask")
    length = len(ids)
    require(length < profile["context_length"] and len(targets) <= min(500, profile["context_length"] - length),
            "complete audio targets exceed generation/context capacity")
    same(reference.get("prompt_length"), length, "audio prompt length")
    audio_positions = [i for i, t in enumerate(ids) if t == 59260]
    require(bool(audio_positions), "audio reference has zero valid audio tokens")
    same(reference.get("audio_positions"), audio_positions, "audio placeholder span")
    same(ids, [*PROMPT_BEFORE_AUDIO, *([59260] * len(audio_positions)), *PROMPT_AFTER_AUDIO],
         "complete audio typed prompt/template")
    same(reference.get("attention_mask"), [1] * length, "complete audio attention mask")
    same(reference.get("logit_steps"), list(range(len(targets))), "complete audio logit steps")
    expected_rows = [{"step": i, "prefix_length": i, "prediction_position": length + i - 1,
                      "target_position": length + i, "target_id": t,
                      "part": "eog" if i == len(targets) - 1 else "body", "score": True}
                     for i, t in enumerate(targets)]
    same(reference.get("rows"), expected_rows, "absolute next-token prediction positions")
    front = reference.get("front_end")
    require(isinstance(front, dict) and bool(front.get("windows")), "audio front-end window identity required")
    require(sum(w["valid_projector_frames"] for w in front["windows"]) == len(audio_positions),
            "audio valid length differs from prompt span")
    for window in front["windows"]:
        require(type(window.get("valid_mel_frames")) is int and 0 < window["valid_mel_frames"] <= 3000,
                "audio valid mel window length invalid")
        same(window.get("valid_projector_frames"), ((window["valid_mel_frames"] + 1) // 2) // 4,
             "audio valid projector length")
    expected_windows = audio_windows(sample["samples"])
    same(front["windows"], expected_windows, "audio PCM window geometry")
    for key in ("input_mel_f32", "input_mel_bf16_as_f32", "input_features_mask"):
        require(isinstance(front.get(key), dict), "missing audio front-end payload: " + key)
        check_sha(front[key].get("sha256"), key)
        shape = [len(expected_windows), 3000] if key == "input_features_mask" else [len(expected_windows), 128, 3000]
        same(front[key].get("shape"), shape, "audio front-end payload shape " + key)
        elements = 1
        for dimension in shape:
            elements *= dimension
        same(front[key].get("bytes"), elements * 4, "audio front-end payload bytes " + key)
        require(front[key].get("dtype") in ("float32", "float32-le"), "original F32 audio front-end payload required")
        if directory is not None:
            path = payload_path(directory, front[key], shape, check_finite=True)
            if key == "input_features_mask":
                import numpy as np
                actual = np.fromfile(path, dtype="<f4").reshape(shape)
                for index, window in enumerate(expected_windows):
                    expected_mask = np.arange(3000) < window["valid_mel_frames"]
                    require(bool(np.array_equal(actual[index], expected_mask)), "actual audio front-end valid mask differs")
    if directory is not None:
        cached = payload_path(directory, reference.get("cached_logits"), [len(targets), VOCABULARY["size"]], check_finite=True)
        import numpy as np
        actual = np.memmap(cached, dtype="<f4", mode="r", shape=(len(targets), VOCABULARY["size"]))
        same(actual.argmax(axis=1).tolist(), targets, "actual HF raw greedy targets")
    require(reference.get("prefix_source_truncated") is False, "truncated HF prefix cannot be a complete audio reference")
    require(reference.get("input_truncated") is False, "truncated PCM cannot be a complete audio reference")
    same(reference.get("target_identity_sha256"), digest(target_identity(reference)), "audio target identity SHA")
    return reference


def payload_path(folder: Path, descriptor: Any, shape: list[int], *, check_finite: bool = False) -> Path:
    require(isinstance(descriptor, dict) and descriptor.get("dtype") in ("float32", "float32-le"),
            "original F32 audio logits required")
    same(descriptor.get("shape"), shape, "audio logits shape/vocabulary")
    path = resolve(descriptor["path"], folder)
    size = 4
    for dimension in shape:
        size *= dimension
    require(path.is_file() and path.stat().st_size == size and descriptor.get("bytes") == size,
            "truncated or extra audio logits payload bytes")
    require(sha_file(path) == check_sha(descriptor.get("sha256"), "audio logits payload"),
            "actual audio logits SHA differs")
    if check_finite:
        import numpy as np
        require(bool(np.isfinite(np.fromfile(path, dtype="<f4")).all()), "audio F32 payload contains NaN/Inf")
    return path
