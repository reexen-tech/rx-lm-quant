"""Verified, ordered data identity for the proposed public ASR engineering sets."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

IDENTITY_SCHEMA = "glmasr-verified-public-data-v1"
SOUNDFILE_VERSION = "0.13.1"


def content_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ManifestSpec:
    """The caller's explicit, frozen manifest selection, independent of predictions."""

    path: Path
    sha256: str


def _required_text(obj: dict, key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing required data identity: {key}")
    return value


def _hex_digest(obj: dict, key: str, length: int = 64) -> str:
    value = _required_text(obj, key)
    if re.fullmatch(r"[0-9a-f]{" + str(length) + r"}", value) is None:
        raise ValueError(f"invalid data identity digest: {key}")
    return value


def _reference_provenance(row: dict) -> dict:
    source = row.get("source")
    if not isinstance(source, dict):
        raise ValueError("missing required data identity: source")
    dataset = _required_text(source, "dataset")
    _hex_digest(source, "revision", 40)
    _required_text(source, "path")
    _required_text(source, "official_split")
    _hex_digest(source, "source_lfs_sha256")
    if dataset == "shenyunhang/AISHELL-1" and row["language"] == "zh":
        if _required_text(source, "transcript_dataset") != "AISHELL/AISHELL-1":
            raise ValueError("unsupported human reference publisher")
        _hex_digest(source, "transcript_revision", 40)
        _hex_digest(source, "transcript_sha256")
        _hex_digest(source, "source_git_oid", 40)
        return {"kind": "official-human-transcript", "dataset": source["transcript_dataset"],
                "revision": source["transcript_revision"], "sha256": source["transcript_sha256"],
                "record_id": row["id"]}
    if dataset == "openslr/librispeech_asr" and row["language"] == "en":
        if type(source.get("parquet_row")) is not int or source["parquet_row"] < 0:
            raise ValueError("missing required human reference provenance: parquet_row")
        return {"kind": "official-human-corpus-parquet-text", **deepcopy(source)}
    raise ValueError("unsupported human reference source; a human label string is insufficient")


def validate_stored_identity(identity: dict) -> None:
    """Reject incomplete serialized identities even if a caller recomputes their digest."""
    if identity.get("schema") != IDENTITY_SCHEMA or not identity.get("records") or not identity.get("manifests"):
        raise ValueError("missing required frozen data identity")
    for selected in identity["manifests"]:
        _hex_digest(selected, "sha256")
        for key in ("samples", "bytes"):
            if type(selected.get(key)) is not int or selected[key] <= 0:
                raise ValueError(f"missing or invalid manifest identity: {key}")
        if selected.get("schema") != "glmasr-public-engineering-data-v1" or selected.get("language") not in ("zh", "en"):
            raise ValueError("missing or invalid manifest schema/language")
    canonical_pcm = identity.get("canonical_pcm", {})
    if canonical_pcm.get("encoding") != "interleaved-float32-little-endian" or canonical_pcm.get("resampling") != "none":
        raise ValueError("missing or invalid canonical PCM contract")
    if canonical_pcm.get("soundfile") != SOUNDFILE_VERSION:
        raise ValueError("missing or unsupported canonical PCM decoder")
    _required_text(canonical_pcm, "libsndfile")
    seen, counts = set(), [0] * len(identity["manifests"])
    previous_manifest = 0
    for bound in identity["records"]:
        row = bound["sample"]
        sample_id = _required_text(row, "id")
        if sample_id in seen:
            raise ValueError("duplicate sample id in metric data identity")
        seen.add(sample_id)
        index = bound["manifest_index"]
        if type(index) is not int or not 0 <= index < len(counts):
            raise ValueError("invalid data identity manifest index")
        if index < previous_manifest:
            raise ValueError("data identity manifest order mismatch")
        previous_manifest = index
        selected = identity["manifests"][index]
        if (bound["manifest_sha256"] != selected["sha256"] or type(row.get("order")) is not int
                or row["order"] != counts[index]):
            raise ValueError("data identity manifest or sample order mismatch")
        counts[index] += 1
        if row.get("split") not in ("development", "holdout") or row.get("language") != selected.get("language"):
            raise ValueError("missing or invalid split/language data identity")
        if row.get("data_role") != "public-engineering" or row.get("label_source") != "human":
            raise ValueError("public human reference data identity required")
        if "derived_from" not in row or row["derived_from"] is not None:
            raise ValueError("missing or invalid derived audio identity")
        _required_text(row, "reference")
        _required_text(row, "audio")
        for key in ("audio_sha256", "decoded_pcm_f32le_sha256"):
            _hex_digest(row, key)
        for key in ("audio_bytes", "sampling_rate", "channels", "samples"):
            if type(row.get(key)) is not int or row[key] <= 0:
                raise ValueError(f"missing or invalid sampling identity: {key}")
        if bound.get("human_reference_provenance") != _reference_provenance(row):
            raise ValueError("human reference provenance differs from manifest source")
    if counts != [item["samples"] for item in identity["manifests"]]:
        raise ValueError("frozen manifest sample count mismatch")


def load_data_identity(manifests: Sequence[ManifestSpec] | None, root: Path | None) -> dict:
    """Check frozen manifests, raw audio and exact interleaved float32-LE decoded PCM.

    Dataset source locations identify the existing human labels, not model outputs.
    Remote archive authenticity is established by the dataset preparation evidence;
    this operation rechecks the selected manifest and local audio content.
    """
    if not manifests or root is None:
        raise ValueError("scoring requires frozen manifest paths/SHA256 and an audio root")
    import soundfile as sf

    if sf.__version__ != SOUNDFILE_VERSION:
        raise RuntimeError(f"expected soundfile=={SOUNDFILE_VERSION}; got {sf.__version__}")
    selected, rows, seen, manifest_digests = [], [], set(), set()
    for manifest_index, spec in enumerate(manifests):
        if not isinstance(spec, ManifestSpec):
            raise ValueError("manifest selection requires ManifestSpec(path, sha256)")
        _hex_digest({"sha256": spec.sha256}, "sha256")
        payload = Path(spec.path).read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != spec.sha256:
            raise ValueError("frozen manifest content SHA256 mismatch")
        if actual in manifest_digests:
            raise ValueError("duplicate manifest selection")
        manifest_digests.add(actual)
        manifest = json.loads(payload)
        if manifest.get("schema") != "glmasr-public-engineering-data-v1":
            raise ValueError("unsupported engineering manifest schema")
        records = manifest.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("manifest requires at least one labeled record")
        selected.append({"sha256": actual, "bytes": len(payload), "samples": len(records),
                         "schema": manifest["schema"], "language": manifest.get("language")})
        for order, original in enumerate(records):
            row = deepcopy(original)
            sample_id = _required_text(row, "id")
            if sample_id in seen:
                raise ValueError(f"duplicate sample id: {sample_id}")
            seen.add(sample_id)
            if row.get("data_role") != "public-engineering" or row.get("label_source") != "human":
                raise ValueError(f"{sample_id}: public human labels required; probes/HF labels cannot be scored")
            if row.get("language") not in ("zh", "en") or row["language"] != manifest.get("language"):
                raise ValueError(f"{sample_id}: manifest language mismatch")
            if row.get("split") not in ("development", "holdout"):
                raise ValueError(f"{sample_id}: missing or unsupported split")
            if type(row.get("order")) is not int or row["order"] != order:
                raise ValueError(f"{sample_id}: manifest sample order mismatch")
            if "derived_from" not in row or row["derived_from"] is not None:
                raise ValueError(f"{sample_id}: missing or unsupported derived audio identity")
            _required_text(row, "reference")
            reference_provenance = _reference_provenance(row)
            audio = Path(root) / _required_text(row, "audio")
            for key in ("audio_sha256", "decoded_pcm_f32le_sha256"):
                _hex_digest(row, key)
            for key in ("audio_bytes", "sampling_rate", "channels", "samples"):
                if type(row.get(key)) is not int or row[key] <= 0:
                    raise ValueError(f"{sample_id}: missing or invalid sampling identity: {key}")
            raw = audio.read_bytes()
            if len(raw) != row["audio_bytes"] or hashlib.sha256(raw).hexdigest() != row["audio_sha256"]:
                raise ValueError(f"{sample_id}: original audio identity mismatch")
            pcm, rate = sf.read(audio, dtype="float32", always_2d=True)
            if (rate, pcm.shape[1], pcm.shape[0]) != (row["sampling_rate"], row["channels"], row["samples"]):
                raise ValueError(f"{sample_id}: sampling parameters mismatch")
            import numpy as np

            if not np.isfinite(pcm).all():
                raise ValueError(f"{sample_id}: nonfinite canonical PCM")
            if hashlib.sha256(pcm.astype("<f4").tobytes()).hexdigest() != row["decoded_pcm_f32le_sha256"]:
                raise ValueError(f"{sample_id}: canonical PCM identity mismatch")
            rows.append({"manifest_index": manifest_index, "manifest_sha256": actual,
                         "sample": row, "human_reference_provenance": reference_provenance})
    return {"schema": IDENTITY_SCHEMA, "manifests": selected, "records": rows,
            "canonical_pcm": {"encoding": "interleaved-float32-little-endian", "resampling": "none",
                              "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__}}
