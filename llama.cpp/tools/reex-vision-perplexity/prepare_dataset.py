#!/usr/bin/env python3
"""Build reproducible dataset bundles for llama-vision-perplexity."""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA_VERSION = "vlppl-dataset-v1"
TOOL_VERSION = "1.0.0"
MMSTAR_ANSWER_HINT = "Answer with the option's letter from the given choices directly."
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DatasetToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class SourceRow:
    source_id: str
    question: str
    answer: str
    metadata: dict[str, Any]
    image_bytes: bytes


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def detect_image_extension(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    raise DatasetToolError("unsupported or unrecognized image encoding")


def require_text(row: dict[str, Any], field: str, source_id: str) -> str:
    value = row.get(field)
    if value is None:
        raise DatasetToolError(f"sample {source_id}: missing {field!r}")
    text = str(value).strip()
    if not text:
        raise DatasetToolError(f"sample {source_id}: empty {field!r}")
    return text


def find_media_file(media_dir: Path, source_id: str) -> Path:
    for suffix in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        candidate = media_dir / f"{source_id}{suffix}"
        if candidate.is_file():
            return candidate
    matches = sorted(path for path in media_dir.glob(f"{source_id}.*") if path.is_file())
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise DatasetToolError(f"sample {source_id}: image not found under {media_dir}")
    raise DatasetToolError(f"sample {source_id}: multiple image files found under {media_dir}")


def mmstar_row(row: dict[str, Any], image_bytes: bytes) -> SourceRow:
    source_id = require_text(row, "index", "unknown")
    answer = require_text(row, "answer", source_id).upper()
    if answer not in {"A", "B", "C", "D"}:
        raise DatasetToolError(f"sample {source_id}: MMStar answer must be A, B, C, or D")
    metadata = {
        "source_id": source_id,
        "question_type": "multiple_choice",
    }
    for field in ("category", "l2_category", "bench"):
        value = row.get(field)
        if value is not None and str(value).strip():
            metadata[field] = str(value).strip()
    return SourceRow(
        source_id=source_id,
        question=require_text(row, "question", source_id),
        answer=answer,
        metadata=metadata,
        image_bytes=image_bytes,
    )


def iter_mmstar_tsv(source: Path, media_dir: Path | None) -> Iterator[SourceRow]:
    csv.field_size_limit(sys.maxsize)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"index", "question", "answer"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise DatasetToolError(
                f"MMStar TSV must contain columns {sorted(required)}; got {reader.fieldnames}"
            )
        for raw in reader:
            source_id = require_text(raw, "index", "unknown")
            if media_dir is not None:
                image_bytes = find_media_file(media_dir, source_id).read_bytes()
            else:
                encoded = require_text(raw, "image", source_id)
                try:
                    image_bytes = base64.b64decode(encoded, validate=True)
                except (ValueError, TypeError) as error:
                    raise DatasetToolError(f"sample {source_id}: invalid base64 image") from error
            yield mmstar_row(raw, image_bytes)


def iter_mmstar_xlsx(source: Path, media_dir: Path | None) -> Iterator[SourceRow]:
    if media_dir is None:
        raise DatasetToolError("--media-dir is required when MMStar source is XLSX")
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise DatasetToolError("XLSX input requires the 'openpyxl' Python package") from error

    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = sheet.iter_rows(values_only=True)
        try:
            header = next(rows)
        except StopIteration as error:
            raise DatasetToolError("MMStar XLSX is empty") from error
        names = [str(value).strip() if value is not None else "" for value in header]
        required = {"index", "question", "answer"}
        if not required.issubset(names):
            raise DatasetToolError(
                f"MMStar XLSX must contain columns {sorted(required)}; got {names}"
            )
        for values in rows:
            raw = dict(zip(names, values))
            source_id = require_text(raw, "index", "unknown")
            image_bytes = find_media_file(media_dir, source_id).read_bytes()
            yield mmstar_row(raw, image_bytes)
    finally:
        workbook.close()


def iter_mmstar(source: Path, media_dir: Path | None) -> Iterator[SourceRow]:
    suffix = source.suffix.lower()
    if suffix == ".tsv":
        yield from iter_mmstar_tsv(source, media_dir)
        return
    if suffix == ".xlsx":
        yield from iter_mmstar_xlsx(source, media_dir)
        return
    raise DatasetToolError("MMStar source must be an official .tsv or an exported .xlsx file")


def slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not result:
        raise DatasetToolError(f"cannot derive identifier from {value!r}")
    return result


def stable_sample_id(prefix: str, source_id: str) -> str:
    if source_id.isdigit():
        return f"{prefix}-{int(source_id):06d}"
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", source_id).strip("-")
    if not normalized:
        normalized = sha256_bytes(source_id.encode("utf-8"))[:16]
    return f"{prefix}-{normalized}"


def ensure_relative_media_path(path: str) -> PurePosixPath:
    if not path or "\\" in path:
        raise DatasetToolError(f"invalid media path: {path!r}")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or pure.parts[0] != "media":
        raise DatasetToolError(f"media path must be relative and stay under media/: {path!r}")
    return pure


def message_image_paths(messages: Any, sample_id: str) -> list[str]:
    if not isinstance(messages, list) or not messages:
        raise DatasetToolError(f"sample {sample_id}: messages must be a non-empty array")
    final = messages[-1]
    if not isinstance(final, dict) or final.get("role") != "assistant":
        raise DatasetToolError(f"sample {sample_id}: final message must be the assistant answer")
    answer = final.get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise DatasetToolError(f"sample {sample_id}: final assistant answer must be non-empty text")

    images: list[str] = []
    for message in messages[:-1]:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise DatasetToolError(f"sample {sample_id}: malformed message")
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise DatasetToolError(f"sample {sample_id}: message content must be text or an array")
        for part in content:
            if not isinstance(part, dict):
                raise DatasetToolError(f"sample {sample_id}: content part must be an object")
            part_type = part.get("type")
            if part_type in {"text", "input_text"}:
                if not isinstance(part.get("text"), str):
                    raise DatasetToolError(f"sample {sample_id}: text part has no text")
                continue
            if part_type == "image":
                path = part.get("path") or part.get("image") or part.get("url")
            elif part_type == "input_image":
                path = part.get("path") or part.get("image_url")
            elif part_type == "image_url":
                image_url = part.get("image_url")
                path = image_url.get("url") if isinstance(image_url, dict) else image_url
            else:
                raise DatasetToolError(f"sample {sample_id}: unsupported content part {part_type!r}")
            if not isinstance(path, str):
                raise DatasetToolError(f"sample {sample_id}: image part has no local path")
            images.append(path)
    if not images:
        raise DatasetToolError(f"sample {sample_id}: no image found before the gold answer")
    return images


def package_files(package_dir: Path) -> list[Path]:
    result: list[Path] = []
    for path in package_dir.rglob("*"):
        if path.is_symlink():
            raise DatasetToolError(f"dataset package must not contain symlinks: {path}")
        if path.is_file() and path.name != "checksums.sha256":
            result.append(path)
    return sorted(result, key=lambda path: path.relative_to(package_dir).as_posix())


def write_checksums(package_dir: Path) -> None:
    checksum_path = package_dir / "checksums.sha256"
    with checksum_path.open("w", encoding="utf-8", newline="\n") as handle:
        for path in package_files(package_dir):
            relative = path.relative_to(package_dir).as_posix()
            handle.write(f"{sha256_file(path)}  {relative}\n")


def read_checksums(package_dir: Path) -> dict[str, str]:
    checksum_path = package_dir / "checksums.sha256"
    if not checksum_path.is_file():
        raise DatasetToolError("dataset package is missing checksums.sha256")
    checksums: dict[str, str] = {}
    with checksum_path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.rstrip("\n")
            if "  " not in line:
                raise DatasetToolError(f"checksums.sha256:{line_number}: malformed line")
            digest, relative = line.split("  ", 1)
            pure = PurePosixPath(relative)
            if not SHA256_RE.fullmatch(digest) or pure.is_absolute() or ".." in pure.parts:
                raise DatasetToolError(f"checksums.sha256:{line_number}: invalid entry")
            if relative in checksums:
                raise DatasetToolError(f"checksums.sha256:{line_number}: duplicate path {relative}")
            checksums[relative] = digest
    return checksums


def validate_package(package_dir: Path) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    if not package_dir.is_dir():
        raise DatasetToolError(f"dataset package is not a directory: {package_dir}")
    metadata_path = package_dir / "dataset.json"
    samples_path = package_dir / "samples.jsonl"
    if not metadata_path.is_file() or not samples_path.is_file():
        raise DatasetToolError("dataset package must contain dataset.json and samples.jsonl")

    checksums = read_checksums(package_dir)
    actual_files = {
        path.relative_to(package_dir).as_posix(): path for path in package_files(package_dir)
    }
    if set(checksums) != set(actual_files):
        missing = sorted(set(actual_files) - set(checksums))
        extra = sorted(set(checksums) - set(actual_files))
        raise DatasetToolError(f"checksum file set mismatch: missing={missing}, extra={extra}")
    for relative, path in actual_files.items():
        actual = sha256_file(path)
        if actual != checksums[relative]:
            raise DatasetToolError(f"checksum mismatch: {relative}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetToolError(f"invalid dataset.json: {error}") from error
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise DatasetToolError(
            f"unsupported schema_version: {metadata.get('schema_version')!r}"
        )
    dataset_name = metadata.get("dataset", {}).get("name")
    split = metadata.get("dataset", {}).get("split")
    if not isinstance(dataset_name, str) or not dataset_name:
        raise DatasetToolError("dataset.json has no dataset.name")
    if not isinstance(split, str) or not split:
        raise DatasetToolError("dataset.json has no dataset.split")
    expected_samples_hash = metadata.get("samples", {}).get("sha256")
    if expected_samples_hash != sha256_file(samples_path):
        raise DatasetToolError("dataset.json samples.sha256 does not match samples.jsonl")

    sample_ids: set[str] = set()
    referenced_media: set[str] = set()
    sample_count = 0
    with samples_path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                raise DatasetToolError(f"samples.jsonl:{line_number}: blank lines are not canonical")
            try:
                sample = json.loads(raw)
            except json.JSONDecodeError as error:
                raise DatasetToolError(f"samples.jsonl:{line_number}: {error}") from error
            sample_id = sample.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise DatasetToolError(f"samples.jsonl:{line_number}: invalid id")
            if sample_id in sample_ids:
                raise DatasetToolError(f"samples.jsonl:{line_number}: duplicate id {sample_id}")
            sample_ids.add(sample_id)
            if sample.get("dataset") != dataset_name or sample.get("split") != split:
                raise DatasetToolError(
                    f"sample {sample_id}: dataset/split differs from dataset.json"
                )
            for relative in message_image_paths(sample.get("messages"), sample_id):
                pure = ensure_relative_media_path(relative)
                media_path = package_dir.joinpath(*pure.parts)
                if not media_path.is_file():
                    raise DatasetToolError(f"sample {sample_id}: missing media file {relative}")
                digest = sha256_file(media_path)
                if media_path.stem != digest:
                    raise DatasetToolError(
                        f"sample {sample_id}: media filename is not its SHA-256: {relative}"
                    )
                referenced_media.add(relative)
            sample_count += 1

    expected_count = metadata.get("samples", {}).get("count")
    if expected_count != sample_count:
        raise DatasetToolError(
            f"dataset.json sample count {expected_count!r} differs from {sample_count}"
        )
    actual_media = {
        path.relative_to(package_dir).as_posix()
        for path in (package_dir / "media").glob("*")
        if path.is_file()
    }
    if actual_media != referenced_media:
        unused = sorted(actual_media - referenced_media)
        missing = sorted(referenced_media - actual_media)
        raise DatasetToolError(f"media reference mismatch: unused={unused}, missing={missing}")
    expected_media_count = metadata.get("media", {}).get("files")
    if expected_media_count != len(actual_media):
        raise DatasetToolError(
            f"dataset.json media count {expected_media_count!r} differs from {len(actual_media)}"
        )
    return {
        "package_id": metadata.get("package_id"),
        "dataset": dataset_name,
        "split": split,
        "samples": sample_count,
        "media_files": len(actual_media),
        "samples_sha256": sha256_file(samples_path),
        "checksums_sha256": sha256_file(package_dir / "checksums.sha256"),
    }


def read_canonical_samples(package_dir: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with (package_dir / "samples.jsonl").open("r", encoding="utf-8") as handle:
        for raw in handle:
            samples.append(json.loads(raw))
    return samples


def dotted_value(value: Any, dotted_path: str) -> Any:
    current = value
    for component in dotted_path.split("."):
        if not isinstance(current, dict) or component not in current:
            return None
        current = current[component]
    return current


def selection_rank(sample_id: str, seed: int) -> str:
    return sha256_bytes(f"{seed}\0{sample_id}".encode("utf-8"))


def choose_subset_indices(
    samples: list[dict[str, Any]],
    count: int,
    strategy: str,
    seed: int,
    stratify_by: list[str],
) -> list[int]:
    if count <= 0:
        raise DatasetToolError("subset count must be positive")
    if count > len(samples):
        raise DatasetToolError(
            f"subset count {count} exceeds source sample count {len(samples)}"
        )
    if strategy == "head":
        return list(range(count))

    def ranked(index: int) -> tuple[str, int]:
        return selection_rank(samples[index]["id"], seed), index

    if strategy == "random":
        return sorted(sorted(range(len(samples)), key=ranked)[:count])
    if strategy != "stratified":
        raise DatasetToolError(f"unsupported subset strategy: {strategy}")
    if not stratify_by:
        raise DatasetToolError("stratified subset requires at least one --stratify-by field")

    groups: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        values = [dotted_value(sample, field) for field in stratify_by]
        key = compact_json(values)
        groups.setdefault(key, []).append(index)

    total = len(samples)
    allocations: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    allocated = 0
    for key, indices in groups.items():
        numerator = count * len(indices)
        quota = numerator // total
        allocations[key] = quota
        allocated += quota
        remainders.append((numerator % total, key))
    for _, key in sorted(remainders, key=lambda item: (-item[0], item[1]))[: count - allocated]:
        allocations[key] += 1

    selected: list[int] = []
    for key in sorted(groups):
        quota = allocations[key]
        selected.extend(sorted(groups[key], key=ranked)[:quota])
    if len(selected) != count:
        raise DatasetToolError(
            f"internal stratified selection error: selected {len(selected)} of {count}"
        )
    return sorted(selected)


def subset_package(args: argparse.Namespace) -> dict[str, Any]:
    source_package = args.package.resolve()
    output = args.output.resolve()
    source_summary = validate_package(source_package)
    if output.exists():
        raise DatasetToolError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    source_metadata = json.loads((source_package / "dataset.json").read_text(encoding="utf-8"))
    source_samples = read_canonical_samples(source_package)
    stratify_by = [field.strip() for field in args.stratify_by.split(",") if field.strip()]
    selected_indices = choose_subset_indices(
        source_samples,
        args.count,
        args.strategy,
        args.seed,
        stratify_by,
    )
    selected_samples = [source_samples[index] for index in selected_indices]
    package_id = args.package_id or output.name

    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        media_output = temporary / "media"
        media_output.mkdir()
        samples_path = temporary / "samples.jsonl"
        referenced_media: set[str] = set()
        with samples_path.open("w", encoding="utf-8", newline="\n") as handle:
            for sample in selected_samples:
                for relative in message_image_paths(sample.get("messages"), sample["id"]):
                    ensure_relative_media_path(relative)
                    referenced_media.add(relative)
                handle.write(compact_json(sample))
                handle.write("\n")

        for relative in sorted(referenced_media):
            source_media = source_package / relative
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_media, destination)

        metadata = copy.deepcopy(source_metadata)
        metadata["package_id"] = package_id
        metadata["generator"] = {
            "adapter": source_metadata.get("generator", {}).get("adapter"),
            "name": Path(__file__).name,
            "operation": "subset",
            "version": TOOL_VERSION,
        }
        metadata["samples"] = {
            "count": len(selected_samples),
            "path": "samples.jsonl",
            "sha256": sha256_file(samples_path),
        }
        metadata["media"] = {
            "content_addressed": True,
            "directory": "media",
            "files": len(referenced_media),
        }
        metadata["selection"] = {
            "count": len(selected_samples),
            "seed": args.seed if args.strategy != "head" else None,
            "source_checksums_sha256": source_summary["checksums_sha256"],
            "source_package_id": source_summary["package_id"],
            "source_samples": source_summary["samples"],
            "source_samples_sha256": source_summary["samples_sha256"],
            "strategy": args.strategy,
            "stratify_by": stratify_by if args.strategy == "stratified" else [],
        }
        write_json(temporary / "dataset.json", metadata)
        write_checksums(temporary)
        summary = validate_package(temporary)
        os.replace(temporary, output)
        return {
            **summary,
            "seed": args.seed if args.strategy != "head" else None,
            "source_samples": len(source_samples),
            "strategy": args.strategy,
            "stratify_by": stratify_by if args.strategy == "stratified" else [],
        }
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def build_package(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source.resolve()
    output = args.output.resolve()
    media_dir = args.media_dir.resolve() if args.media_dir else None
    if not source.is_file():
        raise DatasetToolError(f"source file does not exist: {source}")
    if media_dir is not None and not media_dir.is_dir():
        raise DatasetToolError(f"media directory does not exist: {media_dir}")
    if output.exists():
        raise DatasetToolError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    dataset_name = args.dataset_name
    split = args.split
    package_id = args.package_id or f"{dataset_name}@{split}-{args.dataset_version}"
    id_prefix = args.id_prefix or f"{slug(dataset_name)}-{slug(split)}"
    source_hash = sha256_file(source)
    source_format = source.suffix.lower().lstrip(".")

    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        media_output = temporary / "media"
        media_output.mkdir()
        samples_path = temporary / "samples.jsonl"
        sample_ids: set[str] = set()
        media_paths: set[str] = set()
        count = 0
        if args.adapter != "mmstar":
            raise DatasetToolError(f"unsupported adapter: {args.adapter}")
        rows: Iterable[SourceRow] = iter_mmstar(source, media_dir)
        with samples_path.open("w", encoding="utf-8", newline="\n") as samples_handle:
            for row in rows:
                sample_id = stable_sample_id(id_prefix, row.source_id)
                if sample_id in sample_ids:
                    raise DatasetToolError(f"duplicate generated sample id: {sample_id}")
                sample_ids.add(sample_id)

                image_hash = sha256_bytes(row.image_bytes)
                extension = detect_image_extension(row.image_bytes)
                relative_media = f"media/{image_hash}{extension}"
                destination = temporary / relative_media
                if not destination.exists():
                    destination.write_bytes(row.image_bytes)
                elif sha256_file(destination) != image_hash:
                    raise DatasetToolError(f"media hash collision at {relative_media}")
                media_paths.add(relative_media)

                prompt = row.question
                if args.answer_hint and args.answer_hint not in prompt:
                    prompt = f"{prompt}\n{args.answer_hint}"
                messages: list[dict[str, Any]] = []
                if args.system_prompt:
                    messages.append({"role": "system", "content": args.system_prompt})
                messages.extend(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "path": relative_media},
                                {"type": "text", "text": prompt},
                            ],
                        },
                        {"role": "assistant", "content": row.answer},
                    ]
                )
                sample = {
                    "dataset": dataset_name,
                    "id": sample_id,
                    "messages": messages,
                    "metadata": row.metadata,
                    "split": split,
                }
                samples_handle.write(compact_json(sample))
                samples_handle.write("\n")
                count += 1

        if count == 0:
            raise DatasetToolError("source produced no samples")
        samples_hash = sha256_file(samples_path)
        metadata = {
            "dataset": {
                "name": dataset_name,
                "split": split,
                "version": args.dataset_version,
            },
            "generator": {
                "adapter": args.adapter,
                "name": Path(__file__).name,
                "version": TOOL_VERSION,
            },
            "media": {
                "content_addressed": True,
                "directory": "media",
                "files": len(media_paths),
            },
            "package_id": package_id,
            "prompt": {
                "answer_hint": args.answer_hint or None,
                "system": args.system_prompt or None,
            },
            "samples": {
                "count": count,
                "path": "samples.jsonl",
                "sha256": samples_hash,
            },
            "schema_version": SCHEMA_VERSION,
            "source": {
                "filename": source.name,
                "format": source_format,
                "revision": args.source_revision,
                "sha256": source_hash,
            },
        }
        write_json(temporary / "dataset.json", metadata)
        write_checksums(temporary)
        summary = validate_package(temporary)
        os.replace(temporary, output)
        return summary
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def normalized_tar_info(tar: tarfile.TarFile, path: Path, arcname: str) -> tarfile.TarInfo:
    info = tar.gettarinfo(str(path), arcname=arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    info.mode = 0o755 if path.is_dir() else 0o644
    return info


def add_package_to_tar(tar: tarfile.TarFile, package_dir: Path) -> None:
    paths = [package_dir, *sorted(package_dir.rglob("*"), key=lambda p: p.relative_to(package_dir).as_posix())]
    for path in paths:
        relative = path.relative_to(package_dir)
        arcname = package_dir.name if not relative.parts else f"{package_dir.name}/{relative.as_posix()}"
        info = normalized_tar_info(tar, path, arcname)
        if path.is_dir():
            tar.addfile(info)
        elif path.is_file():
            with path.open("rb") as handle:
                tar.addfile(info, handle)
        else:
            raise DatasetToolError(f"unsupported filesystem entry in package: {path}")


def pack_package(package_dir: Path, output: Path, compression_level: int) -> dict[str, Any]:
    package_dir = package_dir.resolve()
    output = output.resolve()
    validation = validate_package(package_dir)
    if not output.name.endswith(".tar.zst"):
        raise DatasetToolError("packed dataset output must end with .tar.zst")
    if output.exists():
        raise DatasetToolError(f"archive already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import zstandard
    except ImportError as error:
        raise DatasetToolError("packing .tar.zst requires the 'zstandard' Python package") from error

    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.tmp-", dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as raw:
            compressor = zstandard.ZstdCompressor(level=compression_level)
            with compressor.stream_writer(raw, closefd=False) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|") as tar:
                    add_package_to_tar(tar, package_dir)
        os.chmod(temporary, 0o644)
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        **validation,
        "archive": str(output),
        "archive_bytes": output.stat().st_size,
        "archive_sha256": sha256_file(output),
    }


def print_summary(action: str, summary: dict[str, Any]) -> None:
    print(compact_json({"action": action, "status": "ok", **summary}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build, validate, and pack llama-vision-perplexity dataset bundles."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {TOOL_VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build a canonical dataset directory")
    build.add_argument("--adapter", choices=("mmstar",), required=True)
    build.add_argument("--source", type=Path, required=True)
    build.add_argument("--media-dir", type=Path)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--dataset-name", default="MMStar")
    build.add_argument("--split", default="val")
    build.add_argument("--dataset-version", default="v1")
    build.add_argument("--package-id")
    build.add_argument("--source-revision", default="unspecified")
    build.add_argument("--id-prefix")
    build.add_argument("--answer-hint", default=MMSTAR_ANSWER_HINT)
    build.add_argument("--system-prompt", default="")

    validate = subparsers.add_parser("validate", help="validate a canonical dataset directory")
    validate.add_argument("package", type=Path)

    subset = subparsers.add_parser("subset", help="create a fixed subset of a canonical package")
    subset.add_argument("package", type=Path)
    subset.add_argument("--count", type=int, required=True)
    subset.add_argument(
        "--strategy", choices=("stratified", "random", "head"), default="stratified"
    )
    subset.add_argument(
        "--stratify-by", default="metadata.category,metadata.l2_category"
    )
    subset.add_argument("--seed", type=int, default=0)
    subset.add_argument("--package-id")
    subset.add_argument("--output", type=Path, required=True)

    pack = subparsers.add_parser("pack", help="create a deterministic .tar.zst archive")
    pack.add_argument("package", type=Path)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--compression-level", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            print_summary("build", build_package(args))
        elif args.command == "validate":
            print_summary("validate", validate_package(args.package))
        elif args.command == "subset":
            print_summary("subset", subset_package(args))
        elif args.command == "pack":
            print_summary(
                "pack", pack_package(args.package, args.output, args.compression_level)
            )
        else:
            parser.error(f"unknown command: {args.command}")
    except (DatasetToolError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
