#!/usr/bin/env python3
"""Export JPEG images and a hashed manifest for vision quant calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_image_data(
    dataset: Any,
    output_dir: Path,
    *,
    start: int,
    count: int,
    image_column: str,
    jpeg_quality: int,
    manifest_name: str,
) -> Path:
    output_dir = output_dir.expanduser().resolve()

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    if start < 0:
        raise ValueError("--start must be non-negative")
    if count <= 0:
        raise ValueError("--count must be positive")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")
    if start + count > len(dataset):
        raise ValueError(
            f"requested range [{start}, {start + count}) exceeds "
            f"dataset size {len(dataset)}"
        )

    manifest_relative = Path(manifest_name)
    if manifest_relative.is_absolute() or len(manifest_relative.parts) != 1:
        raise ValueError("--manifest-name must be a filename")

    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True)

    rows = []

    for output_index, source_index in enumerate(range(start, start + count)):
        sample = dataset[source_index]

        if image_column not in sample:
            raise KeyError(
                f"image column {image_column!r} is missing from sample {source_index}"
            )

        image = sample[image_column]
        if not hasattr(image, "convert") or not hasattr(image, "save"):
            raise TypeError(
                f"sample {source_index} column {image_column!r} is not a PIL image"
            )

        image_name = f"image-{output_index:04d}.jpg"
        image_path = image_dir / image_name

        image.convert("RGB").save(
            image_path,
            format="JPEG",
            quality=jpeg_quality,
        )

        rows.append(
            json.dumps(
                {
                    "id": f"image-{output_index:04d}",
                    "image": f"images/{image_name}",
                    "sha256": sha256_file(image_path),
                },
                sort_keys=True,
            )
        )

    manifest_path = output_dir / manifest_relative
    manifest_path.write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a fixed JPEG subset and hashed calibration JSONL from "
            "Hugging Face Arrow files."
        )
    )
    parser.add_argument(
        "--data-files",
        type=Path,
        nargs="+",
        required=True,
        help="Arrow files in deterministic input order",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New output directory; existing directories are rejected",
    )
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--manifest-name", default="calibration.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_files = [path.expanduser().resolve() for path in args.data_files]
    missing = [path for path in data_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Arrow file does not exist: {missing[0]}")

    from datasets import load_dataset

    dataset = load_dataset(
        "arrow",
        data_files=[str(path) for path in data_files],
        split="train",
    )
    dataset = dataset.shuffle(seed=args.seed)

    manifest_path = generate_image_data(
        dataset,
        args.output_dir,
        start=args.start,
        count=args.count,
        image_column=args.image_column,
        jpeg_quality=args.jpeg_quality,
        manifest_name=args.manifest_name,
    )

    print(f"dataset_rows={len(dataset)}")
    print(f"selected=[{args.start}, {args.start + args.count})")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
