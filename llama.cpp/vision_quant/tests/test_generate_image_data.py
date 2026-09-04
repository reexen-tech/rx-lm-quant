from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from vision_quant.scripts.generate_image_data import generate_image_data


class FakeImage:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.convert_modes: list[str] = []

    def convert(self, mode: str) -> FakeImage:
        self.convert_modes.append(mode)
        return self

    def save(self, path: Path, *, format: str, quality: int) -> None:
        path.write_bytes(self.payload + f"|{format}|{quality}".encode())


def test_generate_image_data_writes_deterministic_images_and_manifest(
    tmp_path: Path,
) -> None:
    images = [FakeImage(b"zero"), FakeImage(b"one"), FakeImage(b"two")]
    dataset = [{"image": image} for image in images]
    output_dir = tmp_path / "calibration"

    manifest_path = generate_image_data(
        dataset,
        output_dir,
        start=1,
        count=2,
        image_column="image",
        jpeg_quality=90,
        manifest_name="calibration.jsonl",
    )

    first_bytes = b"one|JPEG|90"
    second_bytes = b"two|JPEG|90"
    assert manifest_path == output_dir / "calibration.jsonl"
    assert (output_dir / "images/image-0000.jpg").read_bytes() == first_bytes
    assert (output_dir / "images/image-0001.jpg").read_bytes() == second_bytes
    assert [json.loads(line) for line in manifest_path.read_text().splitlines()] == [
        {
            "id": "image-0000",
            "image": "images/image-0000.jpg",
            "sha256": hashlib.sha256(first_bytes).hexdigest(),
        },
        {
            "id": "image-0001",
            "image": "images/image-0001.jpg",
            "sha256": hashlib.sha256(second_bytes).hexdigest(),
        },
    ]
    assert images[0].convert_modes == []
    assert images[1].convert_modes == ["RGB"]
    assert images[2].convert_modes == ["RGB"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"count": 0}, "--count must be positive"),
        ({"jpeg_quality": 101}, "--jpeg-quality must be between 1 and 100"),
    ],
)
def test_generate_image_data_rejects_invalid_parameters(
    tmp_path: Path,
    overrides: dict[str, int],
    message: str,
) -> None:
    arguments = {
        "start": 0,
        "count": 1,
        "image_column": "image",
        "jpeg_quality": 90,
        "manifest_name": "calibration.jsonl",
    }
    arguments.update(overrides)

    with pytest.raises(ValueError, match=message):
        generate_image_data(
            [{"image": FakeImage(b"image")}],
            tmp_path / "calibration",
            **arguments,
        )


def test_generate_image_data_refuses_to_overwrite_output_directory(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "calibration"
    output_dir.mkdir()
    marker = output_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        generate_image_data(
            [{"image": FakeImage(b"image")}],
            output_dir,
            start=0,
            count=1,
            image_column="image",
            jpeg_quality=90,
            manifest_name="calibration.jsonl",
        )

    assert marker.read_text(encoding="utf-8") == "keep"
