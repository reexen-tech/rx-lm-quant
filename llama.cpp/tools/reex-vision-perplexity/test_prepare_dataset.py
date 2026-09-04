#!/usr/bin/env python3

from __future__ import annotations

import base64
import csv
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("prepare_dataset.py")


class PrepareDatasetTest(unittest.TestCase):
    def run_tool(self, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            check=check,
            capture_output=True,
            text=True,
        )

    def write_tsv(self, path: Path) -> None:
        rows = [
            {
                "index": "0",
                "question": "Which color is shown?\nOptions: A: Red, B: Blue, C: Green, D: Black.",
                "answer": "B",
                "category": "perception",
                "l2_category": "color",
                "bench": "fixture",
                "image": base64.b64encode(b"\xff\xd8\xff\xe0fixture-one").decode(),
            },
            {
                "index": "1",
                "question": "How many objects?\nOptions: A: One, B: Two, C: Three, D: Four.",
                "answer": "A",
                "category": "perception",
                "l2_category": "counting",
                "bench": "fixture",
                "image": base64.b64encode(b"\xff\xd8\xff\xe0fixture-two").decode(),
            },
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    def test_build_validate_and_pack(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "MMStar.tsv"
            package = root / "MMStar@val-v1"
            subset = root / "MMStar@val-n1-stratified-seed0-v1"
            second_subset = root / "MMStar@val-n1-stratified-seed0-copy-v1"
            head_subset = root / "MMStar@val-n1-head-v1"
            random_subset = root / "MMStar@val-n1-random-seed7-v1"
            second_random_subset = root / "MMStar@val-n1-random-seed7-copy-v1"
            archive = root / "MMStar@val-v1.tar.zst"
            second_archive = root / "MMStar@val-v1-copy.tar.zst"
            self.write_tsv(source)

            build = self.run_tool(
                "build",
                "--adapter",
                "mmstar",
                "--source",
                str(source),
                "--source-revision",
                "fixture-revision",
                "--output",
                str(package),
            )
            self.assertEqual(json.loads(build.stdout)["samples"], 2)
            validation = self.run_tool("validate", str(package))
            self.assertEqual(json.loads(validation.stdout)["media_files"], 2)

            samples = [json.loads(line) for line in (package / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(samples[0]["id"], "mmstar-val-000000")
            self.assertEqual(samples[0]["messages"][-1]["content"], "B")
            self.assertIn("Answer with the option's letter", samples[0]["messages"][0]["content"][1]["text"])
            self.assertTrue(samples[0]["messages"][0]["content"][0]["path"].startswith("media/"))

            subset_result = self.run_tool(
                "subset",
                str(package),
                "--count",
                "1",
                "--output",
                str(subset),
            )
            self.assertEqual(json.loads(subset_result.stdout)["samples"], 1)
            self.run_tool(
                "subset",
                str(package),
                "--count",
                "1",
                "--output",
                str(second_subset),
            )
            selected = (subset / "samples.jsonl").read_text()
            self.assertEqual(selected, (second_subset / "samples.jsonl").read_text())
            subset_metadata = json.loads((subset / "dataset.json").read_text())
            self.assertEqual(subset_metadata["selection"]["source_samples"], 2)
            self.assertEqual(subset_metadata["selection"]["strategy"], "stratified")

            self.run_tool(
                "subset",
                str(package),
                "--count",
                "1",
                "--strategy",
                "head",
                "--output",
                str(head_subset),
            )
            head_sample = json.loads((head_subset / "samples.jsonl").read_text())
            self.assertEqual(head_sample["id"], "mmstar-val-000000")

            for destination in (random_subset, second_random_subset):
                self.run_tool(
                    "subset",
                    str(package),
                    "--count",
                    "1",
                    "--strategy",
                    "random",
                    "--seed",
                    "7",
                    "--output",
                    str(destination),
                )
            self.assertEqual(
                (random_subset / "samples.jsonl").read_text(),
                (second_random_subset / "samples.jsonl").read_text(),
            )

            packed = self.run_tool(
                "pack", str(package), "--output", str(archive), "--compression-level", "1"
            )
            self.assertEqual(json.loads(packed.stdout)["archive_sha256"], self.sha256(archive))
            self.run_tool(
                "pack",
                str(package),
                "--output",
                str(second_archive),
                "--compression-level",
                "1",
            )
            self.assertEqual(self.sha256(archive), self.sha256(second_archive))

            import zstandard

            with archive.open("rb") as raw:
                with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                    with tarfile.open(fileobj=stream, mode="r|") as tar:
                        names = [member.name for member in tar]
            self.assertIn("MMStar@val-v1/dataset.json", names)
            self.assertIn("MMStar@val-v1/samples.jsonl", names)

    def test_validate_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "MMStar.tsv"
            package = root / "package"
            self.write_tsv(source)
            self.run_tool(
                "build",
                "--adapter",
                "mmstar",
                "--source",
                str(source),
                "--output",
                str(package),
            )
            media = next((package / "media").iterdir())
            media.write_bytes(media.read_bytes() + b"tampered")
            validation = self.run_tool("validate", str(package), check=False)
            self.assertEqual(validation.returncode, 1)
            self.assertIn("checksum mismatch", validation.stderr)

    def test_xlsx_source_with_media_directory(self) -> None:
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "MMStar.xlsx"
            media_dir = root / "images"
            package = root / "package"
            media_dir.mkdir()
            (media_dir / "7.jpg").write_bytes(b"\xff\xd8\xff\xe0xlsx-fixture")

            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["index", "question", "answer", "category", "l2_category", "bench"])
            sheet.append(
                [
                    7,
                    "Choose one.\nOptions: A: One, B: Two, C: Three, D: Four.",
                    "C",
                    "reasoning",
                    "fixture",
                    "fixture",
                ]
            )
            workbook.save(source)
            workbook.close()

            result = self.run_tool(
                "build",
                "--adapter",
                "mmstar",
                "--source",
                str(source),
                "--media-dir",
                str(media_dir),
                "--output",
                str(package),
            )
            self.assertEqual(json.loads(result.stdout)["samples"], 1)
            sample = json.loads((package / "samples.jsonl").read_text().strip())
            self.assertEqual(sample["id"], "mmstar-val-000007")
            self.assertEqual(sample["messages"][-1]["content"], "C")

    @staticmethod
    def sha256(path: Path) -> str:
        import hashlib

        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


if __name__ == "__main__":
    unittest.main()
