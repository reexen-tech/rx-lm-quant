#!/usr/bin/env python3
"""Verify that a wheelhouse exactly satisfies pinned requirements."""

from __future__ import annotations

import argparse
import zipfile
from email.parser import BytesParser
from pathlib import Path

try:
    from packaging.requirements import Requirement
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename


def load_requirements(paths: list[Path]) -> dict[str, str]:
    expected: dict[str, str] = {}
    for path in paths:
        for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            requirement = Requirement(line)
            specs = list(requirement.specifier)
            if requirement.url or requirement.marker or len(specs) != 1 or specs[0].operator != "==":
                raise ValueError(f"{path}:{line_number}: dependency must use one exact version: {line}")
            name = canonicalize_name(requirement.name)
            version = specs[0].version
            previous = expected.setdefault(name, version)
            if previous != version:
                raise ValueError(f"conflicting versions for {name}: {previous}, {version}")
    return expected


def wheel_metadata(path: Path) -> tuple[str, str]:
    with zipfile.ZipFile(path) as archive:
        metadata_files = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise ValueError(f"{path.name}: expected exactly one METADATA file")
        metadata = BytesParser().parsebytes(archive.read(metadata_files[0]))
    name = metadata.get("Name")
    version = metadata.get("Version")
    if not name or not version:
        raise ValueError(f"{path.name}: METADATA has no Name or Version")
    return canonicalize_name(name), version


def verify(wheel_dir: Path, requirement_paths: list[Path]) -> None:
    expected = load_requirements(requirement_paths)
    compatible_tags = set(sys_tags())
    found: dict[str, tuple[str, Path]] = {}
    for wheel in sorted(wheel_dir.glob("*.whl")):
        distribution, filename_version, _, tags = parse_wheel_filename(wheel.name)
        if compatible_tags.isdisjoint(tags):
            raise ValueError(f"wheel is incompatible with current Python/platform: {wheel.name}")
        metadata_name, metadata_version = wheel_metadata(wheel)
        if canonicalize_name(distribution) != metadata_name or str(filename_version) != metadata_version:
            raise ValueError(f"filename and METADATA disagree: {wheel.name}")
        if metadata_name in found:
            raise ValueError(f"duplicate wheels for {metadata_name}")
        found[metadata_name] = (metadata_version, wheel)

    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    mismatched = sorted(name for name in set(expected) & set(found) if expected[name] != found[name][0])
    errors = []
    if missing:
        errors.append("missing: " + ", ".join(missing))
    if extra:
        errors.append("not locked: " + ", ".join(extra))
    if mismatched:
        errors.append("wrong version: " + ", ".join(mismatched))
    if errors:
        raise ValueError("; ".join(errors))
    print(f"wheelhouse verification passed: {len(found)} locked wheels")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel_dir", type=Path)
    parser.add_argument("requirements", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        verify(args.wheel_dir, args.requirements)
    except (ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"wheelhouse verification failed: {error}") from None


if __name__ == "__main__":
    main()
