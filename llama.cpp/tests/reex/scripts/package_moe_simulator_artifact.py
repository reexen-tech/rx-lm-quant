#!/usr/bin/env python3
"""Create a minimal, directly deliverable MoE reorder simulator package."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_declared_files(source_layer, destination, manifest):
    for section in ("inputs", "tensors"):
        for metadata in manifest[section].values():
            relative = Path(metadata["file"])
            source = source_layer / relative
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha256(target) != metadata["sha256"]:
                raise RuntimeError("checksum mismatch while copying %s" % source)


def write_layer_package(source_root, source_layer, destination, manifest, layer_validation, run_metadata):
    destination.mkdir(parents=True, exist_ok=True)
    source_case = source_layer.parent.name
    copy_declared_files(source_layer, destination, manifest)
    delivery_manifest = dict(manifest)
    delivery_manifest["delivery"] = {
        "package": "simulator_minimal",
        "source_case": source_case,
        "source_layer": int(manifest["layer"]),
        "contains_raw": False,
        "contains_mmid_raw": False,
        "contains_model": False,
        "contains_compatibility_aliases": False,
    }
    (destination / "expert_reorder_manifest.json").write_text(
        json.dumps(delivery_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    (destination / "run_metadata.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    validation_summary = {
        "format": "reex.moe_simulator_validation",
        "status": "passed",
        "source_case": source_case,
        "source_layer": int(manifest["layer"]),
        "dimensions": manifest["dimensions"],
        "weighted_sum_vs_moe_out": layer_validation.get("weighted_sum_vs_moe_out"),
        "expert_reorder": layer_validation.get("expert_reorder"),
        "errors": [],
    }
    (destination / "validation_report.json").write_text(
        json.dumps(validation_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme_writer = Path(__file__).with_name("write_moe_artifact_readme.py")
    subprocess.run(
        [sys.executable, str(readme_writer), "--root", str(destination)],
        check=True,
    )

    inventory = {}
    for path in sorted(p for p in destination.rglob("*") if p.is_file()):
        relative = str(path.relative_to(destination))
        inventory[relative] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    package_metadata = {
        "format": "reex.moe_simulator_delivery",
        "format_version": 1,
        "source_root": str(source_root),
        "source_case": source_case,
        "source_layer": int(manifest["layer"]),
        "dimensions": manifest["dimensions"],
        "files": inventory,
    }
    (destination / "delivery_manifest.json").write_text(
        json.dumps(package_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Package MoE simulator inputs/outputs")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    output = Path(args.output).resolve()
    manifests = sorted(source_root.glob("case_*/layer_*/expert_reorder_manifest.json"))
    if not manifests:
        raise SystemExit("no case/layer manifests under %s" % source_root)

    validation = json.loads((source_root / "validation_report.json").read_text(encoding="utf-8"))
    run_metadata = json.loads((source_root / "run_metadata.json").read_text(encoding="utf-8"))
    layers = []
    for manifest_path in manifests:
        source_layer = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        layer_validation = validation["cases"][source_layer.parent.name][source_layer.name]
        if layer_validation.get("errors"):
            raise SystemExit("source validation contains errors: %s" % source_layer)
        if not layer_validation.get("expert_reorder", {}).get("passed"):
            raise SystemExit("source expert-reorder validation did not pass: %s" % source_layer)
        layers.append((source_layer, manifest, layer_validation))

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name + ".tmp-", dir=output.parent))
    try:
        for source_layer, manifest, layer_validation in layers:
            # A single layer retains the original flat package layout. Multiple
            # layers each get the same self-contained package below case/layer.
            destination = temp if len(layers) == 1 else temp / source_layer.relative_to(source_root)
            write_layer_package(source_root, source_layer, destination, manifest,
                                layer_validation, run_metadata)
        if len(layers) > 1:
            for filename, data in (("run_metadata.json", run_metadata),
                                   ("validation_report.json", validation)):
                (temp / filename).write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("write_moe_artifact_readme.py")),
                 "--root", str(temp)], check=True,
            )
            inventory = {
                str(path.relative_to(temp)): {"size_bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in sorted(temp.rglob("*")) if path.is_file()
            }
            package_metadata = {
                "format": "reex.moe_simulator_delivery",
                "format_version": 1,
                "source_root": str(source_root),
                "packages": [str(layer.relative_to(source_root)) for layer, _, _ in layers],
                "files": inventory,
            }
            (temp / "delivery_manifest.json").write_text(
                json.dumps(package_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if output.exists():
            marker = output / "delivery_manifest.json"
            if not marker.is_file():
                raise SystemExit("refusing to replace non-delivery directory: %s" % output)
            existing = json.loads(marker.read_text(encoding="utf-8"))
            if existing.get("format") != "reex.moe_simulator_delivery":
                raise SystemExit("refusing to replace unrecognized directory: %s" % output)
            shutil.rmtree(output)
        os.replace(temp, output)
    except BaseException:
        if temp.exists():
            shutil.rmtree(temp)
        raise

    print("simulator delivery package -> %s" % output)


if __name__ == "__main__":
    main()
