#!/usr/bin/env python3
"""Generate and validate reproducible Docker dependency artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

try:
    import tomllib
except ImportError:  # Python 3.10 build images
    from pip._vendor import tomli as tomllib

try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
    from packaging.version import Version
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.specifiers import SpecifierSet
    from pip._vendor.packaging.utils import canonicalize_name
    from pip._vendor.packaging.version import Version


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "docker" / "variants.json"
VERSION_PATH = ROOT / "VERSION"
BAKE_PATH = ROOT / "docker" / "docker-bake.hcl"
LOCK_DIR = ROOT / "docker" / "requirements"
BUILD_LOCK = LOCK_DIR / "build.lock"
PYPROJECT_PATH = ROOT / "pyproject.toml"
WHEELHOUSE_VERIFIER = ROOT / "scripts" / "internal" / "verify_dependency_wheelhouse.py"


class DependencyError(ValueError):
    pass


def load_project_version(path: Path = VERSION_PATH) -> str:
    version = path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise DependencyError(f"{path}: version must be MAJOR.MINOR.PATCH")
    return version


def _canonical_packages(packages: Mapping[str, str], context: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_name, raw_version in packages.items():
        name = canonicalize_name(raw_name)
        version = str(raw_version)
        if not name or not version or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+_-]*", version):
            raise DependencyError(f"{context}: invalid package pin {raw_name}={raw_version}")
        if name in result:
            raise DependencyError(f"{context}: duplicate package {name}")
        result[name] = version
    return result


def load_matrix(path: Path = MATRIX_PATH) -> dict[str, Any]:
    matrix = json.loads(path.read_text(encoding="utf-8"))
    if matrix.get("schema_version") != 1:
        raise DependencyError("docker/variants.json: unsupported schema_version")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", matrix.get("environment_version", "")):
        raise DependencyError("docker/variants.json: invalid environment_version")

    matrix["build_packages"] = _canonical_packages(matrix.get("build_packages", {}), "build_packages")
    matrix["common_packages"] = _canonical_packages(matrix.get("common_packages", {}), "common_packages")
    variants = matrix.get("variants")
    if not isinstance(variants, dict) or not variants:
        raise DependencyError("docker/variants.json: variants must be a non-empty object")

    for name, variant in variants.items():
        if not re.fullmatch(r"cu[0-9]{3}", name):
            raise DependencyError(f"invalid variant name: {name}")
        for key in (
            "python_version",
            "cuda_version",
            "devel_image",
            "base_image",
            "cuda_architectures",
            "minimum_driver_version",
            "torch",
        ):
            if key not in variant:
                raise DependencyError(f"{name}: missing {key}")
        if variant["cuda_version"].replace(".", "") != name[2:]:
            raise DependencyError(f"{name}: cuda_version does not match variant name")
        if not re.fullmatch(r"3\.(10|12)", variant["python_version"]):
            raise DependencyError(f"{name}: unsupported Python version")
        architectures = variant["cuda_architectures"]
        if not isinstance(architectures, list) or not architectures or len(set(architectures)) != len(architectures):
            raise DependencyError(f"{name}: invalid cuda_architectures")
        if any(not re.fullmatch(r"[0-9]{2,3}", str(arch)) for arch in architectures):
            raise DependencyError(f"{name}: invalid CUDA architecture")
        if "120" in architectures and Version(variant["cuda_version"]) < Version("12.8"):
            raise DependencyError(f"{name}: sm_120 requires CUDA 12.8+")
        if Version(variant["cuda_version"]) >= Version("13") and any(int(arch) < 75 for arch in architectures):
            raise DependencyError(f"{name}: CUDA 13 cannot target pre-Turing architectures")

        torch = variant["torch"]
        if not isinstance(torch.get("index_url"), str) or not torch["index_url"].startswith("https://"):
            raise DependencyError(f"{name}: invalid torch index_url")
        if not isinstance(torch.get("extra_index_urls"), list):
            raise DependencyError(f"{name}: invalid torch extra_index_urls")
        torch["packages"] = _canonical_packages(torch.get("packages", {}), f"{name}.torch.packages")
        torch_version = torch["packages"].get("torch", "")
        if not torch_version.endswith(f"+{name}"):
            raise DependencyError(f"{name}: torch wheel must use the matching CUDA suffix")
        overlap = set(matrix["common_packages"]) & set(torch["packages"])
        if overlap:
            raise DependencyError(f"{name}: packages appear in common and torch groups: {sorted(overlap)}")

    cpu = matrix.get("cpu_variant")
    if not isinstance(cpu, dict):
        raise DependencyError("docker/variants.json: cpu_variant must be an object")
    for key in ("python_version", "build_image", "base_image", "torch"):
        if key not in cpu:
            raise DependencyError(f"cpu: missing {key}")
    if cpu["python_version"] != "3.10":
        raise DependencyError("cpu: only Python 3.10 is currently supported")
    torch = cpu["torch"]
    if not isinstance(torch.get("index_url"), str) or not torch["index_url"].startswith("https://"):
        raise DependencyError("cpu: invalid torch index_url")
    if not isinstance(torch.get("extra_index_urls"), list):
        raise DependencyError("cpu: invalid torch extra_index_urls")
    torch["packages"] = _canonical_packages(torch.get("packages", {}), "cpu.torch.packages")
    if not torch["packages"].get("torch", "").endswith("+cpu"):
        raise DependencyError("cpu: torch wheel must use the +cpu suffix")
    overlap = set(matrix["common_packages"]) & set(torch["packages"])
    if overlap:
        raise DependencyError(f"cpu: packages appear in common and torch groups: {sorted(overlap)}")
    return matrix


def runtime_packages(matrix: Mapping[str, Any], variant_name: str) -> dict[str, str]:
    if variant_name == "cpu":
        variant = matrix["cpu_variant"]
    elif variant_name in matrix["variants"]:
        variant = matrix["variants"][variant_name]
    else:
        raise DependencyError(f"unknown variant: {variant_name}")
    packages = dict(matrix["cpu_common_packages"] if variant_name == "cpu" else matrix["common_packages"])
    packages.update(variant["torch"]["packages"])
    if variant_name != "cpu":
        packages.update(variant["onnxruntime"]["packages"])
    return packages


def variant_lock_path(matrix: Mapping[str, Any], variant_name: str) -> Path:
    variant = matrix["cpu_variant"] if variant_name == "cpu" else matrix["variants"][variant_name]
    python_tag = variant["python_version"].replace(".", "")
    return LOCK_DIR / f"{variant_name}-py{python_tag}.lock"


def load_project_metadata(
    path: Path = PYPROJECT_PATH,
) -> tuple[SpecifierSet, list[Requirement]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    project = data.get("project", {})

    python_specifier = project.get("requires-python")
    if not isinstance(python_specifier, str) or not python_specifier:
        raise DependencyError("pyproject.toml must define project.requires-python")

    dependencies = project.get("dependencies")
    if not isinstance(dependencies, list) or not dependencies:
        raise DependencyError("pyproject.toml must define project.dependencies")
    requirements = [Requirement(line) for line in dependencies]
    return SpecifierSet(python_specifier), requirements


def validate_project_compatibility(matrix: Mapping[str, Any]) -> None:
    python_range, requirements = load_project_metadata()
    for name, variant in matrix["variants"].items():
        if Version(variant["python_version"]) not in python_range:
            raise DependencyError(f"{name}: Python {variant['python_version']} is outside {python_range}")
    cpu_python = matrix["cpu_variant"]["python_version"]
    if Version(cpu_python) not in python_range:
        raise DependencyError(f"cpu: Python {cpu_python} is outside {python_range}")

    release_pins = matrix["common_packages"]
    for requirement in requirements:
        if requirement.marker is not None or requirement.url is not None:
            raise DependencyError(
                f"project dependency must be an unconditional version range: {requirement}"
            )
        name = canonicalize_name(requirement.name)
        if name not in release_pins:
            raise DependencyError(f"project dependency is not locked: {name}")
        version = Version(release_pins[name])
        if requirement.specifier and not requirement.specifier.contains(
            version, prereleases=True
        ):
            raise DependencyError(
                f"locked {name}=={version} is outside {requirement.specifier}"
            )


def render_lock(packages: Mapping[str, str], description: str) -> str:
    lines = [
        "# Generated by 'python3 scripts/dependencies.py lock'; do not edit.",
        f"# {description}",
    ]
    lines.extend(f"{name}=={version}" for name, version in sorted(packages.items()))
    return "\n".join(lines) + "\n"


def _base_version(version: str) -> str:
    return version.split("+", 1)[0]


def render_bake(matrix: Mapping[str, Any]) -> str:
    version = load_project_version()
    lines = [
        "# Generated by 'python3 scripts/dependencies.py lock'; do not edit.",
        "",
        f'variable "VERSION" {{ default = "{version}" }}',
        f'variable "IMAGE_TAG" {{ default = "v{version}" }}',
        'variable "IMAGE_REPOSITORY" { default = "rx-lm-quant" }',
        'variable "SOURCE_REVISION" { default = "unknown" }',
        f'variable "ENV_VERSION" {{ default = "{matrix["environment_version"]}" }}',
        f'variable "CPU_ENV_VERSION" {{ default = "{matrix["cpu_environment_version"]}" }}',
        'variable "BUILD_ENV_REPOSITORY" { default = "rx-quant-env-build" }',
        'variable "RUNTIME_ENV_REPOSITORY" { default = "rx-quant-env-runtime" }',
        "",
        'group "default" { targets = [' + ", ".join(f'"{name}"' for name in matrix["variants"]) + "] }",
        'group "all" { targets = ['
        + ", ".join([*(f'"{name}"' for name in matrix["variants"]), '"cpu"'])
        + "] }",
        'group "environments" {',
        "  targets = [",
    ]
    for name in matrix["variants"]:
        lines.extend([f'    "environment-build-{name}",', f'    "environment-runtime-{name}",'])
    lines.extend(['    "environment-build-cpu",', '    "environment-runtime-cpu",'])
    lines.extend(["  ]", "}", ""])

    for name, variant in matrix["variants"].items():
        lines.extend(
            [
                f'target "variant-{name}" {{',
                "  args = {",
                f'    CUDA_VARIANT                    = "{name}"',
                f'    RX_LM_QUANT_CUDA_VERSION        = "{variant["cuda_version"]}"',
                f'    DEVEL_IMAGE                     = "{variant["devel_image"]}"',
                f'    BASE_IMAGE                      = "{variant["base_image"]}"',
                '    RX_LM_QUANT_CUDA_ARCHITECTURES = "' + ";".join(variant["cuda_architectures"]) + '"',
                f'    TORCH_VERSION                   = "{_base_version(variant["torch"]["packages"]["torch"])}"',
                f'    PYTHON_VERSION                  = "{variant["python_version"]}"',
                f'    MIN_DRIVER_VERSION              = "{variant["minimum_driver_version"]}"',
                "  }",
                "}",
                "",
            ]
        )

    cpu = matrix["cpu_variant"]
    lines.extend(
        [
            'target "variant-cpu" {',
            "  args = {",
            f'    CPU_BUILD_IMAGE = "{cpu["build_image"]}"',
            f'    CPU_BASE_IMAGE  = "{cpu["base_image"]}"',
            f'    TORCH_VERSION   = "{_base_version(cpu["torch"]["packages"]["torch"])}"',
            f'    PYTHON_VERSION  = "{cpu["python_version"]}"',
            "  }",
            "}",
            "",
        ]
    )

    lines.extend(
        [
            'target "environment-build" {',
            '  context = "."',
            '  dockerfile = "docker/Dockerfile.environment"',
            '  target = "build-env"',
            '  platforms = ["linux/amd64"]',
            "  pull = false",
            "  args = { ENV_VERSION = ENV_VERSION }",
            "}",
            "",
            'target "environment-runtime" {',
            '  context = "."',
            '  dockerfile = "docker/Dockerfile.environment"',
            '  target = "runtime-env"',
            '  platforms = ["linux/amd64"]',
            "  pull = false",
            "  args = { ENV_VERSION = ENV_VERSION }",
            "}",
            "",
        ]
    )
    for name in matrix["variants"]:
        lines.extend(
            [
                f'target "environment-build-{name}" {{',
                f'  inherits = ["environment-build", "variant-{name}"]',
                f'  tags = ["${{BUILD_ENV_REPOSITORY}}:${{ENV_VERSION}}-{name}"]',
                "}",
                f'target "environment-runtime-{name}" {{',
                f'  inherits = ["environment-runtime", "variant-{name}"]',
                f'  tags = ["${{RUNTIME_ENV_REPOSITORY}}:${{ENV_VERSION}}-{name}"]',
                "}",
                "",
            ]
        )
    lines.extend(
        [
            'target "environment-build-cpu" {',
            '  context = "."',
            '  dockerfile = "docker/Dockerfile.environment.cpu"',
            '  target = "build-env"',
            '  platforms = ["linux/amd64"]',
            "  pull = false",
            '  inherits = ["variant-cpu"]',
            '  tags = ["rx-lm-quant-build-env:${CPU_ENV_VERSION}-cpu"]',
            "  args = { ENV_VERSION = CPU_ENV_VERSION }",
            "}",
            'target "environment-runtime-cpu" {',
            '  context = "."',
            '  dockerfile = "docker/Dockerfile.environment.cpu"',
            '  target = "runtime-env"',
            '  platforms = ["linux/amd64"]',
            "  pull = false",
            '  inherits = ["variant-cpu"]',
            '  tags = ["rx-lm-quant-runtime-env:${CPU_ENV_VERSION}-cpu"]',
            "  args = { ENV_VERSION = CPU_ENV_VERSION }",
            "}",
            "",
        ]
    )
    lines.extend(
        [
            'target "release" {',
            '  context = "."',
            '  dockerfile = "docker/Dockerfile"',
            '  target = "artifacts"',
            '  platforms = ["linux/amd64"]',
            "  pull = false",
            "  args = {",
            "    ENV_VERSION = ENV_VERSION",
            "    RX_LM_QUANT_VERSION = VERSION",
            "    RX_LM_QUANT_DATE_TAG = IMAGE_TAG",
            "    SOURCE_REVISION = SOURCE_REVISION",
            "  }",
            "}",
            "",
        ]
    )
    for name in matrix["variants"]:
        lines.extend(
            [
                f'target "{name}" {{',
                f'  inherits = ["release", "variant-{name}"]',
                f'  output = ["type=local,dest=.release/artifacts/${{VERSION}}/${{ENV_VERSION}}/{name}"]',
                "  args = {",
                f'    BUILD_ENV_IMAGE = "${{BUILD_ENV_REPOSITORY}}:${{ENV_VERSION}}-{name}"',
                f'    RUNTIME_ENV_IMAGE = "${{RUNTIME_ENV_REPOSITORY}}:${{ENV_VERSION}}-{name}"',
                "  }",
                "}",
                "",
            ]
        )
    lines.extend(
        [
            'target "cpu" {',
            '  context = "."',
            '  dockerfile = "docker/Dockerfile.cpu"',
            '  target = "artifacts"',
            '  platforms = ["linux/amd64"]',
            "  pull = false",
            '  inherits = ["variant-cpu"]',
            '  output = ["type=local,dest=.release/artifacts/${VERSION}/${CPU_ENV_VERSION}/cpu"]',
            "  args = {",
            '    BUILD_ENV_IMAGE = "rx-lm-quant-build-env:${CPU_ENV_VERSION}-cpu"',
            '    RUNTIME_ENV_IMAGE = "rx-lm-quant-runtime-env:${CPU_ENV_VERSION}-cpu"',
            "    ENV_VERSION = CPU_ENV_VERSION",
            "    RX_LM_QUANT_VERSION = VERSION",
            "    RX_LM_QUANT_DATE_TAG = IMAGE_TAG",
            "    SOURCE_REVISION = SOURCE_REVISION",
            "  }",
            "}",
            "",
        ]
    )
    # Public environment builds use a neutral context prepared by common.py.
    text = "\n".join(lines) + "\n"
    text = re.sub(r'(?ms)^target "environment-(?:build|runtime)(?:-cu[0-9]+)?" \{.*?^\}\n?', '', text)
    text = re.sub(r'^    "environment-(?:build|runtime)-cu[0-9]+",\n', '', text, flags=re.MULTILINE)
    text = re.sub(r'(?ms)^target "environment-(?:build|runtime)-cpu" \{.*?^\}\n?', '', text)
    text = re.sub(r'^    "environment-(?:build|runtime)-cpu",\n', '', text, flags=re.MULTILINE)
    return text.rstrip() + "\n"


def generated_artifacts(matrix: Mapping[str, Any]) -> dict[Path, str]:
    outputs = {
        BAKE_PATH: render_bake(matrix),
        BUILD_LOCK: render_lock(matrix["build_packages"], "Python build tools."),
    }
    for name in matrix["variants"]:
        variant = matrix["variants"][name]
        outputs[variant_lock_path(matrix, name)] = render_lock(
            runtime_packages(matrix, name),
            f"Complete runtime environment for {name} / Python {variant['python_version']}.",
        )
    outputs[LOCK_DIR / "cpu-build.lock"] = render_lock(matrix["cpu_build_packages"], "CPU Python build tools.")
    cpu = matrix["cpu_variant"]
    outputs[variant_lock_path(matrix, "cpu")] = render_lock(
        runtime_packages(matrix, "cpu"),
        f"Complete runtime environment for cpu / Python {cpu['python_version']}.",
    )
    return outputs


def write_generated_artifacts(matrix: Mapping[str, Any]) -> None:
    for path, content in generated_artifacts(matrix).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.read_text(encoding="utf-8") == content:
            print(f"unchanged {path.relative_to(ROOT)}")
            continue
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


def check_generated_artifacts(matrix: Mapping[str, Any]) -> None:
    validate_project_compatibility(matrix)
    outputs = generated_artifacts(matrix)
    stale = [str(path.relative_to(ROOT)) for path, content in outputs.items() if not path.is_file() or path.read_text(encoding="utf-8") != content]
    unexpected = [str(path.relative_to(ROOT)) for path in LOCK_DIR.glob("*.lock") if path not in outputs]
    if stale:
        raise DependencyError("generated artifacts are stale: " + ", ".join(stale))
    if unexpected:
        raise DependencyError("unexpected lock files: " + ", ".join(sorted(unexpected)))
    print("dependency configuration check passed")


def _write_requirement_file(path: Path, packages: Mapping[str, str]) -> None:
    path.write_text("\n".join(f"{name}=={version}" for name, version in sorted(packages.items())) + "\n", encoding="utf-8")


def _pip_download(requirements: Path, output: Path, index_url: str, extra_index_urls: list[str] | None = None) -> None:
    command = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--dest",
        str(output),
        "--only-binary=:all:",
        "--no-deps",
        "--index-url",
        index_url,
    ]
    for url in extra_index_urls or []:
        command.extend(["--extra-index-url", url])
    command.extend(["-r", str(requirements)])
    subprocess.run(command, check=True)


def _load_wheelhouse_verifier() -> Any:
    spec = importlib.util.spec_from_file_location("rx_lm_quant_wheelhouse", WHEELHOUSE_VERIFIER)
    if spec is None or spec.loader is None:
        raise DependencyError(f"cannot load {WHEELHOUSE_VERIFIER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def download_wheelhouse(matrix: Mapping[str, Any], variant_name: str, output: Path) -> None:
    if variant_name != "cpu":
        raise DependencyError("GPU wheelhouse preparation is owned by scripts/environment/build.sh")
    variant = matrix["cpu_variant"] if variant_name == "cpu" else matrix["variants"][variant_name]
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{variant_name}-wheelhouse-", dir=output.parent) as temporary:
        staging = Path(temporary)
        common_requirements = staging / "common.txt"
        torch_requirements = staging / "torch.txt"
        _write_requirement_file(common_requirements, matrix["cpu_common_packages"] if variant_name == "cpu" else matrix["common_packages"])
        _write_requirement_file(torch_requirements, variant["torch"]["packages"])
        _pip_download(common_requirements, staging, "https://pypi.org/simple")
        _pip_download(
            torch_requirements,
            staging,
            variant["torch"]["index_url"],
            variant["torch"]["extra_index_urls"],
        )
        common_requirements.unlink()
        torch_requirements.unlink()
        lock_path = variant_lock_path(matrix, variant_name)
        _load_wheelhouse_verifier().verify(staging, [lock_path])
        wheels = sorted(staging.glob("*.whl"))
        (staging / "SHA256SUMS").write_text(
            "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in wheels),
            encoding="utf-8",
        )
        if output.exists():
            shutil.rmtree(output)
        shutil.copytree(staging, output)
    print(f"wrote verified wheelhouse: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("lock")
    subparsers.add_parser("check")
    download = subparsers.add_parser("download")
    download.add_argument("--variant", required=True)
    download.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        matrix = load_matrix()
        if args.command == "lock":
            validate_project_compatibility(matrix)
            write_generated_artifacts(matrix)
        elif args.command == "check":
            check_generated_artifacts(matrix)
        else:
            if args.variant != "cpu" and args.variant not in matrix["variants"]:
                raise DependencyError(f"unknown variant: {args.variant}")
            check_generated_artifacts(matrix)
            download_wheelhouse(matrix, args.variant, args.output)
    except (DependencyError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"dependency configuration error: {error}") from None


if __name__ == "__main__":
    main()
