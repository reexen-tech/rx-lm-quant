"""Tests for generated Docker dependency configuration."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dependencies = _load_module("rx_lm_quant_dependencies", ROOT / "scripts/dependencies.py")
wheelhouse = _load_module(
    "rx_lm_quant_wheelhouse",
    ROOT / "scripts/internal/verify_dependency_wheelhouse.py",
)


class DependencyConfigurationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix = dependencies.load_matrix()

    def test_project_ranges_accept_all_variants(self) -> None:
        dependencies.validate_project_compatibility(self.matrix)

    def test_project_metadata_declares_runtime_dependencies(self) -> None:
        _, requirements = dependencies.load_project_metadata()
        names = {
            dependencies.canonicalize_name(requirement.name)
            for requirement in requirements
        }
        self.assertEqual(
            {
                "accelerate",
                "datasets",
                "gguf",
                "protobuf",
                "pyyaml",
                "sentencepiece",
                "tqdm",
                "transformers",
            },
            names,
        )

    def test_project_version_is_semver(self) -> None:
        self.assertRegex(dependencies.load_project_version(), r"^[0-9]+\.[0-9]+\.[0-9]+$")

    def test_cpu_is_optional_in_bake_groups(self) -> None:
        bake = dependencies.render_bake(self.matrix)
        default_group = next(line for line in bake.splitlines() if line.startswith('group "default"'))
        all_group = next(line for line in bake.splitlines() if line.startswith('group "all"'))
        self.assertNotIn('"cpu"', default_group)
        self.assertIn('"cpu"', all_group)

    def test_sage_runtime_default_is_gpu_only(self) -> None:
        gpu_dockerfile = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
        cpu_dockerfile = (ROOT / "docker/Dockerfile.cpu").read_text(
            encoding="utf-8"
        )
        package_script = (ROOT / "scripts/package_native.sh").read_text(
            encoding="utf-8"
        )

        self.assertIn("FROM scratch AS artifacts", gpu_dockerfile)
        self.assertNotIn("LLAMA_REEX_SAGE_GROUP=64", gpu_dockerfile)
        self.assertNotIn("LLAMA_REEX_SAGE_A8W8=1", cpu_dockerfile)
        self.assertNotIn("LLAMA_REEX_SAGE_GROUP=64", cpu_dockerfile)
        cuda_branch, non_cuda_branch = package_script.rsplit(
            'if [[ "${ENABLE_CUDA}" == "1" ]]', 1
        )[1].split("else", 1)
        self.assertIn("-DREEX_SAGE_A8W8=ON", cuda_branch)
        self.assertIn("-DREEX_SAGE_A8W8=OFF", non_cuda_branch)

    def test_generated_artifacts_are_current(self) -> None:
        dependencies.check_generated_artifacts(self.matrix)

    def test_generated_artifacts_do_not_read_product_version(self) -> None:
        with patch.object(dependencies, "load_project_version", side_effect=AssertionError("read VERSION")):
            dependencies.check_generated_artifacts(self.matrix)

    def test_variant_locks_are_complete(self) -> None:
        for name in self.matrix["variants"]:
            expected = dependencies.runtime_packages(self.matrix, name)
            actual = wheelhouse.load_requirements([dependencies.variant_lock_path(self.matrix, name)])
            self.assertEqual(expected, actual)

    def test_build_lock_matches_manifest(self) -> None:
        actual = wheelhouse.load_requirements([dependencies.BUILD_LOCK])
        self.assertEqual(self.matrix["build_packages"], actual)

    def test_sm120_is_rejected_for_cuda_118(self) -> None:
        invalid = json.loads(dependencies.MATRIX_PATH.read_text(encoding="utf-8"))
        invalid["variants"]["cu118"]["cuda_architectures"].append("120")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "variants.json"
            path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaises(dependencies.DependencyError):
                dependencies.load_matrix(path)

    def test_environment_version_requires_fixed_month(self) -> None:
        for version in ("v1", "20261026", "202600", "202613", 202610):
            invalid = json.loads(dependencies.MATRIX_PATH.read_text(encoding="utf-8"))
            invalid["environment_version"] = version
            with self.subTest(version=version), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "variants.json"
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(dependencies.DependencyError, "YYYYMM"):
                    dependencies.load_matrix(path)


if __name__ == "__main__":
    unittest.main()
