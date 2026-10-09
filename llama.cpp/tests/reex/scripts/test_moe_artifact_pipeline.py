#!/usr/bin/env python3
"""Regression tests for the public MoE validation and delivery commands."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import test_mmid_postprocess as reorder_fixture


SCRIPTS = Path(__file__).resolve().parent


class MoeArtifactPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "capture"
        self.case, _ = reorder_fixture.ExpertReorderPostprocessTest().make_case(self.root)
        self.layer = self.case / "layer_07"
        (self.root / "run_metadata.json").write_text(json.dumps(
            {"n_expert": 4, "n_tokens": 3, "n_expert_used": 2}
        ))
        self.command("mmid_postprocess.py", self.case, expected=0)
        # Provide the graph outputs required by the full validation command.
        weighted = np.zeros((3, 2, 3), dtype=np.float32)
        np.save(self.layer / "expert_outputs_unweighted.npy", weighted)
        np.save(self.layer / "expert_outputs_weighted.npy", weighted)
        np.save(self.layer / "moe_out.npy", weighted.sum(axis=1))
        self.validate(expected=0)

    def command(self, script, *args, expected=None):
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / script), *map(str, args)],
            text=True, capture_output=True,
        )
        if expected is not None:
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def validate(self, expected=None):
        return self.command("moe_validate.py", "--root", self.root,
                            "--require-reorder", expected=expected)

    def replace_outputs(self, updates):
        """Keep all copies and checksums consistent to isolate semantic checks."""
        path = self.layer / "expert_reorder_manifest.json"
        manifest = json.loads(path.read_text())
        with np.load(self.layer / "expert_reorder.npz") as bundle:
            arrays = {name: bundle[name] for name in bundle.files}
        arrays.update(updates)
        for name, values in updates.items():
            declared = self.layer / manifest["tensors"][name]["file"]
            np.save(declared, values)
            np.save(self.layer / (name + ".npy"), values)
            metadata = manifest["tensors"][name]
            metadata.update(shape=list(values.shape), dtype=str(values.dtype),
                            sha256=hashlib.sha256(declared.read_bytes()).hexdigest())
        np.savez(self.layer / "expert_reorder.npz", **arrays)
        path.write_text(json.dumps(manifest))

    def test_rejects_corrupt_declared_output(self):
        np.save(self.layer / "outputs/sorted_hidden_states.npy",
                np.zeros((6, 3), dtype=np.float32))
        result = self.validate(expected=1)
        self.assertIn("sorted_hidden_states checksum", result.stderr)

    def test_rejects_wrong_hidden_gather_with_consistent_checksums(self):
        self.replace_outputs({"sorted_hidden_states": np.zeros((6, 3), dtype=np.float32)})
        result = self.validate(expected=1)
        self.assertIn("sorted_hidden_states does not match dispatch gather", result.stderr)

    def test_rejects_nonstable_or_non_expert_major_dispatch(self):
        original = {name: np.load(self.layer / (name + ".npy")) for name in (
            "dispatch_indices", "sorted_expert_ids", "sorted_gate_weights", "sorted_hidden_states"
        )}
        for order in ([1, 0, 2, 3, 4, 5], [2, 0, 1, 3, 4, 5]):
            with self.subTest(order=order):
                self.replace_outputs({name: values[order] for name, values in original.items()})
                result = self.validate(expected=1)
                self.assertIn("stable expert-major", result.stderr)

    def test_rejects_float_dispatch_without_traceback(self):
        dispatch = np.load(self.layer / "dispatch_indices.npy").astype(np.float32)
        self.replace_outputs({"dispatch_indices": dispatch})
        result = self.validate(expected=1)
        self.assertIn("dispatch_indices must have dtype int32", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def assert_package(self, destination):
        manifest = json.loads((destination / "expert_reorder_manifest.json").read_text())
        self.assertTrue((destination / "README.md").is_file())
        self.assertTrue((destination / "validation_report.json").is_file())
        inventory = json.loads((destination / "delivery_manifest.json").read_text())
        for relative, metadata in inventory["files"].items():
            self.assertEqual(hashlib.sha256((destination / relative).read_bytes()).hexdigest(),
                             metadata["sha256"])
        for section in ("inputs", "tensors"):
            for metadata in manifest[section].values():
                self.assertTrue((destination / metadata["file"]).is_file())
        self.assertFalse((destination / "raw").exists())
        self.assertFalse((destination / "sorted_hidden_states.npy").exists())

    def test_single_layer_package_keeps_flat_layout(self):
        destination = Path(self.temp.name) / "delivery"
        self.command("package_moe_simulator_artifact.py", "--source-root", self.root,
                     "--output", destination, expected=0)
        self.assert_package(destination)
        self.assertFalse((destination / "case_00").exists())

    def test_multi_case_and_layer_delivery(self):
        second = self.case / "layer_08"
        shutil.copytree(self.layer, second)
        path = second / "expert_reorder_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["layer"] = 8
        path.write_text(json.dumps(manifest))
        shutil.copytree(self.case, self.root / "case_01")
        self.validate(expected=0)
        destination = Path(self.temp.name) / "delivery"
        self.command("package_moe_simulator_artifact.py", "--source-root", self.root,
                     "--output", destination, expected=0)
        for case in ("case_00", "case_01"):
            for layer in ("layer_07", "layer_08"):
                self.assert_package(destination / case / layer)
        self.assertTrue((destination / "README.md").is_file())
        # Re-running the pipeline must be able to replace its own delivery.
        self.command("package_moe_simulator_artifact.py", "--source-root", self.root,
                     "--output", destination, expected=0)

    def test_top4_preset_keeps_all_layers_and_allows_override(self):
        build = Path(self.temp.name) / "build"
        (build / "bin").mkdir(parents=True)
        dump = build / "bin/dump_moe_prefill"
        dump.write_text('#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(23)\n')
        dump.chmod(0o755)
        env = dict(os.environ, MODEL="/unused/model.gguf", BUILD_DIR=str(build))
        env.pop("LAYERS", None)
        for layers in (None, "7,8"):
            with self.subTest(layers=layers):
                if layers is not None:
                    env["LAYERS"] = layers
                result = subprocess.run(["bash", str(SCRIPTS / "run_tok4_4k.sh")],
                                        env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 23, result.stderr)
                args = json.loads(result.stdout)
                if layers is None:
                    self.assertNotIn("--layers", args)
                else:
                    self.assertEqual(args[args.index("--layers") + 1], layers)


if __name__ == "__main__":
    unittest.main()
