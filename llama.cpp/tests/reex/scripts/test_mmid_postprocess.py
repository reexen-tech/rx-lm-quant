#!/usr/bin/env python3

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("mmid_postprocess.py")


class ExpertReorderPostprocessTest(unittest.TestCase):
    def make_case(self, root: Path, dispatch=None) -> tuple[Path, dict[str, np.ndarray]]:
        case_dir = root / "case_00"
        mmid_dir = case_dir / "mmid_raw"
        raw_dir = case_dir / "raw"
        mmid_dir.mkdir(parents=True)
        raw_dir.mkdir()

        router = np.array([[2, 0], [1, 3], [0, 2]], dtype=np.int32)
        if dispatch is None:
            dispatch = np.array([1, 4, 2, 0, 5, 3], dtype=np.int32)
        counts = np.array([2, 1, 2, 1], dtype=np.int32)
        offsets = np.array([0, 2, 3, 5, 6], dtype=np.int32)
        hidden = np.array(
            [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0], [30.0, 31.0, 32.0]],
            dtype=np.float32,
        )
        sorted_hidden = hidden[dispatch // router.shape[1]]

        base = mmid_dir / "ffn_moe_up-7"
        meta = {
            "format_version": 2,
            "name": "ffn_moe_up-7",
            "layer": 7,
            "n_experts": 4,
            "n_tokens": 3,
            "n_expert_used": 2,
            "hidden_size": 3,
            "hidden_type": "f32",
        }
        (Path(str(base) + ".mmid.json")).write_text(json.dumps(meta), encoding="utf-8")
        router.tofile(str(base) + ".router.bin")
        dispatch.tofile(str(base) + ".dispatch_indices.bin")
        counts.tofile(str(base) + ".expert_counts.bin")
        offsets.tofile(str(base) + ".expert_offsets.bin")
        hidden.tofile(str(base) + ".hidden_states.bin")
        sorted_hidden.tofile(str(base) + ".sorted_hidden_states.bin")

        # Legacy aliases keep the fixture readable by the pre-v2 script so this
        # test fails on the missing final schema, not on fixture discovery.
        dispatch.tofile(str(base) + ".ids_dst.bin")
        offsets.tofile(str(base) + ".expert_bounds.bin")

        weights = np.array([[0.6, 0.4], [0.7, 0.3], [0.8, 0.2]], dtype=np.float32)
        weights.tofile(raw_dir / "ffn_moe_weights_norm-7.bin")
        sidecar = {
            "name": "ffn_moe_weights_norm-7",
            "base": "ffn_moe_weights_norm",
            "layer": 7,
            "ggml_type": "f32",
            "type_size": 4,
            "ne": [2, 3, 1, 1],
            "layout": "logical_contiguous",
        }
        (raw_dir / "ffn_moe_weights_norm-7.json").write_text(
            json.dumps(sidecar), encoding="utf-8"
        )

        expected = {
            "expert_counts": counts,
            "expert_offsets": offsets,
            "sorted_expert_ids": router.reshape(-1)[dispatch],
            "dispatch_indices": dispatch,
            "sorted_gate_weights": weights.reshape(-1)[dispatch],
            "sorted_hidden_states": sorted_hidden,
        }
        return case_dir, expected

    def run_postprocess(self, case_dir: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(case_dir)],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_exports_six_field_reorder_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            case_dir, expected = self.make_case(Path(tmp))
            result = self.run_postprocess(case_dir)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            layer_dir = case_dir / "layer_07"
            with np.load(layer_dir / "expert_reorder.npz") as product:
                self.assertEqual(set(product.files), set(expected))
                for name, value in expected.items():
                    np.testing.assert_array_equal(product[name], value)
                    np.testing.assert_array_equal(np.load(layer_dir / f"{name}.npy"), value)

            manifest = json.loads(
                (layer_dir / "expert_reorder_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(set(manifest["tensors"]), set(expected))
            self.assertEqual(manifest["validation"]["status"], "passed")
            self.assertEqual(set(manifest["inputs"]), {"expert_ids", "gate_weights", "hidden_states"})
            self.assertEqual(
                manifest["dimensions"],
                {"T": 3, "D": 3, "K": 2, "E": 4, "T_times_K": 6},
            )
            self.assertEqual(
                manifest["inputs"]["hidden_states"]["shape_expression"],
                "[T, D] = [3, 3]",
            )
            self.assertEqual(
                manifest["tensors"]["sorted_hidden_states"]["shape_expression"],
                "[T * K, D] = [3 * 2, 3] = [6, 3]",
            )
            self.assertTrue(
                manifest["inputs"]["hidden_states"]["file"].startswith("inputs/")
            )
            self.assertTrue(
                manifest["tensors"]["sorted_hidden_states"]["file"].startswith("outputs/")
            )
            self.assertEqual(
                manifest["operators"]["operator_1_expert_sort"]["inputs"],
                ["expert_ids"],
            )
            self.assertIn(
                "hidden_states",
                manifest["operators"]["operator_2_payload_gather"]["inputs"],
            )
            contract = manifest["interface_contract"]
            self.assertEqual(contract["index_base"]["expert_id"], 0)
            self.assertEqual(contract["source_layout"]["order"], "token_major")
            self.assertEqual(
                contract["source_layout"]["flat_index"],
                "token_id * topk + topk_slot",
            )
            self.assertTrue(contract["sorting"]["stable"])
            self.assertEqual(
                contract["dispatch_indices"]["direction"],
                "sorted_row_to_source_flat_index",
            )
            self.assertEqual(
                contract["expert_offsets"]["shape"], "n_experts + 1"
            )
            self.assertEqual(contract["gate_weights"]["output_dtype"], "float32")
            self.assertEqual(contract["gate_weights"]["operation"], "gather_only")

    def test_rejects_corrupt_dispatch_without_publishing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_dispatch = np.array([1, 4, 2, 0, 5, 5], dtype=np.int32)
            case_dir, _ = self.make_case(Path(tmp), dispatch=bad_dispatch)
            result = self.run_postprocess(case_dir)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("VALIDATION FAILED", result.stdout + result.stderr)
            layer_dir = case_dir / "layer_07"
            self.assertFalse((layer_dir / "expert_reorder.npz").exists())
            self.assertFalse((layer_dir / "router_expert_ids.npy").exists())

    def test_builds_reorder_from_graph_dump_without_backend_mmid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "case_00"
            layer_dir = case_dir / "layer_07"
            layer_dir.mkdir(parents=True)
            (case_dir / "mmid_raw").mkdir()
            (root / "run_metadata.json").write_text(
                json.dumps({"n_expert": 4, "n_tokens": 3, "n_expert_used": 2}),
                encoding="utf-8",
            )

            router = np.array([[2, 0], [1, 3], [0, 2]], dtype=np.int32)
            weights = np.array([[0.6, 0.4], [0.7, 0.3], [0.8, 0.2]], dtype=np.float32)
            hidden = np.array(
                [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0], [30.0, 31.0, 32.0]],
                dtype=np.float32,
            )
            dispatch = np.argsort(router.reshape(-1), kind="stable").astype(np.int32)
            np.save(layer_dir / "router_expert_ids.npy", router)
            np.save(layer_dir / "router_expert_weights.npy", weights)
            np.save(layer_dir / "moe_hidden_states.npy", hidden)

            # BF16 gate/up can bypass the sorted fallback while down still
            # reaches it. The backend capture then has routing but no input
            # hidden states and must be completed by the graph capture.
            counts = np.bincount(router.reshape(-1), minlength=4).astype(np.int32)
            offsets = np.concatenate(
                (np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32))
            )
            base = case_dir / "mmid_raw" / "ffn_moe_down-7"
            Path(str(base) + ".mmid.json").write_text(
                json.dumps(
                    {
                        "format_version": 2,
                        "name": "ffn_moe_down-7",
                        "layer": 7,
                        "n_experts": 4,
                        "n_tokens": 3,
                        "n_expert_used": 2,
                        "hidden_size": 0,
                        "hidden_type": "none",
                    }
                ),
                encoding="utf-8",
            )
            router.tofile(str(base) + ".router.bin")
            dispatch.tofile(str(base) + ".dispatch_indices.bin")
            counts.tofile(str(base) + ".expert_counts.bin")
            offsets.tofile(str(base) + ".expert_offsets.bin")

            result = self.run_postprocess(case_dir)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with np.load(layer_dir / "expert_reorder.npz") as product:
                np.testing.assert_array_equal(product["dispatch_indices"], dispatch)
                np.testing.assert_array_equal(
                    product["sorted_expert_ids"], router.reshape(-1)[dispatch]
                )
                np.testing.assert_array_equal(
                    product["sorted_gate_weights"], weights.reshape(-1)[dispatch]
                )
                np.testing.assert_array_equal(
                    product["sorted_hidden_states"], hidden[dispatch // router.shape[1]]
                )


if __name__ == "__main__":
    unittest.main()
