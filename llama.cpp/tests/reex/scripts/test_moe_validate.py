#!/usr/bin/env python3

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("moe_validate.py")


def bf16_rne(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


class MoeValidateTest(unittest.TestCase):
    def test_accepts_sequential_bf16_expert_reduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layer = root / "case_00" / "layer_00"
            layer.mkdir(parents=True)
            (root / "run_metadata.json").write_text(
                json.dumps({"n_expert": 8, "n_expert_used": 8, "n_tokens": 1}),
                encoding="utf-8",
            )

            router = np.arange(8, dtype=np.int32).reshape(1, 8)
            weighted = bf16_rne(
                np.array([10.0] + [0.01] * 7, dtype=np.float32)
            ).reshape(1, 8, 1)
            reduced = weighted[:, 0].copy()
            for slot in range(1, weighted.shape[1]):
                reduced = bf16_rne(reduced + weighted[:, slot])

            np.save(layer / "router_expert_ids.npy", router)
            np.save(layer / "expert_outputs_unweighted.npy", weighted)
            np.save(layer / "expert_outputs_weighted.npy", weighted)
            np.save(layer / "moe_out.npy", reduced)
            token_map = {
                str(expert): [{"token_id": 0, "topk_slot": expert}]
                for expert in range(8)
            }
            (layer / "expert_token_map.json").write_text(
                json.dumps(token_map), encoding="utf-8"
            )

            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--root", str(root)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((root / "validation_report.json").read_text())
            reduction = report["cases"]["case_00"]["layer_00"][
                "weighted_sum_vs_moe_out"
            ]
            self.assertEqual(reduction["mode"], "sequential_bf16")
            self.assertEqual(reduction["max_abs_err"], 0.0)


if __name__ == "__main__":
    unittest.main()
