"""Independent distributions and real CLI identity/shape rejection controls."""

import copy
from decimal import Decimal, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from llm_quant.logits_precision.metrics import (
    ContractError, compare, distribution_metrics, independent_kl, sha256_file, validate_dataset,
)


LLAMA_ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load(path):
    return json.loads(path.read_bytes())


def bind_chunk(chunk):
    chunk["input_ids_sha256"] = hashlib.sha256(np.asarray(chunk["input_ids"], dtype="<i4").tobytes()).hexdigest()
    score = {key: chunk[key] for key in ("input_ids", "score_positions", "target_ids")}
    chunk["score_identity_sha256"] = hashlib.sha256(json.dumps(score, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def decimal_kl(reference, candidate):
    with localcontext() as context:
        context.prec = 70
        a = [Decimal.from_float(float(value)) for value in reference]
        b = [Decimal.from_float(float(value)) for value in candidate]
        az, bz = sum(value.exp() for value in a), sum(value.exp() for value in b)
        p = [value.exp() / az for value in a]
        q = [value.exp() / bz for value in b]
        return float(sum(pv * (pv.ln() - qv.ln()) for pv, qv in zip(p, q)))


def fixture(root, *, vocabulary=4, chunks=2, context=4, start=1, end=3, mode="protocol_test", reference=None, candidate=None):
    source = {"schema": "reex.text-logits.input.v1", "mode": mode,
        "vocabulary": {"size": vocabulary, "sha256": hashlib.sha256(json.dumps([str(index) for index in range(vocabulary)]).encode()).hexdigest(),
            "algorithm": "sha256-json-utf8-token-id-order-v1"},
        "bos": {"policy": "preserve", "token_id": -1, "add_bos": False},
        "comparison_profile": {"profile_id": "synthetic-bulk-control", "execution": "bulk", "context_length": context,
            "chunk_count": chunks, "score_start": start, "score_end": end, "kv_type": "bf16", "flash_attention": False,
            "n_batch": context, "n_ubatch": context, "threads": 1, "lut": False, "bf16_pipeline": False, "sage": False}, "chunks": []}
    for index in range(chunks):
        ids = [(position + index) % vocabulary for position in range(context)]
        source["chunks"].append({"index": index, "raw_input_ids": list(ids), "input_ids": list(ids),
            "score_positions": list(range(start, end)), "target_ids": ids[start + 1:end + 1]})
        bind_chunk(source["chunks"][-1])
    input_path = root / "input.json"
    save(input_path, source)
    paths = []
    for label, values in (("reference", reference), ("candidate", candidate)):
        directory = root / label
        directory.mkdir()
        document = {"schema": "reex.text-logits-f32-output.v1", "dataset": {"path": str(input_path), "sha256": sha256_file(input_path)},
            "vocabulary": copy.deepcopy(source["vocabulary"]), "bos": copy.deepcopy(source["bos"]),
            "comparison_profile": copy.deepcopy(source["comparison_profile"]),
            "producer": {"name": label}, "model": {"name": label + "-different-model-allowed"}, "chunks": []}
        for index, chunk in enumerate(source["chunks"]):
            array = np.zeros((end - start, vocabulary), dtype="<f4") if values is None else np.array(values, dtype="<f4")
            if array.shape == (vocabulary,):
                array = np.tile(array, (end - start, 1))
            assert array.shape == (end - start, vocabulary)
            payload = directory / f"chunk-{index:02d}.f32"
            array.tofile(payload)
            document["chunks"].append({**copy.deepcopy(chunk), "logits": {"path": payload.name,
                "sha256": sha256_file(payload), "dtype": "float32-le", "shape": list(array.shape)}})
        path = directory / "manifest.json"
        save(path, document)
        paths.append(path)
    return input_path, paths[0], paths[1]


class LogitsDistributionTests(unittest.TestCase):
    def test_identical_raw_logits_zero_and_exact_tie_smallest_id(self):
        array = np.array([[2, 2, 1], [-1, 0, 1]], dtype="<f4")
        result = distribution_metrics(array, array.copy())
        np.testing.assert_array_equal(result["kl_nats"], [0, 0])
        np.testing.assert_array_equal(result["reference_top1_id"], [0, 2])
        np.testing.assert_array_equal(result["top1_equal"], [True, True])

    def test_known_distribution_against_high_precision_decimal(self):
        a = np.array([[0, 0], [0, 1]], dtype="<f4")
        b = np.array([[0, 1], [1, 0]], dtype="<f4")
        result = distribution_metrics(a, b)
        for index in range(2):
            self.assertAlmostEqual(result["kl_nats"][index], decimal_kl(a[index], b[index]), places=14)
        np.testing.assert_array_equal(result["top1_equal"], [False, False])

    def test_direction_is_reference_to_candidate(self):
        a, b = np.array([[0, 0]], dtype="<f4"), np.array([[0, 2]], dtype="<f4")
        forward = distribution_metrics(a, b)["kl_nats"][0]
        backward = distribution_metrics(b, a)["kl_nats"][0]
        self.assertAlmostEqual(forward, decimal_kl(a[0], b[0]), places=14)
        self.assertNotAlmostEqual(forward, backward, places=4)

    def test_global_shift_preserves_distribution(self):
        a = np.array([[1, 2, -3, 0]], dtype="<f4")
        result = distribution_metrics(a, a + np.float32(16))
        self.assertEqual(result["kl_nats"][0], 0)
        self.assertTrue(result["top1_equal"][0])

    def test_centered_formula_handles_large_finite_equal_logits(self):
        a = np.array([[3e38, 3e38]], dtype="<f4")
        result = distribution_metrics(a, a)
        self.assertEqual(result["reference_top1_probability"][0], .5)
        self.assertEqual(result["kl_nats"][0], 0)

    def test_near_tie_uses_original_f32_argmax_not_rebuilt_reference(self):
        a = np.array([[1, np.nextafter(np.float32(1), np.float32(2))]], dtype="<f4")
        b = np.array([[1, 1]], dtype="<f4")
        result = distribution_metrics(a, b)
        self.assertEqual(result["reference_top1_id"][0], 1)
        self.assertEqual(result["candidate_top1_id"][0], 0)
        self.assertFalse(result["top1_equal"][0])
        self.assertEqual(result["reference_top1_top2_logit_gap"][0], float(a[0, 1] - a[0, 0]))

    def test_probability_tail_below_legacy_cutoff_is_not_removed(self):
        a, b = np.array([[0, -20]], dtype="<f4"), np.array([[0, -21]], dtype="<f4")
        actual = distribution_metrics(a, b)["kl_nats"][0]
        expected = decimal_kl(a[0], b[0])
        self.assertGreater(actual, 0)
        self.assertAlmostEqual(actual, expected, delta=2e-16)
        self.assertAlmostEqual(independent_kl(a[0], b[0]), expected, delta=2e-16)
        p0, q0 = 1 / (1 + math.exp(-20)), 1 / (1 + math.exp(-21))
        legacy_filtered = p0 * (math.log(p0) - math.log(q0))
        self.assertNotAlmostEqual(actual, legacy_filtered, delta=1e-10)

    def test_invalid_dtype_shape_and_nonfinite_are_errors(self):
        good = np.array([[0, 1]], dtype="<f4")
        controls = [(good.astype(np.float16), good), (good.reshape(-1), good),
                    (good[:, :1], good[:, :1]), (np.array([[0, np.nan]], dtype="<f4"), good),
                    (good, np.array([[np.inf, 0]], dtype="<f4"))]
        for a, b in controls:
            with self.subTest(shape=a.shape, dtype=str(a.dtype)):
                with self.assertRaises(ContractError):
                    distribution_metrics(a, b)


class LogitsManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, reference, candidate, output, *extra):
        environment = dict(os.environ, PYTHONPATH=str(LLAMA_ROOT), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-m", "llm_quant.logits_precision.metrics", str(reference), str(candidate), str(output), *extra],
            cwd=LLAMA_ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_real_cli_legal_pair_preserves_different_models_and_all_positions(self):
        source, a, b = fixture(self.root, reference=[0, 1, 2, 3], candidate=[0, 2, 1, 3])
        result = self.run_cli(a, b, self.root / "score", "--dataset", str(source), "--rows-per-batch", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = load(self.root / "score/summary.json")
        self.assertEqual(summary["scored_positions"], 4)
        self.assertEqual(summary["same_top1"], 4)
        self.assertEqual(summary["different_top1"], 0)
        self.assertFalse(summary["formal_text32_complete"])
        self.assertEqual(summary["quality_threshold_status"], "UNSPECIFIED_NOT_EVALUATED")
        self.assertEqual(len((self.root / "score/positions.jsonl").read_text().splitlines()), 4)
        self.assertEqual(len(load(self.root / "score/chunks.json")), 2)
        self.assertEqual(summary["mean_kl_nats"], summary["sum_kl_nats"] / 4)

    def test_all_mismatches_with_probabilities_and_reference_margin_saved(self):
        _, a, b = fixture(self.root, reference=[0, 2, 1, 0], candidate=[3, 2, 1, 0])
        summary = compare(a, b, self.root / "score")
        self.assertEqual(summary["different_top1"], 4)
        rows = [json.loads(line) for line in (self.root / "score/mismatches.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual((row["reference_top1_id"], row["candidate_top1_id"]), (1, 0))
            self.assertEqual(row["target_position"], row["logit_position"] + 1)
            self.assertGreater(row["reference_top1_probability"], 0)
            self.assertGreater(row["candidate_top1_probability"], 0)
            self.assertEqual(row["reference_top1_top2_logit_gap"], 1)

    def test_actual_negative_f64_reduction_is_preserved_and_independently_recomputed(self):
        a = [-2.026845550062717e-06, 1.8596241488921805e-06, 5.90568106417777e-07, -4.7184451545945194e-07]
        b = [-2.0296647562645376e-06, 1.8606789353725617e-06, 5.974928285468195e-07, -4.7245427481357183e-07]
        _, reference, candidate = fixture(self.root, reference=a, candidate=b)
        summary = compare(reference, candidate, self.root / "score")
        self.assertEqual(summary["negative_kl_positions"], 4)
        self.assertLess(summary["mean_kl_nats"], 0)
        self.assertFalse(summary["negative_kl_clipping"])
        records = [json.loads(line) for line in (self.root / "score/negative-kl.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 4)
        expected_raw = distribution_metrics(np.array([a], dtype="<f4"), np.array([b], dtype="<f4"))["kl_nats"][0]
        for record in records:
            self.assertEqual(record["kl_nats"], expected_raw)
            self.assertIn("independent_kl_nats", record)
            self.assertAlmostEqual(record["independent_kl_nats"], decimal_kl(np.array(a, dtype="<f4"), np.array(b, dtype="<f4")), delta=4e-16)

    def test_synthetic_32_by4096_has65504_rows_but_is_not_formal_measurement(self):
        _, a, b = fixture(self.root, vocabulary=2, chunks=32, context=4096, start=2048, end=4095)
        summary = compare(a, b, self.root / "score", rows_per_batch=128)
        self.assertEqual(summary["scored_positions"], 65504)
        self.assertEqual(summary["input_window_positions"], 131072)
        self.assertEqual(summary["same_top1"], 65504)
        self.assertFalse(summary["formal_text32_complete"])

    def test_real_cli_rejects_identity_shape_mask_payload_and_nonfinite_changes(self):
        controls = {
            "vocabulary_order": lambda d: d["vocabulary"].update(sha256="1" * 64),
            "profile": lambda d: d["comparison_profile"].update(kv_type="f16"),
            "missing_chunk": lambda d: d["chunks"].pop(),
            "duplicate_chunk": lambda d: d["chunks"][1].update(index=0),
            "wrong_input_id": lambda d: d["chunks"][0]["input_ids"].__setitem__(2, 3),
            "wrong_raw_id": lambda d: d["chunks"][0]["raw_input_ids"].__setitem__(2, 3),
            "wrong_mask": lambda d: d["chunks"][0].update(score_positions=[0, 1]),
            "wrong_target": lambda d: d["chunks"][0]["target_ids"].__setitem__(0, 0),
            "wrong_shape": lambda d: d["chunks"][0]["logits"].update(shape=[2, 3]),
            "wrong_dtype": lambda d: d["chunks"][0]["logits"].update(dtype="uint16"),
            "wrong_payload_sha": lambda d: d["chunks"][0]["logits"].update(sha256="a" * 64),
            "same_payload_alias": lambda d: d["chunks"][1]["logits"].update(path="chunk-00.f32"),
            "wrong_dataset_sha": lambda d: d["dataset"].update(sha256="b" * 64),
        }
        for name, mutation in controls.items():
            with self.subTest(control=name):
                directory = self.root / name
                directory.mkdir()
                _, a, b = fixture(directory)
                document = load(b)
                mutation(document)
                save(b, document)
                output = directory / "score"
                result = self.run_cli(a, b, output)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertTrue((output / "failure.json").is_file())
                self.assertFalse((output / "summary.json").exists())
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(nonfinite=str(value)):
                directory = self.root / str(value)
                directory.mkdir()
                _, a, b = fixture(directory)
                document = load(b)
                payload = b.parent / document["chunks"][0]["logits"]["path"]
                data = np.zeros((2, 4), dtype="<f4")
                data[1, 3] = value
                data.tofile(payload)
                document["chunks"][0]["logits"]["sha256"] = sha256_file(payload)
                save(b, document)
                result = self.run_cli(a, b, directory / "score")
                self.assertEqual(result.returncode, 1)
                self.assertIn("NaN or Inf", result.stderr)

    def test_formal_protocol_cannot_shrink_to31_chunks(self):
        source, a, b = fixture(self.root, vocabulary=2, chunks=31, context=4096, start=2048, end=4095, mode="formal_text32")
        document = load(source)
        document["comparison_profile"]["chunk_count"] = 32
        save(source, document)
        for path in (a, b):
            manifest = load(path)
            manifest["dataset"]["sha256"] = sha256_file(source)
            manifest["comparison_profile"]["chunk_count"] = 32
            save(path, manifest)
        result = self.run_cli(a, b, self.root / "score")
        self.assertEqual(result.returncode, 1)
        self.assertIn("INCOMPLETE", result.stderr)

    def test_truncated_or_extra_payload_never_changes_denominator(self):
        for suffix in ("short", "extra"):
            with self.subTest(kind=suffix):
                directory = self.root / suffix
                directory.mkdir()
                _, a, b = fixture(directory)
                document = load(b)
                payload = b.parent / document["chunks"][0]["logits"]["path"]
                original = payload.read_bytes()
                payload.write_bytes(original[:-1] if suffix == "short" else original + b"\0")
                document["chunks"][0]["logits"]["sha256"] = sha256_file(payload)
                save(b, document)
                result = self.run_cli(a, b, directory / "score")
                self.assertEqual(result.returncode, 1)
                self.assertIn("payload bytes", result.stderr)
                self.assertFalse((directory / "score/summary.json").exists())

    def test_explicit_dataset_relocation_requires_exact_original_content(self):
        source, a, b = fixture(self.root)
        for path in (a, b):
            document = load(path)
            document["dataset"]["path"] = "/nonexistent/container/input.json"
            save(path, document)
        result = self.run_cli(a, b, self.root / "score", "--dataset", str(source))
        self.assertEqual(result.returncode, 0, result.stderr)
        source.write_text(source.read_text() + "\n")
        result = self.run_cli(a, b, self.root / "bad-score", "--dataset", str(source))
        self.assertEqual(result.returncode, 1)
        self.assertIn("SHA", result.stderr)

    def test_bos_change_is_validated_against_raw_ids(self):
        source, a, b = fixture(self.root)
        document = load(source)
        document["bos"] = {"policy": "replace_first", "token_id": 3, "add_bos": True}
        for chunk in document["chunks"]:
            chunk["input_ids"][0] = 3
            bind_chunk(chunk)
        validate_dataset(document)
        document["chunks"][0]["input_ids"][1] = 3
        with self.assertRaisesRegex(ContractError, "BOS/input"):
            validate_dataset(document)

    def test_missing_or_invalid_common_profile_bos_algorithm_and_chunk_hash_rejected(self):
        source, _, _ = fixture(self.root)
        original = load(source)
        controls = {
            "vocabulary_algorithm": lambda d: d["vocabulary"].update(algorithm="unknown"),
            "missing_threads": lambda d: d["comparison_profile"].pop("threads"),
            "float_threads": lambda d: d["comparison_profile"].update(threads=1.0),
            "missing_lut": lambda d: d["comparison_profile"].pop("lut"),
            "string_bf16": lambda d: d["comparison_profile"].update(bf16_pipeline="false"),
            "sage_on": lambda d: d["comparison_profile"].update(sage=True),
            "unknown_kv": lambda d: d["comparison_profile"].update(kv_type="q8"),
            "fa_on": lambda d: d["comparison_profile"].update(flash_attention=True),
            "small_batch": lambda d: d["comparison_profile"].update(n_batch=3),
            "large_ubatch": lambda d: d["comparison_profile"].update(n_ubatch=5),
            "missing_add_bos": lambda d: d["bos"].pop("add_bos"),
            "replace_without_add": lambda d: d["bos"].update(policy="replace_first", token_id=1),
            "missing_ids_sha": lambda d: d["chunks"][0].pop("input_ids_sha256"),
            "wrong_ids_sha": lambda d: d["chunks"][0].update(input_ids_sha256="0" * 64),
            "wrong_score_sha": lambda d: d["chunks"][0].update(score_identity_sha256="0" * 64),
            "wrong_offset": lambda d: d["chunks"][0].update(token_offset_begin=1, token_offset_end=4),
        }
        for name, mutate in controls.items():
            with self.subTest(control=name):
                document = copy.deepcopy(original)
                mutate(document)
                with self.assertRaises(ContractError):
                    validate_dataset(document)

    def test_json_duplicate_key_is_rejected_by_real_cli(self):
        _, a, b = fixture(self.root)
        b.write_text('{"schema":"one","schema":"two"}\n')
        result = self.run_cli(a, b, self.root / "score")
        self.assertEqual(result.returncode, 1)
        self.assertIn("duplicate JSON key", result.stderr)

    def test_existing_output_is_not_overwritten(self):
        _, a, b = fixture(self.root)
        output = self.root / "score"
        output.mkdir()
        marker = output / "existing.txt"
        marker.write_text("preserved")
        result = self.run_cli(a, b, output)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(marker.read_text(), "preserved")
        self.assertFalse((output / "failure.json").exists())


if __name__ == "__main__":
    unittest.main()
