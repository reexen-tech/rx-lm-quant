"""Regression controls for rehashed malformed audio inputs and missing execution evidence."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from llm_quant.glmasr_nano.audio_logits.contract import digest, sha_file, target_identity, validate_reference
from llm_quant.glmasr_nano.audio_logits.metrics import compare, main
from test_glmasr_audio_logits import fixture, profile, write


@pytest.mark.parametrize("field,reason", [
    ("offset", "audio PCM window geometry"), ("samples", "audio PCM window geometry"),
    ("index", "audio PCM window geometry"), ("template", "typed prompt/template"),
    ("attention", "audio attention mask"), ("logit_steps", "audio logit steps"),
    ("shape", "audio front-end payload shape"), ("bytes", "audio front-end payload bytes"),
    ("payload_sha", "actual audio logits SHA differs"), ("payload_nan", "NaN/Inf"),
    ("actual_mask", "actual audio front-end valid mask differs"), ("cached_argmax", "actual HF raw greedy targets"),
])
def test_rehashed_reference_corruption_is_rejected(tmp_path, field, reason):
    hf, _, reference, _, selection = fixture(tmp_path)
    sample, folder = selection["samples"][0], hf / selection["samples"][0]["id"]
    validate_reference(reference, sample, profile(), folder)
    if field in ("offset", "samples", "index"):
        key = {"offset": "sample_offset", "samples": "valid_samples", "index": "index"}[field]
        reference["front_end"]["windows"][0][key] += 1
    elif field == "template": reference["input_ids"][-3] = 1
    elif field == "attention": reference["attention_mask"][0] = 0
    elif field == "logit_steps": reference["logit_steps"].pop()
    elif field == "shape": reference["front_end"]["input_mel_f32"]["shape"] = [1, 1, 1]
    elif field == "bytes": reference["front_end"]["input_mel_f32"]["bytes"] += 4
    elif field == "payload_sha": reference["front_end"]["input_mel_f32"]["sha256"] = "0" * 64
    elif field in ("payload_nan", "actual_mask", "cached_argmax"):
        descriptor = reference["cached_logits"] if field == "cached_argmax" else reference["front_end"][
            "input_features_mask" if field == "actual_mask" else "input_mel_f32"]
        path = Path(descriptor["path"])
        values = np.fromfile(path, dtype="<f4")
        if field == "payload_nan": values[0] = np.nan
        elif field == "actual_mask": values[0] = 0
        else: values[1] = 100
        path.write_bytes(values.tobytes())
        descriptor["sha256"] = sha_file(path)
    reference["target_identity_sha256"] = digest(target_identity(reference))
    with pytest.raises(ValueError, match=reason):
        validate_reference(reference, sample, profile(), folder)


@pytest.mark.parametrize("field,reason", [
    ("audio_calls", "HF audio encoder/projector/decoder execution evidence absent"),
    ("projector_calls", "HF audio encoder/projector/decoder execution evidence absent"),
    ("kv_dtype", "HF actual KV is not BF16"), ("kv_shape", "HF KV effective key positions"),
    ("parameter_dtype", "HF native BF16 parameters/attention/compute evidence differs"),
    ("native_audio", "actual native audio encoder/projector stage coverage differs"),
    ("native_placement", "ordinary decoder embedding placement evidence absent"),
    ("native_phase", "native independent audio phase"),
])
def test_metrics_reject_missing_actual_execution(tmp_path, field, reason):
    hf, native, reference, candidate, selection = fixture(tmp_path)
    baseline = compare(hf, native, hf, tmp_path / "baseline")
    assert baseline["teacher_distribution_complete"] and baseline["ordinary_execution_complete"]
    if field in ("audio_calls", "projector_calls", "kv_dtype", "kv_shape"):
        if field in ("audio_calls", "projector_calls"):
            reference["actual_calls"]["audio_tower" if field == "audio_calls" else "multi_modal_projector"] = 0
        elif field == "kv_dtype": reference["kv_layers_actual"][0]["key_dtype"] = "torch.float32"
        else: reference["kv_layers_actual"][0]["key_shape"][2] += 1
        write(hf / selection["samples"][0]["id"] / "reference.json", reference)
    elif field == "parameter_dtype":
        path = hf / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["runtime"]["actual_parameter_dtype"] = "torch.float32"
        write(path, manifest)
    else:
        ordinary = candidate["samples"][0]["generation"]
        if field == "native_audio": ordinary["audio_execution"]["stages"].pop()
        elif field == "native_placement": ordinary["embedding_placement"] = []
        else: ordinary["audio_execution"]["phase"] = "teacher"
        write(native / "manifest.json", candidate)
    with pytest.raises(ValueError, match=reason):
        compare(hf, native, hf, tmp_path / "rejected")
    failure = json.loads((tmp_path / "rejected/failure.json").read_bytes())
    assert failure["planned_samples"] == [selection["samples"][0]["id"]]


def test_truncated_ordinary_keeps_complete_teacher_denominator_and_fails_cli(tmp_path):
    hf, native, reference, candidate, selection = fixture(tmp_path)
    generation = candidate["samples"][0]["generation"]
    generation.update({"output_truncated": True, "stop_reason": "max_new_tokens"})
    write(native / "manifest.json", candidate)
    output = tmp_path / "distribution"
    assert main([str(hf), str(native), str(hf), str(output)]) == 1
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["teacher_distribution_complete"] is True
    assert summary["ordinary_execution_complete"] is False
    assert summary["scored_positions"] == len(reference["target_ids"])
    assert len((output / "positions.jsonl").read_text().splitlines()) == len(reference["target_ids"])
    assert summary["ordinary_coverage_issues"]["candidate"][0]["id"] == selection["samples"][0]["id"]
