"""Real CLI invariants for the variable-length, complete audio target contract."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from llm_quant.glmasr_nano.audio_logits.contract import (
    OUTPUT_SCHEMA, REFERENCE_SCHEMA, VOCABULARY, digest, identity, read_json,
    sha_file, target_identity, validate_profile, validate_reference, validate_selection,
)
from llm_quant.glmasr_nano.audio_logits.metrics import compare


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, allow_nan=False))


def profile():
    return {"profile_id": "audio-serving-structure-bf16kv-v1", "execution": "serving",
        "context_length": 8192, "max_new_tokens": 500, "n_batch": 512, "n_ubatch": 512,
        "threads": 4, "kv_type": "bf16", "flash_attention": False, "lut": False,
        "bf16_pipeline": False, "sage": False, "tf32": False, "cuda_graphs": False,
        "a16w4": False, "psum_bits": None}


def payload(folder, name, values):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    array = np.asarray(values, dtype="<f4")
    path.write_bytes(array.tobytes())
    return {"path": str(path.resolve()), "shape": list(array.shape), "bytes": array.nbytes,
            "sha256": sha_file(path), "dtype": "float32-le"}


def fixture(root):
    hf, native = root / "hf", root / "native"
    name = "fixture-real-cli-no-inference"
    hf_sample, native_sample = hf / name, native / name
    hf_sample.mkdir(parents=True)
    native_sample.mkdir(parents=True)
    pcm = root / "sample.f32"
    pcm.write_bytes(np.zeros(6400, dtype="<f4").tobytes())
    sample = {"id": name, "split": "development", "language": "en", "reference": "test",
        "samples": 6400, "sampling_rate": 16000, "channels": 1, "pcm_f32": str(pcm.resolve()), "pcm_sha256": sha_file(pcm)}
    selection = {"mode": "dev", "samples": [sample]}
    write(root / "selection.json", selection)
    write(root / "profile.json", profile())
    selected = {"schema": "reex.audio-logits-selected.v1", "mode": "dev", "samples": [sample],
        "comparison_profile": profile(), "vocabulary": VOCABULARY}
    write(hf / "selected-inputs.json", selected)
    front_payload = payload(hf_sample, "front.f32", np.zeros((1, 128, 3000), dtype="<f4"))
    mask = np.zeros((1, 3000), dtype="<f4")
    mask[:, :40] = 1
    mask_payload = payload(hf_sample, "mask.f32", mask)
    ids = [59253, 10, 59261, *([59260] * 5), 59262, 59253, 10, 14215, 1700, 8091, 643, 14812, 1636, 2815, 59254, 10]
    targets = [3, 4, 59253]
    rows = [{"step": i, "prefix_length": i, "prediction_position": len(ids) + i - 1,
             "target_position": len(ids) + i, "target_id": target,
             "part": "eog" if i == len(targets) - 1 else "body", "score": True}
            for i, target in enumerate(targets)]
    values = np.zeros((len(targets), VOCABULARY["size"]), dtype="<f4")
    for i, target in enumerate(targets):
        values[i, target] = 1
    reference = {"schema": REFERENCE_SCHEMA, "id": name, "pcm_sha256": sample["pcm_sha256"], "samples": 6400,
        "input_ids": ids, "prompt_length": len(ids), "target_ids": targets, "teacher_prefix": targets[:-1],
        "score_mask": [1] * len(targets), "rows": rows, "audio_positions": list(range(3, 8)),
        "attention_mask": [1] * len(ids), "logit_steps": list(range(len(targets))),
        "cached_argmax_ids": targets,
        "comparison_profile": profile(), "vocabulary": VOCABULARY, "prefix_source_truncated": False,
        "input_truncated": False, "front_end": {"input_mel_f32": front_payload,
            "input_mel_bf16_as_f32": front_payload, "input_features_mask": mask_payload,
            "windows": [{"index": 0, "sample_offset": 0, "valid_samples": 6400,
                         "valid_mel_frames": 40, "valid_projector_frames": 5}]},
        "cached_logits": payload(hf_sample, "logits.f32", values),
        "actual_calls": {"audio_tower": 1, "multi_modal_projector": 1, "language_model": len(targets)},
        "kv_dtype_actual": "torch.bfloat16", "kv_layers_actual": [{"layer": i,
            "key_dtype": "torch.bfloat16", "value_dtype": "torch.bfloat16",
            "key_shape": [1, 4, len(ids) + len(targets) - 1, 128],
            "value_shape": [1, 4, len(ids) + len(targets) - 1, 128]} for i in range(28)],
        "stage_dtype_observations": [
            {"module": "audio_tower", "inputs": [{"dtype": "torch.bfloat16", "shape": [1, 128, 3000]}],
             "outputs": {"last_hidden_state": {"dtype": "torch.bfloat16", "shape": [1, 1500, 1280]}}},
            {"module": "multi_modal_projector", "inputs": [{"dtype": "torch.bfloat16", "shape": [1, 375, 5120]}],
             "outputs": {"dtype": "torch.bfloat16", "shape": [1, 375, 2048]}},
            {"module": "language_model", "inputs": [], "outputs": {"logits": {"dtype": "torch.bfloat16", "shape": [1, 1, 59264]}}}],
        "embedding_placement": {"audio_positions": list(range(3, 8)), "shape": [1, len(ids), 2048],
            "decoder_input_embeddings": payload(hf_sample, "decoder-embedding.f32", np.zeros((1, len(ids), 2048))),
            "projector_output": payload(hf_sample, "projector.f32", np.zeros((1, 375, 2048)))}}
    reference["target_identity_sha256"] = digest(target_identity(reference))
    write(hf_sample / "reference.json", reference)
    hf_manifest = {"schema": OUTPUT_SCHEMA, "kind": "hf", "vocabulary": VOCABULARY,
        "comparison_profile": profile(), "samples": [{"id": name, "status": "completed",
            "actual_calls": reference["actual_calls"]}],
        "producer": {"float32_compute_promotion": False}, "runtime": {"actual_parameter_dtype": "torch.bfloat16",
            "attention_audio": "eager", "attention_text": "eager"}}
    write(hf / "manifest.json", hf_manifest)
    stages = []
    for stage_name, shape in (("glmasr_input_mel", (128, 3000)), ("glmasr_encoder_norm", (1500, 1280)),
                              ("projected", (375, 2048))):
        descriptor = payload(native_sample, stage_name + ".f32", np.zeros(shape))
        descriptor["tensor"] = {"name": stage_name, "dtype": "f32", "op": "CPY",
            "ne": [shape[1], shape[0], 1, 1], "nbytes": descriptor["bytes"]}
        stages.append(descriptor)
    evidence = {"id": name, "stages": stages, "q64_stats": {"synchronized": True, "fallbacks": 0}}
    def embedding_rows(ordinary):
        result = []
        for index, count in enumerate([len(ids)] if ordinary else [len(ids), *([1] * (len(targets) - 1))]):
            descriptor = payload(native_sample, ("ordinary-" if ordinary else "teacher-") + "embedding-" + str(index) + ".f32",
                                 np.zeros((count, 2048)))
            start = 0 if index == 0 else len(ids) + index - 1
            descriptor.update({"checkpoint": "input_embedding", "status": "captured", "source_dtype": "f32",
                "phase": "ordinary-prefill" if ordinary else ("prefill" if index == 0 else "teacher-prefix-" + str(index)),
                "batch_start_position": start, "batch_input_rows": count,
                "row_positions": "all contiguous input positions from batch_start_position",
                "tensor": {"name": "embd", "dtype": "f32", "ne": [2048, count, 1, 1]}})
            result.append(descriptor)
        return result
    teacher = {key: reference[key] for key in ("teacher_prefix", "target_ids", "score_mask", "rows",
        "target_identity_sha256", "vocabulary", "comparison_profile")}
    teacher_evidence = copy.deepcopy(evidence)
    teacher_evidence.update({"phase": "teacher", "text_operations_included": False})
    evidence.update({"phase": "ordinary", "text_operations_included": False})
    teacher.update({"kv_type_requested": "bf16", "actual_context": 8192, "audio_execution": teacher_evidence,
                    "embedding_placement": embedding_rows(False),
                    "logits": payload(native_sample, "logits.f32", values)})
    candidate = {"backend": "gpu", "runtime": {"teacher_only": False}, "audio_logits": {"schema": OUTPUT_SCHEMA,
        "kind": "native", "comparison_profile": profile(), "vocabulary": VOCABULARY,
        "hf_selected_inputs_sha256": sha_file(hf / "selected-inputs.json")},
        "samples": [{"id": name, "status": "completed", "source": sample, "input_ids": ids,
            "pcm_sha256": sample["pcm_sha256"], "input_truncated": False, "generation": {"audio_execution": evidence,
                "embedding_placement": embedding_rows(True), "output_truncated": False, "stop_reason": "eog"},
            "teacher_forced": teacher}]}
    candidate = copy.deepcopy(candidate)
    write(native / "manifest.json", candidate)
    return hf, native, reference, candidate, selection


def metric_cli(hf, native, output):
    command = [sys.executable, "-m", "llm_quant.glmasr_nano.audio_logits.metrics",
        str(hf), str(native), str(hf), str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    write(output.parent / "metrics-cli-observation.json", {"argv": command, "exit_code": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr, "synthetic_fixture_no_model_execution": True})
    return result


def test_complete_variable_audio_rows_micro_and_eog(tmp_path):
    hf, native, reference, candidate, selection = fixture(tmp_path)
    validate_selection(selection)
    validate_profile(profile())
    validate_reference(reference, selection["samples"][0], profile())
    result = metric_cli(hf, native, tmp_path / "metrics")
    assert result.returncode == 0, result.stderr
    summary = read_json(tmp_path / "metrics/summary.json")
    assert summary["scored_positions"] == summary["same_top1"] == 3
    assert summary["mean_kl_nats"] == 0
    groups = read_json(tmp_path / "metrics/groups.json")
    assert groups["part:body"]["scored_positions"] == 2
    assert groups["part:eog"]["scored_positions"] == 1
    rows = [json.loads(line) for line in (tmp_path / "metrics/positions.jsonl").read_text().splitlines()]
    assert [row["prediction_position"] for row in rows] == [len(reference["input_ids"]) - 1 + i for i in range(3)]
    assert [row["target_position"] for row in rows] == [len(reference["input_ids"]) + i for i in range(3)]
    assert rows[-1]["target_id"] == 59253


@pytest.mark.parametrize("case,marker", [
    ("missing_sample", "missing/extra audio samples"), ("extra_sample", "missing/extra audio samples"),
    ("wrong_pcm", "native actual PCM"), ("wrong_prompt", "complete prompt/template/audio span"),
    ("wrong_prefix", "native teacher teacher_prefix"), ("wrong_target", "native teacher target_ids"),
    ("wrong_position", "native teacher rows"), ("wrong_mask", "native teacher score_mask"),
    ("wrong_vocabulary", "output audio vocabulary order"), ("wrong_profile", "output audio profile"),
    ("missing_row", "logits shape/vocabulary"), ("extra_row", "logits shape/vocabulary"),
    ("truncated_bytes", "truncated or extra audio logits payload bytes"),
    ("missing_audio", "stage coverage differs"), ("bad_fallback", "have fallbacks"),
    ("unsynchronized", "unsynchronized"), ("wrong_selection_identity", "selection identity differs"),
    ("failed_attempt", "sample execution failed"), ("input_truncated", "input was truncated"),
    ("teacher_only", "ordinary encoder/projector/greedy execution is required"),
    ("late_nan", "NaN or Inf in raw logits"), ("late_pos_inf", "NaN or Inf in raw logits"),
    ("late_neg_inf", "NaN or Inf in raw logits"),
])
def test_metrics_real_cli_specific_rejections_keep_planned_coverage(tmp_path, case, marker):
    hf, native, reference, candidate, selection = fixture(tmp_path)
    row = candidate["samples"][0]
    teacher = row["teacher_forced"]
    if case == "missing_sample": candidate["samples"] = []
    elif case == "extra_sample": candidate["samples"].append(copy.deepcopy(row))
    elif case == "wrong_pcm": row["pcm_sha256"] = "0" * 64
    elif case == "wrong_prompt": row["input_ids"][0] = 17
    elif case == "wrong_prefix": teacher["teacher_prefix"][0] = 17
    elif case == "wrong_target": teacher["target_ids"][0] = 17
    elif case == "wrong_position": teacher["rows"][0]["prediction_position"] += 1
    elif case == "wrong_mask": teacher["score_mask"][0] = 0
    elif case == "wrong_vocabulary": candidate["audio_logits"]["vocabulary"]["sha256"] = "0" * 64
    elif case == "wrong_profile": candidate["audio_logits"]["comparison_profile"]["execution"] = "bulk"
    elif case == "missing_row": teacher["logits"]["shape"][0] -= 1
    elif case == "extra_row": teacher["logits"]["shape"][0] += 1
    elif case == "truncated_bytes": Path(teacher["logits"]["path"]).write_bytes(b"short")
    elif case == "missing_audio": teacher["audio_execution"]["stages"] = []
    elif case == "bad_fallback": teacher["audio_execution"]["q64_stats"]["fallbacks"] = 1
    elif case == "unsynchronized": teacher["audio_execution"]["q64_stats"]["synchronized"] = False
    elif case == "wrong_selection_identity": candidate["audio_logits"]["hf_selected_inputs_sha256"] = "0" * 64
    elif case == "failed_attempt": row["status"] = "error"
    elif case == "input_truncated": row["input_truncated"] = True
    elif case == "teacher_only": candidate["runtime"]["teacher_only"] = True
    elif case.startswith("late_"):
        values = np.fromfile(teacher["logits"]["path"], dtype="<f4").reshape(teacher["logits"]["shape"])
        values[-1, -1] = {"late_nan": np.nan, "late_pos_inf": np.inf, "late_neg_inf": -np.inf}[case]
        teacher["logits"] = payload(native / row["id"], "nonfinite.f32", values)
    write(native / "manifest.json", candidate)
    result = metric_cli(hf, native, tmp_path / "metrics")
    assert result.returncode != 0
    assert marker in result.stderr, result.stderr
    assert not (tmp_path / "metrics/summary.json").exists()
    failure = read_json(tmp_path / "metrics/failure.json")
    assert failure["planned_samples"] == [selection["samples"][0]["id"]]


@pytest.mark.parametrize("case,marker", [
    ("prefix", "complete audio teacher prefix"), ("eog", "natural EOG"),
    ("position", "prediction positions"), ("mask", "score mask"),
    ("audio_span", "placeholder span"), ("zero_audio", "zero valid audio tokens"),
    ("valid_length", "valid length"), ("bad_window", "mel window length"),
    ("truncated", "truncated HF prefix"), ("capacity", "generation/context capacity"),
])
def test_frozen_audio_reference_rejects_bad_protocol_before_model(tmp_path, case, marker):
    hf, native, reference, candidate, selection = fixture(tmp_path)
    if case == "prefix": reference["teacher_prefix"][0] = 17
    elif case == "eog": reference["target_ids"][-1] = 17
    elif case == "position": reference["rows"][0]["prediction_position"] += 1
    elif case == "mask": reference["score_mask"][0] = 0
    elif case == "audio_span": reference["audio_positions"][0] = 2
    elif case == "zero_audio": reference["input_ids"] = [17] * len(reference["input_ids"])
    elif case == "valid_length": reference["front_end"]["windows"][0]["valid_projector_frames"] += 1
    elif case == "bad_window": reference["front_end"]["windows"][0]["valid_mel_frames"] = 3001
    elif case == "truncated": reference["prefix_source_truncated"] = True
    elif case == "capacity": reference["comparison_profile"]["context_length"] = len(reference["input_ids"]) + 1
    with pytest.raises(ValueError, match=marker):
        validate_reference(reference, selection["samples"][0], reference["comparison_profile"])


def test_audio_profile_does_not_accept_bulk_bool_counts_or_implicit_settings():
    for key, value in (("execution", "bulk"), ("threads", True), ("kv_type", "f16"),
                       ("flash_attention", 0), ("tf32", True), ("psum_bits", 32)):
        bad = profile()
        bad[key] = value
        with pytest.raises(ValueError): validate_profile(bad)


def test_native_preflight_real_cli_no_model_initialization(tmp_path):
    executable = os.environ.get("REEX_AUDIO_LOGITS_NATIVE")
    if not executable:
        pytest.skip("set REEX_AUDIO_LOGITS_NATIVE to a fresh source-bound ASR probe")
    hf, native, reference, candidate, selection = fixture(tmp_path)
    env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1", NVIDIA_TF32_OVERRIDE="0", LLAMA_REEX_SAGE_A8W8="0",
               LLAMA_REEX_SAGE_VISION="0", LLAMA_REEX_A16W4G64="0")
    env.pop("REEX_Q64_PSUM_BITS", None)
    command = [executable, "/nonexistent-text-model", "/nonexistent-audio-model", str(tmp_path / "selection.json"),
        str(tmp_path / "unused-output"), "gpu", "--teacher-reference", str(hf), "--input-mode", "pcm", "--kv-type", "bf16",
        "--audio-logits-profile", str(tmp_path / "profile.json"), "--audio-logits-profile-sha256", sha_file(tmp_path / "profile.json"),
        "--check-audio-logits-input"]
    good = subprocess.run(command, env=env, capture_output=True, text=True)
    write(tmp_path / "native-preflight-positive.json", {"argv": command, "exit_code": good.returncode,
        "stdout": good.stdout, "stderr": good.stderr, "synthetic_fixture_no_model_execution": True})
    assert good.returncode == 0, good.stderr
    assert "no backend/model initialized" in good.stdout
    for field, value, marker in (("teacher_prefix", [18, 4], "prefix/targets/EOG mapping"),
                                ("score_mask", [0, 1, 1], "score mask differs"),
                                ("prefix_source_truncated", True, "truncated HF input/prefix")):
        bad = copy.deepcopy(reference)
        bad[field] = value
        write(hf / selection["samples"][0]["id"] / "reference.json", bad)
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        write(tmp_path / ("native-preflight-negative-" + field + ".json"), {"argv": command,
            "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
            "expected_reason": marker, "synthetic_fixture_no_model_execution": True})
        assert result.returncode != 0 and marker in result.stderr, result.stderr
        assert "cannot load" not in result.stderr
