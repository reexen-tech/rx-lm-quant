"""Keep native product math separate from actual native-BF16 HF references."""
import argparse
import copy
import json

import pytest

from llm_quant.glmasr_nano.audio_logits.contract import (
    digest, sha_file, target_identity, validate_profile, validate_reference,
)
from llm_quant.glmasr_nano.audio_logits.metrics import compare as compare_audio
from llm_quant.logits_precision.dataset import InputError, build_chunks, validate_input
from llm_quant.logits_precision.hf_reference import preflight as text_hf_preflight
from llm_quant.logits_precision.metrics import compare as compare_text, validate_dataset
from llm_quant.logits_precision.profiles import (
    HF_REFERENCE_EXECUTION_PROFILE, PRODUCT_AUDIO_PROFILE_ID, PRODUCT_TEXT_PROFILE_ID,
    TEXT_GRAPH_BF16_POLICY, native_product_build_fields, product_profile_fields, reference_execution_fields,
)
from test_glmasr_audio_logits import fixture, profile as old_audio_profile, write
from test_logits_dataset import data, vocabulary
from test_logits_precision import fixture as text_fixture


def product_audio_profile(*, version=1):
    return {**old_audio_profile(), **product_profile_fields("audio", version=version)}


def product_text_data(*, version=1):
    document = data()
    document["comparison_profile"].update(product_profile_fields("text", version=version))
    document.update(reference_execution_fields(document["comparison_profile"]))
    return document


def sage_graph(profile):
    records = {}
    for layer in range(28):
        for kind, cache in (("qk", "k"), ("pv", "v")):
            descriptor = {"layer": layer, "kind": kind,
                "src0": {"dtype": profile["expected_kv_types"][cache]},
                "src1": {"dtype": "f32"}, "dst": {"dtype": "f32"}}
            records[f"{layer}:{kind}"] = {"layer": layer, "kind": kind, "observations": 1,
                                           "first": descriptor, "last": copy.deepcopy(descriptor)}
    return {"expected_kv_types": profile["expected_kv_types"],
            "observed_kv_view_types": profile["expected_kv_types"],
            "layer_kind_observations": records,
            "scope": "synthetic scheduler metadata fixture, not a claimed CUDA execution"}


def text_bf16_graph():
    boundaries = [{"kind": "input_consumed", "layer": -1}]
    boundaries.extend({"kind": kind, "layer": layer} for layer in range(28)
                      for kind in ("q_rope", "k_rope", "attn_residual", "ffn_residual"))
    for row in boundaries:
        shape = {"q_rope": [128, 16, 8, 1], "k_rope": [128, 4, 8, 1]}.get(row["kind"], [2048, 8, 1, 1])
        row.update({"input_dtype": "f32", "store_dtype": "bf16", "ne": shape,
                    "graph_observations": 1, "executed_sample_checks": 1,
                    "sampled_elements": 32, "rne_mismatches": 0})
    return {"schema": "reex.glmasr-bf16-graph-observations.v1", "policy": TEXT_GRAPH_BF16_POLICY,
            "expected_model_layers": 28, "boundaries": boundaries,
            "graph_observations_are_not_per_layer_gpu_hit_counts": True,
            "scope": "synthetic graph/bitcheck fixture, not a claimed model execution"}


def product_audio_fixture(root, *, version=1):
    hf, native, reference, candidate, selection = fixture(root)
    profile = product_audio_profile(version=version)
    selected = json.loads((hf / "selected-inputs.json").read_bytes())
    selected["comparison_profile"] = profile
    selected.update(reference_execution_fields(profile))
    write(hf / "selected-inputs.json", selected)
    reference["comparison_profile"] = profile
    reference.update(reference_execution_fields(profile))
    reference["target_identity_sha256"] = digest(target_identity(reference))
    write(hf / selection["samples"][0]["id"] / "reference.json", reference)
    hf_manifest = json.loads((hf / "manifest.json").read_bytes())
    hf_manifest["comparison_profile"] = profile
    hf_manifest.update(reference_execution_fields(profile))
    write(hf / "manifest.json", hf_manifest)
    header = candidate["audio_logits"]
    header["comparison_profile"] = profile
    header.update(reference_execution_fields(profile))
    header.update({"expected_kv_types": profile["expected_kv_types"],
                   "sage_kv_policy": profile["sage_kv_policy"],
                   "native_build_profile": native_product_build_fields(profile),
                   "hf_selected_inputs_sha256": sha_file(hf / "selected-inputs.json")})
    if "text_graph_bf16_policy" in profile:
        header["text_graph_bf16_policy"] = profile["text_graph_bf16_policy"]
    sample = candidate["samples"][0]
    teacher = sample["teacher_forced"]
    for key in ("comparison_profile", "target_identity_sha256", "reference_execution_profile"):
        teacher[key] = reference[key]
    for phase in (sample["generation"], teacher):
        phase["kv_type_requested"] = "f16"
        phase["expected_kv_types"] = profile["expected_kv_types"]
        phase["sage_kv_policy"] = profile["sage_kv_policy"]
        phase["sage_graph_observations"] = sage_graph(profile)
        if "text_graph_bf16_policy" in profile:
            phase["text_bf16_graph_observations"] = text_bf16_graph()
    write(native / "manifest.json", candidate)
    return hf, native, reference, candidate, selection


def test_exact_product_profiles_request_sage_native_cache_not_hf_cache():
    profile = product_audio_profile()
    assert validate_profile(profile) == profile
    assert profile["kv_type"] == "f16" and profile["expected_kv_types"] == {"k": "q8_0", "v": "f16"}
    document = product_text_data()
    validate_input(document)
    validate_dataset(document)
    assert document["reference_execution_profile"]["kv_type"] == "bf16"
    assert document["reference_execution_profile"]["applies_reex_product_math"] is False


@pytest.mark.parametrize("domain,key,value", [
    ("audio", "lut", False), ("audio", "sage", False), ("audio", "sage_group", 32),
    ("audio", "sage_group", 64.0), ("audio", "bf16_pipeline", 1),
    ("audio", "expected_kv_types", {"k": "bf16", "v": "bf16"}),
    ("audio", "sage_f16_kv", True), ("audio", "sage_fused_prefill", True),
    ("text", "lut_sfu", False), ("text", "bf16_fma", True),
    ("text", "kv_type", "bf16"), ("text", "tf32", True),
])
def test_product_switch_or_native_cache_tampering_rejected(domain, key, value):
    if domain == "audio":
        profile = product_audio_profile()
        profile[key] = value
        with pytest.raises(ValueError, match="product profile"):
            validate_profile(profile)
    else:
        document = product_text_data()
        document["comparison_profile"][key] = value
        with pytest.raises(ValueError, match="product profile"):
            validate_input(document)
        with pytest.raises(ValueError, match="product profile"):
            validate_dataset(document)


def test_build_chunks_binds_hf_reference_recipe_without_changing_ids():
    profile = product_text_data()["comparison_profile"]
    result = build_chunks(list(range(19)), vocabulary=vocabulary(),
        bos={"token_id": 31, "add_bos": False, "policy": "preserve"}, profile=profile,
        mode="protocol_test")
    assert result["chunks"] == data()["chunks"]
    assert result["reference_execution_profile"] == HF_REFERENCE_EXECUTION_PROFILE


def test_product_hf_text_preflight_keeps_actual_bf16_independent_of_native_f16(tmp_path):
    document = product_text_data()
    dataset = tmp_path / "input.json"
    write(dataset, document)
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic no-model metadata check")
    write(model / "config.json", {"architectures": ["GlmAsrForConditionalGeneration"],
        "text_config": {"vocab_size": 32, "max_position_embeddings": 8}})
    args = argparse.Namespace(dataset=dataset, dataset_sha256=sha_file(dataset), model_dir=model,
        model_sha256=sha_file(model / "model.safetensors"), output_dir=tmp_path / "output")
    assert text_hf_preflight(args) == document
    assert not args.output_dir.exists()


@pytest.mark.parametrize("key,value", [("sage", True), ("lut", True), ("kv_type", "f16"),
                                       ("parameter_dtype", "torch.float32"), ("applies_reex_product_math", True)])
def test_product_hf_recipe_cannot_pretend_to_apply_native_product_math(key, value):
    document = product_text_data()
    document["reference_execution_profile"][key] = value
    with pytest.raises(InputError, match="HF reference execution profile"):
        validate_input(document)


def test_legacy_audio_target_hash_has_no_new_reference_field(tmp_path):
    _, _, reference, _, _ = fixture(tmp_path)
    assert "reference_execution_profile" not in target_identity(reference)
    assert digest(target_identity(reference)) == reference["target_identity_sha256"]


def test_product_audio_full_metrics_keep_hf_bf16_and_native_sage_separate(tmp_path):
    hf, native, reference, _, selection = product_audio_fixture(tmp_path)
    validate_reference(reference, selection["samples"][0], product_audio_profile(), hf / reference["id"])
    result = compare_audio(hf, native, hf, tmp_path / "metrics")
    assert result["scored_positions"] == result["same_top1"] == 3
    assert result["comparison_profile"]["kv_type"] == "f16"
    assert result["reference_execution_profile"]["kv_type"] == "bf16"


def product_text_output_fixture(root, *, version=1):
    dataset, reference, candidate = text_fixture(root)
    document = json.loads(dataset.read_bytes())
    document["comparison_profile"].update(product_profile_fields("text", version=version))
    profile = document["comparison_profile"]
    document.update(reference_execution_fields(profile))
    write(dataset, document)
    for path, hf in ((reference, True), (candidate, False)):
        output = json.loads(path.read_bytes())
        output["comparison_profile"] = profile
        output["dataset"]["sha256"] = sha_file(dataset)
        output.update(reference_execution_fields(profile))
        if hf:
            output["producer"] = {"kind": "transformers-native-bf16-text-decoder",
                "weight_dtype": "torch.bfloat16", "float32_compute_promotion": False}
            output["model"]["parameter_dtypes"] = ["torch.bfloat16"]
            output["effective_runtime"] = {"attention_implementation": "eager",
                "tf32_matmul": False, "tf32_cudnn": False}
            for chunk in output["chunks"]:
                chunk["actual_kv"] = [{"layer": i, "key_dtype": "torch.bfloat16", "value_dtype": "torch.bfloat16",
                    "key_shape": [1, 4, profile["context_length"], 128],
                    "value_shape": [1, 4, profile["context_length"], 128]} for i in range(28)]
        else:
            output["producer"] = {"engine": "llama.cpp", "native_build_profile": native_product_build_fields(profile),
                "expected_kv_types": profile["expected_kv_types"], "sage_kv_policy": profile["sage_kv_policy"],
                "kv_type_k_requested": "f16", "kv_type_v_requested": "f16"}
            if "text_graph_bf16_policy" in profile:
                output["producer"]["text_graph_bf16_policy"] = profile["text_graph_bf16_policy"]
            for chunk in output["chunks"]:
                chunk["sage_graph_observations"] = sage_graph(profile)
                if "text_graph_bf16_policy" in profile:
                    chunk["text_bf16_graph_observations"] = text_bf16_graph()
        write(path, output)
    return dataset, reference, candidate


def test_product_text_full_metrics_preserve_actual_hf_bf16_and_native_sage(tmp_path):
    dataset, reference, candidate = product_text_output_fixture(tmp_path)
    result = compare_text(reference, candidate, tmp_path / "metrics", dataset_path=dataset)
    assert result["scored_positions"] == result["same_top1"] == 4
    assert result["comparison_profile"]["kv_type"] == "f16"
    assert result["reference_execution_profile"]["kv_type"] == "bf16"


@pytest.mark.parametrize("case,reason", [
    ("hf_parameters", "actual HF reference"), ("hf_kv", "actual HF reference KV"),
    ("native_build", "native text product build flags"),
    ("native_kv_request", "native text kv_type_k_requested"),
    ("native_missing_graph", "Sage graph layer/kind coverage"),
])
def test_product_text_output_execution_tampering_rejected(tmp_path, case, reason):
    dataset, reference, candidate = product_text_output_fixture(tmp_path)
    path = reference if case.startswith("hf_") else candidate
    output = json.loads(path.read_bytes())
    if case == "hf_parameters": output["model"]["parameter_dtypes"] = ["torch.float32"]
    elif case == "hf_kv": output["chunks"][0]["actual_kv"][0]["key_dtype"] = "torch.float16"
    elif case == "native_build": output["producer"]["native_build_profile"]["sage_compiled"] = False
    elif case == "native_kv_request": output["producer"]["kv_type_k_requested"] = "bf16"
    else: output["chunks"][0]["sage_graph_observations"]["layer_kind_observations"].pop("27:pv")
    write(path, output)
    with pytest.raises(ValueError, match=reason):
        compare_text(reference, candidate, tmp_path / "metrics", dataset_path=dataset)


@pytest.mark.parametrize("field,reason", [
    ("missing_layer", "Sage graph layer/kind coverage"), ("wrong_cache", "Sage graph observed KV view types"),
    ("zero_observations", "Sage graph observation count"), ("bad_operand", "Sage graph operand/view types"),
    ("missing_build_switch", "native product build flags"), ("hf_sage", "HF reference execution profile"),
])
def test_product_audio_evidence_is_strict(tmp_path, field, reason):
    hf, native, _, candidate, _ = product_audio_fixture(tmp_path)
    if field == "hf_sage":
        manifest = json.loads((hf / "manifest.json").read_bytes())
        manifest["reference_execution_profile"]["sage"] = True
        write(hf / "manifest.json", manifest)
    else:
        phase = candidate["samples"][0]["generation"]
        evidence = phase["sage_graph_observations"]
        if field == "missing_layer": evidence["layer_kind_observations"].pop("27:pv")
        elif field == "wrong_cache": evidence["observed_kv_view_types"] = {"k": "bf16", "v": "bf16"}
        elif field == "zero_observations": evidence["layer_kind_observations"]["0:qk"]["observations"] = 0
        elif field == "bad_operand": evidence["layer_kind_observations"]["0:qk"]["first"]["src1"]["dtype"] = "f16"
        else: candidate["audio_logits"]["native_build_profile"]["lut"] = False
        write(native / "manifest.json", candidate)
    with pytest.raises(ValueError, match=reason):
        compare_audio(hf, native, hf, tmp_path / "metrics")


def test_unknown_product_name_does_not_relax_sage_guard():
    document = product_text_data()
    document["comparison_profile"]["profile_id"] = PRODUCT_TEXT_PROFILE_ID + "-unknown"
    with pytest.raises(ValueError, match="requires Sage OFF"):
        validate_dataset(document)
    profile = product_audio_profile()
    profile["profile_id"] = PRODUCT_AUDIO_PROFILE_ID + "-unknown"
    with pytest.raises(ValueError, match="audio profile profile_id"):
        validate_profile(profile)
