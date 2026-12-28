"""Versioned GLM text graph policy without changing frozen v1/HF identities."""
import copy
import json

import pytest

from llm_quant.glmasr_nano.audio_logits.contract import (
    digest, target_identity, validate_profile, validate_reference,
)
from llm_quant.glmasr_nano.audio_logits.metrics import compare as compare_audio
from llm_quant.logits_precision.dataset import validate_input
from llm_quant.logits_precision.hf_reference import preflight
from llm_quant.logits_precision.metrics import compare as compare_text, validate_dataset
from llm_quant.logits_precision.profiles import (
    HF_REFERENCE_EXECUTION_PROFILE, PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID,
    PRODUCT_TEXT_BF16GRAPH_PROFILE_ID, TEXT_GRAPH_BF16_POLICY,
    is_bf16_graph_profile, is_product_profile, native_product_build_fields,
    product_profile_fields, reference_execution_fields, validate_text_bf16_graph_observations,
)
from test_glmasr_audio_logits import profile as structure_audio_profile, write
from test_logits_dataset import data
from test_product_hardware_profiles import (
    product_audio_fixture, product_audio_profile, product_text_data,
    product_text_output_fixture, text_bf16_graph,
)
from test_text_profile_domain import args_for


@pytest.mark.parametrize("value,expected", [
    (product_profile_fields("audio"), "cbe41311d40bc0c7f86aa14bd6569d0a311ea3b6b86cb73cc293a28bfc8ca444"),
    (product_profile_fields("text"), "9a5d16e44ebd11eb616c78448e752f8506863ee7c00bc492a9fcaa9e6b653e38"),
    (native_product_build_fields(), "14347b512d71c9607b2b6a857edfa414b4b53ba7a042f44214fcc4b0bb02677c"),
    (HF_REFERENCE_EXECUTION_PROFILE, "29c1814b6fbcf99ced589181685173a7565e71a0dafac5a177b830e61f532516"),
    (structure_audio_profile(), "5417950cc123ab5da03ffc8c631df3f4b7db6c664d08a19da4421f46b7886439"),
    (data(), "f72207b96714ff3e602e5b25f7d7250fc654735c5ab66ecdf2fec00d9225087b"),
    (product_text_data(), "c2357443383d70b377041efd057ad10bdb0f1dd63f8d478eb60b7a45ca799192"),
])
def test_frozen_v1_and_structure_identities_unchanged(value, expected):
    assert digest(value) == expected


@pytest.mark.parametrize("domain,profile_id", [
    ("text", PRODUCT_TEXT_BF16GRAPH_PROFILE_ID),
    ("audio", PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID),
])
def test_v2_adds_only_versioned_native_graph_policy(domain, profile_id):
    old, new = product_profile_fields(domain), product_profile_fields(domain, version=2)
    assert new == {**old, "profile_id": profile_id, "text_graph_bf16_policy": TEXT_GRAPH_BF16_POLICY}
    assert is_product_profile(new, domain) and is_bf16_graph_profile(new)
    assert not is_product_profile(new, "audio" if domain == "text" else "text")
    assert native_product_build_fields(old) == native_product_build_fields()
    built = native_product_build_fields(new)
    assert built == {**native_product_build_fields(), "glmasr_bf16_pipeline": built["bf16_pipeline"]}
    assert built["glmasr_bf16_pipeline"] is built["bf16_pipeline"]
    assert reference_execution_fields(new) == reference_execution_fields(old)
    assert reference_execution_fields(new)["reference_execution_profile"] == HF_REFERENCE_EXECUTION_PROFILE


@pytest.mark.parametrize("version", [0, 4, True, 2.0, "2"])
def test_unknown_product_versions_rejected(version):
    with pytest.raises(ValueError, match="product profile version"):
        product_profile_fields("text", version=version)


def test_v2_text_preflight_keeps_frozen_inputs_and_actual_hf_recipe(tmp_path):
    old, new = product_text_data(), product_text_data(version=2)
    assert new["chunks"] == old["chunks"]
    assert new["reference_execution_profile"] == old["reference_execution_profile"]
    validate_input(new)
    validate_dataset(new)
    args = args_for(tmp_path, new)
    assert preflight(args) == new
    assert not args.output_dir.exists()


@pytest.mark.parametrize("domain", ["text", "audio"])
@pytest.mark.parametrize("version,value", [(1, TEXT_GRAPH_BF16_POLICY), (2, None), (2, "unknown"), (2, True)])
def test_policy_cannot_be_silently_added_to_v1_or_changed_in_v2(domain, version, value):
    if domain == "text":
        document = product_text_data(version=version)
        profile = document["comparison_profile"]
    else:
        profile = product_audio_profile(version=version)
    if value is None:
        profile.pop("text_graph_bf16_policy")
    else:
        profile["text_graph_bf16_policy"] = value
    validators = (validate_input, validate_dataset) if domain == "text" else (validate_profile,)
    for validate in validators:
        with pytest.raises(ValueError, match="text_graph_bf16_policy"):
            validate(document if domain == "text" else profile)


def test_v2_profile_domains_remain_separate_at_every_text_boundary(tmp_path):
    document = product_text_data(version=2)
    document["comparison_profile"]["profile_id"] = PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID
    args = args_for(tmp_path, document)
    for validate in (validate_input, validate_dataset):
        with pytest.raises(ValueError, match="text-domain product profile"):
            validate(document)
    with pytest.raises(ValueError, match="text-domain product profile"):
        preflight(args)
    with pytest.raises(ValueError, match="audio profile profile_id"):
        validate_profile(product_text_data(version=2)["comparison_profile"])


def test_v2_hf_text_domain_is_checked_independently(tmp_path, monkeypatch):
    from llm_quant.logits_precision import hf_reference
    document = product_text_data(version=2)
    document["comparison_profile"]["profile_id"] = PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID
    args = args_for(tmp_path, document)
    monkeypatch.setattr(hf_reference, "validate_input", lambda document: None)
    with pytest.raises(ValueError, match="HF text reference requires the text-domain product profile"):
        preflight(args)
    assert not args.output_dir.exists()


def test_v2_audio_identity_changes_without_changing_frozen_targets(tmp_path):
    hf, _, reference, _, selection = product_audio_fixture(tmp_path, version=2)
    validate_profile(reference["comparison_profile"])
    validate_reference(reference, selection["samples"][0], product_audio_profile(version=2), hf / reference["id"])
    old_identity = copy.deepcopy(target_identity(reference))
    old_identity["comparison_profile"] = product_audio_profile()
    assert digest(old_identity) != reference["target_identity_sha256"]
    assert old_identity["target_ids"] == reference["target_ids"]
    assert old_identity["score_mask"] == reference["score_mask"]


@pytest.mark.parametrize("domain", ["text", "audio"])
def test_v2_complete_metrics_keep_actual_hf_bf16_separate(tmp_path, domain):
    if domain == "text":
        dataset, reference, candidate = product_text_output_fixture(tmp_path, version=2)
        result = compare_text(reference, candidate, tmp_path / "metrics", dataset_path=dataset)
        expected = 4
    else:
        hf, native, _, _, _ = product_audio_fixture(tmp_path, version=2)
        result = compare_audio(hf, native, hf, tmp_path / "metrics")
        expected = 3
    assert result["scored_positions"] == result["same_top1"] == expected
    assert result["comparison_profile"]["text_graph_bf16_policy"] == TEXT_GRAPH_BF16_POLICY
    assert result["reference_execution_profile"] == HF_REFERENCE_EXECUTION_PROFILE


@pytest.mark.parametrize("domain", ["text", "audio"])
@pytest.mark.parametrize("case", ["compile_off", "compile_missing", "compile_not_bool", "policy_missing", "policy_wrong"])
def test_v2_native_build_and_emitted_policy_must_be_observed(tmp_path, domain, case):
    if domain == "text":
        dataset, reference, candidate_path = product_text_output_fixture(tmp_path, version=2)
        candidate = json.loads(candidate_path.read_bytes())
        header = candidate["producer"]
    else:
        hf, native, _, candidate, _ = product_audio_fixture(tmp_path, version=2)
        candidate_path = native / "manifest.json"
        header = candidate["audio_logits"]
    if case == "compile_off":
        header["native_build_profile"]["glmasr_bf16_pipeline"] = False
    elif case == "compile_missing":
        header["native_build_profile"].pop("glmasr_bf16_pipeline")
    elif case == "compile_not_bool":
        header["native_build_profile"]["glmasr_bf16_pipeline"] = 1
    elif case == "policy_missing":
        header.pop("text_graph_bf16_policy")
    else:
        header["text_graph_bf16_policy"] = "unknown"
    write(candidate_path, candidate)
    reason = "product build flags" if case.startswith("compile_") else "text graph BF16 policy"
    with pytest.raises(ValueError, match=reason):
        if domain == "text":
            compare_text(reference, candidate_path, tmp_path / "metrics", dataset_path=dataset)
        else:
            compare_audio(hf, native, hf, tmp_path / "metrics")


def test_v2_native_profile_cannot_claim_reex_execution_by_hf():
    document = product_text_data(version=2)
    document["reference_execution_profile"]["applies_reex_product_math"] = True
    with pytest.raises(ValueError, match="HF reference execution profile"):
        validate_input(document)


def test_v2_graph_contract_covers_real_28_layer_model_not_fixture_size():
    evidence = text_bf16_graph()
    assert len(evidence["boundaries"]) == 113
    profile = product_profile_fields("text", version=2)
    validate_text_bf16_graph_observations(evidence, profile)
    evidence["expected_model_layers"] = 2
    evidence["boundaries"] = [row for row in evidence["boundaries"] if row["layer"] < 2]
    with pytest.raises(ValueError, match="model layer count must be 28"):
        validate_text_bf16_graph_observations(evidence, profile)


@pytest.mark.parametrize("field,value,reason", [
    ("schema", "unknown", "schema"),
    ("policy", "unknown", "policy"),
    ("expected_model_layers", 27, "model layer count"),
    ("expected_model_layers", 28.0, "model layer count"),
    ("expected_model_layers", True, "model layer count"),
    ("graph_observations_are_not_per_layer_gpu_hit_counts", False, "observation scope"),
    ("graph_observations_are_not_per_layer_gpu_hit_counts", 1, "observation scope"),
    ("empty_pruned_graph_observations", -1, "empty-pruned observation count"),
    ("empty_pruned_graph_observations", True, "empty-pruned observation count"),
    ("empty_pruned_graph_observations", 0.0, "empty-pruned observation count"),
    ("empty_pruned_graph_observations", None, "empty-pruned observation count"),
    ("empty_pruned_graph_observations", "0", "empty-pruned observation count"),
    ("boundaries", {}, "boundary list"),
    ("boundaries", [], "mandatory boundary coverage"),
])
def test_v2_graph_metadata_identity_and_scope_are_strict(field, value, reason):
    evidence = text_bf16_graph()
    evidence[field] = value
    with pytest.raises(ValueError, match="text BF16 graph .*" + reason):
        validate_text_bf16_graph_observations(evidence, product_profile_fields("text", version=2))


@pytest.mark.parametrize("field,value,reason", [
    ("kind", "unknown", "kind/layer"), ("kind", None, "kind/layer"),
    ("kind", [], "kind/layer"), ("layer", -1, "kind/layer"),
    ("layer", 28, "kind/layer"), ("layer", 0.0, "kind/layer"),
    ("layer", False, "kind/layer"),
    ("input_dtype", "bf16", "input/store dtype"), ("store_dtype", "f32", "input/store dtype"),
    ("ne", [128, 16, 8], "shape"), ("ne", [0, 16, 8, 1], "shape"),
    ("ne", [-1, 16, 8, 1], "shape"), ("ne", [128.0, 16, 8, 1], "shape"),
    ("ne", [True, 16, 8, 1], "shape"), ("ne", None, "shape"),
    ("graph_observations", 0, "counter"), ("graph_observations", True, "counter"),
    ("graph_observations", 1.0, "counter"),
    ("executed_sample_checks", 0, "counter"), ("executed_sample_checks", True, "counter"),
    ("executed_sample_checks", 1.0, "counter"), ("executed_sample_checks", None, "counter"),
    ("sampled_elements", 0, "counter"), ("sampled_elements", True, "counter"),
    ("sampled_elements", 32.0, "counter"),
    ("rne_mismatches", 1, "RNE mismatch"), ("rne_mismatches", -1, "RNE mismatch"),
    ("rne_mismatches", False, "RNE mismatch"), ("rne_mismatches", 0.0, "RNE mismatch"),
])
def test_v2_boundary_types_shape_execution_and_rne_checks_are_strict(field, value, reason):
    evidence = text_bf16_graph()
    evidence["boundaries"][1][field] = value
    with pytest.raises(ValueError, match="text BF16 graph .*" + reason):
        validate_text_bf16_graph_observations(evidence, product_profile_fields("text", version=2))


@pytest.mark.parametrize("case", ["missing_input", "missing_layer", "duplicate", "duplicate_cvec", "bad_input_layer", "not_object"])
def test_v2_graph_requires_all_boundaries_once(case):
    evidence = text_bf16_graph()
    rows = evidence["boundaries"]
    if case == "missing_input":
        rows.pop(0)
    elif case == "missing_layer":
        rows.pop()
    elif case == "duplicate":
        rows.append(copy.deepcopy(rows[1]))
    elif case == "duplicate_cvec":
        rows.extend([{**rows[1], "kind": "cvec"}, {**rows[1], "kind": "cvec"}])
    elif case == "bad_input_layer":
        rows[0]["layer"] = 0
    else:
        rows[1] = None
    with pytest.raises(ValueError, match="text BF16 graph"):
        validate_text_bf16_graph_observations(evidence, product_profile_fields("text", version=2))


def test_v2_optional_cvec_does_not_replace_required_boundaries():
    evidence = text_bf16_graph()
    row = evidence["boundaries"][1]
    evidence["boundaries"].extend({**row, "kind": "cvec", "layer": layer} for layer in range(28))
    validate_text_bf16_graph_observations(evidence, product_profile_fields("audio", version=2))
    evidence["boundaries"].pop(1)
    with pytest.raises(ValueError, match="mandatory boundary coverage"):
        validate_text_bf16_graph_observations(evidence, product_profile_fields("audio", version=2))


@pytest.mark.parametrize("pruned", [0, 1, 113])
def test_v2_empty_pruned_graph_count_never_replaces_executed_boundaries(pruned):
    evidence = text_bf16_graph()
    evidence["empty_pruned_graph_observations"] = pruned
    profile = product_profile_fields("audio", version=2)
    validate_text_bf16_graph_observations(evidence, profile)
    evidence["boundaries"].pop()
    with pytest.raises(ValueError, match="mandatory boundary coverage"):
        validate_text_bf16_graph_observations(evidence, profile)


@pytest.mark.parametrize("phase", ["text", "ordinary", "teacher"])
@pytest.mark.parametrize("failure", ["missing", "no_execution", "mismatch", "missing_boundary"])
def test_v2_metrics_require_executed_bf16_graph_evidence_for_each_phase(tmp_path, phase, failure):
    if phase == "text":
        dataset, reference, candidate_path = product_text_output_fixture(tmp_path, version=2)
        candidate = json.loads(candidate_path.read_bytes())
        record = candidate["chunks"][-1]
    else:
        hf, native, _, candidate, _ = product_audio_fixture(tmp_path, version=2)
        candidate_path = native / "manifest.json"
        record = candidate["samples"][0]["generation" if phase == "ordinary" else "teacher_forced"]
    if failure == "missing":
        record.pop("text_bf16_graph_observations")
    else:
        rows = record["text_bf16_graph_observations"]["boundaries"]
        if failure == "no_execution":
            rows[-1]["executed_sample_checks"] = 0
        elif failure == "mismatch":
            rows[-1]["rne_mismatches"] = 1
        else:
            rows.pop()
    write(candidate_path, candidate)
    with pytest.raises(ValueError, match="text BF16 graph"):
        if phase == "text":
            compare_text(reference, candidate_path, tmp_path / "metrics", dataset_path=dataset)
        else:
            compare_audio(hf, native, hf, tmp_path / "metrics")


def test_v1_does_not_require_or_add_graph_evidence():
    validate_text_bf16_graph_observations(None, product_profile_fields("text"))
    assert "text_graph_bf16_policy" not in product_profile_fields("text")
