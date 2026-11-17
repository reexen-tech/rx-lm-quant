"""Versioned LUT dispatch descriptions remain separate from actual execution evidence."""
import copy
import json

import pytest

from llm_quant.glmasr_nano.audio_logits.contract import target_identity, validate_profile
from llm_quant.glmasr_nano.audio_logits.metrics import compare as compare_audio
from llm_quant.logits_precision.dataset import validate_input
from llm_quant.logits_precision.hf_reference import preflight
from llm_quant.logits_precision.metrics import compare as compare_text, validate_dataset
from llm_quant.logits_precision.profiles import (
    AUDIO_NONLINEAR_POLICY, GELU_ERF_POLICY, HF_REFERENCE_EXECUTION_PROFILE,
    LUT_NATIVE_FIELDS, PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID, PRODUCT_TEXT_LUTGRAPH_PROFILE_ID,
    is_bf16_graph_profile, is_lut_graph_profile, is_product_profile, native_product_build_fields,
    product_profile_fields,
)
from test_glmasr_audio_logits import write
from test_product_hardware_profiles import (
    product_audio_fixture, product_audio_profile, product_text_data, product_text_output_fixture,
)
from test_text_profile_domain import args_for


@pytest.mark.parametrize("domain,profile_id", [
    ("text", PRODUCT_TEXT_LUTGRAPH_PROFILE_ID), ("audio", PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID),
])
def test_v3_keeps_bf16_policy_and_describes_existing_lut_selection(domain, profile_id):
    old = product_profile_fields(domain, version=2)
    new = product_profile_fields(domain, version=3)
    additions = {"audio_nonlinear_policy": AUDIO_NONLINEAR_POLICY, "gelu_erf_policy": GELU_ERF_POLICY,
                 **{field: False for field in LUT_NATIVE_FIELDS}}
    assert new == {**old, "profile_id": profile_id, **additions}
    assert is_product_profile(new, domain) and is_bf16_graph_profile(new) and is_lut_graph_profile(new)
    assert not is_lut_graph_profile(old)
    assert native_product_build_fields(new) == {**native_product_build_fields(old), **additions}


def test_v3_text_boundaries_preserve_inputs_and_native_hf_execution(tmp_path):
    previous, document = product_text_data(version=2), product_text_data(version=3)
    assert document["chunks"] == previous["chunks"]
    assert document["reference_execution_profile"] == HF_REFERENCE_EXECUTION_PROFILE
    validate_input(document)
    validate_dataset(document)
    args = args_for(tmp_path, document)
    assert preflight(args) == document
    assert not args.output_dir.exists()


def test_v3_audio_descriptions_do_not_change_prefix_targets_or_masks(tmp_path):
    hf, _, reference, _, _ = product_audio_fixture(tmp_path, version=3)
    validate_profile(reference["comparison_profile"])
    old = copy.deepcopy(reference)
    old["comparison_profile"] = product_audio_profile(version=2)
    old_targets, new_targets = target_identity(old), target_identity(reference)
    old_targets.pop("comparison_profile")
    new_targets.pop("comparison_profile")
    assert new_targets == old_targets
    assert json.loads((hf / "selected-inputs.json").read_bytes())["reference_execution_profile"] == HF_REFERENCE_EXECUTION_PROFILE


@pytest.mark.parametrize("sage", [False, True])
def test_v3_domain_rejection_does_not_depend_on_sage(tmp_path, sage):
    document = product_text_data(version=3)
    document["comparison_profile"]["profile_id"] = PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID
    document["comparison_profile"]["sage"] = sage
    for validate in (validate_input, validate_dataset):
        with pytest.raises(ValueError, match="text-domain product profile"):
            validate(document)
    with pytest.raises(ValueError, match="text-domain product profile"):
        preflight(args_for(tmp_path, document))
    profile = product_audio_profile(version=3)
    profile["profile_id"] = PRODUCT_TEXT_LUTGRAPH_PROFILE_ID
    profile["sage"] = sage
    with pytest.raises(ValueError, match="text product profile is not valid for audio logits"):
        validate_profile(profile)


@pytest.mark.parametrize("domain", ["audio", "text"])
@pytest.mark.parametrize("field", ["audio_nonlinear_policy", "gelu_erf_policy"])
@pytest.mark.parametrize("case", ["missing", "wrong", "wrong_type"])
def test_v3_nonlinear_policy_descriptions_are_strict(domain, field, case):
    document = product_text_data(version=3) if domain == "text" else None
    profile = document["comparison_profile"] if document else product_audio_profile(version=3)
    if case == "missing":
        profile.pop(field)
    else:
        profile[field] = "unknown" if case == "wrong" else True
    validators = (validate_input, validate_dataset) if domain == "text" else (validate_profile,)
    for validate in validators:
        with pytest.raises(ValueError, match=field):
            validate(document if document else profile)


@pytest.mark.parametrize("domain", ["audio", "text"])
@pytest.mark.parametrize("field", LUT_NATIVE_FIELDS)
@pytest.mark.parametrize("case", ["native", "integer_zero", "missing"])
def test_v3_requires_boolean_false_for_each_native_override(domain, field, case):
    document = product_text_data(version=3) if domain == "text" else None
    profile = document["comparison_profile"] if document else product_audio_profile(version=3)
    if case == "missing":
        profile.pop(field)
    else:
        profile[field] = True if case == "native" else 0
    validators = (validate_input, validate_dataset) if domain == "text" else (validate_profile,)
    for validate in validators:
        with pytest.raises(ValueError, match=field):
            validate(document if document else profile)


@pytest.mark.parametrize("domain", ["audio", "text"])
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("field,value", [("audio_nonlinear_policy", AUDIO_NONLINEAR_POLICY), ("lut_native_exp", False)])
def test_old_profile_ids_cannot_claim_new_policy(domain, version, field, value):
    document = product_text_data(version=version) if domain == "text" else None
    profile = document["comparison_profile"] if document else product_audio_profile(version=version)
    profile[field] = value
    with pytest.raises(ValueError, match=field + ": v3 identity required"):
        (validate_input(document) if document else validate_profile(profile))


@pytest.mark.parametrize("domain", ["audio", "text"])
def test_v3_metrics_consume_emitted_build_facts_and_bf16_boundaries(tmp_path, domain):
    if domain == "text":
        dataset, reference, candidate = product_text_output_fixture(tmp_path, version=3)
        result = compare_text(reference, candidate, tmp_path / "metrics", dataset_path=dataset)
        positions = 4
    else:
        hf, native, _, _, _ = product_audio_fixture(tmp_path, version=3)
        result = compare_audio(hf, native, hf, tmp_path / "metrics")
        positions = 3
    assert result["scored_positions"] == result["same_top1"] == positions
    assert result["comparison_profile"]["audio_nonlinear_policy"] == AUDIO_NONLINEAR_POLICY
    assert result["reference_execution_profile"] == HF_REFERENCE_EXECUTION_PROFILE


@pytest.mark.parametrize("domain", ["audio", "text"])
@pytest.mark.parametrize("field,value", [
    ("lut_native_exp", True), ("lut_native_rsqrt", 0),
    ("lut_native_sin_cos", None), ("audio_nonlinear_policy", "native-precise-v1"),
    ("gelu_erf_policy", "tanh"),
])
def test_v3_metrics_reject_mismatched_or_missing_actual_build_facts(tmp_path, domain, field, value):
    if domain == "text":
        dataset, reference, candidate_path = product_text_output_fixture(tmp_path, version=3)
        candidate = json.loads(candidate_path.read_bytes())
        built = candidate["producer"]["native_build_profile"]
    else:
        hf, native, _, candidate, _ = product_audio_fixture(tmp_path, version=3)
        candidate_path = native / "manifest.json"
        built = candidate["audio_logits"]["native_build_profile"]
    if value is None:
        built.pop(field)
    else:
        built[field] = value
    write(candidate_path, candidate)
    with pytest.raises(ValueError, match="product build flags"):
        if domain == "text":
            compare_text(reference, candidate_path, tmp_path / "metrics", dataset_path=dataset)
        else:
            compare_audio(hf, native, hf, tmp_path / "metrics")
