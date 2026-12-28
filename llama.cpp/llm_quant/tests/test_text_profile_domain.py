"""Text product identity must not accept the audio product domain."""
import argparse
import copy
import json

import pytest

from test_product_hardware_profiles import product_text_data
from test_logits_dataset import data
from llm_quant.logits_precision import hf_reference
from llm_quant.logits_precision.dataset import sha_file, validate_input
from llm_quant.logits_precision.hf_reference import preflight
from llm_quant.logits_precision.profiles import PRODUCT_AUDIO_PROFILE_ID
from llm_quant.glmasr_nano.audio_logits.contract import validate_profile as validate_audio_profile


def args_for(tmp_path, document):
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(document))
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic metadata only, no model forward")
    (model / "config.json").write_text(json.dumps({"architectures": ["GlmAsrForConditionalGeneration"],
        "text_config": {"vocab_size": 32, "max_position_embeddings": 8}}))
    return argparse.Namespace(dataset=input_path, dataset_sha256=sha_file(input_path), model_dir=model,
        model_sha256=sha_file(model / "model.safetensors"), output_dir=tmp_path / "must-not-exist")


def test_product_text_domain_valid_without_forward(tmp_path):
    document = product_text_data()
    validate_input(document)
    args = args_for(tmp_path, document)
    assert preflight(args) == document
    assert not args.output_dir.exists()


def test_audio_product_id_is_not_valid_text_comparison_domain(tmp_path):
    document = product_text_data()
    document["comparison_profile"]["profile_id"] = PRODUCT_AUDIO_PROFILE_ID
    args = args_for(tmp_path, document)
    with pytest.raises(ValueError, match="text-domain product profile"):
        validate_input(document)
    with pytest.raises(ValueError, match="text-domain product profile"):
        preflight(args)
    assert not args.output_dir.exists()


def test_hf_boundary_independently_requires_text_product_identity(tmp_path, monkeypatch):
    document = product_text_data()
    document["comparison_profile"]["profile_id"] = PRODUCT_AUDIO_PROFILE_ID
    args = args_for(tmp_path, document)
    monkeypatch.setattr(hf_reference, "validate_input", lambda document: None)
    with pytest.raises(ValueError, match="HF text reference requires the text-domain product profile"):
        preflight(args)
    assert not args.output_dir.exists()


def test_legacy_structure_input_is_preserved(tmp_path):
    document = data()
    before = copy.deepcopy(document)
    validate_input(document)
    args = args_for(tmp_path, document)
    assert preflight(args) == before
    assert document == before and not args.output_dir.exists()


def test_product_hf_execution_descriptor_still_cannot_claim_sage(tmp_path):
    document = product_text_data()
    document["reference_execution_profile"]["sage"] = True
    args = args_for(tmp_path, document)
    with pytest.raises(ValueError, match="HF reference execution profile"):
        validate_input(document)
    with pytest.raises(ValueError, match="HF reference execution profile"):
        preflight(args)


def test_audio_boundary_already_rejects_text_product_identity():
    profile = product_text_data()["comparison_profile"]
    with pytest.raises(ValueError, match="audio profile profile_id"):
        validate_audio_profile(profile)
