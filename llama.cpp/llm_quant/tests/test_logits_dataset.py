"""Independent text-chunk/BOS/mask and pre-model HF gate controls."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from llm_quant.logits_precision.dataset import (InputError, build_chunks, ids_digest, score_digest,
                                              validate_input, vocabulary_digest)
from llm_quant.logits_precision.hf_reference import preflight


def protocol(count=2):
    return {"profile_id": "synthetic-bulk", "execution": "bulk", "context_length": 8,
            "chunk_count": count, "score_start": 4, "score_end": 7, "kv_type": "bf16",
            "flash_attention": False, "n_batch": 8, "n_ubatch": 4, "threads": 1,
            "lut": False, "bf16_pipeline": False, "sage": False}


def vocabulary(size=32):
    return {"size": size, "sha256": vocabulary_digest([str(index) for index in range(size)]),
            "algorithm": "sha256-json-utf8-token-id-order-v1"}


def data(bos="preserve"):
    return build_chunks(list(range(19)), vocabulary=vocabulary(),
        bos={"token_id": 31, "policy": bos, "add_bos": bos == "replace_first"},
        profile=protocol(), mode="protocol_test")


def test_independent_chunks_keep_actual_ids_offsets_and_tail():
    result = data()
    assert result["input_positions"] == 16 and result["scored_positions"] == 6
    assert result["available_source_tokens"] == 19 and result["unused_source_tokens"] == 3
    assert result["chunks"][1]["raw_input_ids"] == list(range(8, 16))
    assert result["chunks"][1]["score_positions"] == [4, 5, 6]
    assert result["chunks"][1]["target_ids"] == [13, 14, 15]
    assert result["chunks"][1]["token_offset_begin"] == 8
    assert result["chunks"][1]["token_offset_end"] == 16


def test_bos_replaces_only_first_input_not_source_or_next_targets():
    result = data("replace_first")
    for index, chunk in enumerate(result["chunks"]):
        assert chunk["raw_input_ids"][0] == index * 8
        assert chunk["input_ids"][0] == 31
        assert chunk["input_ids"][1:] == chunk["raw_input_ids"][1:]
        assert chunk["target_ids"] == [index * 8 + position for position in (5, 6, 7)]


def test_insufficient_source_is_incomplete_without_repeat_or_padding():
    with pytest.raises(InputError, match="INCOMPLETE"):
        build_chunks(list(range(15)), vocabulary=vocabulary(), bos=data()["bos"], profile=protocol(), mode="protocol_test")


def test_formal32_exact_mask_and_counts():
    profile = {**protocol(32), "context_length": 4096, "score_start": 2048, "score_end": 4095,
               "n_batch": 4096, "n_ubatch": 512}
    result = build_chunks(list(range(131080)), vocabulary=vocabulary(131080), bos={"token_id": 0, "policy": "preserve", "add_bos": False},
                          profile=profile)
    assert len(result["chunks"]) == 32
    assert result["input_positions"] == 131072
    assert result["scored_positions"] == 65504
    assert result["chunks"][31]["score_positions"] == list(range(2048, 4095))
    assert result["chunks"][31]["target_ids"][0] == 31 * 4096 + 2049
    assert result["chunks"][31]["target_ids"][-1] == 131071
    assert result["unused_source_tokens"] == 8


def test_protocol_shortcut_cannot_claim_formal32():
    result = data()
    result["mode"] = "formal_text32"
    with pytest.raises(InputError, match="INCOMPLETE"):
        validate_input(result)


@pytest.mark.parametrize("change", [
    lambda value: value["chunks"].pop(),
    lambda value: value["chunks"].append(copy.deepcopy(value["chunks"][-1])),
    lambda value: value["chunks"][1].__setitem__("index", 0),
    lambda value: value["chunks"][0]["input_ids"].__setitem__(2, 20),
    lambda value: value["chunks"][0]["raw_input_ids"].__setitem__(1, True),
    lambda value: value["chunks"][0]["score_positions"].__setitem__(0, 3),
    lambda value: value["chunks"][0]["score_positions"].__setitem__(0, 4.0),
    lambda value: value["chunks"][0]["target_ids"].__setitem__(0, 6),
    lambda value: value["chunks"][0]["target_ids"].__setitem__(0, 5.0),
    lambda value: value["chunks"][0].__setitem__("token_offset_begin", 0.0),
    lambda value: value["chunks"][0].__setitem__("input_ids_sha256", "0" * 64),
    lambda value: value["chunks"][0].__setitem__("score_identity_sha256", "0" * 64),
    lambda value: value["bos"].__setitem__("add_bos", True),
    lambda value: value["vocabulary"].__setitem__("algorithm", "self-declared"),
])
def test_required_identity_or_actual_mask_tampering_rejected(change):
    result = data()
    change(result)
    with pytest.raises(InputError):
        validate_input(result)


def test_id_digest_is_int32_little_endian_and_score_digest_is_canonical():
    ids = [1, 7, 31]
    assert ids_digest(ids) == hashlib.sha256(struct.pack("<iii", 1, 7, 31)).hexdigest()
    chunk = {"target_ids": [2], "score_positions": [1], "input_ids": [0, 1, 2]}
    assert score_digest(chunk) == hashlib.sha256(b'{"input_ids":[0,1,2],"score_positions":[1],"target_ids":[2]}').hexdigest()
    assert vocabulary_digest(["a", "中", "<pad>"]) == hashlib.sha256('["a","中","<pad>"]'.encode()).hexdigest()


def test_preflight_valid_protocol_does_not_load_model(tmp_path):
    document = data()
    dataset = tmp_path / "input.json"
    dataset.write_text(json.dumps(document))
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic metadata gate, not weights")
    (model / "config.json").write_text(json.dumps({"architectures": ["GlmAsrForConditionalGeneration"],
        "text_config": {"vocab_size": 32, "max_position_embeddings": 8}}))
    args = argparse.Namespace(dataset=dataset, dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        model_dir=model, model_sha256=hashlib.sha256((model / "model.safetensors").read_bytes()).hexdigest(), output_dir=tmp_path / "output")
    assert preflight(args) == document
    assert not args.output_dir.exists()
    args.dataset_sha256 = "0" * 64
    with pytest.raises(InputError, match="manifest SHA"):
        preflight(args)


def test_real_hf_cli_rejects_missing_chunk_before_model_access(tmp_path):
    document = data()
    document["chunks"].pop()
    path = tmp_path / "missing-chunk.json"
    path.write_text(json.dumps(document))
    completed = subprocess.run([sys.executable, "-m", "llm_quant.logits_precision.hf_reference",
        "--model-dir", str(tmp_path / "must-not-access-model"), "--model-sha256", "0" * 64,
        "--dataset", str(path), "--dataset-sha256", hashlib.sha256(path.read_bytes()).hexdigest(),
        "--output-dir", str(tmp_path / "must-not-create-output")], text=True, capture_output=True)
    assert completed.returncode == 2
    result = json.loads(completed.stderr)
    assert result["status"] == "rejected_before_model_load" and result["model_loaded"] is False
    assert "INCOMPLETE" in result["reason"]
    assert not (tmp_path / "must-not-create-output").exists()
