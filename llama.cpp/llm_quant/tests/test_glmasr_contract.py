import json
from pathlib import Path
import shutil
import tempfile
import unittest

from llm_quant.glmasr_nano.contract import (
    ARCHITECTURE, REQUIRED_FILES, add_pair_metadata, build_source_identity,
    pair_metadata, validate_pair_metadata,
)


class PairContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = Path(self.temp.name) / "source"
        self.model.mkdir()
        for name in REQUIRED_FILES:
            (self.model / name).write_text("{}")
        (self.model / "config.json").write_text(json.dumps({
            "architectures": [ARCHITECTURE], "model_type": "glmasr",
        }))
        (self.model / "model.safetensors").write_bytes(b"identity-only fixture")

    def test_identity_depends_on_contents_not_directory(self):
        copy = Path(self.temp.name) / "copy"
        shutil.copytree(self.model, copy)
        self.assertEqual(build_source_identity(self.model), build_source_identity(copy))
        (copy / "tokenizer.json").write_text('{"changed":true}')
        self.assertNotEqual(build_source_identity(self.model)["source_sha256"], build_source_identity(copy)["source_sha256"])

    def test_consumed_model_card_changes_source_and_pair_identity(self):
        previous = pair_metadata(self.model, "text")
        (self.model / "README.md").write_text("---\nlicense: mit\n---\n")
        current = pair_metadata(self.model, "text")
        self.assertNotEqual(previous["reex.glmasr.source_sha256"], current["reex.glmasr.source_sha256"])
        self.assertNotEqual(previous["reex.glmasr.pair_id"], current["reex.glmasr.pair_id"])

    def test_pair_roles_share_identity_and_writable_metadata(self):
        text = pair_metadata(self.model, "text")
        audio = pair_metadata(self.model, "audio")
        validate_pair_metadata(text, audio, build_source_identity(self.model)["source_sha256"])
        self.assertEqual({key for key in text if text[key] != audio[key]}, {"reex.glmasr.role"})
        class Writer:
            def __init__(self):
                self.values = {}
            def add_uint32(self, key, value):
                self.values[key] = value
            def add_string(self, key, value):
                self.values[key] = value
        writer = Writer()
        self.assertEqual(add_pair_metadata(writer, self.model, "audio"), audio)
        self.assertEqual(writer.values, audio)

    def test_changed_weights_produce_a_different_pair_and_are_rejected(self):
        text = pair_metadata(self.model, "text")
        (self.model / "model.safetensors").write_bytes(b"different source bytes")
        audio = pair_metadata(self.model, "audio")
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            validate_pair_metadata(text, audio)

    def test_missing_required_source_and_path_traversal_shards_are_rejected(self):
        (self.model / "processor_config.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing required file"):
            pair_metadata(self.model, "audio")
        (self.model / "processor_config.json").write_text("{}")
        (self.model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"tensor": "../outside.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "Invalid safetensors shard"):
            build_source_identity(self.model)

    def test_unknown_version_wrong_role_missing_fields_and_forged_id_are_rejected(self):
        text = pair_metadata(self.model, "text")
        audio = pair_metadata(self.model, "audio")
        for key, value in [("contract_version", 2), ("role", "text"), ("storage_dtype", "f16")]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                validate_pair_metadata(text, {**audio, "reex.glmasr." + key: value})
        with self.assertRaisesRegex(ValueError, "missing pair metadata"):
            validate_pair_metadata(text, {})
        forged_text = {**text, "reex.glmasr.pair_id": "a" * 64}
        forged_audio = {**audio, "reex.glmasr.pair_id": "a" * 64}
        with self.assertRaisesRegex(ValueError, "pair ID"):
            validate_pair_metadata(forged_text, forged_audio)


if __name__ == "__main__":
    unittest.main()
