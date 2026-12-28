"""Current quantized storage is distinct from the unchanged BF16 source pair."""

from copy import deepcopy
import hashlib
import json
import unittest
import gguf

from llm_quant.glmasr_nano.audio_quant_plan import AudioQuantPlan, AudioTensorPlan
from llm_quant.glmasr_nano.contract import (
    ARCHITECTURE, PREFIX, REQUIRED_RUNTIME, validate_current_pair_metadata, validate_pair_metadata,
)


def pair(text_storage="bf16", audio_storage="bf16"):
    origin = {"contract_version": 1, "architecture": ARCHITECTURE,
              "source_sha256": "a" * 64, "required_runtime": REQUIRED_RUNTIME, "storage_dtype": "bf16"}
    pair_id = hashlib.sha256(json.dumps(origin, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    result = []
    for role, storage in (("text", text_storage), ("audio", audio_storage)):
        metadata = {PREFIX + key: value for key, value in origin.items()}
        metadata["general.file_type"] = int(gguf.LlamaFileType["MOSTLY_" + storage.upper()])
        metadata |= {PREFIX + "role": role, PREFIX + "storage_dtype": storage, PREFIX + "pair_id": pair_id}
        for field in ("weights_sha256", "config_sha256", "tokenizer_sha256", "tokenizer_config_sha256",
                      "processor_sha256", "chat_template_sha256", "generation_config_sha256"):
            metadata[PREFIX + field] = "b" * 64
        if storage != "bf16":
            metadata[PREFIX + "source_storage_dtype"] = "bf16"
        result.append(metadata)
    if audio_storage != "bf16":
        target = audio_storage.upper()
        tensor = AudioTensorPlan("linear.weight", "projector_linear", "BF16", target,
                                 (64, 2), (64, 2), "target-linear", "c" * 64, "d" * 64)
        plan = AudioQuantPlan("e" * 64, "f" * 64, (tensor,), mode="w4a8" if target == "Q4_0_64" else "w8a8")
        result[1].update(plan.to_metadata())
    return result


class CurrentPairTests(unittest.TestCase):
    def test_all_explicit_current_storage_pairs_preserve_origin(self):
        for text_storage in ("bf16", "q8_0_64", "q4_0_64"):
            for audio_storage in ("bf16", "q8_0_64", "q4_0_64"):
                with self.subTest(text=text_storage, audio=audio_storage):
                    text, audio = pair(text_storage, audio_storage)
                    before = deepcopy((text, audio))
                    self.assertEqual(validate_current_pair_metadata(text, audio),
                                     {"text": text_storage, "audio": audio_storage})
                    self.assertEqual((text, audio), before)

    def test_bf16_source_api_still_rejects_quantized_inputs(self):
        for storage in ("q8_0_64", "q4_0_64"):
            with self.assertRaisesRegex(ValueError, "storage/runtime contract"):
                validate_pair_metadata(*pair(storage, "bf16"))

    def test_current_quantization_requires_explicit_bf16_origin(self):
        for role in (0, 1):
            text, audio = pair("q4_0_64", "q4_0_64")
            (text, audio)[role].pop(PREFIX + "source_storage_dtype")
            with self.assertRaisesRegex(ValueError, "explicit BF16 source storage"):
                validate_current_pair_metadata(text, audio)

    def test_source_and_semantic_guards_survive_current_storage(self):
        for field in ("source_sha256", "weights_sha256", "pair_id", "config_sha256", "tokenizer_sha256",
                      "tokenizer_config_sha256", "processor_sha256", "chat_template_sha256", "generation_config_sha256"):
            with self.subTest(field=field):
                text, audio = pair("q8_0_64", "q4_0_64")
                text[PREFIX + field] = "0" * 64
                with self.assertRaisesRegex(ValueError, "Mismatched GLM-ASR source pair field"):
                    validate_current_pair_metadata(text, audio)

    def test_current_storage_cannot_replace_source_pair_contract(self):
        text, audio = pair("q4_0_64", "q4_0_64")
        forged = {field: text[PREFIX + field] for field in (
            "contract_version", "architecture", "source_sha256", "storage_dtype", "required_runtime")}
        digest = hashlib.sha256(json.dumps(forged, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        text[PREFIX + "pair_id"] = audio[PREFIX + "pair_id"] = digest
        with self.assertRaisesRegex(ValueError, "BF16 origin contract"):
            validate_current_pair_metadata(text, audio)

    def test_legacy_plan_or_current_scale_and_hash_required(self):
        text, audio = pair("bf16", "q4_0_64")
        no_plan = {key: value for key, value in audio.items() if not key.startswith("reex.audio.quant.")}
        with self.assertRaisesRegex(ValueError, "audio Q64 scale dtype"):
            validate_current_pair_metadata(text, no_plan)
        no_plan[PREFIX + "quant.scale_dtype"] = "bf16"
        with self.assertRaisesRegex(ValueError, "audio payload SHA256"):
            validate_current_pair_metadata(text, no_plan)
        no_plan[PREFIX + "audio.payload_sha256"] = "a" * 64
        self.assertEqual(validate_current_pair_metadata(text, no_plan)["audio"], "q4_0_64")
        no_plan["general.file_type"] = int(gguf.LlamaFileType.MOSTLY_Q8_0)
        with self.assertRaisesRegex(ValueError, "file type disagrees"):
            validate_current_pair_metadata(text, no_plan)
        for storage in ("bf16", "q8_0_64"):
            changed = dict(audio, **{PREFIX + "storage_dtype": storage})
            with self.assertRaisesRegex(ValueError, "Current audio storage disagrees"):
                validate_current_pair_metadata(text, changed)

    def test_wrong_role_runtime_storage_and_expected_source(self):
        for field, value, reason in (("role", "audio", "role or source architecture"),
                                     ("required_runtime", "OTHER", "storage/runtime"),
                                     ("storage_dtype", "f16", "storage/runtime")):
            text, audio = pair("q8_0_64", "q8_0_64")
            text[PREFIX + field] = value
            with self.assertRaisesRegex(ValueError, reason):
                validate_current_pair_metadata(text, audio)
        with self.assertRaisesRegex(ValueError, "expected source identity"):
            validate_current_pair_metadata(*pair(), expected_source="0" * 64)


if __name__ == "__main__":
    unittest.main()
