"""Audio Q64 format tests use tiny descriptor-driven models and literal blocks."""

import hashlib
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import gguf
import numpy as np
import torch

from llm_quant.glmasr_nano.audio_quant import (
    describe_audio_tensors, export_audio_q8, export_audio_q4, metadata_values, read_audio_gguf,
    reference_q8_payload, reference_q4_payload, verify_audio_export,
)
from llm_quant.glmasr_nano.audio_quant_plan import AudioQuantPlan, AudioTensorPlan, PREFIX
from llm_quant.glmasr_nano.contract import _digest, pair_metadata_keys, sha256_file
from llm_quant.gptq.q8_0_64 import (
    dequantize_q8_0_64, pack_q8_0_64 as pack_codes, quantize_with_scales, unpack_q8_0_64,
)
from vision_quant.q8_0_64 import fake_quantize_q8_0_64, pack_q8_0_64
from llm_quant.gptq.q4_0_64 import (
    dequantize_q4_0_64, pack_q4_0_64 as pack_q4_codes, quantize_q4_0_64,
    quantize_with_scales as quantize_q4_with_scales, unpack_q4_0_64,
)


def fixture_metadata(layers=2):
    return {
        "general.architecture": "clip", "general.file_type": int(gguf.LlamaFileType.MOSTLY_BF16),
        "clip.has_vision_encoder": False, "clip.has_audio_encoder": True,
        "clip.audio.projector_type": "glmasr_nano", "reex.glmasr.audio.schema_version": 1,
        "clip.audio.embedding_length": 64, "clip.audio.feed_forward_length": 128,
        "clip.audio.num_mel_bins": 64, "clip.audio.block_count": layers,
        "reex.glmasr.audio.projector.input_dimension": 128,
        "reex.glmasr.audio.projector.hidden_dimension": 128,
        "reex.glmasr.audio.projector.output_dimension": 64,
        "reex.glmasr.audio.weight_storage": "BF16",
    }


def source_pair_metadata(role):
    contract = {
        "contract_version": 1, "architecture": "GlmAsrForConditionalGeneration",
        "source_sha256": "1" * 64, "storage_dtype": "bf16", "required_runtime": "REEX_GLM_ASR_NANO",
    }
    result = {key: "2" * 64 for key in pair_metadata_keys()}
    result.update({"reex.glmasr." + key: value for key, value in contract.items()})
    result.update({"reex.glmasr.role": role, "reex.glmasr.pair_id": _digest(contract)})
    return result


def write_fixture(path, metadata, tensors):
    writer = gguf.GGUFWriter(path, metadata["general.architecture"])
    for key, value in metadata.items():
        if key == "general.architecture":
            continue
        if type(value) is bool:
            writer.add_bool(key, value)
        elif type(value) is int:
            writer.add_uint32(key, value)
        elif isinstance(value, list):
            writer.add_key_value(key, value, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
        else:
            writer.add_string(key, value)
    for name, array, tensor_type in tensors:
        writer.add_tensor(name, array, raw_dtype=tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def create_fixture_pair(root):
    audio, text = root / "audio-bf16.gguf", root / "text-bf16.gguf"
    metadata = fixture_metadata() | source_pair_metadata("audio")
    tensors = []
    for index, (name, description) in enumerate(sorted(describe_audio_tensors(metadata).items())):
        values = (torch.arange(np.prod(description.shape), dtype=torch.float32).reshape(tuple(reversed(description.shape))) % 251 - 125) / (127 + index)
        bits = values.to(torch.bfloat16).view(torch.uint16).numpy()
        tensors.append((name, bits, gguf.GGMLQuantizationType.BF16))
    write_fixture(audio, metadata, tensors)
    write_fixture(text, {"general.architecture": "llama", "general.file_type": 32} | source_pair_metadata("text"),
                  [("token_embd.weight", np.zeros((2, 64), dtype=np.uint16), gguf.GGMLQuantizationType.BF16)])
    return audio, text


class AudioQ8PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_and_literal_round_away_block(self):
        self.assertEqual(pack_q8_0_64(torch.zeros(1, 64), scale_dtype="bf16").numpy().tobytes(), bytes(66))
        block = torch.zeros(1, 64)
        block[0, :8] = torch.tensor([127, -127, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5])
        expected_codes = bytes([127, 129, 1, 255, 2, 254, 3, 253]) + bytes(56)
        packed = pack_q8_0_64(block, scale_dtype="bf16")
        self.assertEqual(packed.numpy().tobytes(), bytes([0x80, 0x3f]) + expected_codes)
        codes, scales = unpack_q8_0_64(packed, scale_dtype="bf16")
        self.assertEqual(scales.dtype, torch.bfloat16)
        self.assertEqual(codes[0, :8].tolist(), [127, -127, 1, -1, 2, -2, 3, -3])
        self.assertTrue(torch.equal(dequantize_q8_0_64(codes, scales, scale_dtype="bf16"), codes.to(torch.float32)))

    def test_bf16_scale_bits_and_ties_to_even(self):
        rows = torch.zeros(3, 64)
        rows[:, 0] = torch.tensor([128, 127 * 1.00390625, 127 * 1.01171875])
        rows[:, 1] = -rows[:, 0]
        packed = pack_q8_0_64(rows, scale_dtype="bf16")
        self.assertEqual(packed[:, :2].tolist(), [[0x81, 0x3f], [0x80, 0x3f], [0x82, 0x3f]])
        self.assertEqual(packed[:, 2:4].tolist(), [[127, 129]] * 3)
        self.assertEqual(packed.numel(), 3 * 66)
        self.assertFalse(torch.equal(packed, pack_q8_0_64(rows, scale_dtype="fp16")))
        _, _, scales = fake_quantize_q8_0_64(rows, return_codes=True, scale_dtype="bf16")
        self.assertEqual(scales.dtype, torch.bfloat16)

    def test_clip_and_explicit_scale_pack(self):
        values = torch.tensor([[200, -200, 0.5, -0.5] + [0] * 60])
        scales = torch.ones(1, 1, dtype=torch.bfloat16)
        codes = quantize_with_scales(values.reshape(1, 1, 64), scales[..., None], scale_dtype="bf16").reshape(1, 64)
        self.assertEqual(codes[0, :4].tolist(), [127, -127, 1, -1])
        packed = pack_codes(codes, scales, scale_dtype="bf16")
        self.assertEqual(packed[0, :6].tolist(), [0x80, 0x3f, 127, 129, 1, 255])

    def test_independent_numpy_reference_and_nonfinite_rejection(self):
        values = (torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128) - 177).to(torch.bfloat16)
        expected = reference_q8_payload(values.view(torch.uint16).numpy())
        self.assertTrue(np.array_equal(pack_q8_0_64(values, scale_dtype="bf16").numpy(), expected))
        tiny = torch.zeros(1, 64, dtype=torch.bfloat16)
        tiny[0, 0] = torch.finfo(torch.bfloat16).tiny
        self.assertTrue(np.array_equal(pack_q8_0_64(tiny, scale_dtype="bf16").numpy(), reference_q8_payload(tiny.view(torch.uint16).numpy())))
        for bad in (float("nan"), float("inf")):
            values[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "NaN|Inf"):
                pack_q8_0_64(values, scale_dtype="bf16")


class AudioPlanTests(unittest.TestCase):
    def plan(self):
        return AudioQuantPlan("1" * 64, "2" * 64, (
            AudioTensorPlan("a.weight", "encoder_mlp_up", "BF16", "Q8_0_64", (64, 128), (64, 128), "target-linear", "3" * 64, "4" * 64),
            AudioTensorPlan("b.bias", "bias", "BF16", "BF16", (128,), (128,), "bias", "5" * 64, "5" * 64),
        ))

    def test_complete_metadata_roundtrip_and_literal_canonical(self):
        plan = self.plan()
        expected = "reex-audio-quant-plan-v1\naudio\nw8a8\n64\nbf16\nbf16\n0\nbasic-quantization\n" + "1" * 64 + "\n" + "2" * 64 + "\n"
        expected += "a.weight\tencoder_mlp_up\tBF16\tQ8_0_64\t64,128\t64,128\ttarget-linear\t" + "3" * 64 + "\t" + "4" * 64 + "\n"
        expected += "b.bias\tbias\tBF16\tBF16\t128\t128\tbias\t" + "5" * 64 + "\t" + "5" * 64 + "\n"
        self.assertEqual(plan.canonical_bytes(), expected.encode("ascii"))
        self.assertEqual(plan.digest, hashlib.sha256(expected.encode("ascii")).hexdigest())
        self.assertEqual(AudioQuantPlan.from_metadata(plan.to_metadata()), plan)
        self.assertEqual(plan.tensors[0].payload_bytes, 128 * 66)

    def test_reject_corrupt_policy_arrays_role_shape_and_digest(self):
        changes = {
            "modality": "vision", "schema_version": 2, "scale_dtype": "fp16", "block_size": 32,
            "fallback_dtype": "f16", "pad": True, "plan_sha256": "0" * 64,
            "tensor_names": ["a.weight", "a.weight"], "stored_shapes": ["65,128", "128"],
            "logical_shapes": ["64,128", "0"], "tensor_types": ["Q8_0_64", "F16"],
            "tensor_roles": ["bias", "bias"], "source_types": ["F16", "BF16"],
            "reasons": ["target-linear", "convolution"], "payload_sha256": ["4" * 64, "6" * 64],
            "source_bf16_audio_sha256": "not-a-digest",
        }
        for key, value in changes.items():
            metadata = self.plan().to_metadata()
            metadata[PREFIX + key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                AudioQuantPlan.from_metadata(metadata)
        for mutation in ("missing", "unknown", "short-array", "wrong-scalar-type"):
            metadata = self.plan().to_metadata()
            if mutation == "missing":
                del metadata[PREFIX + "source_types"]
            elif mutation == "unknown":
                metadata[PREFIX + "unknown"] = True
            elif mutation == "short-array":
                metadata[PREFIX + "tensor_types"] = ["Q8_0_64"]
            else:
                metadata[PREFIX + "block_size"] = 64.0
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                AudioQuantPlan.from_metadata(metadata)

    def test_roles_reject_retained_linear_and_target_vector(self):
        for role, kind, shape, reason in (
            ("normalization", "BF16", (64, 64), "normalization"),
            ("bias", "BF16", (64, 64), "bias"),
            ("convolution", "BF16", (64,), "convolution"),
            ("encoder_mlp_up", "Q8_0_64", (64, 1), "target-linear"),
        ):
            with self.subTest(role=role), self.assertRaises(ValueError):
                AudioTensorPlan("a.weight", role, "BF16", kind, shape, shape, reason, "3" * 64, "3" * 64)

    def test_inventory_derives_layer_count_and_dimensions(self):
        for layers in (1, 2, 3):
            descriptions = describe_audio_tensors(fixture_metadata(layers))
            self.assertEqual(len(descriptions), 15 * layers + 10)
            self.assertEqual(sum(item.quantize for item in descriptions.values()), 6 * layers + 2)
        metadata = fixture_metadata()
        metadata["clip.has_vision_encoder"] = True
        with self.assertRaisesRegex(ValueError, "pure audio"):
            describe_audio_tensors(metadata)

    def test_q4_has_explicit_v2_policy_and_rejects_mixed_or_disguised_formats(self):
        q8 = self.plan()
        target, retained = q8.tensors
        q4_target = AudioTensorPlan(target.name, target.role, "BF16", "Q4_0_64", target.logical_shape,
                                    target.stored_shape, target.reason, target.source_payload_sha256, target.payload_sha256)
        q4 = AudioQuantPlan(q8.source_bf16_audio_sha256, q8.source_bf16_text_sha256, (q4_target, retained), mode="w4a8")
        self.assertTrue(q4.canonical_bytes().startswith(b"reex-audio-quant-plan-v2\naudio\nw4a8\n64\nbf16\n"))
        self.assertEqual(q4_target.payload_bytes, 128 * 34)
        self.assertEqual(q4.to_metadata()[PREFIX + "schema_version"], 2)
        self.assertEqual(AudioQuantPlan.from_metadata(q4.to_metadata()), q4)
        for mode, tensors in (("w8a8", (q4_target, retained)), ("w4a8", q8.tensors), ("w4a8", (target, q4_target, retained))):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                AudioQuantPlan(q8.source_bf16_audio_sha256, q8.source_bf16_text_sha256, tensors, mode=mode)
        for key, value in (("schema_version", 1), ("mode", "w8a8"), ("scale_dtype", "fp16"), ("block_size", 32)):
            metadata = q4.to_metadata()
            metadata[PREFIX + key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                AudioQuantPlan.from_metadata(metadata)


class AudioQ4PackTests(unittest.TestCase):
    def test_literal_zero_and_signed_nibble_order(self):
        zero = quantize_q4_0_64(torch.zeros(1, 64), scale_dtype="bf16").packed
        self.assertEqual(zero.numpy().tobytes(), b"\x00\x80" + bytes(32))
        values = torch.zeros(1, 64)
        values[0, :8] = torch.tensor([-8, 7, .5, -.5, 1.5, -1.5, 2.5, -2.5])
        values[0, 32:40] = torch.tensor([7, -8, -.5, .5, -1.5, 1.5, -2.5, 2.5])
        packed = quantize_q4_0_64(values, scale_dtype="bf16").packed
        self.assertEqual(packed.numpy().tobytes(), b"\x80\x3f" + bytes([0x78, 0x87, 0, 0, 0xe2, 0x2e, 0xe2, 0x2e]) + bytes(24))
        codes, scales = unpack_q4_0_64(packed, scale_dtype="bf16")
        self.assertEqual(codes[0, :8].tolist(), [-8, 7, 0, 0, 2, -2, 2, -2])
        self.assertTrue(torch.equal(dequantize_q4_0_64(codes, scales), codes.float()))

    def test_bf16_scale_rne_and_unrounded_scale_search(self):
        values = torch.zeros(2, 64)
        values[:, 0] = torch.tensor([-8 * 1.00390625, -8 * 1.01171875])
        result = quantize_q4_0_64(values, scale_dtype="bf16")
        self.assertEqual(result.packed[:, :2].tolist(), [[0x80, 0x3f], [0x82, 0x3f]])
        self.assertEqual(result.codes[:, 0].tolist(), [-8, -8])
        self.assertEqual(result.scales.dtype, torch.bfloat16)
        values[0, 1] = 0.501
        self.assertEqual(quantize_q4_0_64(values, scale_dtype="bf16").codes[0, 1].item(), 0)
        self.assertEqual(quantize_q4_with_scales(values.reshape(2, 1, 64), result.scales[..., None])[0, 0, 1].item(), 1)

    def test_clip_boundary_and_all_signed_codes_roundtrip(self):
        values = torch.tensor([[100, -100, .5, 1.5, 2.5, -.5, -1.5, -2.5] + [0] * 56])
        scales = torch.ones(1, 1, dtype=torch.bfloat16)
        codes = quantize_q4_with_scales(values.reshape(1, 1, 64), scales[..., None]).reshape(1, 64)
        self.assertEqual(codes[0, :8].tolist(), [7, -8, 0, 2, 2, 0, -2, -2])
        codes = torch.arange(-8, 8, dtype=torch.int8).repeat(4).reshape(1, 64)
        packed = pack_q4_codes(codes, -scales)
        unpacked, restored = unpack_q4_0_64(packed)
        self.assertTrue(torch.equal(codes, unpacked))
        self.assertTrue(torch.equal(restored, -scales))
        self.assertTrue(torch.equal(dequantize_q4_0_64(unpacked, restored), -codes.float()))

    def test_independent_oracle_and_nonfinite_rejection(self):
        values = (torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128) - 177).to(torch.bfloat16)
        expected = reference_q4_payload(values.view(torch.uint16).numpy())
        np.testing.assert_array_equal(quantize_q4_0_64(values, scale_dtype="bf16").packed.numpy(), expected)
        for bad in (float("nan"), float("inf"), -float("inf")):
            values[0, 0] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "NaN|Inf"):
                quantize_q4_0_64(values, scale_dtype="bf16")
            with self.subTest(reference=bad), self.assertRaisesRegex(ValueError, "finite"):
                reference_q4_payload(values.view(torch.uint16).numpy())


class AudioExportTests(unittest.TestCase):
    def test_full_q4_direct_export_and_all_tensor_oracle(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_audio, source_text = create_fixture_pair(root)
            kwargs = {"expected_audio_sha256": sha256_file(source_audio), "expected_text_sha256": sha256_file(source_text)}
            report = export_audio_q4(source_audio, source_text, root / "q4", **kwargs)
            self.assertEqual(report["dtype_counts"], {"Q4_0_64": 14, "BF16": 26})
            self.assertTrue(all(row["independent_payload_match"] for row in report["tensors"]))
            artifact = Path(report["artifact"]["path"])
            plan = AudioQuantPlan.from_metadata(metadata_values(read_audio_gguf(artifact)))
            self.assertEqual(plan.mode, "w4a8")
            for case in ("payload-bit", "truncate", "overlap", "unaligned", "type", "shape"):
                candidate = root / (case + ".gguf")
                shutil.copy2(artifact, candidate)
                reader = read_audio_gguf(candidate)
                tensor = next(item for item in reader.tensors if item.tensor_type == gguf.GGMLQuantizationType.Q4_0_64
                              and item.data_offset > reader.data_offset)
                with candidate.open("r+b") as stream:
                    if case == "payload-bit":
                        stream.seek(tensor.data_offset + 3)
                        stream.write(bytes([int(tensor.data.view(np.uint8).reshape(-1)[3]) ^ 1]))
                    elif case == "truncate":
                        stream.truncate(reader.tensors[-1].data_offset + reader.tensors[-1].n_bytes - 1)
                    else:
                        part = tensor.field.parts[5 if case in ("overlap", "unaligned") else 4 if case == "type" else 3]
                        stream.seek(part.ctypes.data - reader.data.ctypes.data)
                        stream.write(struct.pack("<Q", 0 if case == "overlap" else 1) if case in ("overlap", "unaligned") else
                                     struct.pack("<I", int(gguf.GGMLQuantizationType.Q8_0_64)) if case == "type" else struct.pack("<Q", int(tensor.shape[0]) + 1))
                with self.subTest(case=case), self.assertRaises(ValueError):
                    verify_audio_export(source_audio, source_text, candidate, **kwargs)

    def test_full_direct_export_readback_and_physical_negative_cases(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_audio, source_text = create_fixture_pair(root)
            audio_sha, text_sha = sha256_file(source_audio), sha256_file(source_text)
            kwargs = {"expected_audio_sha256": audio_sha, "expected_text_sha256": text_sha}
            report = export_audio_q8(source_audio, source_text, root / "output", **kwargs)
            self.assertEqual(report["dtype_counts"], {"Q8_0_64": 14, "BF16": 26})
            self.assertEqual(report["tensor_count"], 40)
            self.assertTrue(all(row["independent_payload_match"] for row in report["tensors"]))
            artifact = Path(report["artifact"]["path"])
            plan = AudioQuantPlan.from_metadata(metadata_values(read_audio_gguf(artifact)))
            self.assertEqual(plan.digest, report["plan_sha256"])
            self.assertEqual(sha256_file(source_audio), audio_sha)
            self.assertEqual(sha256_file(source_text), text_sha)
            with self.assertRaises(FileExistsError):
                export_audio_q8(source_audio, source_text, root / "output", **kwargs)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                verify_audio_export(source_audio, source_text, artifact, expected_audio_sha256="0" * 64, expected_text_sha256=text_sha)
            for case in ("payload-bit", "truncate", "overlap", "unaligned", "type", "shape"):
                candidate = root / (case + ".gguf")
                shutil.copy2(artifact, candidate)
                reader = read_audio_gguf(candidate)
                tensor = reader.tensors[1]
                with candidate.open("r+b") as stream:
                    if case == "payload-bit":
                        stream.seek(tensor.data_offset + 3)
                        stream.write(bytes([int(tensor.data.view(np.uint8).reshape(-1)[3]) ^ 1]))
                    elif case == "truncate":
                        stream.truncate(reader.tensors[-1].data_offset + reader.tensors[-1].n_bytes - 1)
                    else:
                        part = tensor.field.parts[5 if case in ("overlap", "unaligned") else 4 if case == "type" else 3]
                        stream.seek(part.ctypes.data - reader.data.ctypes.data)
                        stream.write(struct.pack("<Q", 0 if case == "overlap" else 1) if case in ("overlap", "unaligned") else
                                     struct.pack("<I", int(gguf.GGMLQuantizationType.F16)) if case == "type" else struct.pack("<Q", int(tensor.shape[0]) + 1))
                with self.subTest(case=case), self.assertRaises(ValueError):
                    verify_audio_export(source_audio, source_text, candidate, **kwargs)
            bad_audio = root / "wrong-source.gguf"
            metadata = fixture_metadata() | source_pair_metadata("audio")
            metadata["reex.glmasr.source_sha256"] = "9" * 64
            source = read_audio_gguf(source_audio)
            write_fixture(bad_audio, metadata, [(item.name, item.data, item.tensor_type) for item in source.tensors])
            with self.assertRaisesRegex(ValueError, "Mismatched|pair ID"):
                export_audio_q8(bad_audio, source_text, root / "wrong-source-output", expected_audio_sha256=sha256_file(bad_audio), expected_text_sha256=text_sha)


if __name__ == "__main__":
    unittest.main()
