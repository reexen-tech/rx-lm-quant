from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch

from llm_quant.artifacts import build_source_signature
from vision_quant.plan import (
    ResolvedVisionQuantPlan,
    VisionQuantPolicy,
    VisionTensorPlan,
)
from vision_quant.scripts.compare_vlppl import MAGIC
from vision_quant.scripts.paired_bootstrap import paired_bootstrap
from vision_quant.sidecar import (
    FORMAT_VISION_QUANT_PLAN,
    load_vision_sidecar,
    write_vision_sidecar,
)

TOOLS_DIR = Path(__file__).resolve().parents[2] / "vision_quant" / "scripts"

FFN_DOWN_DIM = 4352
VOCAB = 3

ATTN_NAMES = [
    "model.visual.blocks.0.attn.qkv.weight",
    "model.visual.blocks.0.attn.proj.weight",
    "model.visual.blocks.1.attn.qkv.weight",
    "model.visual.blocks.1.attn.proj.weight",
]
FFN_UP_NAMES = [
    "model.visual.blocks.0.mlp.linear_fc1.weight",
    "model.visual.blocks.1.mlp.linear_fc1.weight",
]
FFN_DOWN_NAMES = [
    "model.visual.blocks.0.mlp.linear_fc2.weight",
    "model.visual.blocks.1.mlp.linear_fc2.weight",
]
MERGER_NAMES = [
    "model.visual.merger.linear_fc1.weight",
    "model.visual.merger.linear_fc2.weight",
]


def _quantized_mixed_tensor(name: str, rows: int, cols: int, quant_format: str):
    value = torch.randn(rows, cols).float()
    if quant_format == "Q4_0_64":
        from vision_quant.q4_0_64 import fake_quantize_q4_0_64

        weight, _codes, scales = fake_quantize_q4_0_64(
            value, scale_dtype="bf16", return_codes=True
        )
    else:
        from vision_quant.q8_0_64 import fake_quantize_q8_0_64

        weight, _codes, scales = fake_quantize_q8_0_64(
            value, scale_dtype="bf16", return_codes=True
        )
    return name, weight, scales


def _build_mixed_sidecar(directory: Path) -> Path:
    source = directory / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")

    weights: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    tensor_formats: dict[str, str] = {}

    specs = [
        ("model.visual.blocks.0.attn.qkv.weight", 256, 128, "Q8_0_64"),
        ("model.visual.blocks.0.attn.proj.weight", 128, 128, "Q8_0_64"),
        ("model.visual.blocks.1.attn.qkv.weight", 256, 128, "Q8_0_64"),
        ("model.visual.blocks.1.attn.proj.weight", 128, 128, "Q8_0_64"),
        ("model.visual.blocks.0.mlp.linear_fc1.weight", 128, 128, "Q4_0_64"),
        ("model.visual.blocks.1.mlp.linear_fc1.weight", 128, 128, "Q4_0_64"),
        ("model.visual.blocks.0.mlp.linear_fc2.weight", 128, FFN_DOWN_DIM, "Q8_0_64"),
        ("model.visual.blocks.1.mlp.linear_fc2.weight", 128, FFN_DOWN_DIM, "Q8_0_64"),
        ("model.visual.merger.linear_fc1.weight", 128, 256, "Q8_0_64"),
        ("model.visual.merger.linear_fc2.weight", 128, 256, "Q8_0_64"),
    ]
    for name, rows, cols, quant_format in specs:
        key, weight, scale = _quantized_mixed_tensor(name, rows, cols, quant_format)
        weights[key] = weight
        scales[key] = scale
        tensor_formats[key] = quant_format

    tensor_stats = [
        {
            "name": name.removeprefix("model.visual.").removesuffix(".weight"),
            "shape": (
                [weights[name].shape[0], 4304]
                if name in FFN_DOWN_NAMES
                else list(weights[name].shape)
            ),
            "source_name": name,
            "target_dtype": tensor_formats[name],
            "role": (
                "attention"
                if ".attn." in name
                else "mlp_expand"
                if ".mlp.linear_fc1." in name
                else "mlp_reduce"
                if ".mlp.linear_fc2." in name
                else "projection"
            ),
        }
        for name in weights
    ]
    policy = VisionQuantPolicy(
        mode="w8w4a8",
        scale_dtype="bf16",
        fallback_dtype="bf16",
        pad=True,
        weight_quantization="ptq4vit",
    )

    manifest = write_vision_sidecar(
        directory / "sidecar",
        weights=weights,
        scales=scales,
        source_signature=build_source_signature(source),
        quantization_config={"vision_policy": policy.to_dict()},
        calibration_samples=[{"id": "one"}],
        tensor_stats=tensor_stats,
        skipped_tensors=[],
        feature_metrics={"cosine": 1.0},
        format=FORMAT_VISION_QUANT_PLAN,
        tensor_formats=tensor_formats,
    )
    return manifest.parent


def _run_tool(script: str, *args: str) -> subprocess.CompletedProcess:
    import os

    env = dict(os.environ)
    repo_root = str(TOOLS_DIR.parents[1])
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing}" if existing else repo_root
    return subprocess.run(
        [sys.executable, str(TOOLS_DIR / script), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo_root,
    )


def _write_string(handle, value: str) -> None:
    encoded = value.encode("utf-8")
    handle.write(struct.pack("=I", len(encoded)))
    handle.write(encoded)


def _write_vlppl(
    path: Path,
    logits: list[list[float]],
    *,
    sample_id: str = "sample-1",
) -> None:
    rows = [
        (10, 10, 0, -1, 0),
        (11, 11, -1, 0, 1),
        (12, 12, -1, 1, 2),
    ]
    with path.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("=iQ", VOCAB, 1))
        _write_string(handle, sample_id)
        handle.write(struct.pack("=QQi", 123, 3, 3))
        handle.write(struct.pack("=I", 1))
        handle.write(struct.pack("=IQi", 0, 3, 3))
        _write_string(handle, "")
        handle.write(struct.pack("=Iii", 2, 1, 2))
        handle.write(struct.pack("=I", len(rows)))
        for row in rows:
            handle.write(struct.pack("=Qiiii", *row))
        for row_logits in logits:
            handle.write(struct.pack(f"={VOCAB}f", *row_logits))


def test_derive_paired_sidecar_deterministic_and_report(tmp_path: Path) -> None:
    source = _build_mixed_sidecar(tmp_path)
    out1 = tmp_path / "paired-1"
    out2 = tmp_path / "paired-2"
    report1 = tmp_path / "report1.json"
    report2 = tmp_path / "report2.json"

    result = _run_tool(
        "derive_paired_sidecar.py",
        "--source", str(source),
        "--output", str(out1),
        "--drop-role", "mlp_reduce",
        "--report", str(report1),
        "--expected-drop", "2",
    )
    assert result.returncode == 0, result.stderr

    loaded = load_vision_sidecar(out1)
    assert len(loaded.weights) == 8
    assert all(".mlp.linear_fc2.weight" not in name for name in loaded.weights)
    assert loaded.manifest["vision_policy"]["pad"] is False
    assert all(
        loaded.manifest["source_tensor_plan"][name]["storage_type"] == "BF16"
        for name in FFN_DOWN_NAMES
    )
    stats_names = {entry["source_name"] for entry in loaded.manifest["tensor_stats"]}
    assert stats_names == set(loaded.weights)

    report = json.loads(report1.read_text(encoding="utf-8"))
    assert report["dropped_count"] == 2
    assert report["kept_count"] == 8
    assert report["reloaded_validation"] == "ok"
    assert report["dropped_keys"] == sorted(FFN_DOWN_NAMES)

    result = _run_tool(
        "derive_paired_sidecar.py",
        "--source", str(source),
        "--output", str(out2),
        "--drop-role", "mlp_reduce",
        "--report", str(report2),
        "--expected-drop", "2",
    )
    assert result.returncode == 0, result.stderr
    for filename in ("vision_weights.safetensors", "vision_scales.safetensors"):
        assert (out1 / filename).read_bytes() == (out2 / filename).read_bytes()


def test_derive_paired_sidecar_dry_run_and_rejects_existing(tmp_path: Path) -> None:
    source = _build_mixed_sidecar(tmp_path)
    result = _run_tool(
        "derive_paired_sidecar.py",
        "--source", str(source),
        "--output", str(tmp_path / "never"),
        "--drop-role", "mlp_reduce",
        "--report", str(tmp_path / "never.json"),
        "--expected-drop", "2",
        "--dry-run-verify",
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "never").exists()

    result = _run_tool(
        "derive_paired_sidecar.py",
        "--source", str(source),
        "--output", str(source),
        "--drop-role", "mlp_reduce",
        "--report", str(tmp_path / "r.json"),
        "--expected-drop", "2",
    )
    assert result.returncode != 0

    result = _run_tool(
        "derive_paired_sidecar.py",
        "--source", str(source),
        "--output", str(tmp_path / "bad"),
        "--drop-role", "mlp_reduce",
        "--report", str(tmp_path / "bad.json"),
        "--expected-drop", "27",
    )
    assert result.returncode != 0


def test_read_gguf_round_trip_with_repo_writer(tmp_path: Path) -> None:
    gguf_py_dir = TOOLS_DIR.parents[1] / "gguf-py"
    sys.path.insert(0, str(gguf_py_dir))
    try:
        import gguf as gguf_pkg
    finally:
        sys.path.remove(str(gguf_py_dir))

    import hashlib

    from vision_quant.scripts.check_ab_identity import (
        gguf_tensor_nbytes,
        gguf_tensor_sha256,
        read_gguf,
    )

    path = tmp_path / "fixture.gguf"
    writer = gguf_pkg.GGUFWriter(path, arch="clip")
    writer.add_string("general.name", "fixture")
    writer.add_uint32("fixture.input_dim", 4304)
    writer.add_array("general.tags", ["a", "b"])
    # BF16 tensor: 16 elements -> 32 packed bytes (byte shape [32]).
    bf16_payload = bytes(range(32))
    # Q4_0_64 tensor: byte shape [1, 136] -> logical (256,) reversed to (1, 256)
    # read back as dims (256, 1) given the writer's reversed dim order.
    q4_payload = bytes(range(136))
    writer.add_tensor(
        "mm.0.bias",
        np.frombuffer(bf16_payload, dtype=np.uint8),
        raw_shape=[32],
        raw_dtype=gguf_pkg.GGMLQuantizationType.BF16,
    )
    writer.add_tensor(
        "v.blk.0.ffn_down.weight",
        np.frombuffer(q4_payload, dtype=np.uint8),
        raw_shape=[1, 136],
        raw_dtype=gguf_pkg.GGMLQuantizationType.Q4_0_64,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    parsed = read_gguf(path)
    assert parsed.version == 3
    assert parsed.tensor_count == 2
    assert parsed.metadata["general.name"] == "fixture"
    assert parsed.metadata["fixture.input_dim"] == "4304"
    assert parsed.metadata["general.tags"] == '["a", "b"]'

    bias = parsed.tensors["mm.0.bias"]
    assert bias.dims == (16,)
    assert bias.type_code == 30
    assert gguf_tensor_nbytes(bias) == 32
    assert (
        gguf_tensor_sha256(parsed, "mm.0.bias")
        == hashlib.sha256(bf16_payload).hexdigest()
    )

    ffn = parsed.tensors["v.blk.0.ffn_down.weight"]
    assert ffn.dims == (256, 1)
    assert ffn.type_code == 516
    assert gguf_tensor_nbytes(ffn) == 136
    assert (
        gguf_tensor_sha256(parsed, "v.blk.0.ffn_down.weight")
        == hashlib.sha256(q4_payload).hexdigest()
    )


def _write_paired_ggufs(
    gguf_pkg: Any,
    tmp_path: Path,
) -> tuple[Path, Path]:
    """Build a minimal A/B GGUF pair with the repo writer (real LE layout).

    Both files carry the full tensor set; the only allowed differences are
    the ffn_down weights (A: BF16 4304-dim, B: Q8_0_64 4352-dim) and the
    whitelisted metadata keys.
    """

    def payload(size: int, seed: int) -> bytes:
        return bytes((index * 7 + seed) % 256 for index in range(size))

    # raw_shape is a *byte* shape (uint8 data). The gguf writer turns it into
    # the logical shape and then writes dimensions reversed, so a byte shape
    # [rows, row_bytes] is read back as dims (elements_per_row, rows).
    # Q8_0_64: 640 elements/row -> 660 bytes/row; Q4_0_64: 640 -> 340.
    # BF16 ffn_down A: 4304 elements/row -> 8608 bytes/row.
    # Q8_0_64 ffn_down B: 4352 elements/row -> 4488 bytes/row.
    q8_blob = payload(64 * 660, seed=1)
    q4_blob = payload(64 * 340, seed=2)
    bf16_blob = payload(64 * 8608, seed=3)
    q8_ffn_blob = payload(64 * 4488, seed=4)

    quant_tensors = [
        ("v.blk.0.attn_qkv.weight", q8_blob, [64, 660], gguf_pkg.GGMLQuantizationType.Q8_0_64),
        ("v.blk.0.attn_out.weight", q8_blob, [64, 660], gguf_pkg.GGMLQuantizationType.Q8_0_64),
        ("v.blk.0.ffn_up.weight", q4_blob, [64, 340], gguf_pkg.GGMLQuantizationType.Q4_0_64),
        ("v.blk.1.attn_qkv.weight", q8_blob, [64, 660], gguf_pkg.GGMLQuantizationType.Q8_0_64),
        ("v.blk.1.attn_out.weight", q8_blob, [64, 660], gguf_pkg.GGMLQuantizationType.Q8_0_64),
        ("v.blk.1.ffn_up.weight", q4_blob, [64, 340], gguf_pkg.GGMLQuantizationType.Q4_0_64),
        ("mm.0.weight", q8_blob, [64, 660], gguf_pkg.GGMLQuantizationType.Q8_0_64),
        ("mm.2.weight", q8_blob, [64, 660], gguf_pkg.GGMLQuantizationType.Q8_0_64),
    ]

    def resolved_plan(*, pad: bool, ffn_storage: str, ffn_stored_dim: int):
        entries = []
        for name, _blob, _shape, dtype in quant_tensors:
            entries.append(
                VisionTensorPlan(
                    name=name,
                    role=(
                        "attention"
                        if ".attn_" in name
                        else "mlp_expand"
                        if ".ffn_up." in name
                        else "projection"
                    ),
                    storage_type=dtype.name,
                    logical_input_dim=640,
                    stored_input_dim=640,
                )
            )
        for index in (0, 1):
            entries.append(
                VisionTensorPlan(
                    name=f"v.blk.{index}.ffn_down.weight",
                    role="mlp_reduce",
                    storage_type=ffn_storage,
                    logical_input_dim=4304,
                    stored_input_dim=ffn_stored_dim,
                )
            )
        entries.append(
            VisionTensorPlan(
                name="v.blk.0.attn_k.bias",
                role="other",
                storage_type="BF16",
                logical_input_dim=16,
                stored_input_dim=16,
            )
        )
        return ResolvedVisionQuantPlan(
            policy=VisionQuantPolicy(
                mode="w8w4a8",
                scale_dtype="bf16",
                fallback_dtype="bf16",
                pad=pad,
                weight_quantization="ptq4vit",
            ),
            tensors=tuple(sorted(entries, key=lambda entry: entry.name)),
        )

    def write(path: Path, plan: ResolvedVisionQuantPlan, ffn_down: tuple) -> None:
        writer = gguf_pkg.GGUFWriter(path, arch="clip")
        writer.add_string("general.name", "fixture")
        for key, value in plan.to_metadata().items():
            if isinstance(value, bool):
                writer.add_bool(key, value)
            elif isinstance(value, int):
                writer.add_uint32(key, value)
            elif isinstance(value, str):
                writer.add_string(key, value)
            else:
                writer.add_array(key, value)
        for name, blob, shape, dtype in quant_tensors:
            writer.add_tensor(
                name,
                np.frombuffer(blob, dtype=np.uint8),
                raw_shape=shape,
                raw_dtype=dtype,
            )
        for index in (0, 1):
            blob, shape, dtype = ffn_down
            writer.add_tensor(
                f"v.blk.{index}.ffn_down.weight",
                np.frombuffer(blob, dtype=np.uint8),
                raw_shape=shape,
                raw_dtype=dtype,
            )
        writer.add_tensor(
            "v.blk.0.attn_k.bias",
            np.frombuffer(payload(64 * 32, seed=5), dtype=np.uint8),
            raw_shape=[64, 32],
            raw_dtype=gguf_pkg.GGMLQuantizationType.BF16,
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    gguf_a = tmp_path / "fixture-a.gguf"
    gguf_b = tmp_path / "fixture-b.gguf"
    write(
        gguf_a,
        resolved_plan(pad=False, ffn_storage="BF16", ffn_stored_dim=4304),
        (bf16_blob, [64, 8608], gguf_pkg.GGMLQuantizationType.BF16),
    )
    write(
        gguf_b,
        resolved_plan(pad=True, ffn_storage="Q8_0_64", ffn_stored_dim=4352),
        (q8_ffn_blob, [64, 4488], gguf_pkg.GGMLQuantizationType.Q8_0_64),
    )
    return gguf_a, gguf_b


def test_check_ab_identity_gguf_layer_pass_and_detect_corruption(
    tmp_path: Path,
) -> None:
    gguf_py_dir = TOOLS_DIR.parents[1] / "gguf-py"
    sys.path.insert(0, str(gguf_py_dir))
    try:
        import gguf as gguf_pkg
    finally:
        sys.path.remove(str(gguf_py_dir))

    from vision_quant.scripts.check_ab_identity import read_gguf

    source = _build_mixed_sidecar(tmp_path)
    a_dir = tmp_path / "paired"
    assert (
        _run_tool(
            "derive_paired_sidecar.py",
            "--source", str(source),
            "--output", str(a_dir),
            "--drop-role", "mlp_reduce",
            "--report", str(tmp_path / "derive-report.json"),
            "--expected-drop", "2",
        ).returncode
        == 0
    )
    gguf_a, gguf_b = _write_paired_ggufs(gguf_pkg, tmp_path)

    report_path = tmp_path / "identity-gguf.json"
    result = _run_tool(
        "check_ab_identity.py",
        "--sidecar-a", str(a_dir),
        "--sidecar-b", str(source),
        "--gguf-a", str(gguf_a),
        "--gguf-b", str(gguf_b),
        "--output", str(report_path),
        "--drop-role", "mlp_reduce",
        "--expected-drop", "2",
        "--gguf-expected-tensors", "11",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"] == "pass"
    gguf = report["gguf_check"]
    assert gguf["summary"] == "pass"
    assert all(gguf["checks"].values())
    assert gguf["dtype_counts"] == {
        "a": {"Q8_0_64": 6, "Q4_0_64": 2, "BF16": 3},
        "b": {"Q8_0_64": 8, "Q4_0_64": 2, "BF16": 1},
    }
    assert len(gguf["details"]) == 8

    # Corrupt one packed byte inside B's attn_qkv payload; the per-tensor
    # GGUF checksums must independently catch it.
    parsed_b = read_gguf(gguf_b)
    victim = parsed_b.tensors["v.blk.0.attn_qkv.weight"]
    with gguf_b.open("r+b") as handle:
        handle.seek(parsed_b.data_start + victim.offset)
        handle.write(bytes([handle.read(1)[0] ^ 0xFF]))

    corrupt_path = tmp_path / "identity-gguf-corrupt.json"
    result = _run_tool(
        "check_ab_identity.py",
        "--sidecar-a", str(a_dir),
        "--sidecar-b", str(source),
        "--gguf-a", str(gguf_a),
        "--gguf-b", str(gguf_b),
        "--output", str(corrupt_path),
        "--drop-role", "mlp_reduce",
        "--expected-drop", "2",
        "--gguf-expected-tensors", "11",
    )
    assert result.returncode != 0
    report = json.loads(corrupt_path.read_text(encoding="utf-8"))
    assert report["summary"] == "fail"
    gguf = report["gguf_check"]
    assert not gguf["checks"]["quantized_tensor_payloads_identical"]
    assert not gguf["checks"]["non_drop_tensors_identical"]
    assert [entry["gguf_name"] for entry in gguf["failures"]["quant_blob"]] == [
        "v.blk.0.attn_qkv.weight"
    ]


def test_check_ab_identity_pass_and_detect_corruption(tmp_path: Path) -> None:
    source = _build_mixed_sidecar(tmp_path)
    a_dir = tmp_path / "paired"
    report_path = tmp_path / "derive-report.json"
    assert (
        _run_tool(
            "derive_paired_sidecar.py",
            "--source", str(source),
            "--output", str(a_dir),
            "--drop-role", "mlp_reduce",
            "--report", str(report_path),
            "--expected-drop", "2",
        ).returncode
        == 0
    )

    identity_report = tmp_path / "identity.json"
    result = _run_tool(
        "check_ab_identity.py",
        "--sidecar-a", str(a_dir),
        "--sidecar-b", str(source),
        "--output", str(identity_report),
        "--drop-role", "mlp_reduce",
        "--expected-drop", "2",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(identity_report.read_text(encoding="utf-8"))
    assert report["summary"] == "pass"
    assert report["gguf_scope"] == "skipped"
    assert report["sidecar_check"]["checks"]["only_in_b_matches_drop_role"]
    assert len(report["sidecar_check"]["details"]) == 8

    import hashlib
    import shutil

    from vision_quant.scripts.check_ab_identity import (
        WEIGHTS_NAME,
        safetensors_ranges,
    )

    corrupted = tmp_path / "corrupted-a"
    shutil.copytree(a_dir, corrupted)
    weights_path = corrupted / WEIGHTS_NAME
    ranges = safetensors_ranges(weights_path)
    victim = sorted(ranges)[0]
    start, end = ranges[victim]
    with weights_path.open("r+b") as handle:
        handle.seek(start)
        payload = bytearray(handle.read(end - start))
        payload[0] ^= 1
        handle.seek(start)
        handle.write(bytes(payload))

    # Patch the manifest hash so the loader still validates; the payload-level
    # comparison must independently detect the corrupted weight bytes.
    manifest_path = corrupted / "vision_quant_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    manifest["weights_sha256"] = digest
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    corrupt_report = tmp_path / "identity-corrupt.json"
    result = _run_tool(
        "check_ab_identity.py",
        "--sidecar-a", str(corrupted),
        "--sidecar-b", str(source),
        "--output", str(corrupt_report),
        "--drop-role", "mlp_reduce",
        "--expected-drop", "2",
    )
    assert result.returncode != 0
    report = json.loads(corrupt_report.read_text(encoding="utf-8"))
    assert report["summary"] == "fail"
    assert not report["sidecar_check"]["checks"]["common_tensor_payloads_identical"]
    mismatched = report["sidecar_check"]["mismatched_payload_tensors"]
    assert [entry["name"] for entry in mismatched] == [victim]


def test_paired_bootstrap_known_delta_and_determinism(tmp_path: Path) -> None:
    base_logits = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]]
    shifted_logits = [[1.0, 2.0, 0.0], [0.0, 1.0, 2.0], [1.0, 0.0, 2.0]]
    path_a = tmp_path / "a.vlppl"
    path_b = tmp_path / "b.vlppl"
    _write_vlppl(path_a, base_logits)
    _write_vlppl(path_b, shifted_logits)

    out1 = tmp_path / "boot1.json"
    result = _run_tool(
        "paired_bootstrap.py",
        "--a", str(path_a),
        "--b", str(path_b),
        "--output", str(out1),
        "--scope", "T_ans",
        "--iterations", "2000",
        "--seed", "20260902",
    )
    assert result.returncode == 0, result.stderr

    report1 = json.loads(out1.read_text(encoding="utf-8"))
    assert report1["items"] == 1
    assert report1["non_finite_count"] == 0

    def row_nll(logits: list[float], target: int) -> float:
        probabilities = np.exp(np.asarray(logits, dtype=np.float64))
        probabilities /= probabilities.sum()
        return float(-np.log(probabilities[target]))

    # T_ans rows are score rows 1 and 2 (answer indices 0 and 1) with target
    # tokens 1 and 2; the item metric is their mean per compare_vlppl.
    expected_nll_a = np.mean([row_nll(base_logits[1], 1), row_nll(base_logits[2], 2)])
    expected_nll_b = np.mean([row_nll(shifted_logits[1], 1), row_nll(shifted_logits[2], 2)])
    expected_delta = float(expected_nll_b - expected_nll_a)
    assert report1["a_item_macro_nll"] == pytest.approx(expected_nll_a, rel=1e-9)
    assert report1["b_item_macro_nll"] == pytest.approx(expected_nll_b, rel=1e-9)
    assert report1["mean_delta_nll"] == pytest.approx(expected_delta, rel=1e-9)
    assert report1["tokens_total"] == 2
    assert report1["token_micro_delta_nll"] == pytest.approx(
        expected_delta, rel=1e-9
    )
    assert report1["delta_ci95"][0] <= expected_delta <= report1["delta_ci95"][1]
    assert len(report1["per_item_delta_nll"]) == 1
    assert report1["per_item_delta_nll"][0] == pytest.approx(expected_delta, rel=1e-9)

    out2 = tmp_path / "boot2.json"
    result = _run_tool(
        "paired_bootstrap.py",
        "--a", str(path_a),
        "--b", str(path_b),
        "--output", str(out2),
        "--scope", "T_ans",
        "--iterations", "2000",
        "--seed", "20260902",
    )
    assert result.returncode == 0, result.stderr
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("scope", "expected_tokens"),
    [("T_ans", 2), ("T_first", 1), ("T_post", 3)],
)
def test_paired_bootstrap_token_metrics_follow_scope(
    tmp_path: Path, scope: str, expected_tokens: int
) -> None:
    logits = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]]
    path_a = tmp_path / "a.vlppl"
    path_b = tmp_path / "b.vlppl"
    _write_vlppl(path_a, logits)
    _write_vlppl(path_b, logits)

    result = paired_bootstrap(path_a, path_b, scope, iterations=16, seed=0)

    assert result["tokens_total"] == expected_tokens
    assert result["token_micro_delta_nll"] == pytest.approx(0.0)
