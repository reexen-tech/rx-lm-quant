"""Minimal self-checks for quant_pipeline. Run: ``python -m quant_pipeline.tests``"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent))

import quant_pipeline.paths as paths_mod
from quant_pipeline import LLMQuantPipeline
from quant_pipeline.schema import (
    ConfigError,
    LEGACY_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SUPPORTED_QUANT_TYPES,
    resolve_config,
    _deep_merge,
)
from quant_pipeline.cli import (
    build_hw_export_cmd,
    build_imatrix_cmd,
    build_perplexity_cmd,
    build_quantize_cmd,
)
from quant_pipeline.schema import hw_export_output_gguf, quantized_path

_FAKE_BIN = None


def _patch_binaries() -> None:
    global _FAKE_BIN
    _FAKE_BIN = _tmp_file()

    def _fake_resolve() -> Dict[str, str]:
        p = str(_FAKE_BIN)
        return {
            "llama_quantize": p,
            "llama_imatrix": p,
            "llama_perplexity": p,
            "convert_hf_to_gguf": p,
            "ld_library_path": "/tmp",
            "hw_export": p,
        }

    paths_mod.resolve_binaries = _fake_resolve  # type: ignore[assignment]


def _tmp_file(suffix: str = ".gguf") -> Path:
    fh = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    fh.write(b"\x00")
    fh.close()
    return Path(fh.name)


def _base_config(model_path: Path, ppl_path: Path) -> dict:
    return {
        "model": str(model_path),
        "quant": "Q4_0_64",
        "eval": {"dataset": str(ppl_path)},
    }


def _legacy_config(model_path: Path, ppl_path: Path) -> dict:
    return {
        "schema_version": LEGACY_SCHEMA_VERSION,
        "experiment": {
            "name": "unit_test",
            "output_dir": str(_here.parent / "runs" / "unit_test"),
        },
        "model": {"gguf_fp16_path": str(model_path)},
        "quantization": {
            "default_type": "Q4_0_64",
            "output_quantized": "out.gguf",
            "use_imatrix": False,
        },
        "evaluation": {
            "enabled": True,
            "perplexity": {"dataset_file": str(ppl_path)},
        },
    }


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_defaults_applied():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    resolved = resolve_config(_base_config(model, ppl))
    expect(resolved["quantization"]["n_threads"] == (os.cpu_count() or 8), "n_threads")
    expect(resolved["schema_version"] == SCHEMA_VERSION, "schema v2")


def test_supported_quant_types_match_hardware_contract():
    expect(
        SUPPORTED_QUANT_TYPES
        == {
            "Q4_0_64",
            "Q4_1_64",
            "Q5_0_64",
            "Q5_1_64",
            "Q8_0_64",
            "Q8_1_64",
        },
        "hardware quant types",
    )


def test_user_v2_output_name():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    resolved = resolve_config(_base_config(model, ppl))
    expect(
        resolved["quantization"]["output_quantized"].endswith("-Q4_0_64.gguf"),
        "output name",
    )


def test_legacy_gguf_path_is_migrated():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    resolved = resolve_config(_legacy_config(model, ppl))
    expect(resolved["model"]["gguf_path"] == str(model), "legacy GGUF path")
    expect("gguf_fp16_path" not in resolved["model"], "legacy key removed")


def test_unknown_quant_type_rejected():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    cfg["quant"] = "Q42_K"
    try:
        resolve_config(cfg)
    except ConfigError:
        return
    raise AssertionError("bad quant type")


def test_non_hardware_quant_types_rejected():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    for quant_type in ("Q4_0", "Q4_K", "Q4_K_64", "BF16"):
        cfg = _base_config(model, ppl)
        cfg["quant"] = quant_type
        try:
            resolve_config(cfg)
        except ConfigError:
            continue
        raise AssertionError(f"unsupported quant type accepted: {quant_type}")


def test_plan_is_deterministic():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    expect(LLMQuantPipeline(copy.deepcopy(cfg)).plan() == LLMQuantPipeline(copy.deepcopy(cfg)).plan(), "plan")


def test_quantize_cmd_shape():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    cfg["mixed_precision"] = [{"pattern": ".*\\.attn_v\\.weight$", "type": "Q5_0_64"}]
    argv = build_quantize_cmd(resolve_config(cfg))
    expect("--pure" in argv, "non-hardware mixtures must be disabled")
    expect(argv[-2] == "Q4_0_64", "quant type positional")


def test_hf_plan_uses_conversion_output():
    with tempfile.TemporaryDirectory() as model_dir:
        (Path(model_dir) / "config.json").write_text("{}", encoding="utf-8")
        ppl = _tmp_file(".txt")
        plan = LLMQuantPipeline(_base_config(Path(model_dir), ppl)).plan()
        expected = str(
            Path.cwd()
            / "runs"
            / f"{Path(model_dir).name}-Q4_0_64"
            / f"{Path(model_dir).name}-bf16.gguf"
        )
        convert = plan["hf_convert"]
        expect(convert[convert.index("--outtype") + 1] == "bf16", "HF output type")
        expect("--reex-outtype-all" in convert, "all HF tensors must use BF16")
        expect(plan["quantize"][-4] == expected, "HF quantize input")
        expect("None" not in plan["quantize"], "HF plan must not contain None")


def test_hf_intermediate_type_is_configurable():
    with tempfile.TemporaryDirectory() as model_dir:
        (Path(model_dir) / "config.json").write_text("{}", encoding="utf-8")
        ppl = _tmp_file(".txt")
        for configured_type, outtype in (("FP16", "f16"), ("FP32", "f32")):
            cfg = _base_config(Path(model_dir), ppl)
            cfg["advanced"] = {"intermediate_gguf_type": configured_type}
            plan = LLMQuantPipeline(cfg).plan()
            convert = plan["hf_convert"]
            expected = str(
                Path.cwd()
                / "runs"
                / f"{Path(model_dir).name}-Q4_0_64"
                / f"{Path(model_dir).name}-{outtype}.gguf"
            )
            expect(convert[convert.index("--outtype") + 1] == outtype, "HF output type")
            expect("--reex-outtype-all" in convert, "all HF tensors use selected type")
            expect(plan["quantize"][-4] == expected, "configurable HF input")


def test_quantized_intermediate_type_rejected():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    cfg["advanced"] = {"intermediate_gguf_type": "q8_0"}
    try:
        resolve_config(cfg)
    except ConfigError:
        return
    raise AssertionError("quantized intermediate type accepted")


def test_imatrix_from_calib_dataset():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    calib_ds = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    cfg["calib"] = {"dataset": str(calib_ds), "chunks": 50}
    resolved = resolve_config(cfg)
    argv = build_imatrix_cmd(resolved)
    expect(argv is not None and "--chunks" in argv, "imatrix when calib set")


def test_hw_export_bool():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    cfg["hw_export"] = True
    resolved = resolve_config(cfg)
    expect(resolved["hw_export"]["enabled"] is True, "hw_export true")
    expect(build_hw_export_cmd(resolved) is not None, "hw cmd")


def main():
    _patch_binaries()
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = []
    for t in tests:
        try:
            t()
            print(f"  ok   {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed.append((t.__name__, exc))
            print(f"  FAIL {t.__name__}: {exc}")
    if failed:
        sys.exit(1)
    print(f"All {len(tests)} tests passed")


if __name__ == "__main__":
    main()
