"""Minimal self-checks for quant_pipeline. Run: ``python -m quant_pipeline.tests``"""

from __future__ import annotations

import copy
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent))

import quant_pipeline.paths as paths_mod
import quant_pipeline.pipeline as pipeline_mod
from quant_pipeline import LLMQuantPipeline
from quant_pipeline.artifacts import OutputLayout
from quant_pipeline.cache import PipelineCache
from quant_pipeline.schema import (
    ConfigError,
    QUANTIZATION_RECIPE_IDS,
    RESOLVED_CONFIG_SCHEMA_VERSION,
    SUPPORTED_QUANT_TYPES,
    resolve_config,
)
from quant_pipeline.cli import (
    build_imatrix_cmd,
    build_perplexity_cmd,
    build_quantize_cmd,
)
from quant_pipeline.schema import (
    hf_intermediate_gguf_path,
    imatrix_path,
    quantized_path,
)

_FAKE_BIN = None
_FAKE_TOOL_ROOT = None


def _patch_binaries() -> None:
    global _FAKE_BIN, _FAKE_TOOL_ROOT
    _FAKE_BIN = _tmp_file()
    _FAKE_TOOL_ROOT = Path(tempfile.mkdtemp(prefix="rx-lm-quant-tools-"))
    awq_exporter = _FAKE_TOOL_ROOT / "export_awq_hf.py"
    exporter = _FAKE_TOOL_ROOT / "export_gptq_hf.py"
    smoothquant_exporter = _FAKE_TOOL_ROOT / "export_smoothquant_hf.py"
    spinquant_exporter = _FAKE_TOOL_ROOT / "export_spinquant_hf.py"
    validator = _FAKE_TOOL_ROOT / "validate_gptq_gguf.py"
    awq_exporter.write_text("# fake AWQ exporter\n", encoding="utf-8")
    exporter.write_text("# fake exporter\n", encoding="utf-8")
    smoothquant_exporter.write_text(
        "# fake SmoothQuant exporter\n", encoding="utf-8"
    )
    spinquant_exporter.write_text(
        "# fake SpinQuant exporter\n", encoding="utf-8"
    )
    validator.write_text("# fake validator\n", encoding="utf-8")
    llm_quant_root = _FAKE_TOOL_ROOT / "llm_quant"
    llm_quant_root.mkdir()
    (llm_quant_root / "__init__.py").write_text("", encoding="utf-8")

    def _fake_resolve() -> Dict[str, str]:
        p = str(_FAKE_BIN)
        return {
            "llama_quantize": p,
            "llama_imatrix": p,
            "llama_perplexity": p,
            "convert_hf_to_gguf": p,
            "export_awq_hf": str(awq_exporter),
            "export_gptq_hf": str(exporter),
            "export_smoothquant_hf": str(smoothquant_exporter),
            "export_spinquant_hf": str(spinquant_exporter),
            "validate_gptq_gguf": str(validator),
            "llm_quant_root": str(llm_quant_root),
            "ld_library_path": "/tmp",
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


def _gptq_config(
    model_path: Path,
    calibration_path: Path,
    evaluation_path: Path,
    output_path: Path,
) -> dict:
    return {
        "model": str(model_path),
        "quant": {
            "method": "gptq",
            "format": "Q4_0_64",
            "calibration": str(calibration_path),
        },
        "advanced": {
            "calibration_samples": 32,
            "calibration_sequence_length": 128,
        },
        "eval": {"dataset": str(evaluation_path)},
        "output": str(output_path),
    }


def _preprocess_config(
    method: str,
    model_path: Path,
    calibration_path: Path,
    evaluation_path: Path,
    output_path: Path,
) -> dict:
    quant = {
        "method": method,
        "format": "Q4_0_64",
        "calibration": str(calibration_path),
    }
    return {
        "model": str(model_path),
        "quant": quant,
        "advanced": {
            "calibration_samples": 32,
            "calibration_sequence_length": 128,
        },
        "eval": {"dataset": str(evaluation_path)},
        "output": str(output_path),
    }


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_defaults_applied():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    resolved = resolve_config(_base_config(model, ppl))
    expect(resolved["quantization"]["n_threads"] == (os.cpu_count() or 8), "n_threads")
    expect(
        resolved["schema_version"] == RESOLVED_CONFIG_SCHEMA_VERSION,
        "resolved config schema v1",
    )


def test_manifest_fingerprints_hf_model_directory():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"weights")
        pipeline = LLMQuantPipeline(
            {
                "model": str(model),
                "quant": "Q4_0_64",
                "output": str(root / "run"),
            }
        )
        pipeline._setup_output_dir()
        pipeline._build_manifest()
        identity = pipeline.manifest["inputs"]["hf_model"]
        expect(identity["kind"] == "directory", "HF model identity kind")
        expect(identity["file_count"] == 2, "HF model file count")
        expect(identity["size_bytes"] == 9, "HF model total size")
        expect(len(identity["tree_sha256"]) == 64, "HF model tree digest")


def test_perplexity_parser_accepts_llama_log_prefix():
    log = _tmp_file(".log")
    log.write_text(
        "0.11.835 I Final estimate: PPL = 8.1322 +/- 1.00050\n",
        encoding="utf-8",
    )
    parsed = pipeline_mod._parse_perplexity(log)
    expect(parsed == {"ppl": 8.1322, "stderr": 1.00050}, "prefixed PPL")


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


def test_user_v1_output_name():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    resolved = resolve_config(_base_config(model, ppl))
    expect(
        resolved["quantization"]["output_quantized"].endswith("-Q4_0_64.gguf"),
        "output name",
    )
    model_name = model.stem
    expect(
        Path(resolved["experiment"]["output_dir"])
        == Path("runs") / model_name / "Q4_0_64" / "basic-quantization",
        "default task hierarchy",
    )
    expect(resolved["quantization"]["recipe"] == "basic-quantization", "recipe id")


def test_explicit_output_is_task_root():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        model.touch()
        custom_output = root / "custom-output"
        resolved = resolve_config(
            {
                "model": str(model),
                "quant": "Q4_0_64",
                "output": str(custom_output),
            }
        )

        expect(
            Path(resolved["experiment"]["output_dir"]) == custom_output,
            "explicit output is used directly as the task root",
        )


def test_quantization_recipe_ids_are_stable():
    expect(
        QUANTIZATION_RECIPE_IDS
        == {
            "basic-quantization": "basic-quantization",
            "gptq": "gptq",
            "awq": "awq-block64",
            "smoothquant": "smoothquant-block64",
            "spinquant": "spinquant-gptq",
        },
        "quantization recipe ids",
    )


def test_output_layout_groups_artifacts():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        evaluation = root / "eval.txt"
        calibration = root / "calibration.txt"
        model.write_bytes(b"model")
        evaluation.write_text("eval", encoding="utf-8")
        calibration.write_text("calibration", encoding="utf-8")
        raw = _base_config(model, evaluation)
        raw["output"] = str(root / "run")
        raw["quant"] = {
            "method": "basic-quantization",
            "format": "Q4_0_64",
            "calibration": str(calibration),
        }
        pipeline = LLMQuantPipeline(raw)
        layout = OutputLayout.from_config(pipeline.config)

        expect(quantized_path(pipeline.config).parent == layout.gguf, "GGUF dir")
        expect(
            imatrix_path(pipeline.config).parent == layout.calibration,
            "calibration dir",
        )
        layout.ensure()
        for directory in (
            layout.gguf,
            layout.calibration,
            layout.staging,
            layout.executions,
        ):
            expect(directory.is_dir(), f"missing output directory: {directory.name}")
        execution = layout.create_execution()
        expect(execution.logs.is_dir(), "execution logs dir")
        expect(execution.reports.is_dir(), "execution reports dir")


def test_unknown_top_level_field_rejected():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    config = _base_config(model, ppl)
    config["calib"] = {"dataset": str(ppl)}
    try:
        resolve_config(config)
    except ConfigError as exc:
        expect("quant.calibration" in str(exc), "migration hint")
        return
    raise AssertionError("unknown top-level field accepted")


def test_eval_string_shorthand():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    resolved = resolve_config(
        {"model": str(model), "quant": "Q4_0_64", "eval": str(ppl)}
    )
    expect(resolved["evaluation"]["enabled"], "evaluation enabled")
    expect(
        resolved["evaluation"]["perplexity"]["dataset_file"] == str(ppl),
        "evaluation dataset",
    )


def test_user_v1_rejects_non_public_fields():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    configs = []

    config_schema = _base_config(model, ppl)
    config_schema["schema_version"] = "1"
    configs.append(config_schema)

    raw_eval_args = _base_config(model, ppl)
    raw_eval_args["eval"]["extra_args"] = ["--flash-attn", "off"]
    configs.append(raw_eval_args)

    raw_prune = _base_config(model, ppl)
    raw_prune["advanced"] = {"prune_layers": [0]}
    configs.append(raw_prune)

    for config in configs:
        try:
            resolve_config(config)
        except ConfigError:
            continue
        raise AssertionError(f"implementation field accepted: {config}")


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
            / Path(model_dir).name
            / "Q4_0_64"
            / "basic-quantization"
            / "gguf"
            / f"{Path(model_dir).name}-bf16.gguf"
        )
        convert = plan["hf_convert"]
        expect(convert[convert.index("--outtype") + 1] == "bf16", "HF output type")
        expect("--reex-outtype-all" in convert, "all HF tensors must use BF16")
        expect(plan["quantize"][-4] == expected, "HF quantize input")
        expect(
            plan["perplexity_baseline"][
                plan["perplexity_baseline"].index("-m") + 1
            ] == expected,
            "HF baseline evaluates the intermediate GGUF",
        )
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
                / Path(model_dir).name
                / "Q4_0_64"
                / "basic-quantization"
                / "gguf"
                / f"{Path(model_dir).name}-{outtype}.gguf"
            )
            expect(convert[convert.index("--outtype") + 1] == outtype, "HF output type")
            expect("--reex-outtype-all" in convert, "all HF tensors use selected type")
            expect(plan["quantize"][-4] == expected, "configurable HF input")


def test_gptq_method_plan_uses_direct_packed_conversion():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text(
            '{"model_type":"qwen3_5_moe"}', encoding="utf-8"
        )
        calibration = root / "calib.jsonl"
        evaluation = root / "eval.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        evaluation.write_text("eval", encoding="utf-8")
        pipeline = LLMQuantPipeline(
            _gptq_config(model, calibration, evaluation, root / "run")
        )
        plan = pipeline.plan()
        expect(pipeline.config["quantization"]["method"] == "gptq", "method")
        options = pipeline.config["quantization"]["method_config"]
        expect(options["scale_dtype"] == "bf16", "hardware scale dtype")
        expect(options["resume"] is True, "automatic resume")
        expect(options["device"] == "cuda", "automatic device")
        expect("gptq" in plan, "GPTQ exporter stage")
        expect("--format" in plan["gptq"], "GPTQ format")
        expect(
            plan["gptq"][plan["gptq"].index("--n_samples") + 1] == "32",
            "advanced calibration samples",
        )
        expect("--reex-outtype-all" in plan["quantize"], "packed converter")
        expect("--no-mtp" in plan["quantize"], "Qwen3.5 excludes MTP")
        expect(
            "--pure" not in plan["quantize"],
            "packed recipe does not invoke llama-quantize",
        )
        expect("hf_convert" in plan, "GPTQ creates a float baseline GGUF")
        expect(
            "perplexity_baseline" in plan and "perplexity_quantized" in plan,
            "GPTQ evaluates baseline and quantized GGUFs",
        )
        expect("--sidecar" in plan["gptq_validate"], "GPTQ validation")
        forced = LLMQuantPipeline(
            _gptq_config(model, calibration, evaluation, root / "forced"),
            force=True,
        ).plan()
        expect("--resume" not in forced["gptq"], "force disables GPTQ resume")


def test_gptq_rejects_unsupported_format():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        calibration = root / "calib.jsonl"
        evaluation = root / "eval.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        evaluation.write_text("eval", encoding="utf-8")
        config = _gptq_config(model, calibration, evaluation, root / "run")
        config["quant"]["format"] = "Q5_0_64"
        try:
            resolve_config(config)
        except ConfigError:
            return
        raise AssertionError("unsupported GPTQ format accepted")


def test_method_config_rejects_unknown_fields():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        calibration = root / "calib.jsonl"
        evaluation = root / "eval.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        evaluation.write_text("eval", encoding="utf-8")
        config = _gptq_config(model, calibration, evaluation, root / "run")
        config["quant"]["sequnce_length"] = 512
        try:
            resolve_config(config)
        except ConfigError:
            return
        raise AssertionError("unknown method field accepted")


def test_awq_and_smoothquant_method_plans_feed_basic_quantization():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        calibration = root / "calib.jsonl"
        evaluation = root / "eval.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        evaluation.write_text("eval", encoding="utf-8")

        awq = LLMQuantPipeline(
            _preprocess_config("awq", model, calibration, evaluation, root / "awq")
        ).plan()
        expect("awq" in awq, "AWQ stage")
        expect("--no_zero_point" in awq["awq"], "symmetric AWQ search")
        expect("hf_convert" in awq and "quantize" in awq, "AWQ feeds basic-quantization")

        smooth_output = root / "smooth"
        smooth_config = _preprocess_config(
            "smoothquant", model, calibration, evaluation, smooth_output
        )
        smooth = LLMQuantPipeline(smooth_config).plan()
        expect("smoothquant" in smooth, "SmoothQuant stage")
        smooth_command = smooth["smoothquant"]
        smooth_staging = Path(
            smooth_command[smooth_command.index("--output_dir") + 1]
        )
        expect(
            smooth_staging.parent == OutputLayout(smooth_output.resolve()).staging,
            "SmoothQuant staging dir",
        )
        expect(
            "--resume_act_scales" not in smooth_command,
            "first SmoothQuant run must not resume a missing cache",
        )
        expect("hf_convert" in smooth and "quantize" in smooth, "SQ feeds basic-quantization")

        layout = OutputLayout(smooth_output.resolve())
        layout.calibration.mkdir(parents=True)
        (layout.calibration / "smoothquant-act-scales.pt").write_bytes(b"partial")
        resumed = LLMQuantPipeline(smooth_config).plan()["smoothquant"]
        expect("--resume_act_scales" in resumed, "existing SQ cache resumes")
        forced = LLMQuantPipeline(smooth_config, force=True).plan()["smoothquant"]
        expect("--resume_act_scales" not in forced, "force disables SQ resume")


def test_spinquant_method_plan_uses_safe_packed_preset():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        calibration = root / "calib.jsonl"
        evaluation = root / "eval.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        evaluation.write_text("eval", encoding="utf-8")
        config = _gptq_config(model, calibration, evaluation, root / "run")
        config["quant"]["method"] = "spinquant"
        plan = LLMQuantPipeline(config).plan()
        command = plan["spinquant"]
        expect("--no-apply_r2" in command, "R2 disabled")
        expect("--no-apply_r4" in command, "R4 disabled")
        expect(command[command.index("--seed") + 1] == "0", "SpinQuant seed")
        expect("--reex-outtype-all" in plan["quantize"], "packed converter")
        expect("--sidecar" in plan["gptq_validate"], "packed validation")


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
    cfg["quant"] = {
        "method": "basic-quantization",
        "format": "Q4_0_64",
        "calibration": str(calib_ds),
    }
    cfg["advanced"] = {"imatrix_chunks": 50}
    resolved = resolve_config(cfg)
    argv = build_imatrix_cmd(resolved)
    expect(argv is not None and "--chunks" in argv, "imatrix when calib set")


def test_hf_conversion_cache_tracks_model_directory():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        weights = model / "weights.safetensors"
        weights.write_bytes(b"weights-a")
        evaluation = root / "eval.txt"
        evaluation.write_text("eval", encoding="utf-8")
        raw = _base_config(model, evaluation)
        raw["output"] = str(root / "run")
        pipeline = LLMQuantPipeline(raw)
        artifact = hf_intermediate_gguf_path(pipeline.config)
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"bf16")
        pipeline.cache.record("hf_convert", artifact)
        expect(
            pipeline.cache.lookup("hf_convert", artifact).hit,
            "unchanged HF model reuses conversion",
        )

        weights.write_bytes(b"weights-b-with-a-different-size")
        expect(
            not pipeline.cache.lookup("hf_convert", artifact).hit,
            "changed HF model invalidates conversion",
        )


def test_quant_cache_ignores_evaluation_dataset():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        eval_a = root / "eval-a.txt"
        eval_b = root / "eval-b.txt"
        model.write_bytes(b"model")
        eval_a.write_text("first", encoding="utf-8")
        eval_b.write_text("second", encoding="utf-8")

        config_a = _base_config(model, eval_a)
        config_a["output"] = str(root / "run")
        pipeline_a = LLMQuantPipeline(config_a)
        artifact = quantized_path(pipeline_a.config)
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"quantized")
        pipeline_a.cache.record("quantize", artifact)

        config_b = _base_config(model, eval_b)
        config_b["output"] = str(root / "run")
        pipeline_b = LLMQuantPipeline(config_b)
        pipeline_b._run_quantize()
        expect(pipeline_b.results[-1].skipped, "evaluation-only change reuses quant")
        expect("cache hit" in pipeline_b.results[-1].skip_reason, "cache hit reason")


def test_pipeline_reruns_evaluation_but_not_quantization():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        eval_a = root / "eval-a.txt"
        eval_b = root / "eval-b.txt"
        model.write_bytes(b"model")
        eval_a.write_text("first", encoding="utf-8")
        eval_b.write_text("second", encoding="utf-8")
        counts = {"quantize": 0, "perplexity": 0}
        summaries = []

        def fake_run(cmd, *, stdout, stderr, env, check):
            if "--pure" in cmd:
                counts["quantize"] += 1
                Path(cmd[-3]).write_bytes(b"quantized")
            elif "-f" in cmd:
                counts["perplexity"] += 1
                evaluated_model = Path(cmd[cmd.index("-m") + 1])
                if evaluated_model == model:
                    stdout.write("Final estimate: PPL = 8.0 +/- 0.1\n")
                else:
                    stdout.write("Final estimate: PPL = 9.0 +/- 0.2\n")

            class Result:
                returncode = 0

            return Result()

        original_run = pipeline_mod.subprocess.run
        pipeline_mod.subprocess.run = fake_run  # type: ignore[assignment]
        try:
            for dataset in (eval_a, eval_b):
                config = _base_config(model, dataset)
                config["output"] = str(root / "run")
                summaries.append(LLMQuantPipeline(config).run())
        finally:
            pipeline_mod.subprocess.run = original_run

        expect(counts["quantize"] == 1, "quantization runs once")
        expect(
            counts["perplexity"] == 4,
            "baseline and quantized evaluations run for each dataset",
        )
        comparison = summaries[-1]["evaluation"]["comparison"]
        expect(comparison["ppl_delta"] == 1.0, "absolute PPL delta")
        expect(
            comparison["ppl_relative_change_percent"] == 12.5,
            "relative PPL change",
        )
        expect(
            summaries[0]["execution_dir"] != summaries[1]["execution_dir"],
            "each invocation keeps a distinct execution record",
        )
        execution = Path(summaries[-1]["execution_dir"])
        expect(
            (execution / "logs" / "perplexity_baseline.log").is_file(),
            "baseline PPL log",
        )
        expect(
            (execution / "logs" / "perplexity_quantized.log").is_file(),
            "quantized PPL log",
        )
        report = (execution / "reports" / "experiment_report.md").read_text(
            encoding="utf-8"
        )
        for expected in (
            "# rx-lm-quant 实验报告：",
            "## 配置摘要",
            "- SageAttention A8W8：",
            "## PPL 对比",
            "| 基线 |",
            "| 量化后 |",
            "PPL 变化：`+1.0`",
            "PPL 相对变化：`+12.5%`",
            "## 输入指纹",
            "## 输出指纹",
            "## 执行阶段",
            "*已跳过*（未启用校准）",
            "日志：`logs/perplexity_baseline.log`",
        ):
            expect(expected in report, f"report missing Chinese text: {expected}")
        for old_text in (
            "experiment report",
            "Configuration summary",
            "Perplexity comparison",
            "Inputs (fingerprinted)",
            "Outputs (fingerprinted)",
            "## Stages",
        ):
            expect(old_text not in report, f"report still contains: {old_text}")


def test_gptq_pipeline_reuses_packed_gguf_across_evaluations():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"weights")
        calibration = root / "calib.jsonl"
        eval_a = root / "eval-a.txt"
        eval_b = root / "eval-b.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        eval_a.write_text("first", encoding="utf-8")
        eval_b.write_text("second", encoding="utf-8")
        counts = {"gptq": 0, "convert": 0, "validate": 0, "perplexity": 0}
        summaries = []

        def fake_run(cmd, *, stdout, stderr, env, check):
            if "--model_path" in cmd:
                counts["gptq"] += 1
                staging = Path(cmd[cmd.index("--output_dir") + 1])
                staging.mkdir(parents=True, exist_ok=True)
                (staging / "config.json").write_text("{}", encoding="utf-8")
                (staging / "model.safetensors").write_bytes(b"staging")
                (staging / "gptq_q4_0_64.pt").write_bytes(b"sidecar")
                (staging / "gptq_export_meta.json").write_text(
                    '{"sidecar":"gptq_q4_0_64.pt"}', encoding="utf-8"
                )
            elif "--sidecar" in cmd:
                counts["validate"] += 1
            elif "--reex-outtype-all" in cmd:
                counts["convert"] += 1
                Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"packed-gguf")
            elif "-f" in cmd:
                counts["perplexity"] += 1
                stdout.write("Final estimate: PPL = 1.0 +/- 0.1\n")

            class Result:
                returncode = 0

            return Result()

        original_run = pipeline_mod.subprocess.run
        pipeline_mod.subprocess.run = fake_run  # type: ignore[assignment]
        try:
            for dataset in (eval_a, eval_b):
                config = _gptq_config(
                    model, calibration, dataset, root / "run"
                )
                summaries.append(LLMQuantPipeline(config).run())
        finally:
            pipeline_mod.subprocess.run = original_run

        expect(counts["gptq"] == 1, "GPTQ preprocessing runs once")
        expect(
            counts["convert"] == 2,
            "baseline and packed conversions run once",
        )
        expect(counts["validate"] == 1, "GPTQ validation runs once")
        expect(
            counts["perplexity"] == 4,
            "both evaluations run for each dataset",
        )
        manifest_path = Path(summaries[-1]["reports_dir"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expect(
            "intermediate_gguf" in manifest["outputs"],
            "GPTQ baseline GGUF is recorded",
        )


def test_preprocessing_methods_reuse_staging_across_evaluations():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"weights")
        calibration = root / "calib.jsonl"
        eval_a = root / "eval-a.txt"
        eval_b = root / "eval-b.txt"
        calibration.write_text('{"text":"calibration"}\n', encoding="utf-8")
        eval_a.write_text("first", encoding="utf-8")
        eval_b.write_text("second", encoding="utf-8")
        counts = {
            method: {"preprocess": 0, "convert": 0, "quantize": 0, "ppl": 0}
            for method in ("awq", "smoothquant")
        }
        active_method = ""

        def fake_run(cmd, *, stdout, stderr, env, check):
            nonlocal active_method
            if "--w_bit" in cmd or "--calibration-mode" in cmd:
                active_method = "awq" if "--w_bit" in cmd else "smoothquant"
                counts[active_method]["preprocess"] += 1
                staging = Path(cmd[cmd.index("--output_dir") + 1])
                staging.mkdir(parents=True, exist_ok=True)
                (staging / "config.json").write_text("{}", encoding="utf-8")
                (staging / "model.safetensors").write_bytes(b"staging")
                marker = (
                    "awq_export_meta.json"
                    if active_method == "awq"
                    else "smoothquant_export_meta.json"
                )
                (staging / marker).write_text("{}", encoding="utf-8")
            elif "--reex-outtype-all" in cmd:
                counts[active_method]["convert"] += 1
                Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"float-gguf")
            elif "--pure" in cmd:
                counts[active_method]["quantize"] += 1
                Path(cmd[-3]).write_bytes(b"quantized")
            elif "-f" in cmd:
                counts[active_method]["ppl"] += 1
                stdout.write("Final estimate: PPL = 1.0 +/- 0.1\n")

            class Result:
                returncode = 0

            return Result()

        original_run = pipeline_mod.subprocess.run
        pipeline_mod.subprocess.run = fake_run  # type: ignore[assignment]
        try:
            for method in ("awq", "smoothquant"):
                active_method = method
                for dataset in (eval_a, eval_b):
                    config = _preprocess_config(
                        method,
                        model,
                        calibration,
                        dataset,
                        root / method,
                    )
                    LLMQuantPipeline(config).run()
        finally:
            pipeline_mod.subprocess.run = original_run

        for method in ("awq", "smoothquant"):
            expect(counts[method]["preprocess"] == 1, f"{method} preprocess")
            expect(counts[method]["convert"] == 1, f"{method} conversion")
            expect(counts[method]["quantize"] == 1, f"{method} quantization")
            expect(counts[method]["ppl"] == 4, f"{method} evaluations")


def test_quant_cache_rejects_version_force_and_modified_artifact():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        dataset = root / "eval.txt"
        artifact = root / "quantized.gguf"
        model.write_bytes(b"model")
        dataset.write_text("eval", encoding="utf-8")
        artifact.write_bytes(b"quantized")
        config = resolve_config(_base_config(model, dataset))

        cache = PipelineCache(config, version="1.0.0")
        cache.record("quantize", artifact)
        expect(cache.lookup("quantize", artifact).hit, "matching cache")
        expect(
            not PipelineCache(config, version="2.0.0").lookup(
                "quantize", artifact
            ).hit,
            "version change invalidates cache",
        )
        expect(
            not PipelineCache(config, version="1.0.0", force=True).lookup(
                "quantize", artifact
            ).hit,
            "force invalidates cache",
        )

        artifact.write_bytes(b"modified artifact")
        expect(not cache.lookup("quantize", artifact).hit, "modified artifact")


def test_calibration_change_invalidates_imatrix_and_quant():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        evaluation = root / "eval.txt"
        calib_a = root / "calib-a.txt"
        calib_b = root / "calib-b.txt"
        model.write_bytes(b"model")
        evaluation.write_text("eval", encoding="utf-8")
        calib_a.write_text("first calibration", encoding="utf-8")
        calib_b.write_text("second calibration", encoding="utf-8")

        raw_a = _base_config(model, evaluation)
        raw_a["output"] = str(root / "run")
        raw_a["quant"] = {
            "method": "basic-quantization",
            "format": "Q4_0_64",
            "calibration": str(calib_a),
        }
        config_a = resolve_config(raw_a)
        cache_a = PipelineCache(config_a, version="1.0.0")
        imatrix = imatrix_path(config_a)
        assert imatrix is not None
        imatrix.parent.mkdir(parents=True)
        imatrix.write_bytes(b"imatrix-a")
        cache_a.record("imatrix", imatrix)
        quantized = quantized_path(config_a)
        quantized.parent.mkdir(parents=True)
        quantized.write_bytes(b"quantized-a")
        cache_a.record("quantize", quantized)

        raw_b = _base_config(model, evaluation)
        raw_b["output"] = str(root / "run")
        raw_b["quant"] = {
            "method": "basic-quantization",
            "format": "Q4_0_64",
            "calibration": str(calib_b),
        }
        config_b = resolve_config(raw_b)
        cache_b = PipelineCache(config_b, version="1.0.0")
        expect(not cache_b.lookup("imatrix", imatrix).hit, "calibration change")

        imatrix.write_bytes(b"imatrix-b")
        cache_b.record("imatrix", imatrix)
        expect(not cache_b.lookup("quantize", quantized).hit, "imatrix change")


def test_sage_runtime_change_invalidates_imatrix():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model.gguf"
        evaluation = root / "eval.txt"
        calibration = root / "calibration.txt"
        model.write_bytes(b"model")
        evaluation.write_text("eval", encoding="utf-8")
        calibration.write_text("calibration", encoding="utf-8")
        raw = _base_config(model, evaluation)
        raw["output"] = str(root / "run")
        raw["quant"] = {
            "method": "basic-quantization",
            "format": "Q4_0_64",
            "calibration": str(calibration),
        }

        original = os.environ.get("LLAMA_REEX_SAGE_A8W8")
        try:
            os.environ["LLAMA_REEX_SAGE_A8W8"] = "1"
            config_on = resolve_config(raw)
            cache_on = PipelineCache(config_on, version="1.0.0")
            imatrix = imatrix_path(config_on)
            assert imatrix is not None
            imatrix.parent.mkdir(parents=True)
            imatrix.write_bytes(b"imatrix")
            cache_on.record("imatrix", imatrix)
            expect(cache_on.lookup("imatrix", imatrix).hit, "matching Sage runtime")

            os.environ["LLAMA_REEX_SAGE_A8W8"] = "0"
            config_off = resolve_config(raw)
            cache_off = PipelineCache(config_off, version="1.0.0")
            expect(
                not cache_off.lookup("imatrix", imatrix).hit,
                "Sage runtime change invalidates imatrix",
            )
        finally:
            if original is None:
                os.environ.pop("LLAMA_REEX_SAGE_A8W8", None)
            else:
                os.environ["LLAMA_REEX_SAGE_A8W8"] = original


def test_removed_hw_export_is_rejected():
    model = _tmp_file()
    ppl = _tmp_file(".txt")
    cfg = _base_config(model, ppl)
    cfg["hw_export"] = True
    try:
        resolve_config(cfg)
    except ConfigError:
        return
    raise AssertionError("removed hw_export field accepted")


def test_cli_help_is_chinese():
    help_text = pipeline_mod._build_cli_parser().format_help()
    for expected in ("用法：", "位置参数", "选项", "JSON 配置文件路径"):
        expect(expected in help_text, f"CLI help missing Chinese text: {expected}")
    expect("Path to JSON config" not in help_text, "CLI help still contains English")
    expect(
        "show this help message" not in help_text,
        "default argparse help is still English",
    )


def test_cli_argument_error_is_chinese():
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        try:
            pipeline_mod._build_cli_parser().parse_args([])
        except SystemExit as exc:
            expect(exc.code == 2, "missing config exit code")
        else:
            raise AssertionError("missing config was accepted")
    message = stderr.getvalue()
    expect("错误：缺少必填参数" in message, "CLI argument error is not Chinese")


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
