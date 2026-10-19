"""End-to-end LLM quantization pipeline driven by a single JSON config.

Stage order:

    1. Resolve config + create one execution record.
    2. Hash all input artifacts (model, dataset, binaries) for the manifest.
    3. Convert Hugging Face weights to an all-BF16 GGUF by default when needed.
    4. (optional) Evaluate the intermediate GGUF as the PPL baseline.
    5. (optional) Run ``llama-imatrix`` to produce the importance matrix.
    6. Run ``llama-quantize`` with translated CLI flags.
    7. (optional) Evaluate the quantized GGUF and compare it with the baseline.
    8. Write logs and reports under ``executions/<execution-id>/``.

The whole stage graph is deterministic given the JSON: re-running it
always produces the same command lines, and the manifest captures the
fingerprints of the inputs, so reproducibility is auditable byte by byte.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .artifacts import ExecutionLayout, OutputLayout
from .cache import CacheDecision, PipelineCache, sage_runtime_settings
from .cli import (
    build_imatrix_cmd,
    build_perplexity_cmd,
    build_quantize_cmd,
    format_cmd,
)
from .schema import (
    ConfigError,
    hf_intermediate_gguf_path,
    imatrix_path,
    load_config,
    quantized_path,
    resolve_config,
)
from .methods import (
    MethodPlan,
    build_gptq_validation_command,
    build_packed_conversion_command,
    plan_quantization_method,
    prepared_output_ready,
)


MANIFEST_SCHEMA_VERSION = 1


_CACHE_REASON_ZH = {
    "forced rebuild": "已要求强制重建",
    "artifact is missing": "产物不存在",
    "cache sidecar is missing": "缓存元数据不存在",
    "cache sidecar is unreadable": "无法读取缓存元数据",
    "cache schema changed": "缓存格式版本已变更",
    "stage inputs or settings changed": "阶段输入或设置已变更",
    "artifact changed after it was cached": "产物在写入缓存后发生变化",
    "matching version, inputs, and settings": "版本、输入和设置均匹配",
    "prepared output is incomplete": "预处理产物不完整",
}


def _cache_reason_zh(reason: str) -> str:
    return _CACHE_REASON_ZH.get(reason, reason)


def _skip_reason_zh(reason: str) -> str:
    cache_hit = "cache hit: "
    not_used = "not used by "
    reusing_imatrix = "reusing imatrix="
    if reason.startswith(cache_hit):
        return f"缓存命中：{_cache_reason_zh(reason.removeprefix(cache_hit))}"
    if reason.startswith(not_used):
        return f"量化方法 {reason.removeprefix(not_used)} 不使用该阶段"
    if reason.startswith(reusing_imatrix):
        return f"复用 imatrix={reason.removeprefix(reusing_imatrix)}"
    return {
        "gguf input already set": "已直接提供 GGUF 输入",
        "calibration disabled": "未启用校准",
        "evaluation disabled": "未启用评测",
    }.get(reason, reason)


class _ChineseArgumentParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        return super().format_help().replace("usage:", "用法：", 1)

    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "用法：", 1)

    def error(self, message: str) -> None:
        required = "the following arguments are required: "
        unrecognized = "unrecognized arguments: "
        if message.startswith(required):
            message = f"缺少必填参数：{message.removeprefix(required)}"
        elif message.startswith(unrecognized):
            message = f"无法识别的参数：{message.removeprefix(unrecognized)}"
        else:
            message = f"参数解析失败：{message}"
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: 错误：{message}\n")


@dataclass
class StageResult:
    name: str
    cmd: Optional[List[str]]
    skipped: bool = False
    skip_reason: str = ""
    log_file: Optional[Path] = None
    exit_code: Optional[int] = None
    elapsed_s: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _safe_hash(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    if p.is_dir():
        digest = hashlib.sha256()
        file_count = 0
        total_size = 0
        for candidate in sorted(p.rglob("*")):
            if not candidate.is_file():
                continue
            stat = candidate.stat()
            relative = candidate.relative_to(p).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(b"\0")
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
            digest.update(b"\0")
            file_count += 1
            total_size += stat.st_size
        return {
            "path": str(p),
            "kind": "directory",
            "file_count": file_count,
            "size_bytes": total_size,
            "tree_sha256": digest.hexdigest(),
        }
    if not p.is_file():
        return {"path": str(p), "exists": False}
    return {
        "path": str(p),
        "kind": "file",
        "size_bytes": p.stat().st_size,
        "sha256": _sha256_file(p),
    }


_PPL_FINAL_RE = re.compile(
    r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)"
)


def _parse_perplexity(log_file: Path) -> Optional[Dict[str, float]]:
    """Extract the 'Final estimate: PPL = X +/- Y' line from a log file."""
    try:
        with log_file.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = _PPL_FINAL_RE.search(line)
                if m:
                    return {"ppl": float(m.group(1)), "stderr": float(m.group(2))}
    except OSError:
        pass
    return None


class LLMQuantPipeline:
    """JSON-driven LLM quantization pipeline.

    Construct via :meth:`from_json` (preferred) or directly with a
    pre-resolved config dict.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        *,
        force: bool = False,
        verbose: bool = False,
    ):
        from . import __version__

        self.config: Dict[str, Any] = resolve_config(config)
        self.layout = OutputLayout.from_config(self.config)
        self.output_dir = self.layout.root
        self.cache = PipelineCache(self.config, version=__version__, force=force)
        self.verbose = verbose
        self.method_plan: MethodPlan = plan_quantization_method(
            self.config, force=force
        )
        self.results: List[StageResult] = []
        self.manifest: Dict[str, Any] = {}
        self._cache_metadata: Dict[str, Dict[str, Any]] = {}
        self._started_at: Optional[str] = None
        self._finished_at: Optional[str] = None
        self._total_elapsed: float = 0.0
        self._baseline_gguf: Optional[Path] = None
        self.execution: Optional[ExecutionLayout] = None

    # --- construction --------------------------------------------------

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        force: bool = False,
        verbose: bool = False,
    ) -> "LLMQuantPipeline":
        return cls(load_config(path), force=force, verbose=verbose)

    # --- main entry ----------------------------------------------------

    def run(self) -> Dict[str, Any]:
        self._setup_output_dir()
        self._save_resolved_config()
        self._build_manifest()

        self._started_at = datetime.datetime.now().isoformat(timespec="seconds")
        t0 = time.time()

        if self.method_plan.finalizer == "basic-quantization":
            self._run_method_preprocess()
            self._activate_prepared_hf()
            self._run_hf_convert()
            self._run_baseline_perplexity()
            self._run_imatrix()
            self._run_quantize()
        else:
            self._run_method_preprocess()
            if self.config["evaluation"]["enabled"]:
                self._run_hf_convert()
            self._run_baseline_perplexity()
            self._run_stage(
                "imatrix",
                None,
                skip_reason=f"not used by {self.method_plan.method}",
            )
            self._run_packed_quantization()
        self._run_quantized_perplexity()

        self._total_elapsed = time.time() - t0
        self._finished_at = datetime.datetime.now().isoformat(timespec="seconds")

        self._finalize_manifest()
        if self.config["report"]["save_manifest"]:
            self._write_manifest()
        if self.config["report"]["write_markdown"]:
            self._write_markdown_report()
        return self._summary()

    # --- planning (no side effects) -----------------------------------

    def plan(self) -> Dict[str, List[str]]:
        """Return the exact CLI commands this run would execute. Side-effect free."""
        plan: Dict[str, List[str]] = {}
        if self.method_plan.preprocessing is not None:
            plan[self.method_plan.preprocessing.name] = (
                self.method_plan.preprocessing.command
            )
        if self.method_plan.finalizer == "packed_converter":
            if self.config["evaluation"]["enabled"]:
                hf = self._build_hf_convert_cmd(self.config)
                if hf is not None:
                    plan["hf_convert"] = hf
                baseline = self._planned_baseline_gguf(self.config)
                baseline_ppl = build_perplexity_cmd(
                    self.config,
                    model_path=baseline,
                )
                if baseline_ppl is not None:
                    plan["perplexity_baseline"] = baseline_ppl
            plan["quantize"] = build_packed_conversion_command(
                self.config, self.method_plan
            )
            plan["gptq_validate"] = build_gptq_validation_command(
                self.config, self.method_plan
            )
            ppl = build_perplexity_cmd(
                self.config,
                model_path=quantized_path(self.config),
            )
            if ppl is not None:
                plan["perplexity_quantized"] = ppl
            return plan
        plan_config = self.config
        if self.method_plan.prepared_hf is not None:
            plan_config = copy.deepcopy(self.config)
            plan_config["model"]["hf_path"] = str(self.method_plan.prepared_hf)
            plan_config["model"]["gguf_path"] = None
        hf = self._build_hf_convert_cmd(plan_config)
        if hf is not None:
            plan["hf_convert"] = hf
        baseline = self._planned_baseline_gguf(plan_config)
        baseline_ppl = build_perplexity_cmd(
            plan_config,
            model_path=baseline,
        )
        if baseline_ppl is not None:
            plan["perplexity_baseline"] = baseline_ppl
        imat = build_imatrix_cmd(plan_config)
        if imat is not None:
            plan["imatrix"] = imat
        plan["quantize"] = build_quantize_cmd(plan_config)
        ppl = build_perplexity_cmd(
            self.config,
            model_path=quantized_path(self.config),
        )
        if ppl is not None:
            plan["perplexity_quantized"] = ppl
        return plan

    @staticmethod
    def _planned_baseline_gguf(config: Dict[str, Any]) -> Path:
        gguf_path = config["model"].get("gguf_path")
        if gguf_path:
            return Path(gguf_path).resolve()
        return hf_intermediate_gguf_path(config)

    def print_plan(self, *, verbose: bool = False) -> None:
        plan = self.plan()
        cfg = self.config
        print("[rx-lm-quant] 执行计划")
        print(f"  模型：     {cfg['model'].get('hf_path') or cfg['model'].get('gguf_path')}")
        print(f"  量化流程： {cfg['quantization']['recipe']}")
        print(f"  量化格式： {cfg['quantization']['default_type']}")
        print(f"  输出文件： {quantized_path(cfg)}")
        print(f"  执行阶段： {', '.join(plan) if plan else '无'}")
        if verbose:
            for name, cmd in plan.items():
                print(f"\n# 阶段：{name}")
                print(format_cmd(cmd))

    # --- helpers -------------------------------------------------------

    def _setup_output_dir(self) -> None:
        if self.output_dir.exists():
            if not self.output_dir.is_dir():
                raise ConfigError(
                    f"输出路径已存在，但不是目录：{self.output_dir}"
                )
        self.layout.ensure()
        self.execution = self.layout.create_execution()

    def _active_execution(self) -> ExecutionLayout:
        if self.execution is None:
            raise RuntimeError("执行目录尚未初始化")
        return self.execution

    def _reuse_cached_stage(
        self, stage: str, artifact: Path, decision: CacheDecision
    ) -> StageResult:
        print(
            f"[rx-lm-quant] 阶段={stage}，复用产物 {artifact}"
            f"（{_cache_reason_zh(decision.reason)}）"
        )
        result = self._run_stage(stage, None, skip_reason=f"cache hit: {decision.reason}")
        result.extra["cache"] = {
            "hit": True,
            "sidecar": str(decision.sidecar),
        }
        if decision.metadata is not None:
            self._cache_metadata[str(artifact.resolve())] = decision.metadata
        return result

    @staticmethod
    def _log_cache_miss(stage: str, decision: CacheDecision) -> None:
        print(
            f"[rx-lm-quant] 阶段={stage}，缓存未命中："
            f"{_cache_reason_zh(decision.reason)}"
        )

    def _record_cached_artifact(self, stage: str, artifact: Path) -> None:
        metadata = self.cache.record(stage, artifact)
        self._cache_metadata[str(artifact.resolve())] = metadata

    def _artifact_manifest(self, artifact: Path) -> Optional[Dict[str, Any]]:
        metadata = self._cache_metadata.get(str(artifact.resolve()))
        if metadata is not None:
            cached = metadata.get("artifact", {})
            if cached.get("sha256"):
                return {
                    "path": str(artifact),
                    "size_bytes": cached["size_bytes"],
                    "sha256": cached["sha256"],
                }
        return _safe_hash(str(artifact))

    def _save_resolved_config(self) -> None:
        if not self.config["report"]["save_resolved_config"]:
            return
        path = self._active_execution().reports / "resolved_config.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.config, fh, indent=2, ensure_ascii=False)

    def _build_manifest(self) -> None:
        cfg = self.config
        b = cfg["binaries"]
        self.manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "experiment": cfg["experiment"]["name"],
            "recipe": cfg["quantization"]["recipe"],
            "execution_id": self._active_execution().execution_id,
            "host": {
                "hostname": os.uname().nodename,
                "python": sys.version.split()[0],
                "cwd": os.getcwd(),
            },
            "runtime": {
                "sage_attention": sage_runtime_settings(),
            },
            "inputs": {
                "hf_model": _safe_hash(cfg["model"].get("hf_path")),
                "gguf_input": _safe_hash(cfg["model"].get("gguf_path")),
                "calibration_dataset": _safe_hash(
                    cfg["calibration"].get("dataset_file")
                ),
                "ppl_dataset": _safe_hash(
                    cfg["evaluation"]["perplexity"].get("dataset_file")
                ),
                "reuse_imatrix": _safe_hash(cfg["calibration"].get("reuse_imatrix")),
                "method_calibration": _safe_hash(
                    cfg["quantization"].get("method_config", {})
                    .get("calibration", {})
                    .get("dataset")
                ),
            },
            "binaries": {
                "llama_quantize": _safe_hash(shutil.which(b["llama_quantize"]) or b["llama_quantize"]),
                "llama_imatrix": _safe_hash(shutil.which(b["llama_imatrix"]) or b["llama_imatrix"]),
                "llama_perplexity": _safe_hash(
                    shutil.which(b["llama_perplexity"]) or b["llama_perplexity"]
                ),
            },
            "outputs": {},
            "stages": [],
        }
    def _finalize_manifest(self) -> None:
        out = {}
        if (
            self._baseline_gguf
            and self.config["model"].get("hf_path")
            and self._baseline_gguf.exists()
        ):
            out["intermediate_gguf"] = self._artifact_manifest(
                self._baseline_gguf
            )
        imat = imatrix_path(self.config)
        if imat and imat.exists():
            out["imatrix"] = self._artifact_manifest(imat)
        qpath = quantized_path(self.config)
        if qpath.exists():
            out["quantized_gguf"] = self._artifact_manifest(qpath)
        self.manifest["outputs"] = out
        self.manifest["started_at"] = self._started_at
        self.manifest["finished_at"] = self._finished_at
        self.manifest["total_elapsed_s"] = round(self._total_elapsed, 3)
        self.manifest["stages"] = [self._stage_to_dict(r) for r in self.results]

    @staticmethod
    def _stage_to_dict(r: StageResult) -> Dict[str, Any]:
        return {
            "name": r.name,
            "skipped": r.skipped,
            "skip_reason": r.skip_reason,
            "exit_code": r.exit_code,
            "elapsed_s": round(r.elapsed_s, 3),
            "cmd": r.cmd,
            "cmd_str": shlex.join(r.cmd) if r.cmd else None,
            "log_file": str(r.log_file) if r.log_file else None,
            "extra": r.extra,
        }

    def _write_manifest(self) -> None:
        path = self._active_execution().reports / "manifest.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.manifest, fh, indent=2, ensure_ascii=False)

    # --- subprocess wrapper -------------------------------------------

    def _run_stage(
        self,
        name: str,
        cmd: Optional[List[str]],
        *,
        skip_reason: str = "",
        env_extra: Optional[Dict[str, str]] = None,
        allowed_exit_codes: Optional[set] = None,
    ) -> StageResult:
        if cmd is None:
            res = StageResult(name=name, cmd=None, skipped=True, skip_reason=skip_reason)
            self.results.append(res)
            return res

        log_file = self._active_execution().logs / f"{name}.log"
        env = os.environ.copy()
        env.update({key: value for key, value in sage_runtime_settings().items() if value is not None})
        ld = self.config["binaries"].get("ld_library_path")
        if ld:
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{ld}:{prev}" if prev else ld
        if env_extra:
            env.update(env_extra)

        print(f"\n[rx-lm-quant] 执行阶段：{name}")
        if self.verbose:
            print(format_cmd(cmd))
        print(f"[rx-lm-quant] 日志：{log_file}\n", flush=True)

        t0 = time.time()
        with log_file.open("w", encoding="utf-8", errors="replace") as fh:
            fh.write(f"# rx-lm-quant stage: {name}\n")
            fh.write(f"# cmd: {shlex.join(cmd)}\n")
            if env_extra:
                env_str = " ".join(f"{k}={v}" for k, v in env_extra.items())
                fh.write(f"# env: {env_str}\n")
            fh.write(f"# started_at: {datetime.datetime.now().isoformat()}\n\n")
            fh.flush()
            proc = subprocess.run(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
                check=False,
            )
        elapsed = time.time() - t0
        res = StageResult(
            name=name,
            cmd=cmd,
            log_file=log_file,
            exit_code=proc.returncode,
            elapsed_s=elapsed,
        )
        if env_extra:
            res.extra["env"] = dict(env_extra)
        self.results.append(res)

        allowed = allowed_exit_codes if allowed_exit_codes is not None else {0}
        if proc.returncode not in allowed:
            raise RuntimeError(
                f"阶段 {name!r} 执行失败，退出码为 {proc.returncode}；"
                f"请查看日志 {log_file}"
            )
        return res

    # --- stage runners ------------------------------------------------

    def _run_method_preprocess(self) -> None:
        stage = self.method_plan.preprocessing
        if stage is None:
            return
        decision = self.cache.lookup("preprocess", stage.artifact)
        if decision.hit and prepared_output_ready(self.config, self.method_plan):
            self._reuse_cached_stage(stage.name, stage.artifact, decision)
            return
        if decision.hit:
            decision = CacheDecision(
                False,
                "prepared output is incomplete",
                decision.sidecar,
            )
        self._log_cache_miss(stage.name, decision)
        self._run_stage(stage.name, stage.command)
        if not prepared_output_ready(self.config, self.method_plan):
            raise RuntimeError(
                f"{self.method_plan.method} 未生成完整的预处理目录"
            )
        self._record_cached_artifact("preprocess", stage.artifact)

    def _activate_prepared_hf(self) -> None:
        if self.method_plan.prepared_hf is None:
            return
        self.config["model"]["hf_path"] = str(self.method_plan.prepared_hf)
        self.config["model"]["gguf_path"] = None

    def _run_packed_quantization(self) -> None:
        out_gguf = quantized_path(self.config)
        decision = self.cache.lookup("quantize", out_gguf)
        if decision.hit:
            self._reuse_cached_stage("quantize", out_gguf, decision)
            return
        self._log_cache_miss("quantize", decision)
        command = build_packed_conversion_command(self.config, self.method_plan)
        self._run_stage("quantize", command)
        if not out_gguf.is_file():
            raise RuntimeError(f"打包转换未生成预期文件：{out_gguf}")
        self._run_stage(
            "gptq_validate",
            build_gptq_validation_command(self.config, self.method_plan),
        )
        self._record_cached_artifact("quantize", out_gguf)

    def _build_hf_convert_cmd(
        self, config: Optional[Dict[str, Any]] = None
    ) -> Optional[List[str]]:
        cfg = config or self.config
        model = cfg["model"]
        if model.get("gguf_path"):
            return None
        hf_path = model.get("hf_path")
        if not hf_path:
            raise ConfigError("model 应为 HuggingFace 模型目录或 GGUF 文件")
        out_gguf = hf_intermediate_gguf_path(cfg)
        script = cfg["binaries"]["convert_hf_to_gguf"]
        outtype = cfg["conversion"]["outtype"]
        return [
            sys.executable,
            script,
            hf_path,
            "--outtype", outtype,
            "--reex-outtype-all",
            "--outfile", str(out_gguf),
        ]

    def _run_hf_convert(self) -> None:
        cmd = self._build_hf_convert_cmd()
        if cmd is None:
            self._run_stage("hf_convert", None, skip_reason="gguf input already set")
            return
        out_gguf = hf_intermediate_gguf_path(self.config)
        decision = self.cache.lookup("hf_convert", out_gguf)
        if decision.hit:
            self.config["model"]["gguf_path"] = str(out_gguf.resolve())
            self._reuse_cached_stage("hf_convert", out_gguf, decision)
            return
        self._log_cache_miss("hf_convert", decision)
        self._run_stage("hf_convert", cmd)
        if not out_gguf.is_file():
            raise RuntimeError(f"HuggingFace 模型转换未生成预期文件：{out_gguf}")
        self.config["model"]["gguf_path"] = str(out_gguf.resolve())
        self._record_cached_artifact("hf_convert", out_gguf)

    def _run_imatrix(self) -> None:
        cmd = build_imatrix_cmd(self.config)
        if cmd is None:
            cal = self.config["calibration"]
            reason = (
                "calibration disabled"
                if not cal["enabled"]
                else f"reusing imatrix={cal['reuse_imatrix']}"
            )
            self._run_stage("imatrix", None, skip_reason=reason)
            return
        out_imatrix = imatrix_path(self.config)
        assert out_imatrix is not None
        decision = self.cache.lookup("imatrix", out_imatrix)
        if decision.hit:
            self._reuse_cached_stage("imatrix", out_imatrix, decision)
            return
        self._log_cache_miss("imatrix", decision)
        self._run_stage("imatrix", cmd)
        if not out_imatrix.is_file():
            raise RuntimeError(f"imatrix 阶段未生成预期文件：{out_imatrix}")
        self._record_cached_artifact("imatrix", out_imatrix)

    def _run_quantize(self) -> None:
        out_gguf = quantized_path(self.config)
        decision = self.cache.lookup("quantize", out_gguf)
        if decision.hit:
            self._reuse_cached_stage("quantize", out_gguf, decision)
            return
        self._log_cache_miss("quantize", decision)
        cmd = build_quantize_cmd(self.config)
        self._run_stage("quantize", cmd)
        if not out_gguf.is_file():
            raise RuntimeError(f"量化阶段未生成预期文件：{out_gguf}")
        self._record_cached_artifact("quantize", out_gguf)

    def _run_perplexity(self, stage: str, model_path: Optional[Path]) -> None:
        cmd = build_perplexity_cmd(self.config, model_path=model_path)
        if cmd is None:
            self._run_stage(stage, None, skip_reason="evaluation disabled")
            return
        if model_path is None:
            raise RuntimeError(f"{stage} 缺少待评测的 GGUF 文件")
        res = self._run_stage(stage, cmd)
        res.extra["model"] = str(model_path)
        if res.log_file is not None:
            parsed = _parse_perplexity(res.log_file)
            if parsed is None:
                raise RuntimeError(
                    f"{stage} 日志中没有找到最终 PPL：{res.log_file}"
                )
            res.extra["perplexity"] = parsed

    def _run_baseline_perplexity(self) -> None:
        if self.config["evaluation"]["enabled"]:
            self._baseline_gguf = self._planned_baseline_gguf(self.config)
        self._run_perplexity("perplexity_baseline", self._baseline_gguf)

    def _run_quantized_perplexity(self) -> None:
        self._run_perplexity(
            "perplexity_quantized",
            quantized_path(self.config),
        )

    # --- report -------------------------------------------------------

    def _evaluation_summary(self) -> Optional[Dict[str, Any]]:
        evaluations: Dict[str, Optional[Dict[str, Any]]] = {
            "baseline": None,
            "quantized": None,
        }
        for r in self.results:
            if "perplexity" not in r.extra:
                continue
            if r.name == "perplexity_baseline":
                key = "baseline"
            elif r.name == "perplexity_quantized":
                key = "quantized"
            else:
                continue
            evaluations[key] = {
                "model": r.extra.get("model"),
                **r.extra["perplexity"],
            }

        baseline = evaluations["baseline"]
        quantized = evaluations["quantized"]
        if baseline is None and quantized is None:
            return None

        comparison = None
        if baseline is not None and quantized is not None:
            delta = quantized["ppl"] - baseline["ppl"]
            relative = (
                delta / baseline["ppl"] * 100.0
                if baseline["ppl"] != 0
                else None
            )
            comparison = {
                "ppl_delta": round(delta, 6),
                "ppl_relative_change_percent": (
                    round(relative, 4) if relative is not None else None
                ),
            }
        return {
            **evaluations,
            "comparison": comparison,
        }

    def _summary(self) -> Dict[str, Any]:
        evaluation = self._evaluation_summary()
        quantized_evaluation = evaluation["quantized"] if evaluation else None
        ppl = None
        if quantized_evaluation is not None:
            ppl = {
                "ppl": quantized_evaluation["ppl"],
                "stderr": quantized_evaluation["stderr"],
            }
        return {
            "output_dir": str(self.output_dir),
            "recipe": self.config["quantization"]["recipe"],
            "execution_id": self._active_execution().execution_id,
            "execution_dir": str(self._active_execution().root),
            "logs_dir": str(self._active_execution().logs),
            "reports_dir": str(self._active_execution().reports),
            "intermediate_gguf": (
                str(self._baseline_gguf) if self._baseline_gguf else None
            ),
            "quantized_gguf": str(quantized_path(self.config)),
            "imatrix": str(imatrix_path(self.config)) if imatrix_path(self.config) else None,
            "perplexity": ppl,
            "evaluation": evaluation,
            "total_elapsed_s": round(self._total_elapsed, 3),
            "stages": [self._stage_to_dict(r) for r in self.results],
        }

    def _write_markdown_report(self) -> None:
        cfg = self.config
        exp = cfg["experiment"]
        execution = self._active_execution()
        report = execution.reports / cfg["report"]["markdown_name"]
        lines: List[str] = []

        lines.append(f"# rx-lm-quant 实验报告：`{exp['name']}`")
        if exp.get("description"):
            lines.append(f"\n> {exp['description']}\n")
        lines.append("")
        lines.append(
            f"- resolved config schema 版本：`{cfg['schema_version']}`"
        )
        lines.append(
            f"- manifest schema 版本：`{MANIFEST_SCHEMA_VERSION}`"
        )
        lines.append(f"- 开始时间：`{self._started_at}`")
        lines.append(f"- 结束时间：`{self._finished_at}`")
        lines.append(f"- 总耗时：`{round(self._total_elapsed, 3)}` 秒")
        lines.append(f"- 执行 ID：`{execution.execution_id}`")
        lines.append(f"- 主机：`{self.manifest['host']['hostname']}` "
                     f"（Python {self.manifest['host']['python']}）")

        lines.append("\n## 配置摘要\n")
        lines.append(
            f"- 量化方法（`method`）："
            f"**{cfg['quantization'].get('method', 'basic-quantization')}**"
        )
        lines.append(
            f"- 量化流程（`recipe`）："
            f"**{cfg['quantization']['recipe']}**"
        )
        lines.append(
            f"- 默认类型（`default_type`）："
            f"**{cfg['quantization']['default_type']}**"
        )
        if cfg["quantization"].get("output_tensor_type"):
            lines.append(
                f"- 输出张量类型（`output_tensor_type`）："
                f"**{cfg['quantization']['output_tensor_type']}**"
            )
        if cfg["quantization"].get("token_embedding_type"):
            lines.append(
                f"- token embedding 类型（`token_embedding_type`）："
                f"**{cfg['quantization']['token_embedding_type']}**"
            )
        overrides = cfg["quantization"]["tensor_type_overrides"]
        if overrides:
            lines.append(
                f"- 张量类型覆盖（`tensor_type_overrides`，{len(overrides)} 项）："
            )
            for o in overrides:
                lines.append(f"    - `{o['pattern']}` → **{o['type']}**")
        lines.append(
            f"- imatrix："
            f"{'已使用' if cfg['quantization'].get('use_imatrix') else '未使用'}"
        )
        sage_settings = self.manifest["runtime"]["sage_attention"]
        sage_enabled = sage_settings.get(
            "LLAMA_REEX_SAGE_A8W8"
        ) in {"1", "on", "true"}
        sage_group = sage_settings.get("LLAMA_REEX_SAGE_GROUP") or "64"
        sage_status = f"已启用（group={sage_group}）" if sage_enabled else "未启用"
        lines.append(f"- SageAttention A8W8：{sage_status}")

        evaluation = self._evaluation_summary()
        if evaluation is not None:
            lines.append("\n## PPL 对比\n")
            lines.append("| 类型 | GGUF | PPL | 标准误差 |")
            lines.append("| --- | --- | ---: | ---: |")
            for label in ("baseline", "quantized"):
                value = evaluation[label]
                if value is not None:
                    display_label = "基线" if label == "baseline" else "量化后"
                    lines.append(
                        f"| {display_label} | `{value['model']}` | {value['ppl']} | "
                        f"{value['stderr']} |"
                    )
            comparison = evaluation["comparison"]
            if comparison is not None:
                lines.append("")
                lines.append(
                    f"- PPL 变化：`{comparison['ppl_delta']:+}`"
                )
                relative = comparison["ppl_relative_change_percent"]
                if relative is not None:
                    lines.append(
                        f"- PPL 相对变化：`{relative:+}%`"
                    )
        lines.append("\n## 输入指纹\n")
        for key, val in self.manifest["inputs"].items():
            if val is None:
                continue
            if val.get("exists") is False:
                lines.append(f"- **{key}**：`{val['path']}` *（缺失）*")
            elif val.get("kind") == "directory":
                lines.append(
                    f"- **{key}**：`{val['path']}`  \n"
                    f"  tree_sha256=`{val['tree_sha256']}` "
                    f"文件数={val['file_count']:,} 大小={val['size_bytes']:,} B"
                )
            else:
                lines.append(
                    f"- **{key}**：`{val['path']}`  \n"
                    f"  sha256=`{val['sha256']}` 大小={val['size_bytes']:,} B"
                )

        lines.append("\n## 输出指纹\n")
        if not self.manifest["outputs"]:
            lines.append("_（未生成输出）_")
        for key, val in self.manifest["outputs"].items():
            if val is None:
                continue
            lines.append(
                f"- **{key}**：`{val['path']}`  \n"
                f"  sha256=`{val['sha256']}` 大小={val['size_bytes']:,} B"
            )

        lines.append("\n## 执行阶段\n")
        for r in self.results:
            if r.skipped:
                lines.append(
                    f"### {r.name} — *已跳过*（{_skip_reason_zh(r.skip_reason)}）\n"
                )
                continue
            lines.append(
                f"### {r.name} — 退出码={r.exit_code}，"
                f"耗时={r.elapsed_s:.2f} 秒\n"
            )
            lines.append("```bash")
            lines.append(format_cmd(r.cmd or []))
            lines.append("```\n")
            if r.log_file:
                lines.append(
                    f"日志：`{r.log_file.relative_to(execution.root)}`\n"
                )
            if r.extra:
                lines.append(
                    f"附加信息：`{json.dumps(r.extra, ensure_ascii=False)}`\n"
                )

        with report.open("w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"\n[rx-lm-quant] 实验报告已写入：{report}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    p = _ChineseArgumentParser(
        prog="rx-lm-quant",
        description="通过 JSON 配置运行大语言模型量化流程。",
        add_help=False,
    )
    p._positionals.title = "位置参数"
    p._optionals.title = "选项"
    p.add_argument("-h", "--help", action="help", help="显示帮助信息并退出")
    p.add_argument("config", type=Path, metavar="CONFIG", help="JSON 配置文件路径")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="显示解析后的执行计划并退出，不调用量化工具",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="忽略已有产物缓存，重新执行全部流程阶段",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="显示实际调用的 llama.cpp 命令和完整结果摘要",
    )
    return p


def _cli() -> None:
    p = _build_cli_parser()
    args = p.parse_args()

    try:
        pipe = LLMQuantPipeline.from_json(
            args.config,
            force=args.force,
            verbose=args.verbose,
        )
        if args.dry_run:
            pipe.print_plan(verbose=args.verbose)
            return
        summary = pipe.run()
    except (ConfigError, FileNotFoundError, RuntimeError, ValueError) as exc:
        p.exit(2, f"rx-lm-quant: 错误：{exc}\n")

    print("\n[rx-lm-quant] 执行完成")
    if summary.get("intermediate_gguf"):
        print(f"  中间 GGUF：{summary['intermediate_gguf']}")
    print(f"  GGUF：    {summary['quantized_gguf']}")
    evaluation = summary.get("evaluation")
    if evaluation:
        baseline = evaluation.get("baseline")
        quantized = evaluation.get("quantized")
        comparison = evaluation.get("comparison")
        if baseline:
            print(
                f"  基线 PPL：{baseline['ppl']} +/- {baseline['stderr']}"
            )
        if quantized:
            print(
                f"  量化 PPL：{quantized['ppl']} +/- {quantized['stderr']}"
            )
        if comparison:
            delta = comparison["ppl_delta"]
            relative = comparison["ppl_relative_change_percent"]
            relative_text = (
                f"{relative:+}%" if relative is not None else "无法计算"
            )
            print(f"  PPL 变化：{delta:+}（{relative_text}）")
    print(f"  输出目录：{summary['output_dir']}")
    print(f"  执行记录：{summary['execution_dir']}")
    print(f"  总耗时：  {summary['total_elapsed_s']} 秒")
    if args.verbose:
        print("\n[rx-lm-quant] 完整结果摘要：")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
