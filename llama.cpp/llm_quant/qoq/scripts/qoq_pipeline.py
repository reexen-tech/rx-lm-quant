#!/usr/bin/env python3
# === REEX_QOQ BEGIN: one-command HF → DC dump → QSERVE_G64 ===
"""One-command QoQ: DeepCompressor PTQ then encode-once pack.

This script does **not** reimplement rotation / reorder / Smooth / GPTQ.
Those stay in DeepCompressor. Here we only:

  1. optional HF → F16 GGUF (upstream ``convert_hf_to_gguf.py``, unmodified)
  2. ``python -m deepcompressor.app.llm.ptq --save-model true`` → model.pt / scale.pt
  3. ``qserve_pack_from_dc.py`` → model-qserve-g64.gguf

Already-present artifacts are reused unless ``--force-*`` is set.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
PACKER = Path(__file__).resolve().parent / "qserve_pack_from_dc.py"
CONVERT_HF = REPO / "convert_hf_to_gguf.py"
VENDOR_DC = Path(__file__).resolve().parents[1] / "vendor" / "deepcompressor"
DEFAULT_DC_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "qoq-g128.yaml"


def _die(msg: str) -> None:
    raise SystemExit(f"error: {msg}")


def _run(argv: list[str], *, cwd: Path | None, env: dict[str, str], dry_run: bool) -> None:
    print("+", " ".join(argv), flush=True)
    if dry_run:
        return
    subprocess.run(argv, cwd=str(cwd) if cwd else None, env=env, check=True)


def _dc_pythonpath(dc_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(dc_root) + (os.pathsep + old if old else "")
    return env


def _ensure_dc_llm_deps(python: str, dc_root: Path, *, dry_run: bool) -> None:
    """Vendor DC is imported via PYTHONPATH; ra_qat does not install its extras.

    LLM PTQ import-time extra is omniconfig (pyproject.toml). Skip-eval does not
    need lm_eval / bitsandbytes / xformers.
    """
    if dry_run:
        return
    probe = [
        python,
        "-c",
        "import omniconfig; from deepcompressor.app.llm.config import LlmPtqRunConfig",
    ]
    env = _dc_pythonpath(dc_root)
    result = subprocess.run(probe, env=env, capture_output=True, text=True)
    if result.returncode == 0:
        return
    err = (result.stderr or result.stdout or "").strip()
    missing_omniconfig = "No module named 'omniconfig'" in err or 'No module named "omniconfig"' in err
    if missing_omniconfig:
        print("DeepCompressor needs omniconfig; installing omniconfig>=0.1.10", flush=True)
        subprocess.run([python, "-m", "pip", "install", "omniconfig>=0.1.10"], check=True)
        result = subprocess.run(probe, env=env, capture_output=True, text=True)
        if result.returncode == 0:
            return
        err = (result.stderr or result.stdout or "").strip()
    _die(
        "cannot import DeepCompressor LLM PTQ.\n"
        f"{err}\n"
        "Install the LLM extra: pip install 'omniconfig>=0.1.10'\n"
        f"(see {dc_root / 'pyproject.toml'})"
    )


def _resolve_dc_root(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env = os.environ.get("DEEPCOMPRESSOR_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.extend(
        (
            VENDOR_DC,
            Path("/mnt/data1/llq/vendor/deepcompressor"),
            REPO.parent / "vendor" / "deepcompressor",
        )
    )
    for path in candidates:
        if (path / "deepcompressor" / "app" / "llm" / "ptq.py").is_file():
            return path.resolve()
    _die(
        "DeepCompressor not found. Pass --dc-root /path/to/deepcompressor "
        "or set DEEPCOMPRESSOR_ROOT. QoQ PTQ is not implemented inside llm_quant/qoq."
    )


def _dc_scale0_cli(s0_dtype: str) -> list[str]:
    """Forward scale.0 dtype into DeepCompressor (wgts / ipts / opts)."""
    torch_name = "torch.bfloat16" if s0_dtype == "bf16" else "torch.float16"
    # Only override weight/input scales. Do not touch opts: qoq-g64.yaml sets opts: {}.
    return [
        "--wgts-scale-dtypes",
        torch_name,
        "sint8",
        "--ipts-scale-dtypes",
        torch_name,
    ]


def _recipe_for_s0(spec: str | Path, s0_dtype: str) -> Path | str:
    bundled = Path(__file__).resolve().parents[1] / "configs"
    raw = Path(spec)
    default_names = {"qoq-g128.yaml", "qoq-g128-fp16.yaml"}
    if raw == DEFAULT_DC_CONFIG or raw.name in default_names:
        return bundled / ("qoq-g128.yaml" if s0_dtype == "bf16" else "qoq-g128-fp16.yaml")
    return spec


def _resolve_dc_config(dc_root: Path, spec: str | Path) -> Path:
    raw = Path(spec)
    bundled = Path(__file__).resolve().parents[1] / "configs"
    candidates = [
        raw,
        bundled / spec,
        dc_root / "examples" / "llm" / "configs" / spec,
        dc_root / "examples" / "llm" / spec,
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    _die(f"DC config not found: {spec}")


def _stage_dc_config(dc_root: Path, dc_config: Path) -> Path:
    """Omniconfig only accepts yaml under ``examples/llm`` (the DC cwd)."""
    dest_dir = dc_root / "examples" / "llm" / "configs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / dc_config.name
    if dest.resolve() != dc_config.resolve():
        shutil.copy2(dc_config, dest)
    return dest.resolve()


def _newest_dump_pair(root: Path) -> tuple[Path, Path] | None:
    if not root.is_dir():
        return None
    pairs: list[tuple[float, Path, Path]] = []
    for model in root.rglob("model.pt"):
        scale = model.with_name("scale.pt")
        if not scale.is_file():
            continue
        pairs.append((model.stat().st_mtime, model, scale))
    if not pairs:
        return None
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs[0][1], pairs[0][2]


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _guess_model_name(hf_model: Path | None, explicit: str | None) -> str:
    if explicit:
        return explicit
    if hf_model is not None:
        return hf_model.name.lower().replace("_", "-")
    _die("--model-name is required when --hf-model is omitted")


def ensure_f16_gguf(
    *,
    hf_model: Path | None,
    f16_gguf: Path | None,
    output_dir: Path,
    python: str,
    convert_f16: bool,
    force: bool,
    dry_run: bool,
) -> Path:
    if f16_gguf is not None and f16_gguf.is_file() and not force:
        return f16_gguf.resolve()
    out = f16_gguf if f16_gguf is not None else output_dir / "model-bf16.gguf"
    if out.is_file() and not force:
        return out.resolve()
    if not convert_f16 and hf_model is None:
        _die("need --f16-gguf/--base-gguf, or --hf-model plus --convert-f16")
    if hf_model is None:
        _die("--convert-f16 requires --hf-model")
    if not CONVERT_HF.is_file():
        _die(f"missing {CONVERT_HF}")
    out.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    _run(
        [python, str(CONVERT_HF), str(hf_model), "--outfile", str(out), "--outtype", "bf16"],
        cwd=REPO,
        env=env,
        dry_run=dry_run,
    )
    return out.resolve()


def ensure_dc_dump(
    *,
    dc_root: Path,
    dc_config: Path,
    hf_model: Path | None,
    model_name: str,
    calib_path: Path | None,
    output_dir: Path,
    python: str,
    extra_dc_args: list[str],
    force: bool,
    dry_run: bool,
    existing: tuple[Path, Path] | None,
    s0_dtype: str = "bf16",
) -> tuple[Path, Path]:
    stable_model = output_dir / "model.pt"
    stable_scale = output_dir / "scale.pt"
    if existing is not None and not force:
        _link_or_copy(existing[0], stable_model)
        _link_or_copy(existing[1], stable_scale)
        return stable_model, stable_scale
    found = _newest_dump_pair(output_dir / "dc-output")
    if found is not None and not force:
        _link_or_copy(found[0], stable_model)
        _link_or_copy(found[1], stable_scale)
        return stable_model, stable_scale
    if hf_model is None:
        _die("DeepCompressor needs --hf-model (HuggingFace directory)")
    if calib_path is None:
        _die("DeepCompressor needs --calib-path")

    dc_out = output_dir / "dc-output"
    dc_cache = output_dir / "dc-cache"
    dc_out.mkdir(parents=True, exist_ok=True)
    dc_cache.mkdir(parents=True, exist_ok=True)

    _ensure_dc_llm_deps(python, dc_root, dry_run=dry_run)
    env = _dc_pythonpath(dc_root)

    cwd = dc_root / "examples" / "llm"
    try:
        config_arg = str(dc_config.relative_to(cwd))
    except ValueError:
        config_arg = str(dc_config)
    argv = [
        python,
        "-m",
        "deepcompressor.app.llm.ptq",
        config_arg,
        "--model-name",
        model_name,
        "--model-path",
        str(hf_model),
        "--save-model",
        "true",
        "--skip-eval",
        "true",
        "--output-root",
        str(dc_out),
        "--cache-root",
        str(dc_cache),
        "--calib-path",
        str(calib_path),
        "--calib-local-path",
        str(calib_path),
    ]
    if not any(a == "--wgts-scale-dtypes" or a.startswith("--wgts-scale-dtypes=") for a in extra_dc_args):
        argv.extend(_dc_scale0_cli(s0_dtype))
    argv.extend(extra_dc_args)
    _run(argv, cwd=cwd, env=env, dry_run=dry_run)

    found = _newest_dump_pair(dc_out)
    if found is None:
        if dry_run:
            return stable_model, stable_scale
        _die(f"DeepCompressor finished but model.pt/scale.pt not found under {dc_out}")
    _link_or_copy(found[0], stable_model)
    _link_or_copy(found[1], stable_scale)
    return stable_model, stable_scale


def pack_gguf(
    *,
    f16_gguf: Path,
    model_pt: Path,
    scale_pt: Path,
    output: Path,
    python: str,
    extra_pack_args: list[str],
    dry_run: bool,
) -> Path:
    env = os.environ.copy()
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO / "gguf-py") + os.pathsep + str(REPO) + (os.pathsep + old if old else "")
    argv = [
        python,
        str(PACKER),
        "--f16-gguf",
        str(f16_gguf),
        "--dc-state",
        str(model_pt),
        "--dc-scale",
        str(scale_pt),
        "--output",
        str(output),
    ]
    argv.extend(extra_pack_args)
    _run(argv, cwd=REPO, env=env, dry_run=dry_run)
    return output


def _cast_scale_pt(scale_pt: Path, s0_dtype: str, dry_run: bool) -> None:
    if dry_run:
        print(f"+ cast scale.0 in {scale_pt} -> {s0_dtype}", flush=True)
        return
    if scale_pt.is_symlink():
        real = scale_pt.resolve()
        scale_pt.unlink()
        shutil.copy2(real, scale_pt)
    from llm_quant.qoq.scale_dtype import cast_scale_pt

    got = cast_scale_pt(scale_pt, s0_dtype)
    print(f"scale.pt scale.0 dtype={got} ({scale_pt})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--output-dir", type=Path, required=True, help="Writes model.pt, scale.pt, model-qserve-g64.gguf")
    ap.add_argument("--hf-model", type=Path, default=None, help="HuggingFace model directory (DC input; also BF16 convert)")
    ap.add_argument(
        "--f16-gguf",
        "--base-gguf",
        dest="f16_gguf",
        type=Path,
        default=None,
        help="Baseline GGUF skeleton (prefer BF16; F16 still accepted)",
    )
    ap.add_argument("--convert-f16", action="store_true", help="If baseline GGUF is missing, convert --hf-model to BF16")
    ap.add_argument("--dc-root", type=Path, default=None, help="DeepCompressor checkout (or $DEEPCOMPRESSOR_ROOT)")
    ap.add_argument("--dc-config", default=DEFAULT_DC_CONFIG, help=f"DC yaml (default {DEFAULT_DC_CONFIG})")
    ap.add_argument("--dc-python", default=sys.executable, help="Python that can import deepcompressor + torch")
    ap.add_argument("--model-name", default=None, help="DC --model-name (default: HF directory name)")
    ap.add_argument("--calib-path", type=Path, default=None, help="DC calibration dataset")
    ap.add_argument("--dc-state", type=Path, default=None, help="Reuse an existing model.pt")
    ap.add_argument("--dc-scale", type=Path, default=None, help="Reuse an existing scale.pt")
    ap.add_argument("--skip-dc", action="store_true", help="Do not run DeepCompressor (dumps must already exist)")
    ap.add_argument("--skip-pack", action="store_true", help="Stop after writing model.pt / scale.pt")
    ap.add_argument("--force-convert", action="store_true")
    ap.add_argument("--force-dc", action="store_true")
    ap.add_argument(
        "--s0-dtype",
        default="bf16",
        choices=("bf16", "fp16"),
        help="DC recipe scale.0 + scale.pt + GGUF s0 (default bf16). "
        "Sets --wgts-scale-dtypes and picks configs/qoq-g128.yaml or qoq-g128-fp16.yaml",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "dc_passthrough",
        nargs=argparse.REMAINDER,
        help="After -- , extra args forwarded to deepcompressor.app.llm.ptq",
    )
    args = ap.parse_args()

    extra_dc = list(args.dc_passthrough)
    if extra_dc and extra_dc[0] == "--":
        extra_dc = extra_dc[1:]

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = None
    if args.dc_state is not None or args.dc_scale is not None:
        if args.dc_state is None or args.dc_scale is None:
            _die("--dc-state and --dc-scale must be provided together")
        if not args.dc_state.is_file() or not args.dc_scale.is_file():
            _die("provided --dc-state / --dc-scale do not exist")
        existing = (args.dc_state.resolve(), args.dc_scale.resolve())

    f16_gguf = ensure_f16_gguf(
        hf_model=args.hf_model.resolve() if args.hf_model else None,
        f16_gguf=args.f16_gguf,
        output_dir=output_dir,
        python=args.dc_python,
        convert_f16=args.convert_f16 or (args.f16_gguf is None and args.hf_model is not None),
        force=args.force_convert,
        dry_run=args.dry_run,
    )

    if args.skip_dc:
        if existing is None:
            found = _newest_dump_pair(output_dir) or _newest_dump_pair(output_dir / "dc-output")
            if found is None:
                _die("--skip-dc needs --dc-state/--dc-scale or model.pt+scale.pt under --output-dir")
            existing = found
        model_pt, scale_pt = existing
        _link_or_copy(model_pt, output_dir / "model.pt")
        _link_or_copy(scale_pt, output_dir / "scale.pt")
        model_pt, scale_pt = output_dir / "model.pt", output_dir / "scale.pt"
    else:
        dc_root = _resolve_dc_root(args.dc_root)
        dc_config = _stage_dc_config(
            dc_root, _resolve_dc_config(dc_root, _recipe_for_s0(args.dc_config, args.s0_dtype))
        )
        model_name = _guess_model_name(
            args.hf_model.resolve() if args.hf_model else None,
            args.model_name,
        )
        model_pt, scale_pt = ensure_dc_dump(
            dc_root=dc_root,
            dc_config=dc_config,
            hf_model=args.hf_model.resolve() if args.hf_model else None,
            model_name=model_name,
            calib_path=args.calib_path.resolve() if args.calib_path else None,
            output_dir=output_dir,
            python=args.dc_python,
            extra_dc_args=extra_dc,
            force=args.force_dc,
            dry_run=args.dry_run,
            existing=existing,
            s0_dtype=args.s0_dtype,
        )

    _cast_scale_pt(scale_pt, args.s0_dtype, args.dry_run)

    gguf_out = output_dir / "model-qserve-g64.gguf"
    if not args.skip_pack:
        pack_extra = [f"--s0-dtype={args.s0_dtype}"]
        if not args.dry_run:
            pack_extra.append("--verbose")
        pack_gguf(
            f16_gguf=f16_gguf,
            model_pt=model_pt,
            scale_pt=scale_pt,
            output=gguf_out,
            python=args.dc_python,
            extra_pack_args=pack_extra,
            dry_run=args.dry_run,
        )

    print("outputs:")
    print(f"  f16     {f16_gguf}")
    print(f"  model   {output_dir / 'model.pt'}")
    print(f"  scale   {output_dir / 'scale.pt'}")
    if not args.skip_pack:
        print(f"  qserve  {gguf_out}")


if __name__ == "__main__":
    main()
# === REEX_QOQ END ===
