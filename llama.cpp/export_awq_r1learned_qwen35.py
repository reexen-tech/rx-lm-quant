#!/usr/bin/env python3
"""AWQ on top of SpinQuant R1learned Qwen3.5-35B-A3B, then save float HF.

Pipeline piece: R1learned (already absorbed) -> AWQ scale+clip -> HF.
Next: convert_hf_to_gguf + mix Q4_1_64/sensQ8 + A16 KLD.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from llm_quant.awq import run_awq


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--w_bit", type=int, default=4)
    p.add_argument("--q_group_size", type=int, default=64)
    p.add_argument("--n_samples", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=512)
    p.add_argument("--calib_data", default="pileval")
    p.add_argument("--save_awq_cache", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    source = Path(args.model_path).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Ensure one visible GPU for layer-wise AWQ.
    if str(args.device).startswith("cuda"):
        torch.cuda.set_device(0)

    config = AutoConfig.from_pretrained(source, trust_remote_code=False)
    print(f"* Loading {source} as {config.architectures} dtype=bfloat16")
    tok = AutoTokenizer.from_pretrained(source, use_fast=False, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        source,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    q_config = {"zero_point": True, "q_group_size": args.q_group_size}
    print(f"* AWQ search w_bit={args.w_bit} q_config={q_config} "
          f"n_samples={args.n_samples} seqlen={args.seqlen}")
    awq_results = run_awq(
        model,
        tok,
        w_bit=args.w_bit,
        q_config=q_config,
        n_samples=args.n_samples,
        seqlen=args.seqlen,
        calib_data=args.calib_data,
    )

    if args.save_awq_cache:
        cache = Path(args.save_awq_cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(awq_results, cache)
        print(f"* Saved AWQ cache {cache}")

    print(f"* Saving AWQ-scaled HF to {out}")
    model.cpu()
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    for extra in ("merges.txt", "vocab.json", "preprocessor_config.json",
                  "video_preprocessor_config.json", "chat_template.jinja"):
        src = source / extra
        if src.exists() and not (out / extra).exists():
            (out / extra).write_bytes(src.read_bytes())

    meta = {
        "source_model": str(source),
        "pipeline": "R1learned + AWQ",
        "w_bit": args.w_bit,
        "q_group_size": args.q_group_size,
        "n_samples": args.n_samples,
        "seqlen": args.seqlen,
        "calib_data": args.calib_data,
        "dtype": "bfloat16",
    }
    (out / "awq_export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()
