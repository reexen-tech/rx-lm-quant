#!/usr/bin/env python3
"""Learn SpinQuant R1 (Cayley SGDG) and save ``R1.pt``.

Example (35B MoE needs multi-GPU headroom):

  CUDA_VISIBLE_DEVICES=1,4,6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python optimize_spinquant_r1.py \
    --model_path /path/to/Qwen3.5-35B-A3B \
    --save_r1_path /path/to/R1_learned.pt \
    --device_map auto --max_memory_gib 70 \
    --max_steps 100 --lr 1.5 --w_bits 4 --groupsize 64 --seq_len 512
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from llm_quant.spinquant.learn_r1 import learn_r1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Learn SpinQuant R1 (Cayley SGDG)")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--save_r1_path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1.5)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--w_bits", type=int, default=4)
    parser.add_argument("--groupsize", type=int, default=64)
    parser.add_argument(
        "--device_map",
        default="auto",
        help='HF device_map: "auto" (multi-GPU) or "cuda:0" / single-GPU dict',
    )
    parser.add_argument(
        "--max_memory_gib",
        type=float,
        default=70.0,
        help="Per visible GPU max_memory for device_map=auto (leave headroom)",
    )
    parser.add_argument(
        "--r1_init_path",
        default=None,
        help="Optional warm-start R1 (.pt); default = random Hadamard",
    )
    args = parser.parse_args(argv)

    source = Path(args.model_path).expanduser().resolve()
    out = Path(args.save_r1_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(source, trust_remote_code=False)
    if config.model_type == "qwen4_exp":
        raise ValueError(
            "Qwen4Exp hyper-connection gates require a signed-permutation R1 for "
            "weight-only export; dense Cayley R1 learning is unsupported"
        )
    is_qwen35_moe = config.model_type == "qwen3_5_moe"
    dtype = (
        torch.bfloat16
        if config.model_type in {"qwen3", "qwen3_5_moe"}
        else torch.float16
    )
    auto_model = AutoModelForImageTextToText if is_qwen35_moe else AutoModelForCausalLM

    if args.device_map == "auto":
        n = torch.cuda.device_count() if str(args.device).startswith("cuda") else 0
        max_memory = {i: f"{args.max_memory_gib}GiB" for i in range(n)}
        device_map = "auto"
    elif args.device_map in {"cuda", "cuda:0", "single"}:
        device_map = {"": 0}
        max_memory = None
    else:
        device_map = args.device_map
        max_memory = None

    print(
        f"* Loading {source} dtype={dtype} device_map={device_map} "
        f"max_memory={max_memory} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    )
    model = auto_model.from_pretrained(
        source,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map=device_map,
        max_memory=max_memory,
        trust_remote_code=False,
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        source, use_fast=False, trust_remote_code=False
    )

    r1_init = None
    if args.r1_init_path:
        r1_init = torch.load(args.r1_init_path, map_location="cpu", weights_only=True)
        print(f"* Warm-start R1 from {args.r1_init_path}")

    result = learn_r1(
        model,
        tokenizer,
        seed=args.seed,
        device=args.device,
        max_steps=args.max_steps,
        lr=args.lr,
        seq_len=args.seq_len,
        w_bits=args.w_bits,
        groupsize=args.groupsize,
        fuse_norms=True,
        r1_init=r1_init,
    )
    torch.save(result.r1, out)
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_model": str(source),
                "save_r1_path": str(out),
                "device_map": str(device_map),
                "max_memory": max_memory,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                **result.to_dict(),
            },
            f,
            indent=2,
        )
    print(f"* Saved learned R1 to {out}")
    print(f"* Meta: {meta_path}")


if __name__ == "__main__":
    main()
