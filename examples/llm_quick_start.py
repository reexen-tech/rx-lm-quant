"""LLM quantization quick start for rx-lm-quant.

This script is a thin orchestrator:

    1. import ``quant_pipeline``
    2. point at a JSON config
    3. one call kicks off the whole pipeline

The heavy lifting (model loading, quantization, calibration, inference)
happens inside ``llama.cpp`` binaries.

Usage (run from the ``rx-lm-quant`` directory)::

    python examples/llm_quick_start.py examples/config/llm_quant.json
    python examples/llm_quick_start.py CONFIG.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
# examples/ -> repo root (contains the quant_pipeline package)
sys.path.insert(0, str(HERE.parent))

from quant_pipeline import LLMQuantPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm_quick_start.py",
        description="JSON-driven LLM quantization quick start",
    )
    parser.add_argument("config", type=Path, help="Path to JSON config")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved CLI plan and exit (no binaries invoked)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("rx-lm-quant quick start")
    print("=" * 70)
    print(f"config: {args.config}")
    print()

    pipe = LLMQuantPipeline.from_json(args.config)

    if args.dry_run:
        print("[dry-run] planned CLI commands:\n")
        pipe.print_plan()
        return

    summary = pipe.run()

    print("\n" + "=" * 70)
    print("Done. Summary:")
    print("=" * 70)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
