#!/usr/bin/env bash
# Backward-compatible top-4 / 4096-token preset for run_moe_reorder.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

export MODEL="${MODEL:-/mnt/data8t/share/models/Qwen/Qwen3.5-35B-A3B/Qwen3.5-35B-A3B-Q4_0_64.gguf}"
export OUT="${OUT:-$LLAMA_ROOT/output_tok4_4k}"
export NTOK="${NTOK:-4096}"
export LAYERS="${LAYERS:-all}"
export TOPK="${TOPK:-4}"
export ARCH_KEY="${ARCH_KEY:-qwen35moe.expert_used_count}"
export BUILD_DIR="${BUILD_DIR:-$LLAMA_ROOT/build_cuda_q64}"

exec "$SCRIPT_DIR/run_moe_reorder.sh"
