#!/usr/bin/env bash
# Capture and validate one MoE expert-reorder reference case.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

: "${MODEL:?set MODEL to the MoE GGUF path}"
BUILD_DIR="${BUILD_DIR:-$LLAMA_ROOT/build_moe_dump}"
NTOK="${NTOK:-512}"
LAYERS="${LAYERS:-39}"
CASES="${CASES:-1}"
NGL="${NGL:-999}"
THREADS="${THREADS:-8}"
OUT="${OUT:-$LLAMA_ROOT/output_moe_reorder_${NTOK}}"

export LD_LIBRARY_PATH="$BUILD_DIR/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export DUMP_MOE_CONTAINER="${DUMP_MOE_CONTAINER:-unknown}"
export DUMP_MOE_GIT_COMMIT="${DUMP_MOE_GIT_COMMIT:-$(git -C "$LLAMA_ROOT/.." rev-parse HEAD 2>/dev/null || echo unknown)}"

dump_args=(
    -m "$MODEL"
    -o "$OUT"
    --cases "$CASES"
    --n-tokens "$NTOK"
    -ngl "$NGL"
    -t "$THREADS"
)
if [[ "$LAYERS" != "all" ]]; then
    dump_args+=(--layers "$LAYERS")
fi
if [[ -n "${TOPK:-}" ]]; then
    ARCH_KEY="${ARCH_KEY:-qwen35moe.expert_used_count}"
    dump_args+=(--override-kv "${ARCH_KEY}=int:${TOPK}")
fi

"$BUILD_DIR/bin/dump_moe_prefill" "${dump_args[@]}"
python3 "$SCRIPT_DIR/moe_postprocess.py" --root "$OUT"

for case_dir in "$OUT"/case_*; do
    python3 "$SCRIPT_DIR/mmid_postprocess.py" "$case_dir"
    python3 "$SCRIPT_DIR/make_token_expert_slots.py" "$case_dir"
done

python3 "$SCRIPT_DIR/moe_validate.py" --root "$OUT" --require-reorder
install -m 0644 "$SCRIPT_DIR/../docs/MOE_EXPERT_REORDER_DUMP.md" "$OUT/REFERENCE.md"
python3 "$SCRIPT_DIR/write_moe_artifact_readme.py" --root "$OUT"
DELIVERY_OUT="${DELIVERY_OUT:-${OUT}_simulator_delivery}"
python3 "$SCRIPT_DIR/package_moe_simulator_artifact.py" \
    --source-root "$OUT" \
    --output "$DELIVERY_OUT"
echo "expert-reorder product: $OUT"
echo "simulator delivery: $DELIVERY_OUT"
