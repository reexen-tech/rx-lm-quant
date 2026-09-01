#!/usr/bin/env bash
# Run PPL and KL evaluations for every completed REEX LUT matrix build.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
BUILD_ROOT="${LUT_MATRIX_BUILD_ROOT:-$REPO_ROOT/build_lut_matrix}"
MODEL="${LUT_MATRIX_MODEL:-/mnt/data2/models/gguf_w4_test/Qwen3.5-35B-A3B-f16.gguf}"
CCI2="${LUT_MATRIX_CCI2:-/mnt/data2/datasets/model_evaluation/CCI2-Data/data/cci2-00000-of-00178.ppl32x4096.raw}"
WIKITEXT="${LUT_MATRIX_WIKITEXT:-/mnt/data2/datasets/model_evaluation/wikitext/wikitext-103-v1/test-00000-of-00001.raw}"
OUTPUT_ROOT="${LUT_MATRIX_EXPERIMENT_ROOT:-$BUILD_ROOT/experiments}"
CUDA_DEVICE="${CUDA_DEVICE:-4}"
FIT_SCHEME="${LUT_MATRIX_FIT_SCHEME:-quadratic}"
CTX="${CTX:-4096}"
CHUNKS="${CHUNKS:-32}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-512}"
NGL="${NGL:-999}"
THREADS="${THREADS:-1}"
POLL_SECONDS="${POLL_SECONDS:-30}"
WAIT_FOR_BUILDS="${WAIT_FOR_BUILDS:-1}"
PROFILE_FILTER="${PROFILE_FILTER:-}"
SKIP_SUMMARY="${SKIP_SUMMARY:-0}"

case "$FIT_SCHEME" in
  quadratic) FIT_SUFFIX="quad" ;;
  linear)    FIT_SUFFIX="linear" ;;
  *) echo "LUT_MATRIX_FIT_SCHEME must be linear or quadratic" >&2; exit 2 ;;
esac

BASE_DIR="$OUTPUT_ROOT/no_lut"
mkdir -p "$BASE_DIR/cci2" "$BASE_DIR/wikitext"

find_binary() {
    local build_dir="$1"
    for candidate in "$build_dir/bin/llama-perplexity" "$build_dir/llama-perplexity"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

run_ppl() {
    local build_dir="$1" tag="$2" data="$3" out="$4"
    local bin
    bin="$(find_binary "$build_dir")"
    local libpath="$build_dir/bin:/usr/local/cuda/lib64"
    [[ -n "${LD_LIBRARY_PATH:-}" ]] && libpath="$libpath:$LD_LIBRARY_PATH"
    env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" LD_LIBRARY_PATH="$libpath" \
        "$bin" -m "$MODEL" -f "$data" -ngl "$NGL" -t "$THREADS" -c "$CTX" --chunks "$CHUNKS" \
        -b "$BATCH" -ub "$UBATCH" 2>&1 | tee "$out"
}

run_kl() {
    local build_dir="$1" tag="$2" data="$3" base_logits="$4" out="$5"
    local bin
    bin="$(find_binary "$build_dir")"
    local libpath="$build_dir/bin:/usr/local/cuda/lib64"
    [[ -n "${LD_LIBRARY_PATH:-}" ]] && libpath="$libpath:$LD_LIBRARY_PATH"
    env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" LD_LIBRARY_PATH="$libpath" \
        "$bin" -m "$MODEL" -f "$data" -ngl "$NGL" -t "$THREADS" -c "$CTX" --chunks "$CHUNKS" \
        -b "$BATCH" -ub "$UBATCH" --kl-divergence --kl-divergence-base "$base_logits" \
        2>&1 | tee "$out"
}

ensure_baseline() {
    local data="$1" name="$2"
    local dir="$BASE_DIR/$name" logits="$BASE_DIR/$name/base.kld" log="$BASE_DIR/$name/run.log"
    if [[ -s "$log" && -s "$logits" ]] && grep -q 'Final estimate: PPL' "$log"; then
        return
    fi
    mkdir -p "$dir"
    local bin
    bin="$(find_binary "$BUILD_ROOT/no_lut")"
    local libpath="$BUILD_ROOT/no_lut/bin:/usr/local/cuda/lib64"
    [[ -n "${LD_LIBRARY_PATH:-}" ]] && libpath="$libpath:$LD_LIBRARY_PATH"
    env CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" LD_LIBRARY_PATH="$libpath" \
        "$bin" -m "$MODEL" -f "$data" -ngl "$NGL" -t "$THREADS" -c "$CTX" --chunks "$CHUNKS" \
        -b "$BATCH" -ub "$UBATCH" --save-all-logits "$logits" 2>&1 | tee "$log"
}

collect_value() {
    local file="$1" pattern="$2"
    grep -oE "$pattern" "$file" | tail -n 1 || true
}

evaluate_dir() {
    local name="$1" build_dir="$BUILD_ROOT/$name" out_dir="$OUTPUT_ROOT/$name"
    [[ -f "$build_dir/.matrix-complete" ]] || return 0
    [[ "$name" == "no_lut" ]] && return 0
    local cci2="$out_dir/cci2" wiki="$out_dir/wikitext"
    mkdir -p "$cci2" "$wiki"
    local stamp="$out_dir/.experiment-complete"
    if [[ -f "$stamp" ]] && \
       grep -q 'Final estimate: PPL' "$cci2/ppl.log" 2>/dev/null && \
       grep -qE 'Mean +KLD:' "$cci2/kl.log" 2>/dev/null && \
       grep -q 'Final estimate: PPL' "$wiki/ppl.log" 2>/dev/null && \
       grep -qE 'Mean +KLD:' "$wiki/kl.log" 2>/dev/null; then
        return 0
    fi
    local lock="$out_dir/.experiment-running"
    mkdir "$lock" 2>/dev/null || return 0
    trap 'rmdir "$lock" 2>/dev/null || true' RETURN
    echo "[RUN] $name on CUDA_VISIBLE_DEVICES=$CUDA_DEVICE"
    run_ppl "$build_dir" "$name" "$CCI2" "$cci2/ppl.log"
    run_kl "$build_dir" "$name" "$CCI2" "$BASE_DIR/cci2/base.kld" "$cci2/kl.log"
    run_ppl "$build_dir" "$name" "$WIKITEXT" "$wiki/ppl.log"
    run_kl "$build_dir" "$name" "$WIKITEXT" "$BASE_DIR/wikitext/base.kld" "$wiki/kl.log"
    touch "$stamp"
    echo "[PASS] $name"
}

[[ -f "$MODEL" ]] || { echo "missing model: $MODEL" >&2; exit 1; }
[[ -f "$CCI2" ]] || { echo "missing CCI2 dataset: $CCI2" >&2; exit 1; }
[[ -f "$WIKITEXT" ]] || { echo "missing Wikitext dataset: $WIKITEXT" >&2; exit 1; }
[[ -f "$BUILD_ROOT/no_lut/.matrix-complete" ]] || { echo "baseline build is incomplete" >&2; exit 1; }

ensure_baseline "$CCI2" cci2
ensure_baseline "$WIKITEXT" wikitext

while :; do
    ran=0
    while IFS=$'\t' read -r name _; do
        [[ "$name" == "directory" || -z "$name" ]] && continue
        if [[ -n "$PROFILE_FILTER" && ! "$name" =~ $PROFILE_FILTER ]]; then
            continue
        fi
        if [[ -f "$BUILD_ROOT/$name/.matrix-complete" && ! -f "$OUTPUT_ROOT/$name/.experiment-complete" ]]; then
            evaluate_dir "$name"
            ran=1
        fi
    done < "$BUILD_ROOT/matrix.tsv"
    expected=$(awk -F= '$1 == "expected" { print $2 }' "$BUILD_ROOT/summary.txt" 2>/dev/null || echo 22)
    complete=$(find "$BUILD_ROOT" -mindepth 2 -maxdepth 2 -name .matrix-complete | wc -l)
    evaluated=$(find "$OUTPUT_ROOT" -mindepth 2 -maxdepth 2 -name .experiment-complete | wc -l)
    echo "[STATUS] builds=$complete/$expected evaluated=$evaluated/$(($expected - 1))"
    [[ "$WAIT_FOR_BUILDS" == "0" || "$complete" -ge "$expected" ]] && break
    sleep "$POLL_SECONDS"
done

summary="$OUTPUT_ROOT/summary.tsv"
if [[ "$SKIP_SUMMARY" == "0" ]]; then
{
    printf 'profile\tsegments\tcci2_ppl\tcci2_kl\tcci2_top_p\twikitext_ppl\twikitext_kl\twikitext_top_p\n'
    while IFS=$'\t' read -r name _; do
        [[ "$name" == "directory" || "$name" == "no_lut" || -z "$name" ]] && continue
        dir="$OUTPUT_ROOT/$name"
        [[ -f "$dir/cci2/ppl.log" ]] || continue
        profile=${name%_s*_fp32_*}; segments=${name#*_s}; segments=${segments%_fp32_*}
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$profile" "$segments" \
            "$(collect_value "$dir/cci2/ppl.log" 'Final estimate: PPL = [0-9.]+')" \
            "$(collect_value "$dir/cci2/kl.log" 'Mean +KLD: +[0-9.]+')" \
            "$(collect_value "$dir/cci2/kl.log" 'Same top p: +[0-9.]+')" \
            "$(collect_value "$dir/wikitext/ppl.log" 'Final estimate: PPL = [0-9.]+')" \
            "$(collect_value "$dir/wikitext/kl.log" 'Mean +KLD: +[0-9.]+')" \
            "$(collect_value "$dir/wikitext/kl.log" 'Same top p: +[0-9.]+')"
    done < "$BUILD_ROOT/matrix.tsv"
} > "$summary"
echo "Summary: $summary"
fi
