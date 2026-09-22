#!/usr/bin/env bash
# Two identical Sage A8W8 seq=512 prefill runs; require bit-exact logits.
set -euo pipefail

export HOME="${HOME:-/tmp}"
export TMPDIR="${TMPDIR:-/tmp}"
OUT="${OUT:-/tmp/sage_seq512_verify}"
BIN="${BIN:-/mnt/data1/llq/rx-lm-quant/llama.cpp/build_release/bin}"
MODEL="${MODEL:-/mnt/data1/share/models/Qwen/Qwen3.5-9B-f16.gguf}"
WIKI="${WIKI:-/mnt/data1/share/datasets/model_evaluation/wikitext-103-v1/test-00000-of-00001.raw}"

for path in "$BIN/llama-perplexity" "$MODEL" "$WIKI"; do
  if [[ ! -f "$path" ]]; then
    echo "missing required file: $path" >&2
    exit 2
  fi
done
if [[ ! -x "$BIN/llama-perplexity" ]]; then
  echo "not executable: $BIN/llama-perplexity" >&2
  exit 2
fi

mkdir -p "$OUT"
rm -f "$OUT"/run{1,2}.{bin,stdout,stderr}
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
export LLAMA_REEX_SAGE_A8W8=1
export LLAMA_REEX_SAGE_TRACE=1
export LLAMA_REEX_SAGE_TIME=1
COMMON=(-m "$MODEL" -f "$WIKI" -ngl 99 -c 512 -b 512 --chunks 1 -fa on -ctk q8_0 -ctv q8_0 --threads 8)

run_once() {
  local run="$1"
  local rc=0
  echo "=== run $run $(date -Is) ==="
  "$BIN/llama-perplexity" "${COMMON[@]}" \
    --save-all-logits "$OUT/run${run}.bin" \
    >"$OUT/run${run}.stdout" 2>"$OUT/run${run}.stderr" || rc=$?
  echo "run${run} exit=$rc"
  if (( rc != 0 )); then
    tail -80 "$OUT/run${run}.stderr" >&2 || true
    return "$rc"
  fi
  if [[ ! -s "$OUT/run${run}.bin" ]]; then
    echo "run $run did not produce a non-empty logits file" >&2
    return 1
  fi
  if ! grep -q "reex_sage: A8W8 on" "$OUT/run${run}.stderr"; then
    echo "run $run did not enable text Sage A8W8" >&2
    return 1
  fi
  if ! grep -q "reex_sage_full_qk:" "$OUT/run${run}.stderr" ||
     ! grep -q "reex_sage_full_pv:" "$OUT/run${run}.stderr"; then
    echo "run $run did not exercise both Sage full QK and PV kernels" >&2
    return 1
  fi
  if ! grep -Eq "reex_sage_full_pv_ordered: NQ=[0-9]+ NK=[0-9]+ .*ksplit=([2-9]|[1-9][0-9]+)" \
      "$OUT/run${run}.stderr"; then
    echo "run $run did not exercise the ordered multi-K-tile PV reduction" >&2
    return 1
  fi
}

{
  run_once 1
  run_once 2

  echo "=== hashes ==="
  sha256sum "$OUT/run1.bin" "$OUT/run2.bin"
  if ! cmp -s "$OUT/run1.bin" "$OUT/run2.bin"; then
    echo "LOGITS_BIT_EXACT=NO"
    cmp "$OUT/run1.bin" "$OUT/run2.bin" | head -20 || true
    exit 1
  fi
  echo "LOGITS_BIT_EXACT=YES"

  echo "=== sage markers ==="
  grep -E "reex_sage:|reex_sage_full_(qk|pv|pv_ordered)|wmma-packed|A8W8|reex_sage_time" \
    "$OUT/run1.stderr" | head -40
  grep -E "Final estimate: PPL" "$OUT/run1.stderr" "$OUT/run2.stderr" || true
  echo DONE
} 2>&1 | tee "$OUT/summary.txt"
