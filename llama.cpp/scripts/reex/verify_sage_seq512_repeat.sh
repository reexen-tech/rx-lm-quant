#!/usr/bin/env bash
# Two identical Sage A8W8 seq=512 prefill runs; compare logits dumps.
set -euo pipefail
export HOME=/tmp
export TMPDIR=/tmp
OUT="${OUT:-/tmp/sage_seq512_verify}"
mkdir -p "$OUT"
BIN="${BIN:-/mnt/data1/llq/rx-lm-quant/llama.cpp/build_release/bin}"
export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
export LLAMA_REEX_SAGE_A8W8=1
export LLAMA_REEX_SAGE_TRACE=1
export LLAMA_REEX_SAGE_TIME=1
MODEL="${MODEL:-/mnt/data1/share/models/Qwen/Qwen3.5-9B-f16.gguf}"
WIKI="${WIKI:-/mnt/data1/share/datasets/model_evaluation/wikitext-103-v1/test-00000-of-00001.raw}"
COMMON=(-m "$MODEL" -f "$WIKI" -ngl 99 -c 512 -b 512 --chunks 1 -fa on -ctk q8_0 -ctv q8_0 --threads 8)

{
  echo "=== run 1 $(date -Is) ==="
  set +e
  "$BIN/llama-perplexity" "${COMMON[@]}" --save-all-logits "$OUT/run1.bin" >"$OUT/run1.stdout" 2>"$OUT/run1.stderr"
  echo "run1 exit=$?"
  echo "=== run 2 $(date -Is) ==="
  "$BIN/llama-perplexity" "${COMMON[@]}" --save-all-logits "$OUT/run2.bin" >"$OUT/run2.stdout" 2>"$OUT/run2.stderr"
  echo "run2 exit=$?"
  set -e
  echo "=== hashes ==="
  sha256sum "$OUT/run1.bin" "$OUT/run2.bin" || true
  if [[ -f "$OUT/run1.bin" && -f "$OUT/run2.bin" ]] && cmp -s "$OUT/run1.bin" "$OUT/run2.bin"; then
    echo "LOGITS_BIT_EXACT=YES"
  else
    echo "LOGITS_BIT_EXACT=NO"
    python3 - <<'PY'
import numpy as np, os
p = "/tmp/sage_seq512_verify"
a = np.fromfile(os.path.join(p, "run1.bin"), dtype=np.float32)
b = np.fromfile(os.path.join(p, "run2.bin"), dtype=np.float32)
n = min(a.size, b.size)
d = np.abs(a[:n] - b[:n]) if n else np.array([0.0], dtype=np.float32)
print(f"n={n} ndiff={int((d > 0).sum())} maxabs={float(d.max())} mse={float((d * d).mean())}")
PY
  fi
  echo "=== sage markers ==="
  grep -E "reex_sage:|reex_sage_full_pv|wmma-packed|A8W8|reex_sage_time" "$OUT/run1.stderr" | head -40 || true
  grep -E "Final estimate: PPL" "$OUT/run1.stderr" "$OUT/run2.stderr" || true
  echo DONE
} | tee "$OUT/summary.txt"
