#!/usr/bin/env bash
# Docker smoke: official llama.cpp path + Sage (opt-in) + QoQ.
# Sage stays off unless LLAMA_REEX_SAGE_A8W8=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$LLAMA_ROOT/.." && pwd)"

IMAGE="${SMOKE_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu22.04}"
BUILD_DIR="${SMOKE_BUILD_DIR:-$LLAMA_ROOT/build_docker}"
LOG_DIR="${SMOKE_LOG_DIR:-$REPO_ROOT/smoke_logs_docker}"
JOBS="${SMOKE_JOBS:-32}"
ARCH="${SMOKE_CUDA_ARCH:-90}"

WIKI="${SMOKE_WIKI:-/mnt/data1/share/datasets/model_evaluation/wikitext-103-v1/test-00000-of-00001.raw}"
MODEL_F16="${SMOKE_MODEL_F16:-/mnt/data1/share/models/Qwen/Qwen3.5-9B-f16.gguf}"
MODEL_QOQ="${SMOKE_MODEL_QOQ:-/mnt/data1/llq/tmp/qoq-causal-attribution/models/9b-basic-quantization-qserve_g64.gguf}"

CTX="${SMOKE_CTX:-256}"
CHUNKS="${SMOKE_CHUNKS:-1}"
SKIP_GPU="${SMOKE_SKIP_GPU:-0}"
SKIP_PPL="${SMOKE_SKIP_PPL:-0}"
# Official op subset (not Sage/QoQ). Full suite: SMOKE_FULL_OPS=1
OPS_FILTER="${SMOKE_OPS:-MUL_MAT,ADD,MUL,RMS_NORM,SOFT_MAX,ROPE,GET_ROWS,SET_ROWS,CPY,FLASH_ATTN_EXT}"
CPU_OPS="${SMOKE_CPU_OPS:-MUL_MAT,ADD,MUL,RMS_NORM,SOFT_MAX,ROPE,GET_ROWS,SET_ROWS,CPY}"

mkdir -p "$BUILD_DIR" "$LOG_DIR"

docker_cpu() {
  docker run --rm \
    -e HOME=/tmp \
    -v "$LLAMA_ROOT:/workspace/llama.cpp" \
    -w /workspace/llama.cpp \
    "$IMAGE" \
    bash -lc "$*"
}

run_native() {
  local name="$1"
  shift
  docker run --rm --gpus all \
    -e HOME=/tmp \
    -e LD_LIBRARY_PATH=/build/bin:/usr/local/cuda/lib64 \
    -v "$BUILD_DIR/bin:/build/bin:ro" \
    "$IMAGE" \
    "$@" \
    >"$LOG_DIR/${name}.stdout" 2>"$LOG_DIR/${name}.stderr"
}

echo "==> image=$IMAGE"
echo "==> build=$BUILD_DIR"
echo "==> log=$LOG_DIR"

echo "==> [1/5] cmake + build llama-perplexity / test-backend-ops / test-gguf"
docker run --rm --gpus all \
  -e HOME=/tmp \
  -e LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
  -v "$LLAMA_ROOT:/workspace/llama.cpp" \
  -w /workspace/llama.cpp \
  "$IMAGE" \
  bash -lc "
    set -euo pipefail
    if [[ -f /usr/local/cuda/lib64/stubs/libcuda.so && ! -e /usr/local/cuda/lib64/stubs/libcuda.so.1 ]]; then
      ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1
    fi
    cmake -S . -B /workspace/llama.cpp/build_docker -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=${ARCH} \
      -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
      -DCUDA_cuda_driver_LIBRARY=/usr/local/cuda/lib64/stubs/libcuda.so \
      -DCMAKE_EXE_LINKER_FLAGS='-Wl,-rpath-link,/usr/local/cuda/lib64/stubs' \
      -DGGML_CCACHE=OFF \
      -DLLAMA_BUILD_TESTS=ON \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF \
      -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_CURL=OFF \
      -DREEX_SAGE_A8W8=ON
    cmake --build /workspace/llama.cpp/build_docker \
      --target llama-perplexity test-backend-ops test-gguf -j ${JOBS}
  " 2>&1 | tee "$LOG_DIR/docker_build.log"
echo "BUILD_OK"

echo "==> [2/5] QoQ python unit tests (no GPU)"
docker_cpu "
  set -euo pipefail
  export PYTHONPATH=/workspace/llama.cpp/gguf-py:/workspace/llama.cpp
  python3 -m unittest \
    llm_quant.qoq.test.test_qserve_quant \
    llm_quant.qoq.test.test_qserve_native_packer \
    llm_quant.qoq.test.test_scale_dtype -v
" 2>&1 | tee "$LOG_DIR/docker_qoq_unittest.log"
echo "UNITTEST_OK"

echo "==> [3/5] official C++ tests (not Sage/QoQ)"
run_native official_test_gguf /build/bin/test-gguf
echo "TEST_GGUF_OK"

run_native official_list_ops /build/bin/test-backend-ops --list-ops
echo "LIST_OPS_OK"

echo "==> test-backend-ops CPU ops=$CPU_OPS"
run_native official_backend_ops_cpu /build/bin/test-backend-ops test -b CPU -o "$CPU_OPS"
if ! grep -qE "MUL_MAT|RMS_NORM|SOFT_MAX" "$LOG_DIR/official_backend_ops_cpu.stdout"; then
  echo "CPU backend-ops did not execute cases" >&2
  tail -30 "$LOG_DIR/official_backend_ops_cpu.stdout" || true
  exit 1
fi
echo "OFFICIAL_CPU_OPS_OK"

if [[ "$SKIP_GPU" == "1" ]]; then
  echo "==> skip GPU tests (SMOKE_SKIP_GPU=1)"
  exit 0
fi

if [[ "${SMOKE_FULL_OPS:-0}" == "1" ]]; then
  echo "==> test-backend-ops CUDA0 (full)"
  run_native official_backend_ops /build/bin/test-backend-ops test
else
  echo "==> test-backend-ops CUDA0 ops=$OPS_FILTER"
  run_native official_backend_ops /build/bin/test-backend-ops test -o "$OPS_FILTER"
fi
if ! grep -qE "MUL_MAT|RMS_NORM|SOFT_MAX" "$LOG_DIR/official_backend_ops.stdout"; then
  echo "CUDA backend-ops did not execute cases (device name is CUDA0, do not pass -b CUDA)" >&2
  tail -30 "$LOG_DIR/official_backend_ops.stdout" || true
  exit 1
fi
echo "OFFICIAL_CUDA_OPS_OK"

if [[ "$SKIP_PPL" == "1" ]]; then
  echo "==> skip GPU PPL (SMOKE_SKIP_PPL=1)"
  exit 0
fi

if [[ ! -f "$WIKI" ]]; then
  echo "error: missing wiki $WIKI" >&2
  exit 2
fi

PPL_COMMON=(-f /data.raw -ngl 99 -c "$CTX" -b "$CTX" --chunks "$CHUNKS" --threads 8 -fa on)

run_ppl() {
  local name="$1"
  local model_host="$2"
  local model_ctr="$3"
  shift 3
  local extra_env=()
  if [[ $# -gt 0 ]]; then
    extra_env=("$@")
  fi
  if [[ ! -f "$model_host" ]]; then
    echo "skip $name (missing $model_host)"
    eval "ec_${name}=127"
    return 0
  fi
  set +e
  docker run --rm --gpus all \
    -e HOME=/tmp \
    -e LD_LIBRARY_PATH=/build/bin:/usr/local/cuda/lib64 \
    "${extra_env[@]}" \
    -v "$BUILD_DIR/bin:/build/bin:ro" \
    -v "$model_host:$model_ctr:ro" \
    -v "$WIKI:/data.raw:ro" \
    "$IMAGE" \
    /build/bin/llama-perplexity -m "$model_ctr" "${PPL_COMMON[@]}" \
    >"$LOG_DIR/${name}.stdout" 2>"$LOG_DIR/${name}.stderr"
  local ec=$?
  set -e
  eval "ec_${name}=$ec"
  echo "$name exit=$ec"
}

echo "==> [4/5] GPU PPL: official F16 (Sage off/on) + QoQ"
run_ppl sage_off_f16 "$MODEL_F16" /model_f16.gguf
run_ppl sage_on_f16 "$MODEL_F16" /model_f16.gguf -e LLAMA_REEX_SAGE_A8W8=1
run_ppl qoq_sage_off "$MODEL_QOQ" /model_qoq.gguf

echo "==> [5/5] summary"
fail=0
blocked=0
for n in sage_off_f16 sage_on_f16 qoq_sage_off; do
  echo "---- $n ----"
  if [[ ! -f "$LOG_DIR/${n}.stderr" && ! -f "$LOG_DIR/${n}.stdout" ]]; then
    echo "(no log)"
    continue
  fi
  grep -nE "reex_sage:|Final estimate: PPL|error loading model|cudaMalloc|unknown type|fatal" \
    "$LOG_DIR/${n}.stderr" "$LOG_DIR/${n}.stdout" 2>/dev/null | head -20 || true
  vname="ec_${n}"
  ev="${!vname:-}"
  if [[ -z "$ev" ]]; then
    continue
  elif [[ "$ev" -eq 0 ]]; then
    echo "status=PASS"
  elif grep -q "out of memory" "$LOG_DIR/${n}.stderr" 2>/dev/null; then
    echo "status=BLOCKED_OOM"
    blocked=1
  elif [[ "$ev" -eq 127 ]]; then
    echo "status=SKIP_MISSING_MODEL"
  else
    echo "status=FAIL exit=$ev"
    fail=1
  fi
done

echo "---- official CPU ops ----"
grep -E "OK|FAIL|backends passed" "$LOG_DIR/official_backend_ops_cpu.stdout" | tail -20 || true
echo "---- official CUDA ops ----"
grep -E "OK|FAIL|backends passed" "$LOG_DIR/official_backend_ops.stdout" | tail -20 || true

if [[ $fail -ne 0 ]]; then
  echo "GPU smoke failed (non-OOM error)" >&2
  exit 1
fi
if [[ $blocked -ne 0 ]]; then
  echo "GPU PPL blocked by OOM; official op tests passed"
  exit 3
fi
echo "GPU_SMOKE_OK"
