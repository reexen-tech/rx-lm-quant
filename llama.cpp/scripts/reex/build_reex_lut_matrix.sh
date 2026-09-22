#!/usr/bin/env bash
# Build the CUDA REEX LUT ablation matrix with fixed FP32 output.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
BUILD_ROOT="${LUT_MATRIX_BUILD_ROOT:-$REPO_ROOT/build_lut_matrix}"
JOBS="${LUT_MATRIX_JOBS:-${CMAKE_BUILD_PARALLEL_LEVEL:-64}}"
GENERATOR="${LUT_MATRIX_GENERATOR:-Ninja}"
FIT_SCHEME="${LUT_MATRIX_FIT_SCHEME:-quadratic}"
ABC_LUT_ROOT="${ABC_LUT_ROOT:-$REPO_ROOT/../../abc_lut}"

case "$FIT_SCHEME" in
  quadratic) FIT_SUFFIX="quad"; FIT_MACRO=ON ;;
  linear)    FIT_SUFFIX="linear"; FIT_MACRO=OFF ;;
  *) echo "LUT_MATRIX_FIT_SCHEME must be linear or quadratic" >&2; exit 2 ;;
esac

cd "$REPO_ROOT"
mkdir -p "$BUILD_ROOT"

# shellcheck source=/dev/null
source "$SCRIPT_DIR/reex_cuda_env.sh"
reex_prepend_cuda_path

LUT_NATIVE_OPTIONS=(
  GGML_REEX_LUT_NATIVE_SIN_COS
  GGML_REEX_LUT_NATIVE_EXP
  GGML_REEX_LUT_NATIVE_LOG
  GGML_REEX_LUT_NATIVE_RECIPROCAL
  GGML_REEX_LUT_NATIVE_RSQRT
  GGML_REEX_LUT_NATIVE_SQRT
)

PROFILES=(
  all_lut
  sin_cos_only
  exp_only
  log_only
  reciprocal_only
  rsqrt_only
  sqrt_only
)

profile_label() {
  local profile="$1"
  printf '%s\n' "$profile"
}

cache_expect() {
  local cache="$1"
  local key="$2"
  local type="$3"
  local expected="$4"
  if ! grep -Fqx "${key}:${type}=${expected}" "$cache"; then
    echo "[FAIL] cache mismatch: expected ${key}:${type}=${expected}" >&2
    grep -E "^${key}:" "$cache" >&2 || true
    return 1
  fi
}

find_binary() {
  local build_dir="$1"
  local binary="$2"
  local candidate
  for candidate in "$build_dir/bin/$binary" "$build_dir/tests/$binary" "$build_dir/$binary"; do
    if [[ -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

run_binary() {
  local build_dir="$1"
  local binary="$2"
  shift 2
  local executable
  executable="$(find_binary "$build_dir" "$binary")"
  local library_path="$build_dir/bin:/usr/local/cuda/lib64"
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    library_path="$library_path:$LD_LIBRARY_PATH"
  fi
  env LD_LIBRARY_PATH="$library_path" "$executable" "$@"
}

verify_common_cache() {
  local cache="$1"
  cache_expect "$cache" CMAKE_BUILD_TYPE STRING Release
  cache_expect "$cache" GGML_CUDA BOOL ON
}

configure_baseline() {
  local build_dir="$BUILD_ROOT/no_lut"
  local cache="$build_dir/CMakeCache.txt"
  local stamp="$build_dir/.matrix-complete"
  if [[ -f "$stamp" ]]; then
    echo "[SKIP] no_lut"
    return
  fi

  echo "[1/22] configure + build no_lut"
  mkdir -p "$build_dir"
  cmake -S "$REPO_ROOT" -B "$build_dir" -G "$GENERATOR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DGGML_REEX_LUT=OFF \
    -DGGML_REEX_LUT_FP32_OUTPUT=OFF \
    -DGGML_REEX_LUT_QUADRATIC_FIT=OFF \
    -DGGML_REEX_LUT_NATIVE_SIN_COS=OFF \
    -DGGML_REEX_LUT_NATIVE_EXP=OFF \
    -DGGML_REEX_LUT_NATIVE_LOG=OFF \
    -DGGML_REEX_LUT_NATIVE_RECIPROCAL=OFF \
    -DGGML_REEX_LUT_NATIVE_RSQRT=OFF \
    -DGGML_REEX_LUT_NATIVE_SQRT=OFF \
    >"$build_dir/configure.log" 2>&1
  verify_common_cache "$cache"
  cache_expect "$cache" GGML_REEX_LUT BOOL OFF
  cache_expect "$cache" GGML_REEX_LUT_FP32_OUTPUT BOOL OFF
  cache_expect "$cache" GGML_REEX_LUT_QUADRATIC_FIT BOOL OFF
  cmake --build "$build_dir" -j "$JOBS" --target llama-perplexity \
    >"$build_dir/build.log" 2>&1
  run_binary "$build_dir" llama-perplexity -h \
    >"$build_dir/runtime.log" 2>&1
  touch "$stamp"
  echo "[PASS] no_lut"
}

profile_option() {
  case "$1" in
    all_lut)             printf '\n' ;;
    sin_cos_only)        printf 'GGML_REEX_LUT_NATIVE_SIN_COS\n' ;;
    exp_only)            printf 'GGML_REEX_LUT_NATIVE_EXP\n' ;;
    log_only)            printf 'GGML_REEX_LUT_NATIVE_LOG\n' ;;
    reciprocal_only)     printf 'GGML_REEX_LUT_NATIVE_RECIPROCAL\n' ;;
    rsqrt_only)          printf 'GGML_REEX_LUT_NATIVE_RSQRT\n' ;;
    sqrt_only)           printf 'GGML_REEX_LUT_NATIVE_SQRT\n' ;;
    *)
      echo "unknown profile: $1" >&2
      return 1
      ;;
  esac
}

configure_lut_variant() {
  local ordinal="$1"
  local profile="$2"
  local segments="$3"
  local label
  label="$(profile_label "$profile")"
  local name="${label}_s${segments}_fp32_${FIT_SUFFIX}"
  local build_dir="$BUILD_ROOT/$name"
  local cache="$build_dir/CMakeCache.txt"
  local stamp="$build_dir/.matrix-complete"
  local lut_option
  lut_option="$(profile_option "$profile")"

  if [[ -f "$stamp" ]]; then
    echo "[SKIP] $name"
    return
  fi

  echo "[$ordinal/22] configure + build $name"
  mkdir -p "$build_dir"
  local -a cmake_args=(
    -S "$REPO_ROOT"
    -B "$build_dir"
    -G "$GENERATOR"
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_CUDA=ON
    -DGGML_REEX_LUT=ON
    -DGGML_REEX_LUT_SFU=OFF
    -DGGML_REEX_LUT_SEGMENTS="$segments"
    -DGGML_REEX_LUT_FP32_OUTPUT=ON
    -DGGML_REEX_LUT_QUADRATIC_FIT="$FIT_MACRO"
  )
  local option
  for option in "${LUT_NATIVE_OPTIONS[@]}"; do
    if [[ "$profile" == "all_lut" || "$option" == "$lut_option" ]]; then
      cmake_args+=("-D${option}=OFF")
    else
      cmake_args+=("-D${option}=ON")
    fi
  done

  cmake "${cmake_args[@]}" >"$build_dir/configure.log" 2>&1
  verify_common_cache "$cache"
  cache_expect "$cache" GGML_REEX_LUT BOOL ON
  cache_expect "$cache" GGML_REEX_LUT_SEGMENTS STRING "$segments"
  cache_expect "$cache" GGML_REEX_LUT_FP32_OUTPUT BOOL ON
  cache_expect "$cache" GGML_REEX_LUT_QUADRATIC_FIT BOOL "$FIT_MACRO"
  for option in "${LUT_NATIVE_OPTIONS[@]}"; do
    if [[ "$profile" == "all_lut" || "$option" == "$lut_option" ]]; then
      cache_expect "$cache" "$option" BOOL OFF
    else
      cache_expect "$cache" "$option" BOOL ON
    fi
  done

  local -a targets=(llama-perplexity)
  if [[ "$profile" == "all_lut" ]]; then
    targets+=(test-reex-lut)
  else
    targets+=(test-reex-no-lut-switches)
  fi
  if [[ "$profile" != "all_lut" && "$profile" != "sin_cos_only" ]]; then
    targets+=(test-reex-sin-cos-no-lut)
  fi
  cmake --build "$build_dir" -j "$JOBS" --target "${targets[@]}" \
    >"$build_dir/build.log" 2>&1

  run_binary "$build_dir" llama-perplexity -h \
    >"$build_dir/runtime.log" 2>&1
  if [[ "$profile" != "all_lut" ]]; then
    run_binary "$build_dir" test-reex-no-lut-switches >>"$build_dir/runtime.log" 2>&1
  fi
  if [[ "$profile" != "all_lut" && "$profile" != "sin_cos_only" ]]; then
    run_binary "$build_dir" test-reex-sin-cos-no-lut >>"$build_dir/runtime.log" 2>&1
  fi
  if [[ "$profile" == "all_lut" ]]; then
    local golden="$BUILD_ROOT/golden_${segments}_fp32_${FIT_SUFFIX}.tsv"
    local output_dir="$build_dir/lut-output"
    mkdir -p "$output_dir"
    run_binary "$build_dir" test-reex-lut \
      --golden "$golden" \
      --cpu-output "$output_dir/cpu.tsv" \
      --cuda-output "$output_dir/cuda.tsv" \
      --precision fp32 \
      >>"$build_dir/runtime.log" 2>&1
    python3 "$REPO_ROOT/tests/reex/scripts/compare_ada300_lut_tsv.py" \
      --golden "$golden" \
      --cpu "$output_dir/cpu.tsv" \
      --cuda "$output_dir/cuda.tsv" \
      --output "$output_dir/compare.json" \
      >>"$build_dir/runtime.log" 2>&1
  fi
  touch "$stamp"
  echo "[PASS] $name"
}

write_manifest() {
  local manifest="$BUILD_ROOT/matrix.tsv"
  {
    printf 'directory\tuse_reex\tprofile\tsegments\tfp32_output\tquadratic_fit\n'
    printf 'no_lut\tOFF\tno_lut\tNA\tOFF\tOFF\n'
    local profile segments label
    for profile in "${PROFILES[@]}"; do
      for segments in 16 31 63; do
        label="$(profile_label "$profile")"
        printf '%s_s%s_fp32_%s\tON\t%s\t%s\tON\t%s\n' \
          "$label" "$segments" "$FIT_SUFFIX" "$label" "$segments" "$FIT_MACRO"
      done
    done
  } >"$manifest"
}

write_summary() {
  local complete=0
  local failed=0
  local directory
  while IFS=$'\t' read -r directory _; do
    [[ "$directory" == "directory" ]] && continue
    if [[ -f "$BUILD_ROOT/$directory/.matrix-complete" ]]; then
      complete=$((complete + 1))
    else
      failed=$((failed + 1))
    fi
  done <"$BUILD_ROOT/matrix.tsv"
  {
    printf 'expected=22\n'
    printf 'complete=%s\n' "$complete"
    printf 'incomplete=%s\n' "$failed"
    printf 'fp32_output=ON\n'
    printf 'quadratic_fit=%s\n' "$FIT_MACRO"
    printf 'segments=16,31,63\n'
  } >"$BUILD_ROOT/summary.txt"
  [[ "$failed" -eq 0 ]]
}

prepare_goldens() {
  local segments golden manifest
  for segments in 16 31 63; do
    golden="$BUILD_ROOT/golden_${segments}_fp32_${FIT_SUFFIX}.tsv"
    manifest="$BUILD_ROOT/golden_${segments}_fp32_${FIT_SUFFIX}.manifest.json"
    if [[ -s "$golden" && "$(head -n 1 "$golden")" == "# reex-lut-bit-v2 scheme=$FIT_SCHEME segments=$segments precision=fp32" ]]; then
      continue
    fi
    echo "[GOLDEN] generate $FIT_SCHEME segments=$segments"
    python3 "$REPO_ROOT/tests/reex/scripts/generate_ada300_lut_golden.py" \
      --abc-lut-root "$ABC_LUT_ROOT" \
      --output "$golden" --manifest "$manifest" \
      --segments "$segments" --precision fp32 --fit-scheme "$FIT_SCHEME"
  done
}

write_manifest
prepare_goldens
configure_baseline

ordinal=2
for profile in "${PROFILES[@]}"; do
  for segments in 16 31 63; do
    configure_lut_variant "$ordinal" "$profile" "$segments"
    ordinal=$((ordinal + 1))
  done
done

write_summary
echo "All 22 LUT matrix builds passed. Summary: $BUILD_ROOT/summary.txt"
