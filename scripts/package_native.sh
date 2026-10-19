#!/usr/bin/env bash
# Build llama.cpp and package native tools plus their Python conversion modules.
#
# RX_LM_QUANT_ENABLE_CUDA=1|0   是否开启 GGML CUDA（默认 1）
# RX_LM_QUANT_CUDA_VERSION      CUDA 版本号（如 12.6）；ENABLE_CUDA=1 时必填，用于产物命名
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="${ROOT}/llama.cpp"

if [[ -n "${RX_LM_QUANT_VERSION:-}" ]]; then
    VERSION="${RX_LM_QUANT_VERSION}"
elif [[ -f "${ROOT}/VERSION" ]]; then
    VERSION="$(tr -d '[:space:]' < "${ROOT}/VERSION")"
else
    printf '[package_native] ERROR: missing %s/VERSION\n' "${ROOT}" >&2
    exit 1
fi
if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    printf '[package_native] ERROR: VERSION must be MAJOR.MINOR.PATCH, got %s\n' "${VERSION}" >&2
    exit 1
fi
ENABLE_CUDA="${RX_LM_QUANT_ENABLE_CUDA:-1}"
if [[ "${ENABLE_CUDA}" == "1" ]]; then
    if [[ -z "${RX_LM_QUANT_CUDA_VERSION:-}" ]]; then
        printf '[package_native] ERROR: RX_LM_QUANT_CUDA_VERSION is required when RX_LM_QUANT_ENABLE_CUDA=1\n' >&2
        exit 1
    fi
    PLATFORM_TAG="cuda${RX_LM_QUANT_CUDA_VERSION}"
else
    PLATFORM_TAG="cpu"
fi
BUILD_DIR="${RX_LM_QUANT_LLAMA_BUILD_DIR:-${LLAMA}/build_release}"
OUT_DIR="${RX_LM_QUANT_NATIVE_OUT:-${ROOT}/.release/native}"
TARBALL="${OUT_DIR}/rx-lm-quant-native-${VERSION}-${PLATFORM_TAG}-linux_x86_64.tar.gz"

if [[ "$(uname -m)" != "x86_64" ]]; then
    printf '[package_native] ERROR: release target is x86_64, host is %s\n' "$(uname -m)"
    exit 1
fi
if [[ -n "${RX_LM_QUANT_NATIVE_STAGE:-}" ]]; then
    STAGE="${RX_LM_QUANT_NATIVE_STAGE}"
    STAGE_OWNED=0
else
    STAGE="$(mktemp -d -t rx-lm-quant-native-stage.XXXXXX)"
    STAGE_OWNED=1
fi
cleanup() {
    if [[ "${STAGE_OWNED}" == "1" ]]; then
        rm -rf "${STAGE}"
    fi
}
trap cleanup EXIT

REQUIRED_BIN=(
    llama-quantize
    llama-imatrix
    llama-perplexity
    llama-completion
    llama-bench
    reex-hw-convert
    convert_hf_to_gguf.py
    export_awq_hf.py
    export_gptq_hf.py
    export_smoothquant_hf.py
    export_spinquant_hf.py
    validate_gptq_gguf.py
)

NATIVE_TARGETS=(
    llama-quantize
    llama-imatrix
    llama-perplexity
    llama-completion
    llama-bench
    reex-hw-convert
)

REQUIRED_PYTHON_DIRS=(
    conversion
    gguf-py
    llm_quant
    vision_quant
)

log() { printf '[package_native] %s\n' "$*"; }

if [[ "${SKIP_LLAMA_BUILD:-0}" != "1" ]]; then
    log "configure + build -> ${BUILD_DIR} (platform=${PLATFORM_TAG}, enable_cuda=${ENABLE_CUDA})"
    cmake_args=(
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_NATIVE=OFF

        # Product hardware contract from docs/reex/OUR_CHANGES.md.
        -DGGML_USE_REEX_Q64=ON
        -DGGML_REEX_BF16_SCALE=ON
        -DGGML_REEX_LUT=ON
        -DGGML_REEX_LUT_SFU=ON
        -DGGML_REEX_LUT_SFU_TANH=ON
        -DGGML_REEX_LUT_DIV_HIGH_PRECISION=ON
        -DGGML_REEX_BF16_PIPELINE=ON
        -DGGML_REEX_GDN_STEP_BF16=ON

        # Keep unqualified and experimental numerical paths disabled.
        -DGGML_REEX_LUT_NATIVE_SIN_COS=OFF
        -DGGML_REEX_LUT_NATIVE_EXP=OFF
        -DGGML_REEX_LUT_NATIVE_LOG=OFF
        -DGGML_REEX_LUT_NATIVE_RECIPROCAL=OFF
        -DGGML_REEX_LUT_NATIVE_RSQRT=OFF
        -DGGML_REEX_LUT_NATIVE_SQRT=OFF
        -DGGML_REEX_GEMM=OFF
        -DGGML_REEX_GEMM_ACTIVATION=Q16
        -DGGML_REEX_BF16_FMA=OFF
        -DGGML_REEX_LINEAR_ATTN_FIXED_SIM=OFF
        -DGGML_REEX_GDN_STATE_QUANT=OFF
        -DREEX_TURBOQUANT=OFF
        -DREEX_SAGE_VISION=OFF
        -DREEX_VISION_PERPLEXITY=OFF
        -DREEX_GEMM_DATAGEN=OFF

        -DLLAMA_BUILD_TOOLS=ON
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_SERVER=OFF
        -DLLAMA_BUILD_APP=OFF
        -DLLAMA_BUILD_UI=OFF
        -DGGML_CCACHE=OFF
        -DREEX_HW_CONVERT=ON
    )
    if [[ "${ENABLE_CUDA}" == "1" ]]; then
        cmake_args+=(
            -DGGML_CUDA=ON
            -DREEX_SAGE_A8W8=ON
        )
        if [[ -n "${RX_LM_QUANT_CUDA_ARCHITECTURES:-}" ]]; then
            cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=${RX_LM_QUANT_CUDA_ARCHITECTURES}")
        fi
    else
        cmake_args+=(
            -DGGML_CUDA=OFF
            -DREEX_SAGE_A8W8=OFF
        )
    fi
    cmake -S "${LLAMA}" -B "${BUILD_DIR}" "${cmake_args[@]}"
    build_jobs="${JOBS:-$(nproc)}"
    if ((build_jobs > 32)); then
        build_jobs=32
    fi
    cmake --build "${BUILD_DIR}" --target "${NATIVE_TARGETS[@]}" -j "${build_jobs}"
else
    log "SKIP_LLAMA_BUILD=1, using existing ${BUILD_DIR}"
fi

mkdir -p "${STAGE}"
rm -rf "${STAGE:?}/"*
BIN="${STAGE}/bin"
LIB="${STAGE}/lib"
mkdir -p "${BIN}" "${LIB}"

log "stage selected native tools -> ${STAGE}"
for name in "${NATIVE_TARGETS[@]}"; do
    install -m 0755 "${BUILD_DIR}/bin/${name}" "${BIN}/${name}"
done
shopt -s nullglob
native_libraries=("${BUILD_DIR}/bin/"*.so*)
shopt -u nullglob
((${#native_libraries[@]} > 0)) || {
    log "ERROR: no shared libraries found in ${BUILD_DIR}/bin"
    exit 1
}
cp -a "${native_libraries[@]}" "${LIB}/"

# llama.cpp's CMake install only owns compiled targets. Assemble the Python
# converter beside its import packages so it remains self-contained at runtime.
install -m 0755 "${LLAMA}/convert_hf_to_gguf.py" "${BIN}/convert_hf_to_gguf.py"
install -m 0755 "${LLAMA}/export_awq_hf.py" "${BIN}/export_awq_hf.py"
install -m 0755 "${LLAMA}/export_gptq_hf.py" "${BIN}/export_gptq_hf.py"
install -m 0755 \
    "${LLAMA}/llm_quant/smoothquant/scripts/export_smoothquant_hf.py" \
    "${BIN}/export_smoothquant_hf.py"
install -m 0755 "${LLAMA}/export_spinquant_hf.py" "${BIN}/export_spinquant_hf.py"
install -m 0755 "${LLAMA}/validate_gptq_gguf.py" "${BIN}/validate_gptq_gguf.py"
for directory in "${REQUIRED_PYTHON_DIRS[@]}"; do
    if [[ ! -d "${LLAMA}/${directory}" ]]; then
        log "ERROR: missing Python converter directory: ${LLAMA}/${directory}"
        exit 1
    fi
    rm -rf "${BIN:?}/${directory}"
    cp -a "${LLAMA}/${directory}" "${BIN}/${directory}"
done
find "${BIN}" -type d -name __pycache__ -prune -exec rm -rf {} +
find "${BIN}" -type f -name '*.py[co]' -delete

if [[ "${RX_LM_QUANT_STRIP_NATIVE:-1}" == "1" ]]; then
    while IFS= read -r -d '' file; do
        if readelf -h "${file}" >/dev/null 2>&1; then
            strip --strip-unneeded "${file}"
        fi
    done < <(find "${BIN}" "${LIB}" -type f -print0)
fi

# Some in-tree builds drop shared libs next to binaries; normalize to lib/.
shopt -s nullglob
for so in "${BIN}"/*.so*; do
    base="$(basename "${so}")"
    if [[ -L "${LIB}/${base}" || -e "${LIB}/${base}" ]]; then
        rm -f "${so}"
    else
        mv "${so}" "${LIB}/"
    fi
done
shopt -u nullglob

missing=()
for name in "${REQUIRED_BIN[@]}"; do
    if [[ ! -x "${BIN}/${name}" ]]; then
        missing+=("${name}")
    fi
done
if ((${#missing[@]} > 0)); then
    log "ERROR: missing required tools in ${BIN}:"
    printf '  - %s\n' "${missing[@]}"
    exit 1
fi

for name in llama-quantize llama-imatrix llama-perplexity llama-completion llama-bench reex-hw-convert; do
    if LD_LIBRARY_PATH="${LIB}:${LD_LIBRARY_PATH:-}" \
        ldd "${BIN}/${name}" | grep -q 'not found'; then
        log "ERROR: unresolved shared libraries for ${BIN}/${name}:"
        LD_LIBRARY_PATH="${LIB}:${LD_LIBRARY_PATH:-}" \
            ldd "${BIN}/${name}" | grep 'not found'
        exit 1
    fi
done

if [[ "${RX_LM_QUANT_VERIFY_CONVERTER:-0}" == "1" ]]; then
    for tool in \
        convert_hf_to_gguf.py \
        export_awq_hf.py \
        export_gptq_hf.py \
        export_smoothquant_hf.py \
        export_spinquant_hf.py \
        validate_gptq_gguf.py; do
        "${RX_LM_QUANT_PYTHON:-python3}" "${BIN}/${tool}" --help >/dev/null
    done
fi

mkdir -p "${OUT_DIR}"
log "tar -> ${TARBALL}"
tar -C "${STAGE}" -czf "${TARBALL}" bin lib
log "done: ${TARBALL} ($(du -h "${TARBALL}" | cut -f1))"
