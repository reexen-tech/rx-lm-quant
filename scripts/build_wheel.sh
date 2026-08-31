#!/usr/bin/env bash
# Build the rx-lm-quant wheel (pure Python).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${RX_LM_QUANT_WHEEL_OUT:-${ROOT}/.release/wheels}"
PYTHON="${RX_LM_QUANT_PYTHON:-python3}"

log() { printf '[build_wheel] %s\n' "$*"; }

if [[ ! -f "${ROOT}/VERSION" ]]; then
    if [[ -n "${RX_LM_QUANT_VERSION:-}" ]]; then
        printf '%s\n' "${RX_LM_QUANT_VERSION}" > "${ROOT}/VERSION"
    else
        DATE_TAG_RAW="${RX_LM_QUANT_RELEASE_DATE:-$(date +%y%m%d)}"
        if [[ ! "${DATE_TAG_RAW}" =~ ^[0-9]{6}$ ]]; then
            log "ERROR: RX_LM_QUANT_RELEASE_DATE must be YYMMDD, got ${DATE_TAG_RAW}"
            exit 1
        fi
        printf '%s\n' \
            "${DATE_TAG_RAW:0:2}.$((10#${DATE_TAG_RAW:2:2})).$((10#${DATE_TAG_RAW:4:2}))" \
            > "${ROOT}/VERSION"
    fi
    log "wrote ${ROOT}/VERSION ($(tr -d '[:space:]' < "${ROOT}/VERSION"))"
fi

mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}"/rx_lm_quant-*.whl "${OUT_DIR}"/rx-lm-quant-*.whl

log "pip wheel (no deps) -> ${OUT_DIR}"
"${PYTHON}" -m pip wheel "${ROOT}" -w "${OUT_DIR}" --no-deps --no-build-isolation

shopt -s nullglob
wheel=("${OUT_DIR}"/rx_lm_quant-*.whl)
shopt -u nullglob
if ((${#wheel[@]} != 1)) || [[ ! -f "${wheel[0]}" ]]; then
    log "ERROR: expected exactly one rx_lm_quant wheel in ${OUT_DIR}"
    exit 1
fi
log "done: ${wheel[0]}"
