#!/usr/bin/env bash
# Build the rx-lm-quant wheel (pure Python).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${RX_LM_QUANT_WHEEL_OUT:-${ROOT}/.release/wheels}"
PYTHON="${RX_LM_QUANT_PYTHON:-python3}"

log() { printf '[build_wheel] %s\n' "$*"; }

[[ -f "${ROOT}/VERSION" ]] || { log "ERROR: missing ${ROOT}/VERSION"; exit 1; }
VERSION="$(tr -d '[:space:]' < "${ROOT}/VERSION")"
[[ "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
    || { log "ERROR: VERSION must be MAJOR.MINOR.PATCH, got ${VERSION}"; exit 1; }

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
