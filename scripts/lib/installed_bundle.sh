#!/usr/bin/env bash
# Maintainer-side verification helper; never shipped in application bundles.
INSTALL_PREFIX="${RX_LM_QUANT_INSTALL_PREFIX:-${ROOT}/.release/installed}"
rx_lm_quant_resolve_installation() {
    local variant="$1"
    local version runtime_ref
    version="$(tr -d '[:space:]' < "$ROOT/VERSION")"
    RX_LM_QUANT_INSTALLED_DIR="$(realpath -e -- "$INSTALL_PREFIX/rx-lm-quant-v${version}-${variant}-linux-amd64")" || return 1
    runtime_ref="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"]["image_tag"])' "$RX_LM_QUANT_INSTALLED_DIR/manifest.json")" || return 1
    RX_LM_QUANT_RUNTIME_ID="$(docker image inspect --format '{{.Id}}' "$runtime_ref")" || return 1
}
