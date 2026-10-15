#!/usr/bin/env bash
# Maintainer-side verification helper; never shipped in application bundles.
INSTALL_PREFIX="${RX_LM_QUANT_INSTALL_PREFIX:-${ROOT}/.release/installed}"
rx_lm_quant_resolve_installation() {
    local variant="$1"
    local version env_version
    version="$(tr -d '[:space:]' < "$ROOT/VERSION")"
    env_version="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["environment_version"])' "$ROOT/docker/variants.json")"
    RX_LM_QUANT_INSTALLED_DIR="$(realpath -e -- "$INSTALL_PREFIX/rx-lm-quant-v${version}-${env_version}-${variant}-linux-amd64")" || return 1
    RX_LM_QUANT_RUNTIME_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"]["image_id"])' "$RX_LM_QUANT_INSTALLED_DIR/manifest.json")" || return 1
    docker image inspect "$RX_LM_QUANT_RUNTIME_ID" >/dev/null || return 1
}
