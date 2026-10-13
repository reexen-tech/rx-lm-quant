#!/usr/bin/env bash

if [[ -z "${RX_LM_QUANT_ENV_VERSION:-}" ]]; then
    RX_LM_QUANT_ENV_VERSION="$(
        python3 - "${ROOT}/docker/variants.json" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["cpu_environment_version"])
PY
    )"
fi
RX_LM_QUANT_BUILD_ENV_REPOSITORY="${RX_LM_QUANT_BUILD_ENV_REPOSITORY:-rx-lm-quant-build-env}"
RX_LM_QUANT_RUNTIME_ENV_REPOSITORY="${RX_LM_QUANT_RUNTIME_ENV_REPOSITORY:-rx-lm-quant-runtime-env}"

rx_lm_quant_validate_environment_config() {
    [[ "${RX_LM_QUANT_ENV_VERSION}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || return 1
    [[ "${RX_LM_QUANT_BUILD_ENV_REPOSITORY}" =~ ^[A-Za-z0-9._/-]+$ ]] || return 1
    [[ "${RX_LM_QUANT_RUNTIME_ENV_REPOSITORY}" =~ ^[A-Za-z0-9._/-]+$ ]] || return 1
}

rx_lm_quant_build_environment_image() {
    printf '%s:%s-%s' \
        "${RX_LM_QUANT_BUILD_ENV_REPOSITORY}" "${RX_LM_QUANT_ENV_VERSION}" "$1"
}

rx_lm_quant_runtime_environment_image() {
    printf '%s:%s-%s' \
        "${RX_LM_QUANT_RUNTIME_ENV_REPOSITORY}" "${RX_LM_QUANT_ENV_VERSION}" "$1"
}

rx_lm_quant_environment_archive_name() {
    printf 'rx-lm-quant-environment-%s-%s-linux-amd64.tar.zst' \
        "${RX_LM_QUANT_ENV_VERSION}" "$1"
}

rx_lm_quant_require_docker_builder() {
    local builder="${1:-}"
    local inspect=(docker buildx inspect)
    local driver
    if [[ -n "${builder}" ]]; then
        inspect+=("${builder}")
    fi
    driver="$("${inspect[@]}" | sed -n 's/^Driver:[[:space:]]*//p' | head -n 1)"
    [[ "${driver}" == "docker" ]] || {
        printf 'environment images require a Buildx docker driver; current driver: %s\n' \
            "${driver:-unknown}" >&2
        return 1
    }
}
