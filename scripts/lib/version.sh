#!/usr/bin/env bash

# Resolve VERSION and DATE_TAG from the tracked root VERSION file.
# ROOT must be set by the calling script.
rx_lm_quant_resolve_version() {
    local version_file="${ROOT}/VERSION"
    if [[ ! -f "${version_file}" ]]; then
        printf 'ERROR: missing version file: %s\n' "${version_file}" >&2
        return 1
    fi

    VERSION="$(tr -d '[:space:]' < "${version_file}")"
    if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        printf 'ERROR: VERSION must be MAJOR.MINOR.PATCH, got %s\n' "${VERSION}" >&2
        return 1
    fi
    DATE_TAG="v${VERSION}"
}
