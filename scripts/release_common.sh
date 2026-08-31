#!/usr/bin/env bash
# Shared helpers for GPU/CPU release_build scripts.
#   DATE_TAG = vYYMMDD
#   VERSION  = YY.M.D   (PEP 440, e.g. 260831 -> 26.8.31)
# shellcheck disable=SC2034

rx_lm_quant_resolve_date_version() {
    local raw="${RX_LM_QUANT_RELEASE_DATE:-$(date +%y%m%d)}"
    if [[ ! "${raw}" =~ ^[0-9]{6}$ ]]; then
        printf 'ERROR: RX_LM_QUANT_RELEASE_DATE must be YYMMDD, got %s\n' "${raw}" >&2
        return 1
    fi
    DATE_TAG_RAW="${raw}"
    DATE_TAG="v${raw}"
    VERSION="${raw:0:2}.$((10#${raw:2:2})).$((10#${raw:4:2}))"
}

# Assemble examples/README/env/scripts into RELEASE_DIR and write SHA256SUMS
# for the already-exported IMAGE_TAR basename.
#
# Required variables:
#   ROOT, RELEASE_DIR, README_SRC, ENV_SRC, VERSION, DATE_TAG, IMAGE_TAR
rx_lm_quant_assemble_bundle_files() {
    tar -C "${ROOT}" \
        --exclude='examples/data' \
        --exclude='examples/output' \
        --exclude='*/__pycache__' \
        --exclude='*.pyc' \
        -cf - examples | tar -C "${RELEASE_DIR}" -xf -
    cp "${README_SRC}" "${RELEASE_DIR}/README.md"
    cp "${ENV_SRC}" "${RELEASE_DIR}/env.example"
    cp -a "${ROOT}/release/scripts" "${RELEASE_DIR}/scripts"
    chmod +x "${RELEASE_DIR}/scripts/"*.sh
    sed -i \
        -e "s/@DATE_TAG@/${DATE_TAG}/g" \
        -e "s/@VERSION@/${VERSION}/g" \
        "${RELEASE_DIR}/README.md" \
        "${RELEASE_DIR}/env.example"
    (
        cd "${RELEASE_DIR}"
        sha256sum "$(basename "${IMAGE_TAR}")" > SHA256SUMS
    )
}

# Compress RELEASE_NAME under STAGE_PARENT into RELEASE_BUNDLE (+ .sha256).
#
# Required variables:
#   STAGE_PARENT, RELEASE_NAME, RELEASE_BUNDLE, RELEASE_SHA256, EXPORT_DIR, GZIP_LEVEL
rx_lm_quant_compress_release_bundle() {
    local temp_bundle="${RELEASE_BUNDLE}.tmp.$$"
    mkdir -p "${EXPORT_DIR}"
    tar -C "${STAGE_PARENT}" -cf - "${RELEASE_NAME}" | gzip "-${GZIP_LEVEL}" > "${temp_bundle}"
    mv -f "${temp_bundle}" "${RELEASE_BUNDLE}"
    (
        cd "${EXPORT_DIR}"
        sha256sum "$(basename "${RELEASE_BUNDLE}")" > "$(basename "${RELEASE_SHA256}")"
    )
}

rx_lm_quant_docker_proxy_args() {
    if [[ -z "${RX_LM_QUANT_BUILD_PROXY:-}" ]]; then
        return 0
    fi
    printf '%s\n' \
        --network host \
        --build-arg "HTTP_PROXY=${RX_LM_QUANT_BUILD_PROXY}" \
        --build-arg "HTTPS_PROXY=${RX_LM_QUANT_BUILD_PROXY}" \
        --build-arg "http_proxy=${RX_LM_QUANT_BUILD_PROXY}" \
        --build-arg "https_proxy=${RX_LM_QUANT_BUILD_PROXY}" \
        --build-arg "NO_PROXY=localhost,127.0.0.1"
}
