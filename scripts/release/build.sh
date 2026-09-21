#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BAKE_FILE="${ROOT}/docker/docker-bake.hcl"
# shellcheck source=../lib/version.sh
source "${ROOT}/scripts/lib/version.sh"
# shellcheck source=../lib/environment_images.sh
source "${ROOT}/scripts/lib/environment_images.sh"

TARGETS=()
ENVIRONMENT_DIR=""
EXPORT_DIR="${RX_LM_QUANT_EXPORT_DIR:-${ROOT}/.release/export}"
IMAGE_REPOSITORY="${RX_LM_QUANT_IMAGE_REPOSITORY:-rx-lm-quant}"
VERIFY_GPU=1
EXPORT=1
BUILD=1
ZSTD_THREADS="${RX_LM_QUANT_ZSTD_THREADS:-0}"
rx_lm_quant_resolve_version

log() { printf '[release/build] %s\n' "$*"; }
die() { printf '[release/build] ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --environment-dir) (($# >= 2)) || die "--environment-dir requires a value"; ENVIRONMENT_DIR="$2"; shift ;;
        --export-dir) (($# >= 2)) || die "--export-dir requires a value"; EXPORT_DIR="$2"; shift ;;
        --image-repository) (($# >= 2)) || die "--image-repository requires a value"; IMAGE_REPOSITORY="$2"; shift ;;
        --skip-gpu-verify) VERIFY_GPU=0 ;;
        --no-export) EXPORT=0 ;;
        --skip-build) BUILD=0 ;;
        cpu|cu118|cu126|cu130) TARGETS+=("$1") ;;
        -h|--help)
            cat <<'EOF'
Usage: ./scripts/release/build.sh [options] [cpu|cu118|cu126|cu130 ...]

Options:
  --environment-dir DIR  load missing stable environments from DIR
  --export-dir DIR       write release artifacts to DIR
  --image-repository R   override the product image repository
  --skip-gpu-verify      run only non-GPU product verification
  --skip-build           reuse existing product images and only verify/export
  --no-export            build and verify without exporting archives
EOF
            exit 0
            ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done
if ((${#TARGETS[@]} == 0)); then TARGETS=(cu118 cu126 cu130); fi
python3 "${ROOT}/scripts/dependencies.py" check

if ((BUILD)); then
    missing=()
    for target in "${TARGETS[@]}"; do
        build_image="$(rx_lm_quant_build_environment_image "${target}")"
        runtime_image="$(rx_lm_quant_runtime_environment_image "${target}")"
        build_exists=0
        runtime_exists=0
        docker image inspect "${build_image}" >/dev/null 2>&1 && build_exists=1
        docker image inspect "${runtime_image}" >/dev/null 2>&1 && runtime_exists=1
        ((build_exists == runtime_exists)) || die "incomplete environment pair for ${target}"
        ((build_exists)) || missing+=("${target}")
    done
    if ((${#missing[@]} > 0)); then
        if [[ -n "${ENVIRONMENT_DIR}" ]]; then
            "${ROOT}/scripts/environment/load.sh" --directory "${ENVIRONMENT_DIR}" "${missing[@]}"
        else
            "${ROOT}/scripts/environment/build.sh" --no-export "${missing[@]}"
        fi
    fi
    "${ROOT}/scripts/environment/verify.sh" "${TARGETS[@]}"

    revision="$(git -C "${ROOT}" rev-parse HEAD)"
    if [[ -n "$(git -C "${ROOT}" status --porcelain --untracked-files=normal)" ]]; then
        revision="${revision}-dirty"
    fi
    log "build product images: ${TARGETS[*]}"
    VERSION="${VERSION}" \
    IMAGE_TAG="${DATE_TAG}" \
    IMAGE_REPOSITORY="${IMAGE_REPOSITORY}" \
    SOURCE_REVISION="${revision}" \
    ENV_VERSION="${RX_LM_QUANT_ENV_VERSION}" \
    BUILD_ENV_REPOSITORY="${RX_LM_QUANT_BUILD_ENV_REPOSITORY}" \
    RUNTIME_ENV_REPOSITORY="${RX_LM_QUANT_RUNTIME_ENV_REPOSITORY}" \
    docker buildx bake -f "${BAKE_FILE}" "${TARGETS[@]}"
else
    for target in "${TARGETS[@]}"; do
        docker image inspect "${IMAGE_REPOSITORY}:${DATE_TAG}-${target}" >/dev/null 2>&1 \
            || die "--skip-build requires existing image: ${IMAGE_REPOSITORY}:${DATE_TAG}-${target}"
    done
    log "reuse existing product images: ${TARGETS[*]}"
fi

verify_args=(--image-repository "${IMAGE_REPOSITORY}" --image-tag "${DATE_TAG}" --version "${VERSION}")
((VERIFY_GPU == 0)) || verify_args+=(--gpu)
"${ROOT}/scripts/release/verify_bundle.sh" "${verify_args[@]}" "${TARGETS[@]}"

if ((EXPORT == 0)); then
    log "images built and verified; export skipped"
    exit 0
fi
command -v zstd >/dev/null || die "zstd is required for export"
mkdir -p "${EXPORT_DIR}"
images=()
archives=()
for target in "${TARGETS[@]}"; do
    image="${IMAGE_REPOSITORY}:${DATE_TAG}-${target}"
    archive="rx-lm-quant-${DATE_TAG}-${target}-linux-amd64.tar.zst"
    log "export ${image} -> ${archive}"
    docker save "${image}" | zstd -T"${ZSTD_THREADS}" -10 -o "${EXPORT_DIR}/${archive}.partial"
    zstd -t "${EXPORT_DIR}/${archive}.partial" >/dev/null
    mv -f "${EXPORT_DIR}/${archive}.partial" "${EXPORT_DIR}/${archive}"
    images+=("${image}")
    archives+=("${archive}")
done

rm -rf -- "${EXPORT_DIR}/examples"
cp -a "${ROOT}/examples" "${EXPORT_DIR}/examples"
find "${EXPORT_DIR}/examples" -type d -name __pycache__ -prune -exec rm -rf {} +
docker image inspect "${images[@]}" > "${EXPORT_DIR}/image-manifest.json.partial"
mv -f "${EXPORT_DIR}/image-manifest.json.partial" "${EXPORT_DIR}/image-manifest.json"
cp "${ROOT}/packaging/release-bundle/README.md.in" "${EXPORT_DIR}/README.md"
cp "${ROOT}/packaging/release-bundle/CHANGELOG.md.in" "${EXPORT_DIR}/ChangeLog.md"
target_list="$(IFS=,; echo "${TARGETS[*]}")"
sed -i \
    -e "s/@DATE_TAG@/${DATE_TAG}/g" \
    -e "s/@VERSION@/${VERSION}/g" \
    -e "s/@ENV_VERSION@/${RX_LM_QUANT_ENV_VERSION}/g" \
    -e "s/@TARGETS@/${target_list}/g" \
    "${EXPORT_DIR}/README.md" "${EXPORT_DIR}/ChangeLog.md"
(
    cd "${EXPORT_DIR}"
    mapfile -d '' -t example_files < <(find examples -type f -print0 | sort -z)
    checksum_files=(ChangeLog.md README.md image-manifest.json "${archives[@]}")
    checksum_files+=("${example_files[@]}")
    sha256sum "${checksum_files[@]}" | sort -k2 > SHA256SUMS.partial
    mv -f SHA256SUMS.partial SHA256SUMS
    sha256sum --check --strict SHA256SUMS
)
log "release images and manifest written to ${EXPORT_DIR}"
