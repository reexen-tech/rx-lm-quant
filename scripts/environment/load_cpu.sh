#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../lib/cpu_environment_images.sh
source "${ROOT}/scripts/lib/cpu_environment_images.sh"

DIRECTORY=""
VERIFY=1
TARGETS=()

log() { printf '[environment/load] %s\n' "$*"; }
die() { printf '[environment/load] ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --directory) (($# >= 2)) || die "--directory requires a value"; DIRECTORY="$2"; shift ;;
        --no-verify) VERIFY=0 ;;
        cpu) TARGETS+=("$1") ;;
        -h|--help) echo "Usage: $0 --directory DIR [--no-verify] [cpu]"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done
[[ -n "${DIRECTORY}" ]] || die "--directory is required"
if ((${#TARGETS[@]} == 0)); then TARGETS=(cpu); fi
command -v zstd >/dev/null || die "zstd is required"
DIRECTORY="$(realpath "${DIRECTORY}")"
[[ -f "${DIRECTORY}/SHA256SUMS" ]] || die "missing ${DIRECTORY}/SHA256SUMS"

(
    cd "${DIRECTORY}"
    sha256sum --check --strict SHA256SUMS
)
for target in "${TARGETS[@]}"; do
    archive="${DIRECTORY}/$(rx_lm_quant_environment_archive_name "${target}")"
    [[ -f "${archive}" ]] || die "missing archive: ${archive}"
    log "load ${archive}"
    zstd -dc "${archive}" | docker load
    build_image="$(rx_lm_quant_build_environment_image "${target}")"
    runtime_image="$(rx_lm_quant_runtime_environment_image "${target}")"
    docker image inspect "${build_image}" "${runtime_image}" >/dev/null \
        || die "archive did not load the expected ${target} image pair"
done
if ((VERIFY)); then
    "${ROOT}/scripts/environment/verify_cpu.sh" "${TARGETS[@]}"
fi
log "selected environment images loaded"
