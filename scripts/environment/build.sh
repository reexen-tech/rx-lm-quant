#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BAKE_FILE="${ROOT}/docker/docker-bake.hcl"
# shellcheck source=../lib/environment_images.sh
source "${ROOT}/scripts/lib/environment_images.sh"

BUILDER="${RX_LM_QUANT_BUILDER:-}"
FORCE=0
VERIFY=1
EXPORT=1
EXPORT_DIR=""
TARGETS=()

log() { printf '[environment/build] %s\n' "$*"; }
die() { printf '[environment/build] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: ./scripts/environment/build.sh [options] [cpu|cu118|cu126|cu130 ...]

Options:
  --force             rebuild complete environment pairs
  --no-verify         skip environment verification
  --no-export         do not export portable environment archives
  --export-dir DIR    export archives to DIR
  --builder NAME      use a specific Buildx builder
EOF
}

while (($#)); do
    case "$1" in
        --force) FORCE=1 ;;
        --no-verify) VERIFY=0 ;;
        --no-export) EXPORT=0 ;;
        --export-dir) (($# >= 2)) || die "--export-dir requires a value"; EXPORT_DIR="$2"; shift ;;
        --builder) (($# >= 2)) || die "--builder requires a value"; BUILDER="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        cpu|cu118|cu126|cu130) TARGETS+=("$1") ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done

if ((${#TARGETS[@]} == 0)); then
    TARGETS=(cu118 cu126 cu130)
fi
rx_lm_quant_validate_environment_config || die "invalid environment image configuration"
command -v docker >/dev/null || die "docker is required"
docker info >/dev/null 2>&1 || die "cannot access Docker daemon"
rx_lm_quant_require_docker_builder "${BUILDER}" || die "select a docker-driver Buildx builder"

declare -A seen=()
targets_to_build=()
for target in "${TARGETS[@]}"; do
    [[ -z "${seen[${target}]:-}" ]] || die "duplicate target: ${target}"
    seen["${target}"]=1
    build_image="$(rx_lm_quant_build_environment_image "${target}")"
    runtime_image="$(rx_lm_quant_runtime_environment_image "${target}")"
    build_exists=0
    runtime_exists=0
    docker image inspect "${build_image}" >/dev/null 2>&1 && build_exists=1
    docker image inspect "${runtime_image}" >/dev/null 2>&1 && runtime_exists=1
    if ((FORCE == 0 && build_exists && runtime_exists)); then
        log "reuse ${target}: ${build_image}, ${runtime_image}"
        continue
    fi
    if ((FORCE == 0 && build_exists != runtime_exists)); then
        die "incomplete environment pair for ${target}; rerun with --force"
    fi
    targets_to_build+=("environment-build-${target}" "environment-runtime-${target}")
done

if ((${#targets_to_build[@]} > 0)); then
    command=(docker buildx bake -f "${BAKE_FILE}")
    [[ -z "${BUILDER}" ]] || command+=(--builder "${BUILDER}")
    command+=("${targets_to_build[@]}")
    log "build ${targets_to_build[*]}"
    "${command[@]}"
fi

if ((VERIFY)); then
    "${ROOT}/scripts/environment/verify.sh" "${TARGETS[@]}"
fi
if ((EXPORT)); then
    export_args=()
    [[ -z "${EXPORT_DIR}" ]] || export_args+=(--output-dir "${EXPORT_DIR}")
    "${ROOT}/scripts/environment/export.sh" "${export_args[@]}" "${TARGETS[@]}"
fi
