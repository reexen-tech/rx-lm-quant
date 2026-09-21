#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../lib/environment_images.sh
source "${ROOT}/scripts/lib/environment_images.sh"

VERIFY_GPU=0
GPU_DEVICE="${RX_LM_QUANT_GPU_DEVICE:-0}"
TARGETS=()

log() { printf '[environment/verify] %s\n' "$*"; }
die() { printf '[environment/verify] ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --gpu) VERIFY_GPU=1 ;;
        --gpu-device) (($# >= 2)) || die "--gpu-device requires a value"; GPU_DEVICE="$2"; shift ;;
        cpu|cu118|cu126|cu130) TARGETS+=("$1") ;;
        -h|--help) echo "Usage: $0 [--gpu] [--gpu-device N] [cpu|cu118|cu126|cu130 ...]"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done
if ((${#TARGETS[@]} == 0)); then
    TARGETS=(cu118 cu126 cu130)
fi
rx_lm_quant_validate_environment_config || die "invalid environment image configuration"

for target in "${TARGETS[@]}"; do
    IFS=$'\t' read -r platform_version torch_version python_version < <(
        python3 - "${ROOT}/docker/variants.json" "${target}" <<'PY'
import json
import sys
matrix = json.load(open(sys.argv[1], encoding="utf-8"))
variant = matrix["cpu_variant"] if sys.argv[2] == "cpu" else matrix["variants"][sys.argv[2]]
print("\t".join((variant.get("cuda_version", "cpu"), variant["torch"]["packages"]["torch"].split("+", 1)[0], variant["python_version"])))
PY
    )
    build_image="$(rx_lm_quant_build_environment_image "${target}")"
    runtime_image="$(rx_lm_quant_runtime_environment_image "${target}")"
    for image in "${build_image}" "${runtime_image}"; do
        docker image inspect "${image}" >/dev/null 2>&1 || die "missing image: ${image}"
        platform="$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "${image}")"
        [[ "${platform}" == "linux/amd64" ]] || die "wrong platform for ${image}: ${platform}"
    done

    docker_args=(--rm)
    effective_gpu="${VERIFY_GPU}"
    if [[ "${target}" == "cpu" ]]; then
        effective_gpu=0
    elif ((VERIFY_GPU)); then
        docker_args+=(--gpus "device=${GPU_DEVICE}")
    fi
    for role in build runtime; do
        if [[ "${role}" == "build" ]]; then
            image="${build_image}"
        else
            image="${runtime_image}"
        fi
        log "verify ${image} (gpu=${effective_gpu})"
        docker run "${docker_args[@]}" \
            -e "EXPECTED_ROLE=${role}" \
            -e "EXPECTED_ENV_VERSION=${RX_LM_QUANT_ENV_VERSION}" \
            -e "EXPECTED_VARIANT=${target}" \
            -e "EXPECTED_PLATFORM_VERSION=${platform_version}" \
            -e "EXPECTED_TORCH=${torch_version}" \
            -e "EXPECTED_PYTHON=${python_version}" \
            -e "VERIFY_GPU=${effective_gpu}" \
            "${image}" bash -e -u -o pipefail -c '
                if [[ "${EXPECTED_ROLE}" == build ]]; then
                    command -v cmake >/dev/null
                    if [[ "${EXPECTED_VARIANT}" == cpu ]]; then
                        ! command -v nvcc >/dev/null
                    else
                        command -v nvcc >/dev/null
                    fi
                else
                    ! command -v nvcc >/dev/null
                fi
                python3 -m pip check
                python3 - <<"PY"
import importlib.metadata
import os
import sys
from pathlib import Path

import gguf
import torch
import transformers

metadata = dict(
    line.split("=", 1)
    for line in Path("/opt/rx-lm-quant-env/environment.env").read_text().splitlines()
)
assert metadata["environment_role"] == os.environ["EXPECTED_ROLE"]
assert metadata["environment_version"] == os.environ["EXPECTED_ENV_VERSION"]
assert metadata["python_version"] == os.environ["EXPECTED_PYTHON"]
assert importlib.metadata.version("torch").split("+", 1)[0] == os.environ["EXPECTED_TORCH"]
assert f"{sys.version_info.major}.{sys.version_info.minor}" == os.environ["EXPECTED_PYTHON"]
if os.environ["EXPECTED_VARIANT"] == "cpu":
    assert metadata["platform_variant"] == "cpu"
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()
else:
    assert metadata["cuda_variant"] == os.environ["EXPECTED_VARIANT"]
    assert metadata["cuda_version"] == os.environ["EXPECTED_PLATFORM_VERSION"]
    assert torch.version.cuda == os.environ["EXPECTED_PLATFORM_VERSION"]
if os.environ["VERIFY_GPU"] == "1" and os.environ["EXPECTED_VARIANT"] != "cpu":
    assert torch.cuda.is_available()
    value = torch.tensor([1.0], device="cuda") * 2
    assert value.item() == 2.0
PY
            '
    done
done
log "all selected environment images passed"
