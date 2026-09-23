#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../lib/version.sh
source "${ROOT}/scripts/lib/version.sh"

VERIFY_GPU=0
GPU_DEVICE="${RX_LM_QUANT_GPU_DEVICE:-0}"
IMAGE_REPOSITORY="${RX_LM_QUANT_IMAGE_REPOSITORY:-rx-lm-quant}"
TARGETS=()
rx_lm_quant_resolve_version

log() { printf '[release/verify] %s\n' "$*"; }
die() { printf '[release/verify] ERROR: %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --gpu) VERIFY_GPU=1 ;;
        --gpu-device) (($# >= 2)) || die "--gpu-device requires a value"; GPU_DEVICE="$2"; shift ;;
        --image-repository) (($# >= 2)) || die "--image-repository requires a value"; IMAGE_REPOSITORY="$2"; shift ;;
        --image-tag) (($# >= 2)) || die "--image-tag requires a value"; DATE_TAG="$2"; shift ;;
        --version) (($# >= 2)) || die "--version requires a value"; VERSION="$2"; shift ;;
        cpu|cu118|cu126|cu130) TARGETS+=("$1") ;;
        -h|--help) echo "Usage: $0 [--gpu] [--image-tag TAG] [--version VERSION] [cpu|cu118|cu126|cu130 ...]"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done
if ((${#TARGETS[@]} == 0)); then TARGETS=(cu118 cu126 cu130); fi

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
    image="${IMAGE_REPOSITORY}:${DATE_TAG}-${target}"
    docker image inspect "${image}" >/dev/null 2>&1 || die "missing image: ${image}"
    platform="$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "${image}")"
    [[ "${platform}" == "linux/amd64" ]] || die "wrong platform for ${image}: ${platform}"
    docker_args=(--rm)
    effective_gpu="${VERIFY_GPU}"
    if [[ "${target}" == "cpu" ]]; then
        effective_gpu=0
    elif ((VERIFY_GPU)); then
        docker_args+=(--gpus "device=${GPU_DEVICE}")
    fi
    log "verify ${image} (gpu=${effective_gpu})"
    docker run "${docker_args[@]}" \
        -e "EXPECTED_VERSION=${VERSION}" \
        -e "EXPECTED_VARIANT=${target}" \
        -e "EXPECTED_PLATFORM_VERSION=${platform_version}" \
        -e "EXPECTED_TORCH=${torch_version}" \
        -e "EXPECTED_PYTHON=${python_version}" \
        -e "VERIFY_GPU=${effective_gpu}" \
        "${image}" bash -e -u -o pipefail -c '
            rx-lm-quant --help >/dev/null
            for tool in \
                convert_hf_to_gguf.py \
                export_awq_hf.py \
                export_gptq_hf.py \
                export_smoothquant_hf.py \
                export_spinquant_hf.py \
                validate_gptq_gguf.py; do
                "${RX_LM_QUANT_HOME}/bin/${tool}" --help >/dev/null
            done
            python3 -m pip check
            python3 - <<"PY"
import importlib.metadata
import os
import sys
from pathlib import Path

import gguf
import quant_pipeline
import torch
import transformers
import accelerate
import datasets

metadata = dict(
    line.split("=", 1)
    for line in Path("/opt/rx-lm-quant/metadata/image.env").read_text().splitlines()
)
assert metadata["rx_lm_quant_version"] == os.environ["EXPECTED_VERSION"]
assert quant_pipeline.__version__ == os.environ["EXPECTED_VERSION"]
assert importlib.metadata.version("torch").split("+", 1)[0] == os.environ["EXPECTED_TORCH"]
assert f"{sys.version_info.major}.{sys.version_info.minor}" == os.environ["EXPECTED_PYTHON"]
if os.environ["EXPECTED_VARIANT"] == "cpu":
    assert metadata["platform_variant"] == "cpu"
    assert "sage_a8w8_runtime" not in metadata
    assert "sage_a8w8_group" not in metadata
    assert "LLAMA_REEX_SAGE_A8W8" not in os.environ
    assert "LLAMA_REEX_SAGE_GROUP" not in os.environ
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()
else:
    assert metadata["cuda_variant"] == os.environ["EXPECTED_VARIANT"]
    assert metadata["cuda_version"] == os.environ["EXPECTED_PLATFORM_VERSION"]
    assert metadata["sage_a8w8_runtime"] == "1"
    assert metadata["sage_a8w8_group"] == "64"
    assert os.environ["LLAMA_REEX_SAGE_A8W8"] == "1"
    assert os.environ["LLAMA_REEX_SAGE_GROUP"] == "64"
    assert torch.version.cuda == os.environ["EXPECTED_PLATFORM_VERSION"]
if os.environ["VERIFY_GPU"] == "1" and os.environ["EXPECTED_VARIANT"] != "cpu":
    assert torch.cuda.is_available()
    assert (torch.tensor([2.0], device="cuda") * 3).item() == 6.0
PY
            for binary in llama-quantize llama-imatrix llama-perplexity reex-hw-convert; do
                test -x "${RX_LM_QUANT_HOME}/bin/${binary}"
                missing="$(ldd "${RX_LM_QUANT_HOME}/bin/${binary}" | awk "/not found/{print \$1}" | grep -v "^libcuda[.]so[.]1$" || true)"
                test -z "${missing}" || { echo "unresolved libraries for ${binary}: ${missing}" >&2; exit 1; }
            done
            if [[ "${EXPECTED_VARIANT}" == cpu || "${VERIFY_GPU}" == 1 ]]; then
                set +e
                output="$(llama-quantize --help 2>&1)"
                status=$?
                set -e
                [[ ${status} -eq 0 || ${status} -eq 1 ]]
                grep -q "usage:" <<< "${output}"
            fi
        '
done
log "all selected product images passed"
