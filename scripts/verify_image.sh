#!/usr/bin/env bash
# Smoke-test a built rx-lm-quant Docker image (LLM-only).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=release_common.sh
source "${ROOT}/scripts/release_common.sh"
if [[ -z "${RX_LM_QUANT_VERSION:-}" ]]; then
    rx_lm_quant_resolve_date_version
else
    VERSION="${RX_LM_QUANT_VERSION}"
    DATE_TAG="${RX_LM_QUANT_DATE_TAG:-}"
fi
IMAGE="${RX_LM_QUANT_IMAGE:-rx-lm-quant:${DATE_TAG:-${VERSION}}}"

log() { printf '[verify_image] %s\n' "$*"; }

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    log "ERROR: image not found: ${IMAGE}"
    exit 1
fi

log "rx-lm-quant --help"
docker run --rm "${IMAGE}" rx-lm-quant --help

log "torch + quant_pipeline imports"
docker run --rm "${IMAGE}" python3 -c "
import torch
import quant_pipeline
import gguf
import transformers
assert quant_pipeline.__version__ == '${VERSION}', (quant_pipeline.__version__, '${VERSION}')
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('quant_pipeline', quant_pipeline.__version__)
"

log "llm_quick_start.py import with host UID"
docker run --rm \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e USER="$(id -un)" \
    -v "${ROOT}/examples:/examples:ro" \
    -w /examples \
    "${IMAGE}" \
    python3 -c "
import runpy
ns = runpy.run_path('/examples/llm_quick_start.py', run_name='verify_image')
print('llm_quick_start import OK', 'LLMQuantPipeline' in ns)
"

log "Python dependency consistency"
docker run --rm "${IMAGE}" python3 -m pip check

log "native binaries under RX_LM_QUANT_HOME"
docker run --rm "${IMAGE}" bash -c '
set -e
test -x "${RX_LM_QUANT_HOME}/bin/llama-quantize"
test -x "${RX_LM_QUANT_HOME}/bin/llama-imatrix"
test -x "${RX_LM_QUANT_HOME}/bin/llama-perplexity"
test -x "${RX_LM_QUANT_HOME}/bin/reex-hw-convert"
test -f "${RX_LM_QUANT_HOME}/bin/convert_hf_to_gguf.py"
echo "binaries ok"
'

if [[ "${SKIP_GPU_TEST:-0}" == "1" ]]; then
    log "SKIP_GPU_TEST=1, skipping required GPU smoke test"
else
    log "GPU torch.cuda.is_available()"
    docker run --rm --gpus all "${IMAGE}" \
        python3 -c "import torch; assert torch.cuda.is_available()"
fi

log "all checks passed for ${IMAGE}"
