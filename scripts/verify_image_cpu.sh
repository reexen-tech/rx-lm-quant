#!/usr/bin/env bash
# Smoke-test a CPU-only rx-lm-quant Docker image (no CUDA).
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
IMAGE="${RX_LM_QUANT_IMAGE:-rx-lm-quant:${DATE_TAG:-${VERSION}}-cpu}"

log() { printf '[verify_image_cpu] %s\n' "$*"; }

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    log "ERROR: image not found: ${IMAGE}"
    exit 1
fi

log "rx-lm-quant --help"
docker run --rm "${IMAGE}" rx-lm-quant --help

log "torch + quant_pipeline imports (CPU)"
docker run --rm "${IMAGE}" python3 -c "
import torch
import quant_pipeline
import gguf
import transformers
assert quant_pipeline.__version__ == '${VERSION}', (quant_pipeline.__version__, '${VERSION}')
assert torch.cuda.is_available() is False, 'CPU image must not report CUDA'
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('quant_pipeline', quant_pipeline.__version__)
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

log "all checks passed for ${IMAGE}"
