#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../lib/environment_images.sh
source "${ROOT}/scripts/lib/environment_images.sh"

OUTPUT_DIR="${ROOT}/.release/environment-images/${RX_LM_QUANT_ENV_VERSION}"
ZSTD_THREADS="${RX_LM_QUANT_ZSTD_THREADS:-0}"
TARGETS=()
STAGING=""

log() { printf '[environment/export] %s\n' "$*"; }
die() { printf '[environment/export] ERROR: %s\n' "$*" >&2; exit 1; }
cleanup() { [[ -z "${STAGING}" ]] || rm -rf -- "${STAGING}"; }
trap cleanup EXIT

while (($#)); do
    case "$1" in
        --output-dir) (($# >= 2)) || die "--output-dir requires a value"; OUTPUT_DIR="$2"; shift ;;
        cpu|cu118|cu126|cu130) TARGETS+=("$1") ;;
        -h|--help) echo "Usage: $0 [--output-dir DIR] [cpu|cu118|cu126|cu130 ...]"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
    shift
done
if ((${#TARGETS[@]} == 0)); then TARGETS=(cu118 cu126 cu130); fi
command -v zstd >/dev/null || die "zstd is required"
rx_lm_quant_validate_environment_config || die "invalid environment image configuration"

OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR}")"
mkdir -p "$(dirname "${OUTPUT_DIR}")"
STAGING="$(mktemp -d "$(dirname "${OUTPUT_DIR}")/.rx-lm-quant-environments.XXXXXX")"
images=()
archives=()
for target in "${TARGETS[@]}"; do
    build_image="$(rx_lm_quant_build_environment_image "${target}")"
    runtime_image="$(rx_lm_quant_runtime_environment_image "${target}")"
    docker image inspect "${build_image}" "${runtime_image}" >/dev/null \
        || die "missing environment pair for ${target}"
    archive="$(rx_lm_quant_environment_archive_name "${target}")"
    log "export ${target} -> ${archive}"
    docker save "${build_image}" "${runtime_image}" \
        | zstd -T"${ZSTD_THREADS}" -10 -o "${STAGING}/${archive}"
    zstd -t "${STAGING}/${archive}" >/dev/null
    images+=("${build_image}" "${runtime_image}")
    archives+=("${archive}")
done

docker image inspect "${images[@]}" > "${STAGING}/environment-manifest.json"
cat > "${STAGING}/README.md" <<EOF
# rx-lm-quant 环境镜像

环境版本：${RX_LM_QUANT_ENV_VERSION}

每个 \`tar.zst\` 归档包含同一 target 的 build-env/runtime-env 镜像对。归档用于在
不同构建主机之间复用稳定依赖环境，不包含产品 runtime 镜像。

## 完整性校验

在本目录执行：

\`\`\`bash
sha256sum --check --strict SHA256SUMS
\`\`\`

全部文件显示 \`OK\` 且命令退出码为 \`0\` 时，归档完整。

## 加载与验证

在 rx-lm-quant 仓库根目录执行，将目录参数替换为本目录的实际路径：

\`\`\`bash
./scripts/environment/load.sh --directory /path/to/environment-images/${RX_LM_QUANT_ENV_VERSION}
\`\`\`

脚本先校验 \`SHA256SUMS\`，再加载默认的 GPU 镜像对并执行环境验证。归档只包含
部分 target 时，在命令末尾显式列出 target，例如 \`cu126\` 或 \`cpu\`。成功时
命令退出码为 \`0\`，末行显示 \`selected environment images loaded\`。

预期镜像名称和完整 metadata 记录在 \`environment-manifest.json\` 中。
EOF
(
    cd "${STAGING}"
    sha256sum README.md environment-manifest.json "${archives[@]}" | sort -k2 > SHA256SUMS
    sha256sum --check --strict SHA256SUMS
)

previous=""
if [[ -e "${OUTPUT_DIR}" ]]; then
    previous="${OUTPUT_DIR}.previous.$$"
    mv -- "${OUTPUT_DIR}" "${previous}"
fi
mv -- "${STAGING}" "${OUTPUT_DIR}"
STAGING=""
[[ -z "${previous}" ]] || rm -rf -- "${previous}"
log "environment archives written to ${OUTPUT_DIR}"
