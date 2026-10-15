#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
args=()
while (($#)); do
    case "$1" in
        cpu) shift ;;
        --install-prefix|--gpu-device)
            (($# >= 2)) || { printf '%s 缺少参数\n' "$1" >&2; exit 2; }
            args+=("$1" "$2"); shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
exec "$ROOT/scripts/release/verify_bundle.sh" cpu "${args[@]}"
