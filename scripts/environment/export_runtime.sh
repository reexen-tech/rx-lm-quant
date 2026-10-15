#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
for arg in "$@"; do
    if [[ "$arg" == cpu ]]; then
        exec "$ROOT/scripts/environment/export_cpu.sh" "$@"
    fi
done
exec python3 "$ROOT/scripts/environment/runtime_archives.py" export "$@"
