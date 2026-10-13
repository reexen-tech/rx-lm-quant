#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
for arg in "$@"; do
    if [[ "$arg" == cpu ]]; then exec "$ROOT/scripts/release/verify_cpu.sh" "$@"; fi
done
exec python3 "$ROOT/scripts/release/verify_bundle.py" "$@"
