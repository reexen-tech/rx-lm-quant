#!/usr/bin/env bash
# Build three small application bundles against already published environment images.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
for arg in "$@"; do
    if [[ "$arg" == cpu ]]; then exec "$ROOT/scripts/release/build_cpu.sh" "$@"; fi
done
exec python3 "$ROOT/scripts/release/artifacts.py" build "$@"
