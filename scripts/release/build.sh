#!/usr/bin/env bash
# Build application bundles against published CPU or CUDA environments.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec python3 "$ROOT/scripts/release/artifacts.py" build "$@"
