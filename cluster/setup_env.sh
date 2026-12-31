#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source cluster/env.sh

command -v uv >/dev/null || {
    echo "Error: uv is not installed." >&2
    exit 1
}

uv sync --locked --extra dev

uv run --no-sync python -c \
    "from importlib.metadata import version; print('Environment installed, NumPy:', version('numpy'))"