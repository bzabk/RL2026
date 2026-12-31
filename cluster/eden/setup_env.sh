#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

source cluster/env.sh

command -v uv >/dev/null || {
    echo "Error: uv is not installed." >&2
    exit 1
}

uv sync --locked --extra dev

uv run --no-sync python -c \
    "import paper_soccer, numpy; print('Environment OK, NumPy:', numpy.__version__)"