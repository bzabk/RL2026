#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source cluster/env.sh

REMOTE_REPO="${EDEN_REPO_DIR:-projects/RL2026}"

RESULTS_DIR="${LOCAL_RESULTS_DIR:-$ROOT/results}"
RESULT_LOG_DIR="${LOCAL_LOG_DIR:-$ROOT/logs/eden}"

ALL=0
NO_LOGS=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage:
    cluster/sync_results.sh [options]

Options:
    --all                 Include models and checkpoints
    --no-logs             Skip Slurm logs
    --dry-run             Display synchronization plan
    --results-dir PATH    Override local results directory
    --logs-dir PATH       Override local logs directory
    --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            ALL=1
            shift
            ;;
        --no-logs)
            NO_LOGS=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --results-dir)
            RESULTS_DIR="${2:?Missing results directory}"
            shift 2
            ;;
        --logs-dir)
            RESULT_LOG_DIR="${2:?Missing logs directory}"
            shift 2
            ;;
        --help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# Read the actual storage paths from the remote environment.
# The local and remote .env files may have different settings.
read -r -d '' REMOTE_SCRIPT <<'REMOTE' || true
set -euo pipefail

REPO="$1"

case "$REPO" in
    /*)
        ;;
    "~/"*)
        REPO="$HOME/${REPO:2}"
        ;;
    *)
        REPO="$HOME/$REPO"
        ;;
esac

cd "$REPO"

source cluster/env.sh

if [[ -d "$OUTPUT_DIR" ]]; then
    printf '%s\n' "$OUTPUT_DIR"
else
    printf '%s\n' "-"
fi

if [[ -d "$LOG_DIR" ]]; then
    printf '%s\n' "$LOG_DIR"
else
    printf '%s\n' "-"
fi
REMOTE

REMOTE_PATHS="$(
    printf '%s\n' "$REMOTE_SCRIPT" |
        ssh "$EDEN_SSH_HOST" \
            "bash -s -- $(printf '%q' "$REMOTE_REPO")"
)"

REMOTE_OUTPUT="${REMOTE_PATHS%%$'\n'*}"
REMOTE_LOGS="${REMOTE_PATHS#*$'\n'}"

if [[ "$REMOTE_PATHS" != *$'\n'* ]] || \
    [[ "$REMOTE_LOGS" == *$'\n'* ]] || \
    [[ "$REMOTE_OUTPUT" != /* && "$REMOTE_OUTPUT" != "-" ]] || \
    [[ "$REMOTE_LOGS" != /* && "$REMOTE_LOGS" != "-" ]]; then
    echo "Could not determine remote storage paths" >&2
    exit 1
fi

EXCLUDES=(
    '--exclude=*.tmp'
    '--exclude=.run.lock'
)

if (( ALL == 0 )); then
    EXCLUDES+=(
        '--exclude=*.pkl'
        '--exclude=*.pt'
        '--exclude=*.pth'
        '--exclude=*.ckpt'
    )
fi

sync_directory() {
    local remote_path="$1"
    local local_path="$2"

    if [[ "$remote_path" == "-" ]]; then
        echo "Remote directory does not exist yet: $local_path"
        return
    fi

    echo "Source: ${EDEN_SSH_HOST}:${remote_path}/"
    echo "Destination: ${local_path}/"

    if (( DRY_RUN == 1 )); then
        echo "[dry-run] No files transferred"
        return
    fi

    mkdir -p "$local_path"

    local escaped_path
    escaped_path="$(printf '%q' "${remote_path%/}/")"

    rsync -avz --progress \
        "${EXCLUDES[@]}" \
        "${EDEN_SSH_HOST}:${escaped_path}" \
        "${local_path%/}/"
}

echo "=== Experiment results ==="

sync_directory "$REMOTE_OUTPUT" "$RESULTS_DIR"

if (( NO_LOGS == 0 )); then
    echo
    echo "=== Slurm logs ==="

    sync_directory "$REMOTE_LOGS" "$RESULT_LOG_DIR"
fi

echo
echo "Synchronization finished."