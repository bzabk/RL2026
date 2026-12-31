#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source cluster/env.sh

ALGO="${1:?Missing algorithm}"
BOARD="${2:?Missing board size}"
SEEDS="${3:-0 1 2}"
STEPS="${4:-1000000}"

if [[ -z "${SBATCH_ACCOUNT:-}" ]]; then
    echo "Error: SBATCH_ACCOUNT is not configured in .env." >&2
    exit 1
fi

if ! command -v sbatch >/dev/null; then
    echo "Error: run this script on the Eden login node." >&2
    exit 1
fi

mkdir -p slurm_logs results

args=(
    --account="$SBATCH_ACCOUNT"
    --partition="$SLURM_PARTITION"
)

if [[ -n "${MAIL_USER:-}" ]]; then
    args+=(
        --mail-type=BEGIN,END,FAIL
        --mail-user="$MAIL_USER"
    )
fi

for seed in $SEEDS; do
    sbatch "${args[@]}" \
        --job-name="${ALGO}_${BOARD}_s${seed}" \
        cluster/slurm/train_cpu.sbatch \
        "$ALGO" "$BOARD" "$seed" "$STEPS"
done

echo "Monitor jobs with: squeue --me"