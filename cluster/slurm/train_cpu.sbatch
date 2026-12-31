#!/usr/bin/env bash

#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=paper_soccer
#SBATCH --output=slurm_logs/%x-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/env.sh

ALGO="${1:?Missing algorithm}"
BOARD="${2:?Missing board size}"
SEED="${3:?Missing seed}"
STEPS="${4:-1000000}"

OUT="results/${ALGO}_${BOARD}_s${SEED}"

echo "Job: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Algorithm: $ALGO"
echo "Board: $BOARD"
echo "Seed: $SEED"
echo "Started: $(date)"

uv run --no-sync python scripts/train.py \
    --algo "$ALGO" \
    --board "$BOARD" \
    --seed "$SEED" \
    --max-env-steps "$STEPS" \
    --out-dir "$OUT" \
    --resume \
    --time-limit-min 110