#!/usr/bin/env bash

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=paper_soccer

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
source cluster/env.sh

CONFIG="${1:?Missing configuration snapshot}"
OUTPUT_ROOT="${2:?Missing output directory}"
TRAIN_MIN="${3:?Missing training time limit}"
EXPECTED_REV="${4:?Missing Git revision}"
DEVICE="${5:?Missing training device}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?Missing Slurm array task ID}"

CURRENT_REV="$(git rev-parse HEAD)"

if [[ "$CURRENT_REV" != "$EXPECTED_REV" ]]; then
    echo "Repository changed after job submission." >&2
    echo "Expected: $EXPECTED_REV" >&2
    echo "Current: $CURRENT_REV" >&2
    exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
    echo "Repository has uncommitted changes" >&2
    exit 1
fi

echo "Job: ${SLURM_JOB_ID}"
echo "Array task: $TASK_ID"
echo "Node: $(hostname)"
echo "Git revision: $CURRENT_REV"
echo "Configuration: $CONFIG"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "Training device: $DEVICE"
echo "Started: $(date)"
echo "Allocated GPUs: ${SLURM_JOB_GPUS:-none}"
echo "CUDA devices: ${CUDA_VISIBLE_DEVICES:-none}"

exec uv run --no-sync scripts/run_experiment.py \
    "$CONFIG" \
    --output-dir "$OUTPUT_ROOT" \
    --time-limit-min "$TRAIN_MIN" \
    --device "$DEVICE" \
    --task-id "$TASK_ID"