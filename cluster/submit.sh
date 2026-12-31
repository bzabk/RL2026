#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source cluster/env.sh

usage() {
    cat <<'EOF'
Usage:
    cluster/submit.sh TIME CONFIG [options]

Options:
    --max-parallel N    Maximum concurrent tasks (default: 2)
    --cpus N            CPUs per task (default: 1)
    --mem SIZE          Memory per task (default: 8G)
    --task-id N         Submit only one specific task
    --dry-run           Display plan without submitting jobs
    --profile cpu|gpu   Resource profile (default: cpu)
    --help              Show this help
EOF
}

if [[ "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

TIME_LIMIT="$1"
CONFIG="$2"

shift 2

PROFILE=cpu
MAX_PARALLEL=""
CPUS=""
MEM=""
TASK_ID=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-parallel)
            MAX_PARALLEL="${2:?Missing parallel task count}"
            shift 2
            ;;
        --cpus)
            CPUS="${2:?Missing CPU count}"
            shift 2
            ;;
        --mem)
            MEM="${2:?Missing memory size}"
            shift 2
            ;;
        --task-id)
            TASK_ID="${2:?Missing task ID}"
            shift 2
            ;;
        --profile)
            PROFILE="${2:?Missing resource profile}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "$PROFILE" in
    cpu)
        MAX_PARALLEL="${MAX_PARALLEL:-2}"
        CPUS="${CPUS:-1}"
        MEM="${MEM:-8G}"
        GPUS=0
        DEVICE=cpu
        ;;

    gpu)
        MAX_PARALLEL="${MAX_PARALLEL:-1}"
        CPUS="${CPUS:-4}"
        MEM="${MEM:-16G}"
        GPUS=1
        DEVICE=cuda
        ;;

    *)
        echo "Unknown resource profile: $PROFILE" >&2
        exit 1
        ;;
esac

if [[ ! -f "$CONFIG" ]]; then
    echo "Configuration not found: $CONFIG" >&2
    exit 1
fi

if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid --max-parallel value" >&2
    exit 1
fi

if [[ ! "$CPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid --cpus value" >&2
    exit 1
fi

if [[ ! "$MEM" =~ ^[1-9][0-9]*[KMGT]?$ ]]; then
    echo "Invalid --mem value" >&2
    exit 1
fi

if [[ ! "$TIME_LIMIT" =~ ^([0-9]{1,3}):([0-5][0-9]):([0-5][0-9])$ ]]; then
    echo "Use a time limit in HH:MM:SS format" >&2
    exit 1
fi

# Convert the Slurm time limit to seconds.
HOURS=$((10#${BASH_REMATCH[1]}))
MINUTES=$((10#${BASH_REMATCH[2]}))
SECONDS_PART=$((10#${BASH_REMATCH[3]}))

TOTAL_SECONDS=$((HOURS * 3600 + MINUTES * 60 + SECONDS_PART))

if (( TOTAL_SECONDS < 120 )); then
    echo "Time limit must be at least two minutes" >&2
    exit 1
fi

# Reserve 10% of the wall time for checkpointing,
# with a minimum of 60 and a maximum of 600 seconds.
MARGIN=$((TOTAL_SECONDS / 10))

if (( MARGIN < 60 )); then
    MARGIN=60
elif (( MARGIN > 600 )); then
    MARGIN=600
fi

TRAIN_MIN=$(((TOTAL_SECONDS - MARGIN) / 60))

if [[ "$OUTPUT_DIR" != /* || "$LOG_DIR" != /* ]]; then
    echo "OUTPUT_DIR and LOG_DIR must be absolute paths" >&2
    exit 1
fi

get_count() {
    uv run --no-sync scripts/run_experiment.py \
        "$1" \
        --output-dir "$OUTPUT_DIR" \
        --count
}

get_array() {
    local count="$1"

    if [[ -n "$TASK_ID" ]]; then
        if [[ ! "$TASK_ID" =~ ^(0|[1-9][0-9]*)$ ]] || \
            (( TASK_ID >= count )); then
            echo "Invalid task ID: $TASK_ID" >&2
            return 1
        fi

        echo "$TASK_ID"
    else
        local parallel="$MAX_PARALLEL"

        if (( parallel > count )); then
            parallel="$count"
        fi

        echo "0-$((count - 1))%${parallel}"
    fi
}

GPU_CAPABLE=false

if [[ "$PROFILE" == "gpu" ]]; then
    GPU_CAPABLE="$(
        uv run --no-sync scripts/run_experiment.py \
            "$CONFIG" \
            --gpu-capable
    )"

    if [[ "$GPU_CAPABLE" != "true" ]] && \
        (( DRY_RUN == 0 )); then

        echo "The configured algorithm does not support GPU execution." >&2
        echo "Use --profile cpu instead." >&2
        exit 1
    fi
fi

if (( DRY_RUN == 1 )); then
    COUNT="$(get_count "$CONFIG")"
    ARRAY="$(get_array "$COUNT")"

    echo "=== DRY RUN: no jobs will be submitted ==="
    echo "Partition: $SLURM_PARTITION"
    echo "Account: ${SBATCH_ACCOUNT:-<not configured>}"
    echo "Array: $ARRAY"
    echo "CPUs per task: $CPUS"
    echo "Memory per task: $MEM"
    echo "GPUs per task: $GPUS"

    if [[ "$PROFILE" == "gpu" && "$GPU_CAPABLE" != "true" ]]; then
        echo "Warning: algorithm is not GPU-capable"
    fi
    echo "Slurm time limit: $TIME_LIMIT"
    echo "Training time limit: $TRAIN_MIN minutes"
    echo "Profile: $PROFILE"
    echo

    uv run --no-sync scripts/run_experiment.py \
        "$CONFIG" \
        --output-dir "$OUTPUT_DIR" \
        --device "$DEVICE" \
        --dry-run

    exit 0
fi

if ! command -v sbatch >/dev/null; then
    echo "Run this script on the Eden login node" >&2
    exit 1
fi

if [[ -z "${SBATCH_ACCOUNT:-}" ]]; then
    echo "Configure SBATCH_ACCOUNT in .env" >&2
    exit 1
fi

# Do not submit jobs based on uncommitted source code.
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Commit your changes before submitting jobs" >&2
    exit 1
fi

GIT_REV="$(git rev-parse HEAD)"

mkdir -p "$LOG_DIR/submissions"

SUBMISSION_DIR="$(mktemp -d \
    "$LOG_DIR/submissions/eden-XXXXXXXX")"

SNAPSHOT="$SUBMISSION_DIR/config.yaml"

uv run --no-sync scripts/run_experiment.py \
    "$CONFIG" \
    --output-dir "$OUTPUT_DIR" \
    --snapshot "$SNAPSHOT"

if [[ "$PROFILE" == "gpu" ]]; then
    GPU_CAPABLE="$(
        uv run --no-sync scripts/run_experiment.py \
            "$SNAPSHOT" \
            --gpu-capable
    )"

    if [[ "$GPU_CAPABLE" != "true" ]]; then
        echo "Snapshot algorithm does not support GPU execution" >&2
        exit 1
    fi
fi

COUNT="$(get_count "$SNAPSHOT")"
ARRAY="$(get_array "$COUNT")"

JOB_NAME="$(basename "$CONFIG" .yaml)"
JOB_NAME="${JOB_NAME//[^a-zA-Z0-9_-]/_}"

SBATCH_ARGS=(
    --parsable
    --account="$SBATCH_ACCOUNT"
    --partition="$SLURM_PARTITION"
    --nodes=1
    --ntasks=1
    --cpus-per-task="$CPUS"
    --mem="$MEM"
    --time="$TIME_LIMIT"
    --array="$ARRAY"
    --job-name="$JOB_NAME"
    --output="$SUBMISSION_DIR/%x-%A_%a.log"
)

if [[ -n "${MAIL_USER:-}" ]]; then
    SBATCH_ARGS+=(
        --mail-type=BEGIN,END,FAIL
        --mail-user="$MAIL_USER"
    )
fi

if (( GPUS > 0 )); then
    SBATCH_ARGS+=(
        --gres="gpu:$GPUS"
    )
fi

JOB_ID="$(sbatch "${SBATCH_ARGS[@]}" \
    cluster/slurm/train.sbatch \
    "$SNAPSHOT" \
    "$OUTPUT_DIR" \
    "$TRAIN_MIN" \
    "$GIT_REV" \
    "$DEVICE")"

echo "Submitted job array: $JOB_ID"
echo "Tasks: $ARRAY"
echo "Submission directory: $SUBMISSION_DIR"
echo "Monitor with: squeue --me"