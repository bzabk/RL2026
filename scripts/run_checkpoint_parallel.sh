#!/usr/bin/env bash
# Run from anywhere after placing both scripts in RL2026/scripts/.
# macOS Bash 3.2 compatible. No changes to Git or project dependencies.
# Run independent training processes in bounded parallel batches.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ ! -f scripts/train.py || ! -f scripts/plot_checkpoint.py || ! -f pyproject.toml ]]; then
    echo 'Place run_checkpoint_parallel.sh and plot_checkpoint.py in RL2026/scripts/.' >&2
    exit 1
fi
PROFILE=full
JOBS=4
PROFILE_SET=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full|--quick|--medium|--long|--ultra)
            [[ "$PROFILE_SET" == 0 ]] || { echo 'Choose only one profile.' >&2; exit 2; }
            PROFILE="${1#--}"
            PROFILE_SET=1
            shift ;;
        --jobs|-j)
            [[ $# -ge 2 ]] || { echo 'Missing job count.' >&2; exit 2; }
            JOBS="$2"
            shift 2 ;;
        -h|--help)
            echo 'Usage: bash scripts/run_checkpoint_parallel.sh [--full|--quick|--medium|--long|--ultra] [--jobs N]'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$JOBS" in
    [1-9]|[1-9][0-9]) ;;
    *) echo '--jobs must be an integer from 1 to 99.' >&2; exit 2 ;;
esac
command -v uv >/dev/null || { echo 'uv is required.' >&2; exit 1; }
BOARDS=(4x4 6x8 8x10)
if [[ "$PROFILE" == full ]]; then
    SEEDS=(0 1 2)
    STEPS=200000
    MILESTONES=10000,50000,100000,200000
    EVAL_GAMES=100
    OUT=results/checkpoint
elif [[ "$PROFILE" == medium ]]; then
    SEEDS=(0 1 2)
    STEPS=2000000
    MILESTONES=10000,50000,100000,200000,500000,1000000,2000000
    EVAL_GAMES=200
    OUT=results/checkpoint_medium
elif [[ "$PROFILE" == long ]]; then
    SEEDS=(0 1 2 3 4)
    STEPS=5000000
    MILESTONES=10000,50000,100000,200000,500000,1000000,2000000,3000000,5000000
    EVAL_GAMES=200
    OUT=results/checkpoint_long
elif [[ "$PROFILE" == ultra ]]; then
    SEEDS=(0 1 2 3 4)
    STEPS=20000000
    MILESTONES=10000,50000,100000,200000,500000,1000000,2000000,3000000,5000000,7500000,10000000,15000000,20000000
    EVAL_GAMES=200
    OUT=results/checkpoint_ultra
else
    SEEDS=(0)
    STEPS=10000
    MILESTONES=1000,5000,10000
    EVAL_GAMES=20
    OUT=results/checkpoint_quick
fi
printf '[profile] %s | steps/run=%s | eval games/side/opponent=%s | output=%s\n' "$PROFILE" "$STEPS" "$EVAL_GAMES" "$OUT"
printf '[profile] seeds: %s\n' "${SEEDS[*]}"
printf '[parallel] up to %s training processes\n' "$JOBS"
mkdir -p "$OUT"
LOCK="$OUT/.parallel.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    echo "Lock exists: $LOCK. Check whether another run is active. Remove an empty stale lock only after verifying that no workers are running." >&2
    exit 1
fi
PIDS=()
RUNS=()
ACTIVE=0
cleanup() { rmdir "$LOCK" 2>/dev/null || true; }
interrupt() {
    trap '' INT TERM
    echo 'Stopping active training processes (SIGTERM requests a checkpoint)...' >&2
    for pid in "${PIDS[@]+${PIDS[@]}}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${PIDS[@]+${PIDS[@]}}"; do wait "$pid" 2>/dev/null || true; done
    exit 130
}
trap cleanup EXIT
trap interrupt INT TERM
uv sync --extra dev
uv run --no-sync --extra dev pytest -q
# Use the already-synced interpreter directly: no concurrent uv sync,
# and signals are delivered straight to the Python training process.
PYTHON="$(uv run --no-sync python -c 'import sys; print(sys.executable)')"
# Avoid oversubscribing BLAS/OpenMP threads across independent workers.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Existing runner checks done.json and appends CSV on resume. Verify settings
# BEFORE invoking it, so an old run cannot silently be mistaken for this one.
for board in "${BOARDS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run="$OUT/tabular_q_${board}_s${seed}"
        "$PYTHON" - "$run" "$board" "$seed" "$STEPS" "$MILESTONES" "$EVAL_GAMES" <<'PY'
import json, sys
from pathlib import Path
p, board, seed, steps, milestones, games = sys.argv[1:]
p = Path(p)
if not p.exists() or not any(p.iterdir()):
    raise SystemExit(0)
if not (p / 'config.json').is_file():
    raise SystemExit(f'{p}: existing files without config.json; move directory aside manually.')
c = json.loads((p / 'config.json').read_text())
expected = dict(algo='tabular_q', board=board, seed=int(seed), max_env_steps=int(steps),
                milestones=list(map(int, milestones.split(','))), eval_games=int(games),
                gate_size=2, alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05,
                eps_decay_frac=0.5, greedy_frac=0.5, eval_opening_moves=2)
wrong = {k: (c.get(k), v) for k, v in expected.items() if c.get(k) != v}
if wrong:
    raise SystemExit(f'{p}: incompatible configuration: {wrong}. Move directory aside manually.')
if (p / 'done.json').exists():
    if not all((p / f).is_file() for f in ('eval.csv','final.pkl','ckpt.pkl')):
        raise SystemExit(f'{p}: done.json exists but output files are missing.')
elif not (p / 'ckpt.pkl').is_file():
    raise SystemExit(f'{p}: interrupted before first checkpoint; move directory aside manually.')
PY
    done
done

# Validate ALL configurations before launching any training process.
mkdir -p "$OUT/logs"
wait_batch() {
    local i failed=0 pid
    for i in "${!PIDS[@]}"; do
        pid="${PIDS[$i]}"
        if wait "$pid"; then
            printf '[done] %s\n' "${RUNS[$i]}"
        else
            printf '[failed] %s (see %s/logs/%s.log)\n' "${RUNS[$i]}" "$OUT" "${RUNS[$i]##*/}" >&2
            failed=1
        fi
        unset 'PIDS[i]' 'RUNS[i]'
    done
    PIDS=()
    RUNS=()
    ACTIVE=0
    return "$failed"
}

for board in "${BOARDS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run="$OUT/tabular_q_${board}_s${seed}"
        if [[ -f "$run/done.json" ]]; then
            printf '[skip] %s already completed\n' "$run"
            continue
        fi
        log="$OUT/logs/${run##*/}.log"
        printf '[start] %s -> %s\n' "$run" "$log"
        printf '\n--- %s ---\n' "$(date)" >> "$log"
        "$PYTHON" -u scripts/train.py \
            --algo tabular_q --board "$board" --seed "$seed" \
            --max-env-steps "$STEPS" --milestones "$MILESTONES" \
            --eval-games "$EVAL_GAMES" --eval-opening-moves 2 \
            --alpha 0.1 --gamma 0.99 --eps-start 1.0 --eps-end 0.05 \
            --eps-decay-frac 0.5 --greedy-frac 0.5 --ckpt-every-s 60 \
            --out-dir "$run" --resume >> "$log" 2>&1 &
        PIDS+=("$!")
        RUNS+=("$run")
        ACTIVE=$((ACTIVE + 1))
        if [[ "$ACTIVE" -ge "$JOBS" ]]; then
            wait_batch || { echo 'Batch failed; correct the error and rerun the same command.' >&2; exit 1; }
        fi
    done
done
if [[ "$ACTIVE" -gt 0 ]]; then
    wait_batch || { echo 'Batch failed; correct the error and rerun the same command.' >&2; exit 1; }
fi
uv run --with matplotlib python scripts/plot_checkpoint.py --results "$OUT" --seeds "${SEEDS[@]}"
printf '\nFinished. Figures and CSV summaries: %s/plots/\n' "$OUT"
