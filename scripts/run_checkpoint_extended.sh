#!/usr/bin/env bash
# Run from anywhere after placing both scripts in RL2026/scripts/.
# macOS Bash 3.2 compatible. No changes to Git or project dependencies.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ ! -f scripts/train.py || ! -f scripts/plot_checkpoint.py || ! -f pyproject.toml ]]; then
    echo 'Place run_checkpoint.sh and plot_checkpoint.py in RL2026/scripts/.' >&2
    exit 1
fi
PROFILE=full
case "${1:-}" in
  ''|--full) ;;
  --quick) PROFILE=quick ;;
  --medium) PROFILE=medium ;;
  --long) PROFILE=long ;;
  -h|--help) echo 'Usage: bash scripts/run_checkpoint.sh [--full|--quick|--medium|--long]'; exit 0 ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then echo 'Only one profile is supported.' >&2; exit 2; fi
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
else
    SEEDS=(0)
    STEPS=10000
    MILESTONES=1000,5000,10000
    EVAL_GAMES=20
    OUT=results/checkpoint_quick
fi
printf '[profile] %s | steps/run=%s | eval games/side/opponent=%s | output=%s\n' "$PROFILE" "$STEPS" "$EVAL_GAMES" "$OUT"
printf '[profile] seeds: %s\n' "${SEEDS[*]}"
mkdir -p "$OUT"
uv sync --extra dev
uv run --extra dev pytest -q

# Existing runner checks done.json and appends CSV on resume. Verify settings
# BEFORE invoking it, so an old run cannot silently be mistaken for this one.
for board in "${BOARDS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run="$OUT/tabular_q_${board}_s${seed}"
        uv run python - "$run" "$board" "$seed" "$STEPS" "$MILESTONES" "$EVAL_GAMES" <<'PY'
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
        if [[ -f "$run/done.json" ]]; then
            printf '\n[skip] %s already completed\n' "$run"
            continue
        fi
        printf '\n[train] %s\n' "$run"
        uv run python scripts/train.py \
            --algo tabular_q --board "$board" --seed "$seed" \
            --max-env-steps "$STEPS" --milestones "$MILESTONES" \
            --eval-games "$EVAL_GAMES" --eval-opening-moves 2 \
            --alpha 0.1 --gamma 0.99 --eps-start 1.0 --eps-end 0.05 \
            --eps-decay-frac 0.5 --greedy-frac 0.5 --ckpt-every-s 60 \
            --out-dir "$run" --resume
    done
done
uv run --with matplotlib python scripts/plot_checkpoint.py --results "$OUT" --seeds "${SEEDS[@]}"
printf '\nFinished. Figures and CSV summaries: %s/plots/\n' "$OUT"
