#!/usr/bin/env python3
"""Show the progress of running experiments (read-only, safe at any time).

    uv run --no-sync scripts/show_progress.py CONFIG.yaml [CONFIG.yaml ...] --watch
"""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import build_plan


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as file:
        # A row that is just being written may be incomplete.
        return [row for row in csv.DictReader(file) if None not in row.values()]


def win_rate(rows, opponent):
    rows = [row for row in rows if row["opponent"] == opponent]
    if not rows:
        return "-"
    last = [row for row in rows if row["env_steps"] == rows[-1]["env_steps"]]
    return f"{100 * sum(float(r['win_rate']) for r in last) / len(last):.0f}%"


def describe(run):
    out = Path(run.out_dir)
    train, evaluation = read_rows(out / "train.csv"), read_rows(out / "eval.csv")
    steps, status, left = 0, "waiting", "-"
    if train:
        steps, wall = int(train[-1]["env_steps"]), float(train[-1]["wall_s"])
        status = "started"
        left = f"{max(0, run.max_env_steps - steps) * wall / steps / 60:.0f} min"
    elif out.is_dir():
        status = "started"
    if (out / "done.json").is_file():
        steps, status, left = run.max_env_steps, "done", "-"
    return (f"{out.parent.name.rsplit('_', 1)[0]:28} {run.board:>5} s{run.seed} "
            f"{status:>8} {100 * steps / run.max_env_steps:4.0f}% {left:>8} "
            f"{win_rate(evaluation, 'random'):>10} {win_rate(evaluation, 'greedy'):>10}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="+")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "results"))
    p.add_argument("--watch", action="store_true", help="refresh every 10 seconds (Ctrl+C ends)")
    args = p.parse_args()
    runs = [run for config in args.configs
            for run in build_plan(load_experiment(config), args.output_dir).runs]
    try:
        while True:
            print(f"\n{time.strftime('%H:%M:%S')}\n{'experiment':28} {'board':>5} {'':2} "
                  f"{'status':>8} {'done':>5} {'left':>8} {'vs random':>10} {'vs greedy':>10}")
            for run in runs:
                print(describe(run))
            if not args.watch:
                return
            time.sleep(10)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
