#!/usr/bin/env python3
"""Test finished models against chosen opponents, without any training.

    uv run --no-sync scripts/evaluate_models.py \
        configs/experiments/opponents_fixed.yaml \
        configs/experiments/opponents_selfplay.yaml \
        --opponents greedy minimax4 minimax6 --jobs 6

Agents are trained against random and greedy only, so minimax shows how they
play against an opponent they have never met.
"""
import argparse
import csv
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compare_experiments import finished_runs

from paper_soccer.evaluation.arena import evaluate_vs
from paper_soccer.evaluation.loading import load_agent
from paper_soccer.game import parse_board
from paper_soccer.opponents import make_opponent


def evaluate(task):
    experiment, run, opponent, games, opening_moves = task
    board = parse_board(run.board)
    agent, _ = load_agent(Path(run.out_dir) / "final.pkl", board, run.gate_size)
    rows = evaluate_vs(agent, make_opponent(opponent), board, games, seed=2026,
                       gate_size=run.gate_size, opening_moves=opening_moves)
    starting, second = (row["win_rate"] for row in rows)  # sides -1 and 1
    return {"experiment": experiment, "algo": run.algo, "board": run.board,
            "seed": run.seed, "opponent": opponent, "games": 2 * games,
            "win_rate_starting": starting, "win_rate_second": second,
            "win_rate": (starting + second) / 2}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="+", help="YAML files of finished experiments")
    p.add_argument("--opponents", nargs="+", default=["greedy", "minimax4", "minimax6"],
                   help="random, greedy or minimax<depth>")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "results"))
    p.add_argument("--games", type=int, default=100, help="games per side")
    p.add_argument("--opening-moves", type=int, default=4, help="random moves at the start")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes")
    p.add_argument("--allow-partial", action="store_true",
                   help="test the finished runs even if some are missing")
    args = p.parse_args()

    try:
        for opponent in args.opponents:
            make_opponent(opponent)
    except ValueError as exc:
        p.error(str(exc))

    tasks = []
    for config in args.configs:
        name, runs, missing = finished_runs(config, args.output_dir)
        if missing and not args.allow_partial:
            p.error("complete all runs, or pass --allow-partial")
        tasks += [(name, run, opponent, args.games, args.opening_moves)
                  for run in runs for opponent in args.opponents]
    if not tasks:
        p.error("no finished runs found")

    rows = []
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for row in pool.imap(evaluate, tasks):
            rows.append(row)
            print(f"[{len(rows)}/{len(tasks)}] {row['experiment']} {row['board']} "
                  f"s{row['seed']} vs {row['opponent']}: {100 * row['win_rate']:.1f}%",
                  flush=True)

    print("\nWin rate (mean over seeds, min-max)")
    groups = {}
    for row in rows:
        key = (row["experiment"], row["board"], row["opponent"])
        groups.setdefault(key, []).append(100 * row["win_rate"])
    for (experiment, board, opponent), rates in groups.items():
        print(f"  {experiment:24} {board:>5}  {opponent:>9}  {statistics.mean(rates):5.1f}% "
              f"({min(rates):.1f}-{max(rates):.1f})")

    path = Path(args.output_dir) / "model_evaluation.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
