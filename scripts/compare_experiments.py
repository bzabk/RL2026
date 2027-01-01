#!/usr/bin/env python3
"""Compare two finished experiments: fixed-opponent results and direct matches.

    uv run --no-sync scripts/compare_experiments.py \
        configs/experiments/opponents_fixed.yaml \
        configs/experiments/opponents_selfplay.yaml

Every final model of A plays every final model of B on the same board, on both
sides, from the same random openings. Results are also saved as CSV.
"""
import argparse
import csv
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from paper_soccer.evaluation.arena import play_game
from paper_soccer.evaluation.loading import load_agent
from paper_soccer.evaluation.results import OPPONENTS, read_run
from paper_soccer.game import PaperSoccerGame, parse_board
from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import build_plan


def finished_runs(config, output_dir):
    plan = build_plan(load_experiment(config), output_dir=output_dir)
    runs = [run for run in plan.runs if (Path(run.out_dir) / "done.json").is_file()]
    print(f"{plan.name}: {len(runs)}/{plan.n_runs} finished runs")
    missing = [Path(run.out_dir).name for run in plan.runs if run not in runs]
    if missing:
        print(f"  Missing or incomplete: {', '.join(missing)}")
    return plan.name, runs, missing


def head_to_head(first, second, board, gate_size, games, opening_moves):
    """Wins of ``first``; each opening is played twice with sides swapped."""
    game = PaperSoccerGame(*board, gate_size)
    wins = {}
    for side in (-1, 1):
        wins[side] = 0
        for index in range(games):
            result = play_game({side: first, -side: second}, game,
                               np.random.default_rng([2026, index]),
                               opening_moves=opening_moves)
            wins[side] += result["winner"] == side
    return wins


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="YAML of experiment A")
    p.add_argument("b", help="YAML of experiment B")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", "results"))
    p.add_argument("--games", type=int, default=200, help="games per side and model pair")
    p.add_argument("--opening-moves", type=int, default=4,
                   help="random moves at the start; models are deterministic, "
                        "so without them all games would be the same")
    p.add_argument("--allow-partial", action="store_true",
                   help="compare the finished runs even if some are missing")
    args = p.parse_args()

    names, runs, missing = zip(
        *(finished_runs(c, args.output_dir) for c in (args.a, args.b))
    )
    if any(missing) and not args.allow_partial:
        p.error("complete all runs, or pass --allow-partial")
    if not all(runs):
        p.error("each experiment needs at least one finished run")

    print("\nWin rate vs fixed opponents (mean over seeds, min-max)")
    for name, group in zip(names, runs):
        table = {}
        for run in group:
            for row in read_run(Path(run.out_dir))[1]:
                key = (row["board"], row["milestone"], row["opponent"])
                table.setdefault(key, []).append(100 * row["win_rate"])
        for board, milestone in sorted({key[:2] for key in table}):
            cells = []
            for opponent in OPPONENTS:
                rates = table[board, milestone, opponent]
                cells.append(f"{opponent} {statistics.mean(rates):5.1f}% "
                             f"({min(rates):.1f}-{max(rates):.1f})")
            print(f"  {name:20} {board:>5} {milestone:>9,}  " + "  ".join(cells))

    print(f"\nDirect matches: win rate of {names[0]} (A) against {names[1]} (B)")
    rows = []
    for a in runs[0]:
        for b in runs[1]:
            if (a.board, a.gate_size) != (b.board, b.gate_size):
                continue
            board = parse_board(a.board)
            players = [load_agent(Path(r.out_dir) / "final.pkl", board, r.gate_size)[0]
                       for r in (a, b)]
            wins = head_to_head(*players, board, a.gate_size, args.games, args.opening_moves)
            rate = sum(wins.values()) / (2 * args.games)
            rows.append({"board": a.board, "seed_a": a.seed, "seed_b": b.seed,
                         "games": 2 * args.games, "a_wins_starting": wins[-1],
                         "a_wins_second": wins[1], "a_win_rate": rate})
            print(f"  {a.board:>5}  A seed {a.seed} vs B seed {b.seed}: {100 * rate:5.1f}%",
                  flush=True)

    for board in sorted({row["board"] for row in rows}):
        rates = [100 * row["a_win_rate"] for row in rows if row["board"] == board]
        print(f"  {board:>5}  mean: A {statistics.mean(rates):.1f}%  "
              f"B {100 - statistics.mean(rates):.1f}%")

    if rows:
        path = Path(args.output_dir) / f"{names[0]}_vs_{names[1]}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
