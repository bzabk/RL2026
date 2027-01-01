"""Minimax opponent and the evaluation of finished models against it."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from paper_soccer.evaluation.arena import evaluate_vs
from paper_soccer.evaluation.loading import load_player
from paper_soccer.game import PaperSoccerGame
from paper_soccer.opponents import GreedyOpponent, MinimaxOpponent, make_opponent
from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import build_plan
from paper_soccer.training.runner import train

ROOT = Path(__file__).resolve().parents[1]


def positions(board, games, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(games):
        game = PaperSoccerGame(*board)
        while not game.done:
            yield game
            game.step(int(rng.choice(game.legal_actions())))


def outcome(game, depth):
    """Plain minimax from player +1's perspective: no pruning, no sign changes."""
    if game.done:
        return game.winner * (1000 + depth + 1)
    if depth == 0:
        player = game.current_player
        return player * (0.5 - abs(game.cur_pos[0] - game.goal_row(player)))
    values = []
    for action in game.legal_actions():
        child, _, _ = game.peek(int(action))
        values.append(outcome(child, depth - 1))
    return max(values) if game.current_player == 1 else min(values)


@pytest.mark.parametrize("board, games, depth", [((4, 4), 12, 3), ((8, 10), 2, 3), ((4, 4), 3, 4)])
def test_pruned_search_plays_an_optimal_move_of_full_minimax(board, games, depth):
    rng, opponent = np.random.default_rng(1), MinimaxOpponent(depth)
    for game in positions(board, games):
        before = game.state_key()
        action = opponent.act(game, rng)
        assert game.state_key() == before
        child, _, _ = game.peek(action)
        assert outcome(child, depth - 1) == outcome(game, depth)


def test_deeper_search_and_greedy():
    def rate(a, b, games):
        rows = evaluate_vs(a, b, (6, 8), games, seed=0, opening_moves=2)
        return np.mean([row["win_rate"] for row in rows])

    assert rate(MinimaxOpponent(4), MinimaxOpponent(1), 30) > 0.7
    assert rate(MinimaxOpponent(5), GreedyOpponent(), 30) > 0.6


def test_names():
    assert make_opponent("minimax6").depth == 6
    assert load_player("minimax4", (4, 4))[1] == "Minimax4"
    for name in ("minimax", "minimax0", "minimax-1", "other"):
        with pytest.raises(ValueError):
            make_opponent(name)


def test_evaluate_models(tmp_path):
    config = tmp_path / "small.yaml"
    config.write_text(yaml.safe_dump({
        "name": "small", "boards": ["4x4"], "seeds": [0, 1],
        "training": {"algo": "tabular_q", "max_env_steps": 400, "milestones": [400],
                     "eval_games": 2},
    }))
    runs = build_plan(load_experiment(config), tmp_path / "out").runs

    def evaluate(*options):
        return subprocess.run(
            [sys.executable, "scripts/evaluate_models.py", str(config), "--games", "2",
             "--opponents", "greedy", "minimax2", "--jobs", "2", *options],
            cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "OUTPUT_DIR": str(tmp_path / "out")},
        )

    train(runs[0])
    result = evaluate()
    assert result.returncode != 0 and "--allow-partial" in result.stderr

    train(runs[1])
    result = evaluate()
    assert result.returncode == 0, result.stderr
    rows = (tmp_path / "out" / "model_evaluation.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 2
