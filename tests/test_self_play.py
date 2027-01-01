"""Self-play pool, its integration with the runner and experiment comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from paper_soccer.agents import AGENTS, SELF_PLAY_CAPABLE_AGENTS, make_agent
from paper_soccer.evaluation.results import load_data
from paper_soccer.game import PaperSoccerGame
from paper_soccer.opponents import RandomOpponent
from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import build_plan
from paper_soccer.training.run_state import experiment_parameters
from paper_soccer.training.runner import train
from paper_soccer.training.self_play import SelfPlayParams, SelfPlayPool
from paper_soccer.training.train_config import TrainConfig
from paper_soccer.utils.io import load_pickle

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"hidden": [32], "batch_size": 16, "learning_starts": 50, "target_update": 20}
POOL = {"start_frac": 0.2, "snapshot_every": 150, "pool_size": 3}


def config(out, algo="double_dqn", **kwargs):
    return TrainConfig(**{**dict(
        algo=algo, alpha=1e-3, seed=5, out_dir=str(out), max_env_steps=1500,
        milestones=(1500,), eval_games=3, log_every=20, extra=SMALL, self_play=POOL,
    ), **kwargs})


def test_snapshot_is_frozen_while_the_agent_keeps_learning():
    agent = make_agent(config("unused"))
    game, rng = PaperSoccerGame(4, 4), np.random.default_rng(0)
    snapshot = agent.snapshot()
    before = agent.q_values(game)
    assert np.array_equal(snapshot.q_values(game), before)
    while agent.gradient_updates < 50:
        agent.train_episode(game, RandomOpponent(), 1, rng, 0.5)
    game.reset()
    assert np.array_equal(snapshot.q_values(game), before)
    assert not np.array_equal(agent.q_values(game), before)


def test_pool_schedule_and_opponents():
    agent = make_agent(config("unused"))
    pool = SelfPlayPool(SelfPlayParams(frac=0.5, start_frac=0.1, snapshot_every=100,
                                       pool_size=2), agent, 1000)
    rng = np.random.default_rng(0)
    sizes = []
    for steps in (0, 99, 100, 150, 205, 310):
        agent.env_steps = steps
        pool.update(agent)
        sizes.append(len(pool.policies))
        if steps < 100:
            assert pool.draw(rng) is None
    assert sizes == [0, 0, 1, 1, 2, 2]

    share = np.mean([pool.draw(rng) is not None for _ in range(2000)])
    assert share == pytest.approx(0.5, abs=0.05)

    opponent = next(o for o in iter(lambda: pool.draw(rng), 0) if o is not None)
    game = PaperSoccerGame(4, 4)
    while not game.done:
        action = opponent.act(game, rng, deterministic=False)
        assert action in game.legal_actions()
        game.step(action)


def test_listed_opponents_replace_the_default_ones():
    agent = make_agent(config("unused"))
    weights = {"minimax2": 3, "greedy": 1}
    pool = SelfPlayPool(SelfPlayParams(frac=0.5, start_frac=0.1, opponents=weights),
                        agent, 1000)
    rng = np.random.default_rng(0)
    assert pool.draw(rng) is None  # start phase: default opponents

    agent.env_steps = 100
    pool.update(agent)
    names = [pool.draw(rng).name for _ in range(4000)]
    share = {name: names.count(name) / len(names) for name in set(names)}
    assert share == pytest.approx(
        {"snapshot": 0.5, "minimax2": 0.375, "greedy": 0.125}, abs=0.03)


@pytest.mark.parametrize("algo, opponents", [
    ("double_dqn", {}),
    ("double_dqn", {"random": 1, "minimax2": 1}),
    ("dyna_double_dqn", {}),
])
def test_interrupted_self_play_resumes_identically(algo, opponents, tmp_path):
    self_play = {**POOL, "opponents": opponents}
    assert train(config(tmp_path / "a", algo, self_play=self_play)) == "done"
    assert train(config(tmp_path / "b", algo, self_play=self_play,
                        stop_after_episodes=60)) == "stopped"
    interrupted = load_pickle(tmp_path / "b" / "ckpt.pkl")
    assert interrupted["self_play"]["policies"]
    assert train(config(tmp_path / "b", algo, self_play=self_play, resume=True)) == "done"

    a, b = (load_pickle(tmp_path / n / "ckpt.pkl") for n in "ab")
    assert np.array_equal(a["agent"]["online"], b["agent"]["online"])
    assert a["rng_state"] == b["rng_state"]
    assert len(a["self_play"]["policies"]) == 3
    for first, second in zip(a["self_play"]["policies"], b["self_play"]["policies"]):
        assert np.array_equal(first.online.params, second.online.params)


def test_existing_experiments_keep_their_configuration(tmp_path):
    assert "self_play" not in experiment_parameters(TrainConfig())
    assert train(config(tmp_path / "run", stop_after_episodes=5)) == "stopped"
    with pytest.raises(SystemExit, match="self_play"):
        train(config(tmp_path / "run", self_play={}, resume=True))


def test_invalid_settings_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported self_play"):
        SelfPlayParams.from_config({"fraction": 0.5})
    with pytest.raises(ValueError, match="pool_size"):
        SelfPlayParams(pool_size=0)
    for opponents in ({"minimax0": 1}, {"human": 1}, {"greedy": 0}, ["greedy"]):
        with pytest.raises(ValueError, match="opponents"):
            SelfPlayParams(opponents=opponents)
    with pytest.raises(ValueError, match="does not support self-play"):
        train(config(tmp_path / "run", algo="tabular_q", extra={}))


@pytest.mark.parametrize("algo", sorted(AGENTS))
def test_declared_self_play_support_matches_the_agent(algo):
    agent = make_agent(TrainConfig(algo=algo, alpha=1e-3))
    assert hasattr(agent, "snapshot") == (algo in SELF_PLAY_CAPABLE_AGENTS)


def test_unsupported_self_play_fails_while_planning(tmp_path):
    path = tmp_path / "experiment.yaml"
    training = {"algo": "tabular_q", "max_env_steps": 400, "milestones": [400]}
    data = {"name": "tabular", "boards": ["4x4"], "seeds": [0], "training": training}

    path.write_text(yaml.safe_dump(data))
    assert build_plan(load_experiment(path), tmp_path).n_runs == 1

    training["self_play"] = POOL
    path.write_text(yaml.safe_dump(data))
    result = subprocess.run(
        [sys.executable, "scripts/run_experiment.py", str(path), "--dry-run"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "tabular_q does not support self-play" in result.stderr


def test_runs_with_and_without_self_play_are_not_aggregated(tmp_path):
    common = dict(max_env_steps=400, milestones=(400,))

    def run(seed, **kwargs):
        out = tmp_path / f"double_dqn_4x4_s{seed}"
        assert train(config(out, seed=seed, **common, **kwargs)) == "done"

    run(0)
    run(1)
    run(2, self_play={})
    load_data(tmp_path, [0, 1], algo="double_dqn", boards=["4x4"])
    with pytest.raises(ValueError, match="different experimental configurations"):
        load_data(tmp_path, [0, 2], algo="double_dqn", boards=["4x4"])

    # Runs created before self-play existed have no such key.
    path = tmp_path / "double_dqn_4x4_s2" / "config.json"
    old = json.loads(path.read_text())
    del old["self_play"]
    path.write_text(json.dumps(old))
    run(3, self_play={})
    load_data(tmp_path, [2, 3], algo="double_dqn", boards=["4x4"])


def test_compare_experiments(tmp_path):
    paths = []
    for name, self_play in (("fixed", {}), ("selfplay", POOL)):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump({
            "name": name, "boards": ["4x4"], "seeds": [0, 1],
            "training": {"algo": "double_dqn", "alpha": 1e-3, "max_env_steps": 400,
                         "milestones": [400], "eval_games": 2, "extra": SMALL,
                         "self_play": self_play},
        }))
        for run in build_plan(load_experiment(path), tmp_path / "out").runs:
            assert train(run) == "done"
        paths.append(str(path))

    # Both scripts look where run_experiment.py writes, also on Eden.
    environment = {**os.environ, "OUTPUT_DIR": str(tmp_path / "out")}
    progress = subprocess.run(
        [sys.executable, "scripts/show_progress.py", *paths],
        cwd=ROOT, capture_output=True, text=True, env=environment,
    )
    assert progress.returncode == 0, progress.stderr
    assert progress.stdout.count("done") == 1 + 4  # header and four runs

    def compare(*options):
        return subprocess.run(
            [sys.executable, "scripts/compare_experiments.py", *paths,
             "--games", "3", *options],
            cwd=ROOT, capture_output=True, text=True, env=environment,
        )

    result = compare()
    assert result.returncode == 0, result.stderr
    assert "mean: A" in result.stdout
    rows = (tmp_path / "out" / "fixed_vs_selfplay.csv").read_text().splitlines()
    assert len(rows) == 1 + 4

    # An unfinished run is accepted only on request.
    (build_plan(load_experiment(paths[1]), tmp_path / "out").directory
     / "double_dqn_4x4_s1" / "done.json").unlink()
    result = compare()
    assert result.returncode != 0
    assert "--allow-partial" in result.stderr
    assert "double_dqn_4x4_s1" in result.stdout
    result = compare("--allow-partial")
    assert result.returncode == 0, result.stderr
    rows = (tmp_path / "out" / "fixed_vs_selfplay.csv").read_text().splitlines()
    assert len(rows) == 1 + 2
