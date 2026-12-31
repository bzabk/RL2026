import csv
import json
from dataclasses import asdict

import pytest

from paper_soccer.evaluation.results import (
    load_data,
    summarize,
)
from paper_soccer.training.train_config import TrainConfig


def write_run(root, algo, seed=0, extra=None):

    cfg = TrainConfig(
        algo=algo,
        board="4x4",
        seed=seed,
        max_env_steps=100,
        milestones=(50, 100),
        eval_games=2,
        extra=extra or {},
    )

    folder = root / f"{algo}_4x4_s{seed}"
    folder.mkdir(parents=True)

    (folder / "config.json").write_text(
        json.dumps(asdict(cfg))
    )

    (folder / "done.json").write_text(
        json.dumps({"env_steps": 102})
    )

    rows = []

    for step in (52, 102):

        for opponent in ("random", "greedy"):

            for side in (-1, 1):

                rows.append({
                    "algo": algo,
                    "board": "4x4",
                    "seed": seed,
                    "env_steps": step,
                    "decisions": step // 2,
                    "train_wall_s": step / 10,
                    "n_states": (
                        step * 2
                        if algo == "tabular_q"
                        else ""
                    ),
                    "opponent": opponent,
                    "side": side,
                    "games": 2,
                    "opening_moves": cfg.eval_opening_moves,
                    "wins": 1,
                })

    with (folder / "eval.csv").open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def test_tabular_results(tmp_path):

    write_run(tmp_path, "tabular_q")

    rows, cfg, missing = load_data(
        tmp_path,
        [0],
        boards=["4x4"],
    )

    summary = summarize(rows)

    result = summary[("4x4", 100, "random")]

    assert result["mean_win_rate"] == 0.5
    assert result["mean_n_states"] == 204
    assert not missing


def test_non_tabular_results(tmp_path):

    write_run(tmp_path, "dummy_agent")

    rows, cfg, missing = load_data(
        tmp_path,
        [0],
        algo="dummy_agent",
        boards=["4x4"],
    )

    summary = summarize(rows)

    result = summary[("4x4", 100, "random")]

    assert result["mean_win_rate"] == 0.5
    assert result["mean_n_states"] is None
    assert result["mean_decisions"] == 51

    assert cfg["algo"] == "dummy_agent"
    assert not missing


def test_different_extra_parameters_are_rejected(tmp_path):

    write_run(
        tmp_path,
        "dummy_agent",
        seed=0,
        extra={"batch_size": 32},
    )

    write_run(
        tmp_path,
        "dummy_agent",
        seed=1,
        extra={"batch_size": 64},
    )

    with pytest.raises(
        ValueError,
        match="different experimental configurations",
    ):
        load_data(
            tmp_path,
            [0, 1],
            algo="dummy_agent",
            boards=["4x4"],
        )


def test_missing_runs_require_explicit_permission(tmp_path):

    write_run(tmp_path, "tabular_q")

    with pytest.raises(ValueError, match="allow-partial"):
        load_data(
            tmp_path,
            [0, 1],
            boards=["4x4"],
        )

    rows, _, missing = load_data(
        tmp_path,
        [0, 1],
        allow_partial=True,
        boards=["4x4"],
    )

    assert rows
    assert missing == ["tabular_q_4x4_s1"]