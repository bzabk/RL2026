import csv

import pytest

from paper_soccer.training.runner import TrainConfig, train
from paper_soccer.utils.io import (
    load_pickle,
    save_pickle_atomic,
)


def make_config(out, **kwargs):
    config = {
        "algo": "tabular_q",
        "board": "4x4",
        "seed": 3,
        "out_dir": str(out),
        "max_env_steps": 6000,
        "milestones": (2000, 4000, 6000),
        "eval_games": 10,
        "log_every": 20,
    }

    config.update(kwargs)

    return TrainConfig(**config)


def read_metrics(path):
    with path.open(newline="") as file:
        return [
            {
                key: value
                for key, value in row.items()
                if key not in {"wall_s", "train_wall_s"}
            }
            for row in csv.DictReader(file)
        ]


def test_resume_recovers_consistent_csv_logs(tmp_path):
    straight = tmp_path / "straight"
    resumed = tmp_path / "resumed"

    assert train(make_config(straight)) == "done"

    assert train(
        make_config(
            resumed,
            stop_after_episodes=47,
        )
    ) == "stopped"

    # Simulate writes that were not committed to a checkpoint.
    for filename in ("train.csv", "eval.csv", "metrics.csv"):
        with (resumed / filename).open("a") as file:
            file.write("uncommitted,invalid,row\n")

    assert train(
        make_config(resumed, resume=True)
    ) == "done"

    for filename in ("train.csv", "eval.csv", "metrics.csv"):
        assert read_metrics(
            straight / filename
        ) == read_metrics(
            resumed / filename
        )


def test_truncated_csv_is_rejected(tmp_path):
    out = tmp_path / "run"

    assert train(
        make_config(out, stop_after_episodes=10)
    ) == "stopped"

    # Simulate accidental data loss.
    (out / "train.csv").write_text("")

    with pytest.raises(
        ValueError,
        match="shorter than its checkpoint",
    ):
        train(make_config(out, resume=True))


def test_legacy_checkpoint_is_rejected(tmp_path):
    out = tmp_path / "run"

    assert train(
        make_config(out, stop_after_episodes=10)
    ) == "stopped"

    checkpoint_path = out / "ckpt.pkl"
    checkpoint = load_pickle(checkpoint_path)

    checkpoint.pop("log_offsets")

    save_pickle_atomic(
        checkpoint,
        checkpoint_path,
    )

    with pytest.raises(
        SystemExit,
        match="Legacy checkpoint",
    ):
        train(make_config(out, resume=True))