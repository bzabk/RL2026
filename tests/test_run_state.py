import json

import pytest

from paper_soccer.training.runner import TrainConfig, train
from paper_soccer.training.run_state import run_lock


def make_config(out, **kwargs):
    config = {
        "algo": "tabular_q",
        "board": "4x4",
        "seed": 0,
        "out_dir": str(out),
        "max_env_steps": 1000,
        "milestones": (500, 1000),
        "eval_games": 5,
        "log_every": 20,
    }

    config.update(kwargs)

    return TrainConfig(**config)


def test_completed_run_rejects_different_config(tmp_path):
    out = tmp_path / "run"

    assert train(make_config(out)) == "done"

    with pytest.raises(SystemExit, match="Incompatible"):
        train(
            make_config(
                out,
                alpha=0.01,
                resume=True,
            )
        )


def test_resume_rejects_different_config(tmp_path):
    out = tmp_path / "run"

    assert train(
        make_config(out, stop_after_episodes=5)
    ) == "stopped"

    with pytest.raises(SystemExit, match="Incompatible"):
        train(
            make_config(
                out,
                gamma=0.8,
                resume=True,
            )
        )


def test_resume_preserves_original_config(tmp_path):
    out = tmp_path / "run"

    assert train(
        make_config(out, stop_after_episodes=5)
    ) == "stopped"

    config_path = out / "config.json"
    original = json.loads(config_path.read_text())

    assert train(
        make_config(out, resume=True)
    ) == "done"

    current = json.loads(config_path.read_text())

    assert original == current


def test_concurrent_run_is_rejected(tmp_path):
    out = tmp_path / "run"

    with run_lock(out):
        with pytest.raises(
            SystemExit,
            match="already locked",
        ):
            train(make_config(out))


def test_lock_is_released(tmp_path):
    out = tmp_path / "run"

    with run_lock(out):
        pass

    with run_lock(out):
        pass


def test_completed_run_requires_artifacts(tmp_path):
    out = tmp_path / "run"

    assert train(make_config(out)) == "done"

    (out / "final.pkl").unlink()

    with pytest.raises(
        SystemExit,
        match="Incomplete completed run",
    ):
        train(make_config(out, resume=True))


def test_existing_files_without_config_are_rejected(tmp_path):
    out = tmp_path / "run"
    out.mkdir()

    (out / "train.csv").write_text("existing data")

    with pytest.raises(
        SystemExit,
        match="no config.json",
    ):
        train(make_config(out, resume=True))