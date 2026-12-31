import json

import pytest

from paper_soccer.training.runner import TrainConfig, train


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


def read_metadata(out):
    return json.loads(
        (out / "meta.json").read_text()
    )


def test_metadata_created_for_completed_run(tmp_path):
    out = tmp_path / "run"

    assert train(make_config(out)) == "done"

    metadata = read_metadata(out)
    attempts = metadata["attempts"]

    assert len(attempts) == 1

    attempt = attempts[0]

    assert attempt["status"] == "done"
    assert attempt["device_requested"] == "cpu"
    assert attempt["device"] == "cpu"
    assert attempt["duration_s"] >= 0
    assert attempt["process_peak_rss_mib"] > 0
    assert attempt["versions"]["numpy"] is not None
    assert attempt["git_commit"]


def test_metadata_preserves_resume_history(tmp_path):
    out = tmp_path / "run"

    assert train(
        make_config(out, stop_after_episodes=5)
    ) == "stopped"

    assert train(
        make_config(out, resume=True)
    ) == "done"

    attempts = read_metadata(out)["attempts"]

    assert len(attempts) == 2

    assert [
        attempt["status"]
        for attempt in attempts
    ] == ["stopped", "done"]


def test_completed_run_does_not_add_attempt(tmp_path):
    out = tmp_path / "run"

    assert train(make_config(out)) == "done"

    original = read_metadata(out)

    assert train(
        make_config(out, resume=True)
    ) == "done"

    assert read_metadata(out) == original


def test_failed_attempt_is_recorded(tmp_path):
    out = tmp_path / "run"

    with pytest.raises(ValueError):
        train(
            make_config(out, algo="unknown_agent")
        )

    attempts = read_metadata(out)["attempts"]

    assert len(attempts) == 1
    assert attempts[0]["status"] == "failed"
    assert attempts[0]["error_type"] == "ValueError"