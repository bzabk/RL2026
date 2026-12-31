from pathlib import Path

import pytest

from paper_soccer.training.config import load_experiment


CONFIG_DIR = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "experiments"
)


@pytest.mark.parametrize(
    ("profile", "steps", "n_runs", "eval_games"),
    [
        ("quick", 10000, 3, 20),
        ("full", 200000, 9, 100),
        ("medium", 2000000, 9, 200),
        ("long", 5000000, 15, 200),
        ("ultra", 20000000, 15, 200),
    ],
)
def test_checkpoint_profiles(profile, steps, n_runs, eval_games):
    config = load_experiment(
        CONFIG_DIR / f"checkpoint_{profile}.yaml"
    )

    assert config.n_runs == n_runs
    assert config.training["max_env_steps"] == steps
    assert config.training["milestones"][-1] == steps
    assert config.training["eval_games"] == eval_games

    assert config.training["algo"] == "tabular_q"
    assert config.training["alpha"] == 0.1
    assert config.training["gamma"] == 0.99

    assert config.boards == ("4x4", "6x8", "8x10")


def test_unknown_training_parameter(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(
        """
name: invalid
boards: [4x4]
seeds: [0]
training:
  unknown_parameter: 123
"""
    )

    with pytest.raises(ValueError, match="Unknown training"):
        load_experiment(path)


def test_duplicate_seeds(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(
        """
name: invalid
boards: [4x4]
seeds: [0, 0]
training:
  max_env_steps: 1000
  milestones: [1000]
"""
    )

    with pytest.raises(ValueError, match="Duplicate seeds"):
        load_experiment(path)


def test_incompatible_milestones(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(
        """
name: invalid
boards: [4x4]
seeds: [0]
training:
  max_env_steps: 1000
  milestones: [500, 2000]
"""
    )

    with pytest.raises(ValueError, match="Last milestone"):
        load_experiment(path)