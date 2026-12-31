from pathlib import Path
import subprocess

import pytest

from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import (
    build_plan,
    write_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]

CONFIG = (
    ROOT
    / "configs"
    / "experiments"
    / "checkpoint_quick.yaml"
)

SUBMIT = ROOT / "cluster" / "submit.sh"


def test_snapshot_preserves_experiment(tmp_path):
    experiment = load_experiment(CONFIG)

    original = build_plan(
        experiment,
        output_dir=tmp_path,
    )

    snapshot = tmp_path / "snapshot.yaml"

    write_snapshot(
        experiment,
        original,
        snapshot,
    )

    recovered = build_plan(
        load_experiment(snapshot),
        output_dir=tmp_path,
    )

    assert recovered.config_hash == original.config_hash
    assert recovered.directory == original.directory
    assert recovered.runs == original.runs


def test_snapshot_cannot_be_overwritten(tmp_path):
    experiment = load_experiment(CONFIG)
    plan = build_plan(experiment, tmp_path)

    snapshot = tmp_path / "snapshot.yaml"

    write_snapshot(experiment, plan, snapshot)

    with pytest.raises(FileExistsError):
        write_snapshot(experiment, plan, snapshot)


def test_slurm_dry_run():
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "00:15:00",
            str(CONFIG),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "Array: 0-2%2" in result.stdout
    assert "GPUs per task: 0" in result.stdout
    assert "Training time limit: 13 minutes" in result.stdout


def test_slurm_invalid_time():
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "00:00:30",
            str(CONFIG),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "at least two minutes" in result.stderr