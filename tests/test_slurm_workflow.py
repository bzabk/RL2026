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
    assert "Device: cpu" in result.stdout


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

def test_gpu_profile_dry_run():
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "00:15:00",
            str(CONFIG),
            "--profile",
            "gpu",
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr

    assert "Profile: gpu" in result.stdout
    assert "Array: 0-2%1" in result.stdout
    assert "CPUs per task: 4" in result.stdout
    assert "Memory per task: 16G" in result.stdout
    assert "GPUs per task: 1" in result.stdout
    assert "not GPU-capable" in result.stdout
    assert "Device: cuda" in result.stdout


def test_gpu_profile_overrides():
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "00:15:00",
            str(CONFIG),
            "--profile",
            "gpu",
            "--cpus",
            "8",
            "--mem",
            "32G",
            "--max-parallel",
            "2",
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr

    assert "Array: 0-2%2" in result.stdout
    assert "CPUs per task: 8" in result.stdout
    assert "Memory per task: 32G" in result.stdout


def test_gpu_submission_rejects_cpu_only_agent():
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "00:15:00",
            str(CONFIG),
            "--profile",
            "gpu",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "does not support GPU execution" in result.stderr

def test_gpu_profile_argument_order():
    result = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "00:15:00",
            str(CONFIG),
            "--dry-run",
            "--profile",
            "gpu",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "Array: 0-2%1" in result.stdout
    assert "CPUs per task: 4" in result.stdout
    assert "Memory per task: 16G" in result.stdout
    assert "GPUs per task: 1" in result.stdout