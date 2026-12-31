from dataclasses import replace
from pathlib import Path
import subprocess
import sys

from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import build_plan


ROOT = Path(__file__).resolve().parents[1]

CONFIG = (
    ROOT
    / "configs"
    / "experiments"
    / "checkpoint_quick.yaml"
)

SCRIPT = ROOT / "scripts" / "run_experiment.py"


def test_plan_expansion(tmp_path):
    experiment = load_experiment(CONFIG)

    plan = build_plan(
        experiment,
        output_dir=tmp_path,
    )

    assert plan.n_runs == 3

    assert [
        (run.board, run.seed)
        for run in plan.runs
    ] == [
        ("4x4", 0),
        ("6x8", 0),
        ("8x10", 0),
    ]

    assert len({
        run.out_dir for run in plan.runs
    }) == plan.n_runs

    assert all(
        run.resume for run in plan.runs
    )


def test_different_parameters_produce_different_hash(tmp_path):
    experiment = load_experiment(CONFIG)

    changed = replace(
        experiment,
        training={
            **experiment.training,
            "alpha": 0.01,
        },
    )

    original = build_plan(experiment, tmp_path)
    modified = build_plan(changed, tmp_path)

    assert original.config_hash != modified.config_hash
    assert original.directory != modified.directory


def test_runtime_settings_do_not_change_hash(tmp_path):
    experiment = load_experiment(CONFIG)

    original = build_plan(experiment, tmp_path)

    modified = build_plan(
        experiment,
        tmp_path,
        time_limit_min=30,
        resume=False,
    )

    assert original.config_hash == modified.config_hash


def test_additional_seeds_reuse_experiment_directory(tmp_path):
    experiment = load_experiment(CONFIG)

    extended = replace(
        experiment,
        seeds=(0, 1, 2),
    )

    original = build_plan(experiment, tmp_path)
    modified = build_plan(extended, tmp_path)

    assert original.directory == modified.directory
    assert modified.n_runs == 9


def test_parallel_runner(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(CONFIG),
            "--output-dir",
            str(tmp_path),
            "--jobs",
            "2",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr

    experiment = load_experiment(CONFIG)
    plan = build_plan(experiment, tmp_path)

    for run in plan.runs:
        assert (
            Path(run.out_dir) / "done.json"
        ).is_file()


def test_device_does_not_change_config_hash(tmp_path):
    experiment = load_experiment(CONFIG)

    cpu = build_plan(
        experiment,
        tmp_path,
        device="cpu",
    )

    gpu = build_plan(
        experiment,
        tmp_path,
        device="cuda",
    )

    assert cpu.config_hash == gpu.config_hash
    assert cpu.directory == gpu.directory

    assert all(
        run.device == "cuda"
        for run in gpu.runs
    )
