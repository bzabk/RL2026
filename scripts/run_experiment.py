#!/usr/bin/env python3
"""Run YAML-defined experiments locally or as individual Slurm tasks."""

import argparse
from collections import deque
import math
import multiprocessing as mp
import os
import signal
import time

# Avoid thread oversubscription when running independent agents.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(variable, "1")

from paper_soccer.training.config import load_experiment
from paper_soccer.training.experiment import (
    build_plan,
    write_snapshot,
)
from paper_soccer.training.train_config import TrainConfig
from paper_soccer.agents import (
    GPU_CAPABLE_AGENTS,
    MPS_CAPABLE_AGENTS,
)
from paper_soccer.training.devices import DEVICE_CHOICES


def _worker(config: TrainConfig) -> None:
    # The parent handles Ctrl+C and signals active workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from paper_soccer.training.runner import train

    status = train(config)

    raise SystemExit(0 if status == "done" else 3)


def run_local(
    configs: tuple[TrainConfig, ...],
    jobs: int,
) -> int:
    """Run independent training processes with bounded concurrency."""
    context = mp.get_context("spawn")

    pending = deque(enumerate(configs))
    active = {}
    exit_codes = []

    try:
        while pending or active:

            while pending and len(active) < jobs:
                index, config = pending.popleft()

                process = context.Process(
                    target=_worker,
                    args=(config,),
                    name=f"experiment-{index}",
                )

                print(
                    f"[start] task={index} "
                    f"{config.algo} "
                    f"{config.board} "
                    f"seed={config.seed}",
                    flush=True,
                )

                process.start()
                active[index] = process

            for index, process in list(active.items()):
                if process.is_alive():
                    continue

                process.join()
                code = process.exitcode

                exit_codes.append(code)

                print(
                    f"[finish] task={index}, exit_code={code}",
                    flush=True,
                )

                process.close()
                del active[index]

            if active:
                time.sleep(0.1)

    except KeyboardInterrupt:
        print(
            "\nStopping active training processes...",
            flush=True,
        )

        for process in active.values():
            if process.is_alive():
                process.terminate()

        for process in active.values():
            process.join()
            process.close()

        return 130

    if any(code not in (0, 3) for code in exit_codes):
        return 1

    if 3 in exit_codes:
        return 3

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "config",
        help="Path to YAML experiment configuration",
    )

    parser.add_argument(
        "--output-dir",
        default=os.environ.get("OUTPUT_DIR", "results"),
        help="Root directory for experiment outputs",
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of parallel local training processes",
    )

    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="cpu",
        help="Training device (default: cpu)",
    )

    parser.add_argument(
        "--time-limit-min",
        type=float,
        default=0.0,
        help="Time limit per training run in minutes",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not resume partially completed runs",
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--task-id",
        type=int,
        help="Execute one zero-based task index",
    )

    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all planned tasks without training",
    )

    mode.add_argument(
        "--count",
        action="store_true",
        help="Print only the number of tasks",
    )

    mode.add_argument(
        "--print-output-dir",
        action="store_true",
        help="Print the resolved experiment directory",
    )

    mode.add_argument(
        "--snapshot",
        help="Save a self-contained experiment configuration",
    )
    mode.add_argument(
        "--gpu-capable",
        action="store_true",
        help="Report whether the algorithm supports GPU execution",
    )

    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be positive")

    if (
        not math.isfinite(args.time_limit_min)
        or args.time_limit_min < 0
    ):
        parser.error("--time-limit-min must be non-negative")

    experiment = load_experiment(args.config)

    plan = build_plan(
        experiment,
        output_dir=args.output_dir,
        time_limit_min=args.time_limit_min,
        resume=not args.no_resume,
        device=args.device,
    )

    if args.gpu_capable:
        capable = all(
            run.algo in GPU_CAPABLE_AGENTS
            for run in plan.runs
        )

        print("true" if capable else "false")
        return 0

    if args.snapshot is not None:
        write_snapshot(
            experiment,
            plan,
            args.snapshot,
        )

        print(f"Snapshot saved: {args.snapshot}")
        return 0

    if args.count:
        print(plan.n_runs)
        return 0

    if args.print_output_dir:
        print(plan.directory)
        return 0

    if args.dry_run:
        print(f"Experiment: {plan.name}")
        print(f"Config hash: {plan.config_hash}")
        print(f"Device: {args.device}")
        print(f"Output directory: {plan.directory}")
        print(f"Total runs: {plan.n_runs}")

        for index, config in enumerate(plan.runs):
            print(
                f"[{index:02d}] "
                f"{config.algo} "
                f"board={config.board} "
                f"seed={config.seed} "
                f"steps={config.max_env_steps}"
            )

        return 0

    if args.device == "cuda" and any(
        run.algo not in GPU_CAPABLE_AGENTS
        for run in plan.runs
    ):
        parser.error("Configured algorithm does not support CUDA")

    if args.device == "mps" and any(
        run.algo not in MPS_CAPABLE_AGENTS
        for run in plan.runs
    ):
        parser.error("Configured algorithm does not support MPS")

    if (
        args.device != "cpu"
        and args.jobs > 1
        and args.task_id is None
    ):
        parser.error("Use --jobs 1 for accelerator execution")

    if args.task_id is not None:
        if not 0 <= args.task_id < plan.n_runs:
            parser.error(
                f"Invalid task ID. "
                f"Expected 0-{plan.n_runs - 1}"
            )

        from paper_soccer.training.runner import train

        status = train(plan.runs[args.task_id])

        return 0 if status == "done" else 3

    print(f"Experiment: {plan.name}")
    print(f"Output directory: {plan.directory}")
    print(f"Total runs: {plan.n_runs}")
    print(f"Parallel jobs: {args.jobs}", flush=True)

    return run_local(plan.runs, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())