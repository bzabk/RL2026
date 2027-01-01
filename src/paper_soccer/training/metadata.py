"""Reproducibility metadata for training attempts."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

from ..utils.io import write_json_atomic

try:
    import resource
except ImportError:  # Windows
    resource = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _git_dirty() -> bool | None:
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )

        return bool(output.strip())

    except (OSError, subprocess.SubprocessError):
        return None


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")

    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass

    return platform.processor() or platform.machine()


def _peak_rss_mib() -> float | None:
    if resource is None:
        return None

    rss = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    if sys.platform == "darwin":
        return round(rss / (1024 ** 2), 2)

    return round(rss / 1024, 2)


class RunMetadata:
    """Track every actual training attempt in a run directory."""

    def __init__(
        self,
        out: Path,
        git_rev: str,
        requested_device: str = "cpu",
    ):
        self.path = out / "meta.json"
        self.started = time.monotonic()

        if self.path.exists():
            self.data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        else:
            self.data = {
                "schema_version": 1,
                "attempts": [],
            }

        attempts = self.data["attempts"]

        # A previous attempt may have been killed before
        # its metadata could be finalized.
        for attempt in attempts:
            if attempt["status"] == "running":
                attempt["status"] = "interrupted"

        on_slurm = bool(os.environ.get("SLURM_JOB_ID"))

        self.attempt = {
            "attempt": len(attempts) + 1,
            "status": "running",
            "device_requested": requested_device,
            "device": None,
            "started_at": _utc_now(),
            "git_commit": git_rev,
            "git_dirty": _git_dirty(),
            "python": platform.python_version(),
            "versions": {
                package: _package_version(package)
                for package in (
                    "paper-soccer-rl",
                    "numpy",
                    "pyyaml",
                    "torch",
                )
            },
            "system": platform.system(),
            "architecture": platform.machine(),
            "cpu_model": _cpu_model(),
            "execution": "slurm" if on_slurm else "local",
            "node": socket.gethostname() if on_slurm else None,
            "slurm": {
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "array_job_id": os.environ.get(
                    "SLURM_ARRAY_JOB_ID"
                ),
                "array_task_id": os.environ.get(
                    "SLURM_ARRAY_TASK_ID"
                ),
                "cpus_per_task": os.environ.get(
                    "SLURM_CPUS_PER_TASK"
                ),
                "job_gpus": os.environ.get(
                    "SLURM_JOB_GPUS"
                ),
            },
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            ),
        }

        attempts.append(self.attempt)

        self._save()

    def _save(self) -> None:
        write_json_atomic(self.data, self.path)

    def set_device(self, device: str) -> None:
        self.attempt["device"] = device
        self._save()

    def finish(
        self,
        status: str,
        error_type: str | None = None,
    ) -> None:
        self.attempt.update(
            {
                "status": status,
                "finished_at": _utc_now(),
                "duration_s": round(
                    time.monotonic() - self.started,
                    3,
                ),
                "process_peak_rss_mib": _peak_rss_mib(),
            }
        )

        if error_type is not None:
            self.attempt["error_type"] = error_type

        self._save()