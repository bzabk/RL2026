"""Run directory management and protection against concurrent training."""

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..utils.io import write_json_atomic

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

if TYPE_CHECKING:
    from .train_config import TrainConfig


# These fields may change between attempts without changing
# the underlying training experiment.
RUNTIME_FIELDS = {
    "out_dir",
    "device",
    "resume",
    "time_limit_min",
    "stop_after_episodes",
}


def _try_lock(file) -> None:
    """Take an exclusive lock or raise OSError if it is already held."""
    if fcntl is not None:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)


def _unlock(file) -> None:
    if fcntl is not None:
        fcntl.flock(file.fileno(), fcntl.LOCK_UN)
    else:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def run_lock(out: Path):
    """Allow only one training process per run directory."""
    out.mkdir(parents=True, exist_ok=True)

    lock_path = out / ".run.lock"

    with lock_path.open("a+b") as lock:
        try:
            _try_lock(lock)
        except (BlockingIOError, PermissionError):
            raise SystemExit(
                f"Run is already locked: {out}"
            ) from None

        try:
            yield
        finally:
            _unlock(lock)


def experiment_parameters(cfg: "TrainConfig") -> dict:
    """Return JSON-compatible experiment parameters."""
    data = asdict(cfg)

    parameters = {
        key: value
        for key, value in data.items()
        if key not in RUNTIME_FIELDS
    }

    # Keep hashes and configurations of runs without self-play unchanged.
    if not parameters["self_play"]:
        del parameters["self_play"]

    return json.loads(
        json.dumps(parameters, allow_nan=False)
    )


def prepare_run(
    out: Path,
    cfg: "TrainConfig",
    git_rev: str,
) -> None:
    """Create or validate the immutable run configuration."""
    config_path = out / "config.json"
    expected = experiment_parameters(cfg)

    if config_path.exists():
        saved = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        mismatches = {
            key: {
                "saved": saved.get(key),
                "requested": value,
            }
            for key, value in expected.items()
            if key not in saved or saved[key] != value
        }

        if saved.get("self_play") and not cfg.self_play:
            mismatches["self_play"] = {
                "saved": saved["self_play"],
                "requested": {},
            }

        if mismatches:
            details = json.dumps(
                mismatches,
                indent=2,
                ensure_ascii=False,
            )

            raise SystemExit(
                f"Incompatible run configuration: {out}\n"
                f"{details}\n"
                "Use a different output directory."
            )

    else:
        existing = [
            path.name
            for path in out.iterdir()
            if path.name != ".run.lock"
        ]

        if existing:
            raise SystemExit(
                f"Run directory contains files but no "
                f"config.json: {out}"
            )

        write_json_atomic(
            {
                **asdict(cfg),
                "git_rev": git_rev,
            },
            config_path,
        )

    if (out / "done.json").exists():
        required = (
            "ckpt.pkl",
            "final.pkl",
            "train.csv",
            "eval.csv",
        )

        missing = [
            filename
            for filename in required
            if not (out / filename).is_file()
        ]

        if missing:
            raise SystemExit(
                f"Incomplete completed run: {out}. "
                f"Missing files: {missing}"
            )