"""Shared experiment configuration for local and Slurm execution."""

from dataclasses import dataclass, fields
from pathlib import Path
import re

import yaml

from .self_play import SelfPlayParams
from .train_config import TrainConfig


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    boards: tuple[str, ...]
    seeds: tuple[int, ...]
    training: dict

    @property
    def n_runs(self) -> int:
        return len(self.boards) * len(self.seeds)


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")

    return data


def load_experiment(path: str | Path) -> ExperimentConfig:
    path = Path(path).resolve()
    data = _read_yaml(path)

    base = {}

    if "base" in data:
        base_path = path.parent / data["base"]
        base = _read_yaml(base_path)

    allowed_keys = {
        "base",
        "name",
        "boards",
        "seeds",
        "training",
    }

    unknown = (base.keys() | data.keys()) - allowed_keys

    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")

    merged = {**base, **data}

    training = {
        **base.get("training", {}),
        **data.get("training", {}),
    }

    reserved_fields = {
        "board",
        "seed",
        "out_dir",
        "device",
        "resume",
        "time_limit_min",
        "stop_after_episodes",
    }

    allowed_training = {
        field.name for field in fields(TrainConfig)
    } - reserved_fields

    unknown_training = training.keys() - allowed_training

    if unknown_training:
        raise ValueError(
            f"Unknown training parameters: {unknown_training}"
        )

    extra = training.get("extra", {})

    if not isinstance(extra, dict) or not all(
        isinstance(key, str) for key in extra
    ):
        raise ValueError(
            "training.extra must be a mapping "
            "with string keys"
        )

    self_play = training.get("self_play", {})

    if not isinstance(self_play, dict):
        raise ValueError("training.self_play must be a mapping")

    if self_play:
        SelfPlayParams.from_config(self_play)

    name = merged["name"]
    boards = merged["boards"]
    seeds = merged["seeds"]

    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]+", name
    ):
        raise ValueError(f"Invalid experiment name: {name}")

    if not isinstance(boards, list) or not boards:
        raise ValueError("boards must be a non-empty list")

    if any(
        not isinstance(board, str)
        or not re.fullmatch(r"[1-9]\d*x[1-9]\d*", board)
        for board in boards
    ):
        raise ValueError("Invalid board size")

    if len(set(boards)) != len(boards):
        raise ValueError("Duplicate board sizes")

    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list")

    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Seeds must be non-negative integers")

    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds")

    steps = training.get("max_env_steps")
    milestones = training.get("milestones")

    if type(steps) is not int or steps <= 0:
        raise ValueError("max_env_steps must be a positive integer")

    if not isinstance(milestones, list) or not milestones:
        raise ValueError("milestones must be a non-empty list")

    if any(type(step) is not int or step <= 0 for step in milestones):
        raise ValueError("Milestones must be positive integers")

    if milestones != sorted(set(milestones)):
        raise ValueError("Milestones must be unique and increasing")

    if milestones[-1] != steps:
        raise ValueError("Last milestone must equal max_env_steps")

    training["milestones"] = tuple(milestones)

    return ExperimentConfig(
        name=name,
        boards=tuple(boards),
        seeds=tuple(seeds),
        training=training,
    )