"""Common loading of trained agents and baseline opponents."""

from dataclasses import fields
import json
from pathlib import Path

from ..agents import make_agent
from ..game import parse_board
from ..opponents import make_opponent
from ..training.train_config import TrainConfig
from ..utils.io import load_pickle


def load_agent(
    path: str | Path,
    board: tuple[int, int],
    gate_size: int = 2,
    device: str = "cpu",
):
    """Load a trusted local model using its training configuration."""

    path = Path(path)

    if not path.is_file():
        raise ValueError(f"Model file not found: {path}")

    config_path = path.parent / "config.json"

    raw = {}

    if config_path.is_file():
        raw = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if not isinstance(raw, dict):
            raise ValueError("Invalid model configuration")

        if "board" in raw and parse_board(raw["board"]) != board:
            raise ValueError(
                f"Model was trained on {raw['board']}, "
                f"not {board[0]}x{board[1]}"
            )

        if "gate_size" in raw and raw["gate_size"] != gate_size:
            raise ValueError(
                f"Model uses gate size {raw['gate_size']}"
            )

    state = load_pickle(path)

    if not isinstance(state, dict):
        raise ValueError("Invalid model checkpoint")

    # Distinguish the runner envelope from arbitrary agent state dictionaries.
    runner_keys = {
        "checkpoint_version",
        "rng_state",
        "log_offsets",
        "next_milestone",
        "last_eval_steps",
        "wall_s",
    }

    if "agent" in state and (
        path.name == "ckpt.pkl"
        or runner_keys.issubset(state)
    ):
        state = state["agent"]

    if not isinstance(state, dict):
        raise ValueError("Invalid agent state")

    # Support older standalone Tabular Q-learning checkpoints.
    if "algo" not in raw:
        legacy_keys = {
            "q",
            "alpha",
            "gamma",
            "env_steps",
            "decisions",
            "episodes",
        }

        if not legacy_keys.issubset(state):
            raise ValueError(
                "config.json is required for non-tabular models"
            )

    allowed = {
        field.name for field in fields(TrainConfig)
    }

    unknown = set(raw) - allowed - {"git_rev"}

    if unknown:
        raise ValueError(
            f"Unsupported model configuration fields: "
            f"{sorted(unknown)}"
        )

    parameters = {
        key: value
        for key, value in raw.items()
        if key in allowed
    }

    parameters.update(
        board=f"{board[0]}x{board[1]}",
        gate_size=gate_size,
        device=device,
        out_dir=str(path.parent),
        resume=False,
        stop_after_episodes=0,
        time_limit_min=0.0,
    )

    if "milestones" in parameters:
        parameters["milestones"] = tuple(
            parameters["milestones"]
        )

    cfg = TrainConfig(**parameters)

    agent = make_agent(cfg)
    agent.load_state_dict(state)

    return agent, cfg


def load_player(
    spec: str,
    board: tuple[int, int],
    gate_size: int = 2,
    device: str = "cpu",
):
    """Load a baseline opponent or a trained agent."""

    if spec in ("random", "greedy") or spec.startswith("minimax"):
        opponent = make_opponent(spec)
        return opponent, opponent.name.capitalize()

    path = Path(spec)

    agent, cfg = load_agent(
        path,
        board,
        gate_size,
        device,
    )

    label = (
        f"{cfg.algo} · "
        f"{path.parent.name}/{path.name}"
    )

    return agent, label