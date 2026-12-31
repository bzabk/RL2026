"""Common interfaces for agents and training policies."""

from __future__ import annotations

from typing import Protocol, TypedDict, runtime_checkable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..game import PaperSoccerGame


class EpisodeStats(TypedDict):
    moves: int
    win: int


@runtime_checkable
class Policy(Protocol):
    """Policy capable of selecting legal actions."""

    def act(
        self,
        game: PaperSoccerGame,
        rng: np.random.Generator,
        deterministic: bool = True,
    ) -> int:
        ...


@runtime_checkable
class TrainableAgent(Policy, Protocol):
    """Common contract for trainable reinforcement learning agents."""

    env_steps: int
    decisions: int
    episodes: int

    def train_episode(
        self,
        game: PaperSoccerGame,
        opponent: Policy,
        side: int,
        rng: np.random.Generator,
        eps: float,
    ) -> EpisodeStats:
        ...

    def state_dict(self) -> dict:
        ...

    def load_state_dict(self, state: dict) -> None:
        ...


def argmax_random_tiebreak(
    values: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Return argmax with random tie-breaking."""

    best = values.max()

    return int(
        rng.choice(np.flatnonzero(values == best))
    )