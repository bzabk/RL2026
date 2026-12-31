"""Single-agent decision-to-decision Paper Soccer adapter."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..agents.base import Policy
from ..game import N_ACTIONS, PaperSoccerGame


@dataclass(frozen=True)
class DecisionStep:
    reward: int
    done: bool
    env_steps: int


class DecisionEnv:
    """Play against a fixed opponent from one player's perspective."""

    def __init__(
        self,
        game: PaperSoccerGame,
        opponent: Policy,
        side: int,
        rng: np.random.Generator,
    ):
        if side not in (-1, 1):
            raise ValueError("side must be -1 or 1")

        self.game = game
        self.opponent = opponent
        self.side = side
        self.rng = rng

        self.env_steps = 0
        self.decisions = 0
        self.reward = 0

        self._started = False

    @property
    def done(self) -> bool:
        return self.game.done

    def reset(self) -> DecisionStep:
        """Start an episode and advance to the agent's first decision."""

        self.game.reset()

        self.env_steps = 0
        self.decisions = 0
        self.reward = 0

        self._started = True

        self._advance_opponent()

        return DecisionStep(
            reward=self.reward,
            done=self.done,
            env_steps=self.env_steps,
        )

    def action_masks(self) -> np.ndarray:
        """Return the legal action mask at the agent's decision."""

        if not self._started:
            raise RuntimeError("Call reset before requesting actions")

        if self.done:
            return np.zeros(N_ACTIONS, dtype=bool)

        return self.game.action_masks()

    def step(self, action: int) -> DecisionStep:
        """Execute one agent decision and subsequent opponent moves."""

        if not self._started:
            raise RuntimeError("Call reset before step")

        if self.done:
            raise RuntimeError("Episode already terminated")

        if self.game.current_player != self.side:
            raise RuntimeError("Not the agent's turn")

        before = self.env_steps

        self._play(action)

        self.decisions += 1

        self._advance_opponent()

        return DecisionStep(
            reward=self.reward,
            done=self.done,
            env_steps=self.env_steps - before,
        )

    def _play(self, action: int) -> None:

        if (
            isinstance(action, bool)
            or not isinstance(action, Integral)
            or not 0 <= action < N_ACTIONS
        ):
            raise ValueError(f"Invalid action: {action}")

        action = int(action)

        if not self.game.action_masks()[action]:
            raise ValueError(f"Illegal action: {action}")

        _, rewards, _, _ = self.game.step(
            action,
            copy_grid=False,
        )

        self.env_steps += 1
        self.reward = int(rewards[self.side])

    def _advance_opponent(self) -> None:
        """Play until the learning agent can act or the game ends."""

        while (
            not self.done
            and self.game.current_player != self.side
        ):
            action = self.opponent.act(
                self.game,
                self.rng,
                deterministic=False,
            )

            self._play(action)