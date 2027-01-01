"""Dyna-style Double DQN: Double DQN plus planning with the exact game model.

After every real move, K previously visited states are drawn from the replay
buffer. In each of them a legal action other than the one really played is
simulated on a copy of the state (H = 1). The resulting transitions go to a
separate buffer and fill a fixed fraction of every minibatch.

Batch size and the number of gradient updates are the same as in Double DQN, so
a difference in results comes from the new transitions, not from more updates.
With ``planning_steps = 0`` the agent is exactly Double DQN.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from ..game import PaperSoccerGame
from .double_dqn import DoubleDQNAgent, DoubleDQNParams
from .neural.encoding import to_canonical
from .neural.replay import ReplayBuffer


@dataclass(frozen=True)
class DynaParams(DoubleDQNParams):
    planning_steps: int = 5            # K: simulated transitions per real move
    simulated_fraction: float = 0.5    # rho: simulated share of a minibatch
    simulated_buffer_size: int = 100_000

    def __post_init__(self):
        super().__post_init__()
        if type(self.planning_steps) is not int or self.planning_steps < 0:
            raise ValueError("planning_steps must be a non-negative integer")
        if not 0.0 <= self.simulated_fraction <= 1.0:
            raise ValueError("simulated_fraction must be between 0 and 1")
        if type(self.simulated_buffer_size) is not int or self.simulated_buffer_size < 1:
            raise ValueError("simulated_buffer_size must be a positive integer")


class DynaDoubleDQNAgent(DoubleDQNAgent):
    name = "dyna_double_dqn"
    Params = DynaParams

    def __init__(self, board, gate_size: int = 2, **kwargs):
        super().__init__(board, gate_size, **kwargs)
        self.model = PaperSoccerGame(*board, gate_size)
        self.simulated = ReplayBuffer(
            self.params.simulated_buffer_size, self.encoder.packed_size
        )
        self.simulated_steps = 0
        self.counterfactual_steps = 0
        self.simulated_terminals = 0
        self.simulation_time_s = 0.0

    def _make_replay(self) -> ReplayBuffer:
        # The exact position is kept next to each transition for planning.
        return ReplayBuffer(self.params.buffer_size, self.encoder.packed_size, extra={
            "grid": (np.uint8, ((self.encoder.n_cells + 7) // 8,)),
            "position": (np.uint8, (2,)),
            "player": (np.int8, ()),
        })

    def _origin(self, game) -> dict:
        return {
            "grid": np.packbits(game.grid),
            "position": game.cur_pos,
            "player": game.current_player,
        }

    def _after_real_step(self) -> None:
        self._plan()
        super()._after_real_step()

    # ---------------------------------------------------------------- planning
    def _plan(self) -> None:
        if self.params.planning_steps == 0:
            return
        started = time.perf_counter()
        rows = self.plan_rng.integers(len(self.replay), size=self.params.planning_steps)
        for row in rows:
            self._simulate(int(row))
        self.simulation_time_s += time.perf_counter() - started

    def _restore(self, row: int) -> int:
        """Put the model in a stored state; returns the player to move."""
        data = self.replay.data
        grid = np.unpackbits(data["grid"][row], count=self.encoder.n_cells)
        player = int(data["player"][row])
        self.model.set_state((
            grid.reshape(self.encoder.shape),
            [int(v) for v in data["position"][row]],
            player,
        ))
        return player

    def _simulate(self, row: int) -> None:
        player = self._restore(row)
        played = to_canonical(self.replay.data["action"][row], player)
        legal = self.model.legal_actions()
        alternatives = legal[legal != played]
        if len(alternatives):
            legal = alternatives
            self.counterfactual_steps += 1
        action = int(legal[self.plan_rng.integers(len(legal))])

        _, rewards, end, _ = self.model.step(action, copy_grid=False)
        self.simulated.add(**self._transition(
            self.replay.data["state"][row], action, player, self.model, rewards, end
        ))
        self.simulated_steps += 1
        self.simulated_terminals += int(end)

    def _sample_batch(self) -> dict:
        size = self.params.batch_size
        count = round(size * self.params.simulated_fraction) if len(self.simulated) else 0
        if count == 0:
            return super()._sample_batch()
        planned = self._take(self.simulated, count)
        if count == size:
            return planned
        real = self._take(self.replay, size - count)
        return {name: np.concatenate([real[name], planned[name]]) for name in real}

    # ------------------------------------------------------ logging and saving
    def metrics(self) -> dict[str, int | float]:
        return {
            **super().metrics(),
            "simulated_steps": self.simulated_steps,
            "counterfactual_steps": self.counterfactual_steps,
            "simulated_terminals": self.simulated_terminals,
            "simulated_replay_size": len(self.simulated),
            "simulation_time_s": self.simulation_time_s,
            "planning_k": self.params.planning_steps,
            "planning_h": 1,
            "simulated_fraction": self.params.simulated_fraction,
        }

    _PLANNING_COUNTERS = ("simulated_steps", "counterfactual_steps",
                          "simulated_terminals", "simulation_time_s")

    def state_dict(self) -> dict:
        return {
            **super().state_dict(),
            "simulated": self.simulated.state_dict(),
            "planning": {name: getattr(self, name) for name in self._PLANNING_COUNTERS},
        }

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        if "simulated" in state:
            self.simulated.load_state_dict(state["simulated"])
            for name, value in state["planning"].items():
                setattr(self, name, value)
