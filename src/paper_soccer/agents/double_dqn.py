"""Double DQN implemented in NumPy.

Convention: Q(s, a) is the value for the player to move in ``s``. One transition
is one elementary move, and the bootstrap sign follows the turn (docs, 1.2):

    y = r + gamma * eta * Q_target(s', argmax_a Q_online(s', a))

with eta = +1 after a bounce and -1 when the turn changes. The rule holds for
both players, so the moves of the training opponent are used as (off-policy)
experience too. The target does not depend on who the opponent is.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np

from .base import argmax_random_tiebreak
from .neural.encoding import StateEncoder, canonical_mask, to_canonical
from .neural.network import MLP, Adam
from .neural.replay import ReplayBuffer


@dataclass(frozen=True)
class DoubleDQNParams:
    """Algorithm settings read from ``training.extra``."""

    hidden: tuple[int, ...] = (256, 256)
    window: int = 2               # radius of the ball-centred window
    buffer_size: int = 100_000
    batch_size: int = 64
    learning_starts: int = 1_000  # real transitions before the first update
    train_every: int = 4          # real moves between optimization phases
    gradient_steps: int = 1       # updates per optimization phase
    target_update: int = 1_000    # updates between target network copies
    max_grad_norm: float = 10.0

    def __post_init__(self):
        object.__setattr__(self, "hidden", tuple(self.hidden))
        integers = {
            name: getattr(self, name)
            for name in ("buffer_size", "batch_size", "learning_starts",
                         "train_every", "gradient_steps", "target_update")
        }
        integers.update({f"hidden[{i}]": n for i, n in enumerate(self.hidden)})
        for name, value in integers.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.learning_starts > self.buffer_size:
            raise ValueError("learning_starts must not exceed buffer_size")
        if not self.max_grad_norm > 0:
            raise ValueError("max_grad_norm must be positive")


class QPolicy:
    """Greedy policy of a Q-network."""

    def __init__(self, encoder: StateEncoder, online: MLP):
        self.encoder, self.online = encoder, online

    def q_values(self, game) -> np.ndarray:
        """Q for the eight board directions; illegal actions are -inf."""
        features = self.encoder.encode(game).astype(np.float32)
        q = self.online.forward(features[None])[0]
        q[~canonical_mask(game)] = -np.inf
        return np.array([q[to_canonical(a, game.current_player)] for a in range(8)])

    def act(self, game, rng, deterministic: bool = True) -> int:
        return argmax_random_tiebreak(self.q_values(game), rng)


class DoubleDQNAgent(QPolicy):
    name = "double_dqn"
    Params = DoubleDQNParams

    def __init__(self, board: tuple[int, int], gate_size: int = 2, lr: float = 5e-4,
                 gamma: float = 0.99, seed: int = 0, params: DoubleDQNParams | None = None):
        self.params = params or self.Params()
        self.gamma = gamma
        self.encoder = StateEncoder(*board, gate_size, window=self.params.window)

        # Separate streams: planning never changes initialization or sampling.
        init_rng, self.sample_rng, self.plan_rng = (
            np.random.default_rng([seed, 104_729, stream]) for stream in range(3)
        )
        sizes = (self.encoder.size, *self.params.hidden, 8)
        self.online = MLP(sizes, init_rng)
        self.target = MLP(sizes, init_rng)
        self.target.params[...] = self.online.params
        self.optimizer = Adam(self.online.params.size, lr, self.params.max_grad_norm)
        self.replay = self._make_replay()

        self.env_steps = 0
        self.decisions = 0
        self.episodes = 0
        self.gradient_updates = 0
        self._averages: dict[str, float] = {}

    def _make_replay(self) -> ReplayBuffer:
        return ReplayBuffer(self.params.buffer_size, self.encoder.packed_size)

    def snapshot(self) -> QPolicy:
        """Frozen copy of the current policy (a self-play opponent)."""
        network = copy.copy(self.online)
        network.params = self.online.params.copy()
        network.layers = network._views(network.params)
        network.grads = network._grad_layers = None
        return QPolicy(self.encoder, network)

    # ---------------------------------------------------------------- training
    def train_episode(self, game, opponent, side: int, rng, eps: float) -> dict:
        game.reset()
        moves, end = 0, False
        state = self.encoder.encode_packed(game)
        rewards = {1: 0, -1: 0}

        while not end:
            player = game.current_player
            if player != side:
                action = opponent.act(game, rng, deterministic=False)
            else:
                self.decisions += 1
                if rng.random() < eps:
                    action = int(rng.choice(game.legal_actions()))
                else:
                    action = self.act(game, rng)

            origin = self._origin(game)
            _, rewards, end, _ = game.step(action, copy_grid=False)
            row = self._transition(state, action, player, game, rewards, end)
            self.replay.add(**row, **origin)
            state = row["next_state"]
            moves += 1
            self.env_steps += 1
            self._after_real_step()

        self.episodes += 1
        return {"moves": moves, "win": int(rewards[side] == 1)}

    def _origin(self, game) -> dict:
        """Additional replay fields describing the state before the move."""
        return {}

    def _transition(self, state, action, player, game, rewards, end) -> dict:
        """Describe a move of ``player`` that has just been played in ``game``."""
        if end:
            next_state, next_mask, eta = np.zeros_like(state), 0, 0
        else:
            next_state = self.encoder.encode_packed(game)
            next_mask = np.packbits(canonical_mask(game))[0]
            eta = 1 if game.current_player == player else -1
        return {
            "state": state,
            "action": to_canonical(action, player),
            "reward": rewards[player],
            "next_state": next_state,
            "next_mask": next_mask,
            "eta": eta,
        }

    def _after_real_step(self) -> None:
        p = self.params
        if len(self.replay) >= p.learning_starts and self.env_steps % p.train_every == 0:
            for _ in range(p.gradient_steps):
                self._update(self._sample_batch())

    def _take(self, buffer: ReplayBuffer, count: int) -> dict:
        rows = self.sample_rng.integers(len(buffer), size=count)
        return {
            name: buffer.data[name][rows]
            for name in ("state", "action", "reward", "next_state", "next_mask", "eta")
        }

    def _sample_batch(self) -> dict:
        return self._take(self.replay, self.params.batch_size)

    def _targets(self, batch: dict) -> np.ndarray:
        next_x = self.encoder.unpack(batch["next_state"])
        legal = np.unpackbits(batch["next_mask"][:, None], axis=1).astype(bool)
        best = np.where(legal, self.online.forward(next_x), -np.inf).argmax(axis=1)
        value = self.target.forward(next_x)[np.arange(len(best)), best]
        # Every outcome is in [-1, 1], so estimates outside it are errors.
        value = np.clip(value, -1.0, 1.0)
        return batch["reward"] + np.float32(self.gamma) * batch["eta"] * value

    def _update(self, batch: dict) -> None:
        x = self.encoder.unpack(batch["state"])
        targets = self._targets(batch)
        loss, q, grads = self.online.regression_step(x, batch["action"], targets)
        if not np.isfinite(loss):
            raise FloatingPointError("Double DQN diverged: non-finite loss")
        norm = self.optimizer.step(self.online.params, grads)

        self.gradient_updates += 1
        if self.gradient_updates % self.params.target_update == 0:
            self.target.params[...] = self.online.params

        for key, value in (("td_loss", loss), ("grad_norm", norm),
                           ("q_abs_mean", float(np.abs(q).mean()))):
            old = self._averages.get(key, value)
            self._averages[key] = old + 0.01 * (value - old)

    # ----------------------------------------------------------------- logging
    def metrics(self) -> dict[str, int | float]:
        return {
            "gradient_updates": self.gradient_updates,
            "simulated_steps": 0,
            "replay_size": len(self.replay),
            "parameters": self.online.params.size,
            **self._averages,
        }

    # ----------------------------------------------------------- serialization
    def _signature(self) -> dict:
        return {"algo": self.name, "grid": self.encoder.shape,
                "gamma": self.gamma, "lr": self.optimizer.lr, **asdict(self.params)}

    def policy_state_dict(self) -> dict:
        """Weights and counters only: enough to play, not to resume training."""
        return {
            "signature": self._signature(),
            "online": self.online.params.copy(),
            "env_steps": self.env_steps,
            "decisions": self.decisions,
            "episodes": self.episodes,
            "gradient_updates": self.gradient_updates,
        }

    def state_dict(self) -> dict:
        return {
            **self.policy_state_dict(),
            "target": self.target.params.copy(),
            "optimizer": self.optimizer.state_dict(),
            "replay": self.replay.state_dict(),
            "sample_rng": self.sample_rng.bit_generator.state,
            "plan_rng": self.plan_rng.bit_generator.state,
            "averages": dict(self._averages),
        }

    def load_state_dict(self, state: dict) -> None:
        """Load a full checkpoint or a policy-only state (for playing)."""
        if state["signature"] != self._signature():
            raise ValueError("Checkpoint was created with different agent settings")
        self.online.params[...] = state["online"]
        for name in ("env_steps", "decisions", "episodes", "gradient_updates"):
            setattr(self, name, state[name])
        if "replay" not in state:
            self.target.params[...] = self.online.params
            return
        self.target.params[...] = state["target"]
        self.optimizer.load_state_dict(state["optimizer"])
        self.replay.load_state_dict(state["replay"])
        self.sample_rng.bit_generator.state = state["sample_rng"]
        self.plan_rng.bit_generator.state = state["plan_rng"]
        self._averages = dict(state["averages"])
