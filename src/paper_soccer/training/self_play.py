"""Self-play: training against a pool of frozen earlier versions of the agent.

Until ``start_frac`` of the budget only the fixed opponents (random, greedy) are
used. From then on a copy of the agent joins the pool every ``snapshot_every``
real moves (the newest ``pool_size`` are kept) and each episode is played
against a uniformly drawn snapshot with probability ``frac``. The remaining
episodes use ``opponents`` (name: weight), or random and greedy if it is empty.
The opponent never changes during an episode.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
import re


@dataclass(frozen=True)
class SelfPlayParams:
    frac: float = 0.8              # share of episodes against snapshots
    start_frac: float = 0.1        # part of the budget before self-play starts
    snapshot_every: int = 50_000   # real moves between snapshots
    pool_size: int = 10
    opponent_eps: float = 0.05     # random moves of snapshots (more varied games)
    opponents: dict = field(default_factory=dict)  # e.g. {greedy: 1, minimax4: 2}

    def __post_init__(self):
        for name in ("frac", "start_frac", "opponent_eps"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"self_play.{name} must be between 0 and 1")
        for name in ("snapshot_every", "pool_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"self_play.{name} must be a positive integer")
        if not isinstance(self.opponents, dict):
            raise ValueError("self_play.opponents must map names to weights")
        # Checked without importing opponents.py: planning must not need NumPy.
        for name, weight in self.opponents.items():
            if not re.fullmatch(r"random|greedy|minimax[1-9]\d*", str(name)):
                raise ValueError(f"self_play.opponents: unknown opponent {name}")
            if type(weight) not in (int, float) or not 0 < weight < math.inf:
                raise ValueError(f"self_play.opponents.{name} must be a positive number")

    @classmethod
    def from_config(cls, config: dict) -> SelfPlayParams:
        unknown = sorted(config.keys() - {field.name for field in fields(cls)})
        if unknown:
            raise ValueError(f"Unsupported self_play parameters: {unknown}")
        return cls(**config)


class _Opponent:
    """A snapshot that occasionally plays a random legal move."""

    name = "snapshot"

    def __init__(self, policy, eps: float):
        self.policy, self.eps = policy, eps

    def act(self, game, rng, deterministic: bool = True) -> int:
        if not deterministic and rng.random() < self.eps:
            return int(rng.choice(game.legal_actions()))
        return self.policy.act(game, rng, deterministic)


class SelfPlayPool:
    """``agent.snapshot()`` must return an independent policy that can be pickled."""

    def __init__(self, params: SelfPlayParams, agent, max_env_steps: int):
        if not callable(getattr(agent, "snapshot", None)):
            raise ValueError(f"{agent.name} does not support self-play (no snapshot method)")
        self.params = params
        self.next_snapshot = params.start_frac * max_env_steps
        self.policies: list = []

        from ..opponents import make_opponent

        total = sum(params.opponents.values())
        # Sorted: the order of keys in YAML must not change the results.
        names = sorted(params.opponents)
        self.fixed = [make_opponent(name) for name in names]
        self.weights = [params.opponents[name] / total for name in names]

    def update(self, agent) -> None:
        """Call between episodes."""
        if agent.env_steps >= self.next_snapshot:
            self.policies.append(agent.snapshot())
            del self.policies[:-self.params.pool_size]
            self.next_snapshot = agent.env_steps + self.params.snapshot_every

    def draw(self, rng):
        """Return the next opponent, or None for the default random/greedy mix."""
        if not self.policies:
            return None
        if rng.random() >= self.params.frac:
            if not self.fixed:
                return None
            return self.fixed[int(rng.choice(len(self.fixed), p=self.weights))]
        policy = self.policies[int(rng.integers(len(self.policies)))]
        return _Opponent(policy, self.params.opponent_eps)

    def state_dict(self) -> dict:
        return {"next_snapshot": self.next_snapshot, "policies": list(self.policies)}

    def load_state_dict(self, state: dict) -> None:
        self.next_snapshot = state["next_snapshot"]
        self.policies = list(state["policies"])
