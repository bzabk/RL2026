"""Fixed-size ring buffer of transitions stored as packed bits."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Stores (s, a, r, s', legal(s'), eta).

    ``eta`` is +1 when the same player moves next (bounce), -1 when the turn
    passes to the other player and 0 for terminal transitions, so the target is
    always ``r + gamma * eta * Q(s', a*)``.
    """

    def __init__(self, capacity: int, state_bytes: int, extra: dict | None = None):
        self.capacity = capacity
        self.size = 0
        self.position = 0
        fields = {
            "state": (np.uint8, (state_bytes,)),
            "action": (np.uint8, ()),
            "reward": (np.int8, ()),
            "next_state": (np.uint8, (state_bytes,)),
            "next_mask": (np.uint8, ()),
            "eta": (np.int8, ()),
            **(extra or {}),
        }
        self.data = {
            name: np.zeros((capacity, *shape), dtype=dtype)
            for name, (dtype, shape) in fields.items()
        }

    def __len__(self) -> int:
        return self.size

    def add(self, **row) -> None:
        for name, value in row.items():
            self.data[name][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def state_dict(self) -> dict:
        return {
            "position": self.position,
            "data": {name: array[:self.size].copy() for name, array in self.data.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        size = len(state["data"]["action"])
        if size > self.capacity or state["data"].keys() != self.data.keys():
            raise ValueError("Incompatible replay buffer")
        for name, array in state["data"].items():
            self.data[name][:size] = array
        self.size = size
        self.position = state["position"]
