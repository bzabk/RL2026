"""Canonical binary state encoding for neural agents.

Every state is described from the perspective of the player to move: the board
is flipped vertically for player -1, so the mover always attacks row 0. Action
indices are flipped accordingly (``to_canonical`` is its own inverse).

Features (all binary, derived only from the current state and the static board):

* every playable edge: used / free,
* every interior point: visited / not visited,
* ball row and column (one-hot),
* a window centred on the ball: 8 blocked directions, bounce flag, and flags
  for the opponent's and the player's own goal points.

The window repeats information present in the global features, but relative to
the ball, which spares an MLP from learning translation. No look-ahead is used.
"""
from __future__ import annotations

import numpy as np

from ...game import PaperSoccerGame

# Vertical flip (dy -> -dy) of the eight directions.
FLIP_ACTIONS = np.array([6, 5, 4, 3, 2, 1, 0, 7])
_CHANNEL_FLIP = np.append(FLIP_ACTIONS, 8)

# Each undirected edge is stored at both ends; these directions cover it once.
_EDGE_DIRECTIONS = (3, 4, 5, 6)


def to_canonical(action: int, player: int) -> int:
    """Convert between board and canonical actions (works both ways)."""
    return int(action) if player == 1 else int(FLIP_ACTIONS[action])


class StateEncoder:
    """Encodes states with one precomputed table lookup per position."""

    def __init__(self, x_length: int, y_length: int, gate_size: int = 2, window: int = 2):
        if window < 0:
            raise ValueError("window must be non-negative")

        template = PaperSoccerGame(x_length, y_length, gate_size).grid
        self.shape = template.shape
        height, width, channels = self.shape
        self.n_cells = template.size

        # Flat grid extended with constant 0 and 1 entries.
        zero, one = self.n_cells, self.n_cells + 1
        cells = np.arange(self.n_cells).reshape(self.shape)
        in_play = ~template.all(axis=2)
        in_play[[0, -1]] = False  # goal rows are always terminal

        edges = np.argwhere(template[:, :, _EDGE_DIRECTIONS] == 0)
        points = np.argwhere(template[:, :, 8] == 0)

        # Reachable goal points (the ends of the goal line included).
        left, right = (x_length - gate_size) // 2, (x_length + gate_size) // 2

        size = (
            len(edges) + len(points) + height + width
            + (2 * window + 1) ** 2 * (channels + 2)
        )
        table = np.full((2, height, width, size), zero, dtype=np.int32)

        for side, player in enumerate((-1, 1)):
            view = cells if player == 1 else cells[::-1][:, :, _CHANNEL_FLIP]

            static = np.concatenate([
                [view[y, x, _EDGE_DIRECTIONS[k]] for y, x, k in edges],
                [view[y, x, 8] for y, x in points],
            ])

            padded = np.full(
                (height + 2 * window, width + 2 * window, channels + 2),
                one, dtype=np.int32,
            )
            padded[:, :, channels:] = zero
            inner = padded[window:window + height, window:window + width]
            inner[:, :, :channels] = view
            inner[0, left:right + 1, channels] = one
            inner[-1, left:right + 1, channels + 1] = one

            for y, x in np.argwhere(in_play):
                rows = np.full(height, zero)
                cols = np.full(width, zero)
                rows[y], cols[x] = one, one
                patch = padded[y:y + 2 * window + 1, x:x + 2 * window + 1]
                board_y = y if player == 1 else height - 1 - y
                table[side, board_y, x] = np.concatenate(
                    [static, rows, cols, patch.ravel()]
                )

        self._table = table
        self._buffer = np.zeros(self.n_cells + 2, dtype=np.uint8)
        self._buffer[one] = 1
        self.size = size
        self.packed_size = (size + 7) // 8

    def encode(self, game: PaperSoccerGame) -> np.ndarray:
        """Return the binary feature vector (uint8) of a non-terminal state."""
        y, x = game.cur_pos
        self._buffer[:self.n_cells] = game.grid.ravel()
        return self._buffer[self._table[(game.current_player + 1) // 2, y, x]]

    def encode_packed(self, game: PaperSoccerGame) -> np.ndarray:
        return np.packbits(self.encode(game))

    def unpack(self, packed: np.ndarray) -> np.ndarray:
        return np.unpackbits(packed, axis=1, count=self.size).astype(np.float32)


def canonical_mask(game: PaperSoccerGame) -> np.ndarray:
    """Legal actions (bool[8]) in canonical orientation."""
    mask = game.action_masks()
    return mask if game.current_player == 1 else mask[FLIP_ACTIONS]
