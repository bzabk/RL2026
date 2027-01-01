"""Przeciwnicy testowi i treningowi.

Wspólny interfejs (taki sam jak agenci): ``act(game, rng, deterministic=True) -> int``.
Losowość zawsze przez przekazany ``rng`` (numpy Generator) - dzięki temu partie są odtwarzalne.
"""
from __future__ import annotations

import re

import numpy as np


class RandomOpponent:
    name = "random"

    def act(self, game, rng, deterministic: bool = True) -> int:
        return int(rng.choice(game.legal_actions()))


class GreedyOpponent:
    """Prosta heurystyka (drabinka trudności: random < greedy).

    Kolejność reguł dla każdego legalnego ruchu ``a`` (gracz ``me`` na ruchu):
      1. ruch dający natychmiastową wygraną  -> wybierz go,
      2. ruch kończący grę porażką            -> unikaj,
      3. (opcjonalnie) ruch po którym przeciwnik ma natychmiastową wygraną -> duża kara,
      4. wynik = postęp w stronę bramki rywala + bonus za odbicie (zachowuję ruch)
                 + mała premia za liczbę wyjść z nowego punktu (unikanie ślepych uliczek).
    Remisy rozstrzyga losowy szum z ``rng``.
    """

    name = "greedy"

    def __init__(self, check_reply: bool = True):
        self.check_reply = check_reply

    def act(self, game, rng, deterministic: bool = True) -> int:
        me = game.current_player
        goal_y = game.goal_row(me)
        y0 = game.cur_pos[0]
        best_a, best_score = None, -np.inf
        for a in game.legal_actions():
            a = int(a)
            g2, rewards, end = game.peek(a)
            if end:
                if rewards[me] == 1:
                    return a
                continue  # natychmiastowa porażka
            new_y = g2.cur_pos[0]
            progress = abs(y0 - goal_y) - abs(new_y - goal_y)  # +1 / 0 / -1
            bounce = g2.current_player == me
            exits = int(g2.action_masks().sum())
            score = progress + (1.5 if bounce else 0.0) + 0.1 * exits
            if self.check_reply and not bounce:
                opp = g2.current_player
                for b in g2.legal_actions():
                    _, r2, e2 = g2.peek(int(b))
                    if e2 and r2[opp] == 1:
                        score -= 10.0
                        break
            score += 1e-3 * rng.random()
            if score > best_score:
                best_a, best_score = a, score
        if best_a is None:  # każdy ruch przegrywa - zagraj cokolwiek legalnego
            best_a = int(rng.choice(game.legal_actions()))
        return best_a


class MinimaxOpponent:
    """Depth-limited minimax with alpha-beta pruning.

    Looks ``depth`` elementary moves ahead with the exact rules, assuming that
    both players choose their best moves. After a bounce the same player moves
    again, so the sign of a value changes only when the turn does. Positions at
    the search limit are scored by the distance of the ball from the goal that
    the player to move attacks.

    Meant mainly for testing: agents meet it in training only if it is listed in
    ``self_play.opponents``. Each extra level is stronger and a few times slower.
    """

    WIN = 1000.0

    def __init__(self, depth: int = 4):
        if type(depth) is not int or depth < 1:
            raise ValueError("minimax depth must be a positive integer")
        self.depth = depth
        self.name = f"minimax{depth}"

    def act(self, game, rng, deterministic: bool = True) -> int:
        # Random order makes the choice between equally good moves random.
        best_action, best = None, -np.inf
        for action in rng.permutation(game.legal_actions()):
            value = self._after(game, int(action), self.depth, best, np.inf)
            if value > best:
                best_action, best = int(action), value
        return best_action

    def _after(self, game, action, depth, alpha, beta) -> float:
        """Value of playing ``action`` for the player to move in ``game``."""
        me = game.current_player
        child = game.copy()
        child.step(action, copy_grid=False)
        if child.done:
            # Prefer quick wins and late losses.
            value = self.WIN + depth
            return value if child.winner == me else -value
        if child.current_player == me:
            return self._search(child, depth - 1, alpha, beta)
        return -self._search(child, depth - 1, -beta, -alpha)

    def _search(self, game, depth, alpha, beta) -> float:
        """Value for the player to move, exact within (alpha, beta)."""
        player = game.current_player
        if depth == 0:
            # Half a step of credit for having the move.
            return 0.5 - abs(game.cur_pos[0] - game.goal_row(player))

        legal = game.action_masks()
        best = -np.inf
        for action in _FORWARD_FIRST[player]:
            if not legal[action]:
                continue
            value = self._after(game, action, depth, alpha, beta)
            if value > best:
                best = value
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        return best


# Moves towards the attacked goal first: good moves early mean more pruning.
_FORWARD_FIRST = {1: (1, 0, 2, 3, 7, 4, 6, 5), -1: (5, 4, 6, 3, 7, 0, 2, 1)}


def make_opponent(name: str):
    """``random``, ``greedy`` or ``minimax<depth>``, e.g. ``minimax4``."""
    if name == "random":
        return RandomOpponent()
    if name == "greedy":
        return GreedyOpponent()
    if re.fullmatch(r"minimax[1-9]\d*", name):
        return MinimaxOpponent(int(name.removeprefix("minimax")))
    raise ValueError(f"nieznany przeciwnik: {name}")
