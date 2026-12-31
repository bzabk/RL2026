#!/usr/bin/env python3
"""Play a Paper Soccer match in the terminal."""

import argparse

import numpy as np

from paper_soccer.evaluation.loading import load_player
from paper_soccer.game import PaperSoccerGame, parse_board
from paper_soccer.training.devices import DEVICE_CHOICES


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument("--board", default="4x4")
    parser.add_argument("--gate-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="cpu",
    )

    parser.add_argument(
        "--player1",
        default=None,
        help="Random, greedy or a trusted model path",
    )

    parser.add_argument(
        "--player2",
        default="random",
        help="Random, greedy or a trusted model path",
    )

    parser.add_argument(
        "--agent",
        default=None,
        help="Shortcut for --player1 MODEL",
    )

    args = parser.parse_args()

    if args.agent and args.player1:
        parser.error(
            "Use either --agent or --player1, not both"
        )

    board = parse_board(args.board)

    game = PaperSoccerGame(
        *board,
        args.gate_size,
    )

    rng = np.random.default_rng(args.seed)

    first, label1 = load_player(
        args.agent or args.player1 or "greedy",
        board,
        args.gate_size,
        args.device,
    )

    second, label2 = load_player(
        args.player2,
        board,
        args.gate_size,
        args.device,
    )

    players = {
        -1: first,
        1: second,
    }

    game.reset()

    while not game.done:
        actor = game.current_player

        action = players[actor].act(game, rng)

        game.step(
            action,
            copy_grid=False,
        )

    print(f"Player 1: {label1}")
    print(f"Player 2: {label2}")
    print(game.render())
    print(f"Winner: {game.winner}")
    print(f"Reason: {game.termination_reason}")


if __name__ == "__main__":
    main()