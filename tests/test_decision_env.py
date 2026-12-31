import numpy as np
import pytest

from paper_soccer.game import PaperSoccerGame
from paper_soccer.opponents import (
    GreedyOpponent,
    RandomOpponent,
)
from paper_soccer.training.decision_env import DecisionEnv


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "opponent_class",
    [RandomOpponent, GreedyOpponent],
)
def test_adapter_matches_original_game(
    side,
    opponent_class,
):
    for seed in range(10):
        raw_game = PaperSoccerGame(4, 4)
        raw_rng = np.random.default_rng(seed)
        raw_opponent = opponent_class()

        raw_game.reset()

        moves = 0
        decisions = 0

        while not raw_game.done:
            if raw_game.current_player == side:
                action = int(
                    raw_rng.choice(raw_game.legal_actions())
                )

                decisions += 1

            else:
                action = raw_opponent.act(
                    raw_game,
                    raw_rng,
                    deterministic=False,
                )

            _, rewards, _, _ = raw_game.step(
                action,
                copy_grid=False,
            )

            moves += 1

        adapter_game = PaperSoccerGame(4, 4)
        adapter_rng = np.random.default_rng(seed)

        env = DecisionEnv(
            adapter_game,
            opponent_class(),
            side,
            adapter_rng,
        )

        initial = env.reset()
        counted_moves = initial.env_steps

        while not env.done:
            assert adapter_game.current_player == side

            legal = np.flatnonzero(env.action_masks())

            action = int(adapter_rng.choice(legal))

            result = env.step(action)

            counted_moves += result.env_steps

            assert result.env_steps >= 1

        assert env.env_steps == moves
        assert env.decisions == decisions
        assert counted_moves == moves

        assert env.reward == rewards[side]

        assert (
            adapter_game.state_key()
            == raw_game.state_key()
        )

        assert (
            adapter_game.winner
            == raw_game.winner
        )

        assert (
            adapter_game.termination_reason
            == raw_game.termination_reason
        )

        assert (
            adapter_rng.bit_generator.state
            == raw_rng.bit_generator.state
        )

        assert not env.action_masks().any()


def test_bounce_keeps_agent_turn():

    class LeftOpponent:
        def act(self, game, rng, deterministic=True):
            return 7

    game = PaperSoccerGame(4, 4)

    env = DecisionEnv(
        game,
        LeftOpponent(),
        side=1,
        rng=np.random.default_rng(0),
    )

    initial = env.reset()

    assert initial.env_steps == 1
    assert game.current_player == 1

    # Move left onto the boundary: bounce.
    result = env.step(7)

    assert not result.done
    assert result.env_steps == 1
    assert game.current_player == 1
    assert env.decisions == 1


def test_invalid_action_is_rejected():

    env = DecisionEnv(
        PaperSoccerGame(4, 4),
        RandomOpponent(),
        side=-1,
        rng=np.random.default_rng(0),
    )

    env.reset()

    before = env.game.state_key()

    with pytest.raises(ValueError, match="Invalid action"):
        env.step(8)

    assert env.game.state_key() == before
    assert env.env_steps == 0
    assert env.decisions == 0


def test_step_before_reset_is_rejected():

    env = DecisionEnv(
        PaperSoccerGame(4, 4),
        RandomOpponent(),
        side=-1,
        rng=np.random.default_rng(0),
    )

    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)


def test_step_after_termination_is_rejected():

    rng = np.random.default_rng(0)

    env = DecisionEnv(
        PaperSoccerGame(4, 4),
        RandomOpponent(),
        side=-1,
        rng=rng,
    )

    env.reset()

    while not env.done:
        action = int(
            rng.choice(np.flatnonzero(env.action_masks()))
        )

        env.step(action)

    with pytest.raises(
        RuntimeError,
        match="terminated",
    ):
        env.step(0)