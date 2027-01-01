"""Double DQN and Dyna-style Double DQN: encoding, learning rule, planning, resume."""
import copy

import numpy as np
import pytest

from paper_soccer.agents import make_agent
from paper_soccer.agents.base import TrainableAgent
from paper_soccer.agents.neural.encoding import (
    FLIP_ACTIONS, StateEncoder, canonical_mask, to_canonical,
)
from paper_soccer.agents.neural.network import MLP, Adam
from paper_soccer.evaluation.arena import evaluate_vs, play_game
from paper_soccer.evaluation.loading import load_agent
from paper_soccer.game import PaperSoccerGame
from paper_soccer.opponents import GreedyOpponent, RandomOpponent
from paper_soccer.training.runner import train
from paper_soccer.training.train_config import TrainConfig
from paper_soccer.utils.io import load_pickle

BOARDS = [(4, 4), (6, 8), (8, 10)]
ALGOS = ["double_dqn", "dyna_double_dqn"]
SMALL = {"hidden": [32], "batch_size": 16, "learning_starts": 50, "target_update": 20}


def make(algo="double_dqn", board="4x4", seed=0, gamma=0.99, **extra):
    return make_agent(TrainConfig(algo=algo, board=board, seed=seed, alpha=1e-3,
                                  gamma=gamma, extra={**SMALL, **extra}))


def play_training(agent, episodes, board=(4, 4), seed=0, eps=0.3):
    game, rng = PaperSoccerGame(*board), np.random.default_rng(seed)
    for episode in range(episodes):
        agent.train_episode(game, RandomOpponent(), 1 if episode % 2 else -1, rng, eps)
    return agent


def random_states(board, games=10, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(games):
        game, end = PaperSoccerGame(*board), False
        while not end:
            yield game
            _, _, end, _ = game.step(int(rng.choice(game.legal_actions())))


# ---------------------------------------------------------------- encoding
@pytest.mark.parametrize("board", BOARDS)
def test_encoding_is_identical_for_mirrored_players(board):
    """The same situation seen by either player gives the same input and mask."""
    encoder = StateEncoder(*board)
    channels = np.append(FLIP_ACTIONS, 8)
    for game in random_states(board):
        mirrored = PaperSoccerGame(*board)
        grid = game.grid[::-1][:, :, channels]
        y, x = game.cur_pos
        mirrored.set_state((grid, (grid.shape[0] - 1 - y, x), -game.current_player))
        assert np.array_equal(encoder.encode(game), encoder.encode(mirrored))
        assert np.array_equal(canonical_mask(game), canonical_mask(mirrored))


@pytest.mark.parametrize("board", BOARDS)
def test_encoding_distinguishes_every_state_and_packs_losslessly(board):
    encoder = StateEncoder(*board)
    seen = {}
    for game in random_states(board, games=30):
        if game.current_player != 1:
            continue
        packed = encoder.encode_packed(game)
        assert np.array_equal(encoder.unpack(packed[None])[0], encoder.encode(game))
        assert seen.setdefault(packed.tobytes(), game.state_key()) == game.state_key()
    assert len(seen) > 50


def test_canonical_actions_and_masks():
    for game in random_states((4, 4)):
        legal = {to_canonical(a, game.current_player) for a in game.legal_actions()}
        assert legal == set(np.flatnonzero(canonical_mask(game)))
    for player in (-1, 1):
        assert [to_canonical(to_canonical(a, player), player) for a in range(8)] == list(range(8))


# ----------------------------------------------------------------- network
def test_backpropagation_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    network = MLP((6, 10, 7, 4), rng)
    # Double precision copy of the same network for finite differences.
    network.params = rng.normal(0, 0.5, network.params.size)
    network.grads = np.zeros_like(network.params)
    network.layers = network._views(network.params)
    network._grad_layers = network._views(network.grads)

    x, actions = rng.normal(size=(5, 6)), np.array([0, 3, 1, 1, 2])
    targets = np.array([0.1, 5.0, -0.5, -4.0, 0.3])  # both Huber branches
    grads = network.regression_step(x, actions, targets)[2].copy()

    for index in rng.choice(network.params.size, 60, replace=False):
        original, values = network.params[index], []
        for shift in (1e-6, -1e-6):
            network.params[index] = original + shift
            values.append(network.regression_step(x, actions, targets)[0])
        network.params[index] = original
        assert (values[0] - values[1]) / 2e-6 == pytest.approx(grads[index], abs=1e-6)


def test_network_fits_a_nonlinear_function():
    rng = np.random.default_rng(1)
    network = MLP((2, 32, 8), rng)
    optimizer = Adam(network.params.size, 1e-2, 10.0)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([0, 1, 1, 0], dtype=np.float32)
    for _ in range(500):
        loss, _, grads = network.regression_step(x, np.zeros(4, int), y)
        optimizer.step(network.params, grads)
    assert loss < 1e-3


# ------------------------------------------------------------ learning rule
def test_double_dqn_targets():
    """Online network selects among legal actions, target network evaluates."""
    agent = make(gamma=0.9)

    class Fixed:
        def __init__(self, q):
            self.q = np.array(q, dtype=np.float32)

        def forward(self, x):
            return np.tile(self.q, (len(x), 1))

    # Action 7 is best online but illegal; 2 is the best legal one.
    agent.online = Fixed([0, 0.1, 0.5, 0, 0, 0, 0, 0.9])
    agent.target = Fixed([0.8, 0.7, 0.4, 0, 0, 0, 0, 0.6])
    mask = np.packbits([1, 1, 1, 0, 0, 0, 0, 0])[0]
    batch = {
        "next_state": np.zeros((4, agent.encoder.packed_size), np.uint8),
        "next_mask": np.array([mask, mask, 0, 0], np.uint8),
        "reward": np.array([0, 0, 1, -1], np.int8),
        "eta": np.array([1, -1, 0, 0], np.int8),
    }
    # bounce keeps the sign, a turn change flips it, terminals do not bootstrap
    assert agent._targets(batch) == pytest.approx([0.36, -0.36, 1.0, -1.0])


def test_stored_transitions_follow_the_game():
    agent = play_training(make(), 30)
    data, size = agent.replay.data, len(agent.replay)
    eta, reward = data["eta"][:size], data["reward"][:size]
    assert size == agent.env_steps
    assert set(eta) == {-1, 0, 1}
    assert np.array_equal(eta == 0, reward != 0)       # reward only at the end
    assert (eta == 0).sum() == agent.episodes
    assert np.array_equal(eta == 0, data["next_mask"][:size] == 0)
    # s' of a non-terminal move is s of the following row
    follow = np.flatnonzero(eta[:-1] != 0)
    assert np.array_equal(data["next_state"][follow], data["state"][follow + 1])


@pytest.mark.parametrize("algo", ALGOS)
def test_agent_interface_and_legal_actions(algo):
    agent = play_training(make(algo, "6x8"), 5, (6, 8))
    assert isinstance(agent, TrainableAgent)
    rng = np.random.default_rng(0)
    for game in random_states((6, 8), games=5):
        assert agent.act(game, rng) in game.legal_actions()
        q = agent.q_values(game)
        assert np.array_equal(np.isfinite(q), game.action_masks())


def test_double_dqn_learns():
    agent = make(hidden=[64], batch_size=32, learning_starts=200, target_update=200)
    before = evaluate_vs(agent, RandomOpponent(), (4, 4), 100, seed=1, opening_moves=2)
    play_training(agent, 1200)
    after = evaluate_vs(agent, RandomOpponent(), (4, 4), 100, seed=1, opening_moves=2)
    before, after = (np.mean([r["win_rate"] for r in rows]) for rows in (before, after))
    assert after > 0.75 and after > before, (before, after)


# ---------------------------------------------------------------- planning
@pytest.mark.parametrize("board", BOARDS)
def test_restored_states_are_exact(board):
    """A state rebuilt from the replay buffer equals the state really played."""
    agent = make("dyna_double_dqn", "x".join(map(str, board)), planning_steps=0)
    history = []
    original = agent._origin

    def spy(game):
        history.append(game.copy())
        return original(game)

    agent._origin = spy
    play_training(agent, 5, board)
    assert len(history) == len(agent.replay)
    for row, game in enumerate(history):
        agent._restore(row)
        assert np.array_equal(agent.model.grid, game.grid)
        assert agent.model.cur_pos == game.cur_pos
        assert agent.model.state_key() == game.state_key()
        assert np.array_equal(agent.encoder.encode_packed(agent.model),
                              agent.replay.data["state"][row])


def test_simulated_transition_equals_real_step():
    agent = make("dyna_double_dqn", planning_steps=0)
    play_training(agent, 20)
    data = agent.replay.data
    for row in range(len(agent.replay)):
        player = agent._restore(row)
        real = agent.model.copy()
        agent._simulate(row)
        last = {k: v[(agent.simulated.position - 1) % agent.simulated.capacity]
                for k, v in agent.simulated.data.items()}
        action = to_canonical(last["action"], player)
        assert action in real.legal_actions()
        if len(real.legal_actions()) > 1:
            assert last["action"] != data["action"][row]  # counterfactual
        _, rewards, end, _ = real.step(action)
        expected = agent._transition(data["state"][row], action, player, real, rewards, end)
        for key, value in expected.items():
            assert np.array_equal(last[key], value), key


def test_planning_does_not_affect_the_real_game():
    """Same behaviour policy (eps=1): identical real experience with and without K."""
    plain = play_training(make("double_dqn"), 20, eps=1.0)
    dyna = play_training(make("dyna_double_dqn", planning_steps=5), 20, eps=1.0)
    for name in plain.replay.data:
        assert np.array_equal(plain.replay.data[name], dyna.replay.data[name]), name
    assert dyna.simulated_steps == 5 * dyna.env_steps
    # same number of updates: the comparison is compute-matched
    assert dyna.gradient_updates == plain.gradient_updates > 0


def test_dyna_without_planning_is_double_dqn():
    plain = play_training(make("double_dqn"), 40)
    dyna = play_training(make("dyna_double_dqn", planning_steps=0), 40)
    assert plain.gradient_updates > 0
    assert np.array_equal(plain.online.params, dyna.online.params)


# ------------------------------------------------------ configuration, resume
@pytest.mark.parametrize("cfg, message", [
    (dict(alpha=0.1), "learning rate"),
    (dict(extra={"planning_steps": 5}), "Unsupported double_dqn"),
    (dict(extra={"batch_size": 0}), "batch_size"),
    (dict(algo="dyna_double_dqn", extra={"simulated_fraction": 2}), "simulated_fraction"),
])
def test_invalid_settings_are_rejected(cfg, message):
    with pytest.raises(ValueError, match=message):
        make_agent(TrainConfig(**{"algo": "double_dqn", "alpha": 1e-3, **cfg}))


def assert_same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            if key != "simulation_time_s":
                assert_same(a[key], b[key], f"{path}/{key}")
    else:
        assert np.array_equal(a, b), path


@pytest.mark.parametrize("algo", ALGOS)
def test_interrupted_training_resumes_identically(algo, tmp_path):
    def config(name, **kwargs):
        return TrainConfig(algo=algo, board="4x4", seed=3, alpha=1e-3,
                           out_dir=str(tmp_path / name), max_env_steps=1500,
                           milestones=(700, 1500), eval_games=3, log_every=20,
                           extra={**SMALL, "buffer_size": 400}, **kwargs)

    assert train(config("straight")) == "done"
    assert train(config("resumed", stop_after_episodes=45)) == "stopped"
    assert train(config("resumed", resume=True)) == "done"

    a, b = (load_pickle(tmp_path / n / "ckpt.pkl")["agent"] for n in ("straight", "resumed"))
    assert a["gradient_updates"] > 100
    assert_same(a, b)


@pytest.mark.parametrize("algo", ALGOS)
def test_saved_models_load_and_play_identically(algo, tmp_path):
    cfg = TrainConfig(algo=algo, alpha=1e-3, out_dir=str(tmp_path / "run"),
                      max_env_steps=600, milestones=(600,), eval_games=2, extra=SMALL)
    assert train(cfg) == "done"
    assert "replay" not in load_pickle(tmp_path / "run" / "final.pkl")  # policy only

    results = []
    for name in ("final.pkl", "milestone_600.pkl", "ckpt.pkl"):
        agent, _ = load_agent(tmp_path / "run" / name, (4, 4))
        assert agent.name == algo and agent.env_steps >= 600
        results.append(play_game({-1: agent, 1: GreedyOpponent()}, PaperSoccerGame(4, 4),
                                 np.random.default_rng(0)))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("algo", ALGOS)
def test_evaluation_does_not_change_training_state(algo):
    agent = play_training(make(algo), 20)
    before = copy.deepcopy(agent.state_dict())
    evaluate_vs(agent, GreedyOpponent(), (4, 4), 5, seed=0, opening_moves=2)
    assert_same(before, agent.state_dict())
