from dataclasses import asdict
import json

import pytest

from paper_soccer.agents import AGENTS
from paper_soccer.agents.tabular_q import TabularQAgent
from paper_soccer.evaluation.loading import load_agent
from paper_soccer.training.train_config import TrainConfig
from paper_soccer.utils.io import save_pickle_atomic


def write_config(directory, cfg):

    (directory / "config.json").write_text(
        json.dumps(asdict(cfg))
    )


@pytest.mark.parametrize(
    "filename",
    ["final.pkl", "milestone_1000.pkl", "ckpt.pkl"],
)
def test_load_tabular_checkpoint(tmp_path, filename):

    original = TabularQAgent(alpha=0.25)

    write_config(
        tmp_path,
        TrainConfig(alpha=0.25),
    )

    state = original.state_dict()

    if filename == "ckpt.pkl":
        state = {
            "checkpoint_version": 2,
            "agent": state,
        }

    path = tmp_path / filename

    save_pickle_atomic(state, path)

    agent, cfg = load_agent(path, (4, 4))

    assert isinstance(agent, TabularQAgent)
    assert agent.alpha == 0.25
    assert cfg.algo == "tabular_q"


def test_legacy_checkpoint_without_config(tmp_path):

    path = tmp_path / "final.pkl"

    save_pickle_atomic(
        TabularQAgent().state_dict(),
        path,
    )

    agent, _ = load_agent(path, (4, 4))

    assert isinstance(agent, TabularQAgent)


def test_wrong_board_is_rejected(tmp_path):

    write_config(
        tmp_path,
        TrainConfig(board="6x8"),
    )

    path = tmp_path / "final.pkl"

    save_pickle_atomic(
        TabularQAgent().state_dict(),
        path,
    )

    with pytest.raises(ValueError, match="trained on"):
        load_agent(path, (4, 4))


def test_wrong_gate_size_is_rejected(tmp_path):

    write_config(
        tmp_path,
        TrainConfig(gate_size=4),
    )

    path = tmp_path / "final.pkl"

    save_pickle_atomic(
        TabularQAgent().state_dict(),
        path,
    )

    with pytest.raises(ValueError, match="gate size"):
        load_agent(path, (4, 4), gate_size=2)


def test_non_tabular_agent_loading(
    monkeypatch,
    tmp_path,
):

    class DummyAgent:

        def load_state_dict(self, state):
            self.weights = state["weights"]

    def factory(cfg):
        assert cfg.extra["hidden_size"] == 64
        assert cfg.device == "cpu"

        return DummyAgent()

    monkeypatch.setitem(
        AGENTS,
        "dummy_agent",
        factory,
    )

    write_config(
        tmp_path,
        TrainConfig(
            algo="dummy_agent",
            extra={"hidden_size": 64},
        ),
    )

    path = tmp_path / "final.pkl"

    save_pickle_atomic(
        {"weights": [1.0, 2.0]},
        path,
    )

    agent, cfg = load_agent(path, (4, 4))

    assert isinstance(agent, DummyAgent)
    assert agent.weights == [1.0, 2.0]
    assert cfg.algo == "dummy_agent"


def test_unknown_model_without_config(tmp_path):

    path = tmp_path / "final.pkl"

    save_pickle_atomic(
        {"weights": [1.0, 2.0]},
        path,
    )

    with pytest.raises(ValueError, match="config.json"):
        load_agent(path, (4, 4))


@pytest.mark.parametrize("filename", ["final.pkl", "milestone_1000.pkl"])
def test_raw_agent_state_is_not_unwrapped(monkeypatch, tmp_path, filename):
    class DummyAgent:
        def load_state_dict(self, state):
            self.state = state

    monkeypatch.setitem(
        AGENTS,
        "dummy_agent",
        lambda cfg: DummyAgent(),
    )

    write_config(tmp_path, TrainConfig(algo="dummy_agent"))

    state = {
        "agent": {"weights": [1.0, 2.0]},
        "rng_state": {"seed": 42},
        "checkpoint_version": 1,
    }

    path = tmp_path / filename

    save_pickle_atomic(state, path)

    loaded, _ = load_agent(path, (4, 4))

    assert loaded.state == state
