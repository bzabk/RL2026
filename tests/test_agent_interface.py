import pytest

from paper_soccer.agents import (
    AGENTS,
    make_agent,
)
from paper_soccer.agents.base import TrainableAgent
from paper_soccer.agents.tabular_q import TabularQAgent
from paper_soccer.training.train_config import TrainConfig
from paper_soccer.training.runner import train
from paper_soccer.utils.io import load_pickle


def test_tabular_agent_matches_protocol():
    agent = make_agent(TrainConfig())

    assert isinstance(agent, TrainableAgent)


def test_tabular_agent_receives_parameters():
    cfg = TrainConfig(
        alpha=0.25,
        gamma=0.95,
    )

    agent = make_agent(cfg)

    assert agent.alpha == 0.25
    assert agent.gamma == 0.95


def test_unknown_algorithm():
    cfg = TrainConfig(algo="unknown")

    with pytest.raises(ValueError, match="Unknown algorithm"):
        make_agent(cfg)


def test_unsupported_parameters_are_rejected():
    cfg = TrainConfig(
        extra={"batch_size": 128},
    )

    with pytest.raises(
        ValueError,
        match="Unsupported tabular_q parameters",
    ):
        make_agent(cfg)


def test_invalid_extra_parameters():
    cfg = TrainConfig(extra=[])

    with pytest.raises(ValueError, match="mapping"):
        make_agent(cfg)


def test_runner_passes_complete_config(
    monkeypatch,
    tmp_path,
):
    def factory(cfg):
        assert cfg.board == "4x4"
        assert cfg.seed == 42
        assert cfg.extra["learning_rate"] == 0.25

        return TabularQAgent(
            alpha=cfg.extra["learning_rate"],
            gamma=cfg.gamma,
        )

    monkeypatch.setitem(
        AGENTS,
        "test_agent",
        factory,
    )

    cfg = TrainConfig(
        algo="test_agent",
        board="4x4",
        seed=42,
        out_dir=str(tmp_path / "run"),
        max_env_steps=100,
        milestones=(100,),
        eval_games=2,
        extra={"learning_rate": 0.25},
    )

    assert train(cfg) == "done"

    state = load_pickle(
        tmp_path / "run" / "final.pkl"
    )

    assert state["alpha"] == 0.25