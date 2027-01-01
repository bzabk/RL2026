"""Registry of available agents with lazy imports."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .base import TrainableAgent
    from ..training.train_config import TrainConfig


def _make_tabular_q(
    cfg: TrainConfig,
) -> TrainableAgent:

    if cfg.extra:
        raise ValueError(
            f"Unsupported tabular_q parameters: "
            f"{sorted(cfg.extra)}"
        )

    from .tabular_q import TabularQAgent

    return TabularQAgent(
        alpha=cfg.alpha,
        gamma=cfg.gamma,
    )


def _make_neural(cfg: TrainConfig, agent_class) -> TrainableAgent:
    from ..game import parse_board

    known = agent_class.Params.__dataclass_fields__
    unknown = sorted(cfg.extra.keys() - known.keys())

    if unknown:
        raise ValueError(
            f"Unsupported {cfg.algo} parameters: {unknown}"
        )

    # alpha is the Adam learning rate here; tabular values diverge.
    if not 0 < cfg.alpha <= 0.01:
        raise ValueError(
            f"{cfg.algo} uses alpha as the Adam learning rate: "
            f"expected 0 < alpha <= 0.01, got {cfg.alpha}"
        )

    return agent_class(
        parse_board(cfg.board),
        cfg.gate_size,
        lr=cfg.alpha,
        gamma=cfg.gamma,
        seed=cfg.seed,
        params=agent_class.Params(**cfg.extra),
    )


def _make_double_dqn(cfg: TrainConfig) -> TrainableAgent:
    from .double_dqn import DoubleDQNAgent

    return _make_neural(cfg, DoubleDQNAgent)


def _make_dyna_double_dqn(cfg: TrainConfig) -> TrainableAgent:
    from .dyna_double_dqn import DynaDoubleDQNAgent

    return _make_neural(cfg, DynaDoubleDQNAgent)


AGENTS: dict[
    str,
    Callable[[TrainConfig], TrainableAgent],
] = {
    "tabular_q": _make_tabular_q,
    "double_dqn": _make_double_dqn,
    "dyna_double_dqn": _make_dyna_double_dqn,
}


GPU_CAPABLE_AGENTS: frozenset[str] = frozenset()
MPS_CAPABLE_AGENTS: frozenset[str] = frozenset()

# Agents with a snapshot() method, required by training.self_play.
SELF_PLAY_CAPABLE_AGENTS: frozenset[str] = frozenset({
    "double_dqn",
    "dyna_double_dqn",
})


def resolve_agent_device(cfg: TrainConfig) -> str:
    from ..training.devices import resolve_device

    return resolve_device(
        cfg.device,
        allow_cuda=cfg.algo in GPU_CAPABLE_AGENTS,
        allow_mps=cfg.algo in MPS_CAPABLE_AGENTS,
    )


def make_agent(cfg: TrainConfig) -> TrainableAgent:
    """Create an agent from a complete training configuration."""

    if cfg.algo not in AGENTS:
        raise ValueError(
            f"Unknown algorithm '{cfg.algo}'. "
            f"Available: {sorted(AGENTS)}"
        )

    if not isinstance(cfg.extra, dict) or not all(
        isinstance(key, str) for key in cfg.extra
    ):
        raise ValueError(
            "Agent extra parameters must be a mapping "
            "with string keys"
        )

    resolved = replace(
        cfg,
        device=resolve_agent_device(cfg),
    )

    return AGENTS[cfg.algo](resolved)


def __getattr__(name: str):
    """Preserve compatibility with older imports."""

    if name == "TabularQAgent":
        from .tabular_q import TabularQAgent

        return TabularQAgent

    raise AttributeError(name)