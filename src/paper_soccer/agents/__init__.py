"""Registry of available agents with lazy imports."""

from __future__ import annotations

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


AGENTS: dict[
    str,
    Callable[[TrainConfig], TrainableAgent],
] = {
    "tabular_q": _make_tabular_q,
}


GPU_CAPABLE_AGENTS: frozenset[str] = frozenset()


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

    return AGENTS[cfg.algo](cfg)


def __getattr__(name: str):
    """Preserve compatibility with older imports."""

    if name == "TabularQAgent":
        from .tabular_q import TabularQAgent

        return TabularQAgent

    raise AttributeError(name)