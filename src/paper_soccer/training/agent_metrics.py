"""Collection of algorithm-specific training metrics."""

from collections.abc import Mapping
from numbers import Integral, Real
import math
import re


METRIC_FIELDS = [
    "episodes",
    "env_steps",
    "decisions",
    "wall_s",
    "phase",
    "metric",
    "value",
]


def collect_agent_metrics(agent) -> dict[str, int | float]:
    """Collect optional scalar metrics exposed by an agent."""

    provider = getattr(agent, "metrics", None)

    if provider is None:
        return {}

    if not callable(provider):
        raise TypeError("Agent metrics must be callable")

    raw = provider()

    if not isinstance(raw, Mapping):
        raise TypeError("Agent metrics must return a mapping")

    result = {}

    for name, value in raw.items():
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]*", name
        ):
            raise ValueError(f"Invalid metric name: {name}")

        if isinstance(value, bool):
            raise TypeError(
                f"Metric '{name}' must be numeric"
            )

        if isinstance(value, Integral):
            result[name] = int(value)

        elif isinstance(value, Real):
            value = float(value)

            if not math.isfinite(value):
                raise ValueError(
                    f"Metric '{name}' must be finite"
                )

            result[name] = value

        else:
            raise TypeError(
                f"Metric '{name}' must be numeric"
            )

    return dict(sorted(result.items()))