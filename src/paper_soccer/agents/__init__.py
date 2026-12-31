"""Registry of available agents with lazy imports."""


def _make_tabular_q(**kwargs):
    from .tabular_q import TabularQAgent

    return TabularQAgent(**kwargs)


AGENTS = {
    "tabular_q": _make_tabular_q,
}

# Agents that explicitly support GPU execution.
GPU_CAPABLE_AGENTS: frozenset[str] = frozenset()

def make_agent(algo: str, **kwargs):
    if algo not in AGENTS:
        raise ValueError(
            f"Unknown algorithm '{algo}'. "
            f"Available: {sorted(AGENTS)}"
        )

    return AGENTS[algo](**kwargs)


def __getattr__(name: str):
    # Preserve compatibility with older imports.
    if name == "TabularQAgent":
        from .tabular_q import TabularQAgent

        return TabularQAgent

    raise AttributeError(name)