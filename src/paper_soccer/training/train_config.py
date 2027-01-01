"""Training configuration independent of numerical dependencies."""

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    algo: str = "tabular_q"
    board: str = "4x4"
    gate_size: int = 2
    seed: int = 0
    out_dir: str = "results/run"

    max_env_steps: int = 1_000_000

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.5

    greedy_frac: float = 0.5

    alpha: float = 0.1
    gamma: float = 0.99

    milestones: tuple = (
        10_000,
        50_000,
        100_000,
        500_000,
        1_000_000,
    )

    eval_games: int = 200
    eval_opening_moves: int = 2

    log_every: int = 1000
    ckpt_every_s: float = 300.0

    time_limit_min: float = 0.0
    device: str = "cpu"
    resume: bool = False
    stop_after_episodes: int = 0

    extra: dict = field(default_factory=dict)

    # Empty: fixed opponents only. See training/self_play.py for the keys.
    self_play: dict = field(default_factory=dict)
