"""Build reproducible experiment plans from YAML configurations."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import yaml

from ..agents import AGENTS, SELF_PLAY_CAPABLE_AGENTS
from .config import ExperimentConfig
from .run_state import experiment_parameters
from .train_config import TrainConfig


@dataclass(frozen=True)
class ExperimentPlan:
    name: str
    config_hash: str
    directory: Path
    runs: tuple[TrainConfig, ...]

    @property
    def n_runs(self) -> int:
        return len(self.runs)


def build_plan(
    experiment: ExperimentConfig,
    output_dir: str | Path = "results",
    time_limit_min: float = 0.0,
    resume: bool = True,
    device: str = "cpu",
) -> ExperimentPlan:
    """Expand an experiment into independent training runs."""
    template = TrainConfig(**experiment.training)

    if template.algo not in AGENTS:
        raise ValueError(f"Unknown algorithm: {template.algo}")

    # Fail while planning, before a job waits in the Slurm queue.
    if template.self_play and template.algo not in SELF_PLAY_CAPABLE_AGENTS:
        raise ValueError(
            f"{template.algo} does not support self-play. "
            f"Supported: {sorted(SELF_PLAY_CAPABLE_AGENTS)}"
        )

    parameters = experiment_parameters(template)

    # Board and seed identify individual runs, not the
    # shared training configuration.
    parameters.pop("board")
    parameters.pop("seed")

    serialized = json.dumps(
        parameters,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    config_hash = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:12]

    directory = (
        Path(output_dir).expanduser().resolve()
        / f"{experiment.name}_{config_hash}"
    )

    runs = []

    for board in experiment.boards:
        for seed in experiment.seeds:
            run_name = f"{template.algo}_{board}_s{seed}"

            runs.append(
                TrainConfig(
                    **experiment.training,
                    board=board,
                    seed=seed,
                    out_dir=str(directory / run_name),
                    time_limit_min=time_limit_min,
                    resume=resume,
                    device=device,
                )
            )

    return ExperimentPlan(
        name=experiment.name,
        config_hash=config_hash,
        directory=directory,
        runs=tuple(runs),
    )

def write_snapshot(
    experiment: ExperimentConfig,
    plan: ExperimentPlan,
    path: str | Path,
) -> None:
    """Save a self-contained experiment configuration."""
    parameters = experiment_parameters(plan.runs[0])

    parameters.pop("board")
    parameters.pop("seed")

    snapshot = {
        "name": experiment.name,
        "boards": list(experiment.boards),
        "seeds": list(experiment.seeds),
        "training": parameters,
    }

    path = Path(path)

    # Never overwrite an existing submission snapshot.
    with path.open("x", encoding="utf-8") as file:
        yaml.safe_dump(
            snapshot,
            file,
            sort_keys=False,
        )