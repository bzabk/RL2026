import csv
import json

import numpy as np
import pytest

from paper_soccer.training.agent_metrics import (
    collect_agent_metrics,
)
from paper_soccer.training.runner import TrainConfig, train
from paper_soccer.utils.io import (
    load_pickle,
    save_pickle_atomic,
)


def test_metrics_are_optional():
    assert collect_agent_metrics(object()) == {}


def test_numpy_metrics_are_supported():

    class Agent:
        def metrics(self):
            return {
                "loss": np.float32(0.5),
                "updates": np.int64(100),
            }

    metrics = collect_agent_metrics(Agent())

    assert metrics == {
        "loss": 0.5,
        "updates": 100,
    }

    assert type(metrics["loss"]) is float
    assert type(metrics["updates"]) is int


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_non_finite_metrics_are_rejected(value):

    class Agent:
        def metrics(self):
            return {"loss": value}

    with pytest.raises(ValueError, match="finite"):
        collect_agent_metrics(Agent())


@pytest.mark.parametrize(
    "value",
    ["invalid", True, [1, 2]],
)
def test_non_numeric_metrics_are_rejected(value):

    class Agent:
        def metrics(self):
            return {"loss": value}

    with pytest.raises(TypeError, match="numeric"):
        collect_agent_metrics(Agent())


def make_config(out, **kwargs):

    parameters = {
        "out_dir": str(out),
        "max_env_steps": 500,
        "milestones": (200, 500),
        "eval_games": 2,
        "log_every": 1,
    }

    parameters.update(kwargs)

    return TrainConfig(**parameters)


def read_metrics(out):
    with (out / "metrics.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def test_training_writes_metrics(tmp_path):
    out = tmp_path / "run"

    assert train(make_config(out)) == "done"

    rows = read_metrics(out)

    assert rows

    names = {row["metric"] for row in rows}

    assert names == {
        "q_table_states",
        "gradient_updates",
        "simulated_steps",
    }

    done = json.loads(
        (out / "done.json").read_text()
    )

    final_metrics = {
        row["metric"]: float(row["value"])
        for row in rows
        if row["phase"] == "eval"
        and int(row["env_steps"]) == done["env_steps"]
    }

    assert final_metrics["q_table_states"] == done["n_states"]
    assert final_metrics["gradient_updates"] == 0
    assert final_metrics["simulated_steps"] == 0


def test_resume_from_checkpoint_without_metrics_offset(tmp_path):
    out = tmp_path / "run"

    assert train(
        make_config(out, stop_after_episodes=1)
    ) == "stopped"

    checkpoint_path = out / "ckpt.pkl"

    checkpoint = load_pickle(checkpoint_path)

    checkpoint["log_offsets"].pop("metrics")

    save_pickle_atomic(
        checkpoint,
        checkpoint_path,
    )

    (out / "metrics.csv").unlink()

    assert train(
        make_config(out, resume=True)
    ) == "done"

    assert read_metrics(out)