# Paper Soccer RL

Comparison of reinforcement learning agents in the Paper Soccer game.

The project investigates playing strength, sample efficiency, training
stability, and computational cost across different RL algorithms and board sizes.

## Setup

Requirements:

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/bzabk/RL2026.git
cd RL2026

uv sync --locked --extra dev
uv run --no-sync pytest -q
```

For plotting, install the optional `plots` dependency group:

```bash
uv sync --locked --extra dev --group plots
```

## Repository structure

```text
configs/
    base.yaml
    experiments/       # Experiment definitions
cluster/
    EDEN.md            # Eden cluster documentation
    env.sh             # Project environment
    setup_env.sh       # Environment setup
    submit.sh          # Slurm job submission
    sync_results.sh    # Remote artifact synchronization
    slurm/train.sbatch
scripts/
    train.py           # Single-agent training
    run_experiment.py  # Local and Slurm experiment runner
    plot_checkpoint.py
    play_demo.py
    play_visual.py
src/paper_soccer/
    game.py            # Core game engine
    opponents.py       # Baseline opponents
    agents/            # RL agents and registry
    evaluation/        # Evaluation protocol
    training/          # Training and experiment management
    utils/             # Artifact serialization
tests/
docs/
```

## Running experiments locally

Preview an experiment without training:

```bash
uv run scripts/run_experiment.py \
    configs/experiments/checkpoint_quick.yaml \
    --output-dir results \
    --dry-run
```

Run an experiment with three parallel training processes:

```bash
uv run scripts/run_experiment.py \
    configs/experiments/checkpoint_quick.yaml \
    --output-dir results \
    --jobs 3
```

Available checkpoint profiles:

| Profile | Steps per run | Seeds | Runs |
|---|---:|---:|---:|
| quick | 10,000 | 1 | 3 |
| full | 200,000 | 3 | 9 |
| medium | 2,000,000 | 3 | 9 |
| long | 5,000,000 | 5 | 15 |
| ultra | 20,000,000 | 5 | 15 |

All profiles use the 4x4, 6x8, and 8x10 boards.

## Single-agent training

```bash
uv run scripts/train.py \
    --algo tabular_q \
    --board 4x4 \
    --seed 0 \
    --max-env-steps 200000 \
    --milestones 10000,50000,200000
```

## Eden cluster

See [Eden cluster documentation](cluster/EDEN.md) for SSH setup,
environment configuration, Slurm submission, monitoring, and artifact
synchronization.

Example CPU experiment on the Eden login node:

```bash
bash cluster/submit.sh \
    00:15:00 \
    configs/experiments/checkpoint_quick.yaml \
    --max-parallel 2
```

Use `--dry-run` to preview the submission without allocating resources.

## Experiment outputs

Experiments are identified by their name and a hash of the shared
training configuration:

```text
results/
    experiment_name_config_hash/
        tabular_q_4x4_s0/
            config.json
            meta.json
            train.csv
            eval.csv
            ckpt.pkl
            milestone_*.pkl
            final.pkl
            done.json
```

- `config.json`: original training configuration.
- `meta.json`: hardware, software, Git revision, and training attempts.
- `train.csv`: training progress.
- `eval.csv`: evaluation results.
- `ckpt.pkl`: latest resumable checkpoint.
- `milestone_*.pkl`: intermediate agent states.
- `final.pkl`: final trained agent.
- `done.json`: completion marker.

Repeated executions automatically resume compatible interrupted runs
and skip completed runs.

The configuration hash identifies training parameters, not the Git
revision. Use a new experiment name or output directory when changes
to implementation affect the scientific meaning of an experiment.

Completed runs created before checkpoint format version 2 remain
readable. Interrupted legacy runs without CSV checkpoint offsets
cannot be resumed by the new recovery mechanism.

## Plotting results

Obtain the experiment output directory:

```bash
RESULT_DIR="$(uv run scripts/run_experiment.py \
    configs/experiments/checkpoint_quick.yaml \
    --output-dir results \
    --print-output-dir)"
```

Generate the checkpoint plots for the Tabular Q-learning baseline:

```bash
uv run --group plots scripts/plot_checkpoint.py \
    --results "$RESULT_DIR" \
    --seeds 0
```

## Adding an agent

1. Implement the agent under `src/paper_soccer/agents/`.
2. Register its factory in `agents/__init__.py`.
3. Implement training, action selection, serialization, and restoration.
4. Add tests for action legality and checkpoint recovery.
5. Define experiment configurations under `configs/`.
6. Register GPU capability only if the agent supports GPU execution.

## Documentation

- [Experiment plan](docs/paper_soccer_init_plan.md)
- [RL algorithms](docs/paper_soccer_algorithms.md)
- [Eden cluster workflow](cluster/EDEN.md)
