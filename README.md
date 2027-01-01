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
uv run --no-sync scripts/run_experiment.py \
    configs/experiments/checkpoint_quick.yaml \
    --output-dir results \
    --dry-run
```

Run an experiment with three parallel training processes:

```bash
uv run --no-sync scripts/run_experiment.py \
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
uv run --no-sync scripts/train.py \
    --algo tabular_q \
    --board 4x4 \
    --seed 0 \
    --max-env-steps 200000 \
    --milestones 10000,50000,200000
```

## Neural agents (NumPy only)

`double_dqn` and `dyna_double_dqn` are implemented from scratch in NumPy and run
on the CPU. Quick local check (about a minute each):

```bash
uv run --no-sync scripts/run_experiment.py configs/experiments/double_dqn_quick.yaml
uv run --no-sync scripts/run_experiment.py configs/experiments/dyna_k5_quick.yaml
```

- `alpha` is the Adam learning rate (at most 0.01), not the tabular step size.
- Other settings go to `training.extra` in YAML, or `--extra KEY=VALUE` in
  `train.py`. Names and defaults: `DoubleDQNParams` in `agents/double_dqn.py`
  and `DynaParams` in `agents/dyna_double_dqn.py`.
- Values are stored from the perspective of the player to move. The bootstrap
  sign changes only when the turn does, and the moves of both players are used
  as experience.
- `gamma` is applied per elementary move, not per decision as in Tabular Q
  (`DecisionEnv` is therefore not used). This lets Dyna simulate one exact move
  without assuming anything about the opponent's reply.
- Dyna simulates `planning_steps` (K) alternative moves from visited states per
  real move. They fill `simulated_fraction` (rho) of each minibatch. The number
  of updates is the same as in Double DQN, so the comparison is compute-matched
  in updates, but not in wall-clock time.
- Plot with `scripts/plot_checkpoint.py --algo double_dqn --boards 4x4 --seeds 0`.
- `metrics.csv` logs gradient updates, simulated steps and simulation time.
- `ckpt.pkl` contains the replay buffers (up to about 50 MB). `final.pkl` and
  `milestone_*.pkl` contain only the policy and cannot resume training.

Experiment E5 (K = 0, 5, 10, 20) uses `double_dqn_full.yaml` and
`dyna_k5_full.yaml`, `dyna_k10_full.yaml`, `dyna_k20_full.yaml`. On Eden:

```bash
bash cluster/submit.sh 02:00:00 configs/experiments/double_dqn_full.yaml --profile cpu
```

## Self-play

`training.self_play` in YAML adds frozen earlier versions of the agent to the
training opponents (see `training/self_play.py`). It is off by default and works
for agents with a `snapshot()` method, currently the Double DQN family.

The effect of the opponents is measured with one algorithm in two variants,
`opponents_fixed.yaml` and `opponents_selfplay.yaml` (`*_quick.yaml` for a trial):

```bash
uv run --no-sync scripts/run_experiment.py configs/experiments/opponents_fixed.yaml --jobs 3
uv run --no-sync scripts/run_experiment.py configs/experiments/opponents_selfplay.yaml --jobs 3
uv run --no-sync scripts/show_progress.py configs/experiments/opponents_fixed.yaml configs/experiments/opponents_selfplay.yaml --watch
uv run --no-sync scripts/compare_experiments.py configs/experiments/opponents_fixed.yaml configs/experiments/opponents_selfplay.yaml
```

By default the remaining episodes use random and greedy. `self_play.opponents`
replaces them after the start phase, e.g. `{greedy: 1, minimax4: 1}` (weights).
`opponents_selfplay_minimax.yaml` uses it to add minimax to the training.

## Testing against minimax

`minimax<depth>` looks `depth` moves ahead with alpha-beta pruning. It is meant
mainly for testing: agents train against it only if `self_play.opponents` lists
it, and then it is no longer an independent test. On 8x10, depth 4 is about
as strong as greedy, and depth 6 beats greedy in about 87% of games.

```bash
uv run --no-sync scripts/evaluate_models.py configs/experiments/opponents_fixed.yaml configs/experiments/opponents_selfplay.yaml --opponents greedy minimax4 minimax6 --jobs 6
uv run --no-sync scripts/play_visual.py --board 8x10 --player1 minimax6 --player2 greedy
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
            metrics.csv
            ckpt.pkl
            milestone_*.pkl
            final.pkl
            done.json
```

- `config.json`: original training configuration.
- `meta.json`: hardware, software, Git revision, and training attempts.
- `train.csv`: training progress.
- `eval.csv`: evaluation results.
- `metrics.csv`: optional algorithm-specific metrics.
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
RESULT_DIR="$(uv run --no-sync scripts/run_experiment.py \
    configs/experiments/checkpoint_quick.yaml \
    --output-dir results \
    --print-output-dir)"
```

Generate the checkpoint plots for the Tabular Q-learning baseline:

```bash
uv run --no-sync scripts/plot_checkpoint.py \
    --results "$RESULT_DIR" \
    --algo tabular_q \
    --seeds 0
```

## Visualizing trained agents

```bash
uv run --no-sync scripts/play_visual.py \
    --board 4x4 \
    --player1 "$RESULT_DIR/tabular_q_4x4_s0/final.pkl" \
    --player2 greedy
```

## Adding an agent

See the [agent integration guide](docs/ADDING_AGENT.md).

Each agent implements the shared `TrainableAgent` interface
and registers a configuration-driven factory.

The shared infrastructure handles experiment execution,
checkpoint management, evaluation, metrics, plotting
and Eden submissions.

Tabular Q-learning is the reference implementation.

## Documentation

- [Experiment plan](docs/paper_soccer_init_plan.md)
- [RL algorithms](docs/paper_soccer_algorithms.md)
- [Eden cluster workflow](cluster/EDEN.md)
- [Adding a new agent](docs/ADDING_AGENT.md)
