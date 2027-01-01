# Adding a reinforcement learning agent

This guide describes how to integrate a new algorithm with the shared
training, evaluation, checkpointing and Eden infrastructure.

## 1. Files to create or modify

Each algorithm should have its own implementation, experiment
configuration and tests.

```text
src/paper_soccer/agents/my_agent.py
src/paper_soccer/agents/__init__.py
configs/experiments/my_agent_quick.yaml
tests/test_my_agent.py
```

Use `tabular_q.py` as the reference implementation.

Avoid modifying the game engine, training runner or cluster scripts
unless the algorithm genuinely requires new shared functionality.

## 2. Agent interface

Every trainable agent must satisfy the `TrainableAgent` protocol
defined in `agents/base.py`.

Required methods:

| Method | Responsibility |
|---|---|
| `act(game, rng, deterministic=True)` | Select a legal action |
| `train_episode(game, opponent, side, rng, eps)` | Train for one complete episode |
| `state_dict()` | Serialize the agent and its training state |
| `load_state_dict(state)` | Restore the serialized state |

Required counters:

- `env_steps`: actual game moves made by both players during training.
- `decisions`: decisions made by the learning agent during training.
- `episodes`: completed training episodes.

The `train_episode()` method returns:

```python
{
    "moves": int,  # Game moves during this episode
    "win": int,    # 1 for a win, otherwise 0
}
```

The `act()` method must not update the model, training buffers,
training counters or other persistent training state.

When `deterministic=True`, disable exploration and stochastic policy
sampling, except for intentional tie-breaking using the supplied RNG.

## 3. Decision-to-decision environment

Use the shared adapter:

```python
from paper_soccer.training.decision_env import DecisionEnv

env = DecisionEnv(game, opponent, side, rng)
env.reset()

while not env.done:
    mask = env.action_masks()

    # Select a legal action and capture the current observation.
    # Perform algorithm-specific training using the transition.

    transition = env.step(action)
```

The adapter handles:

- opponent moves;
- consecutive decisions caused by bounces;
- terminal states;
- rewards from the learning agent's perspective;
- legal action masks;
- real environment step and decision counters.

There are eight possible actions. A mask value of `True` means
that the corresponding action is legal.

The adapter advances from one decision of the learning agent
to its next decision or to a terminal state.

The opponent may complete the game during `reset()`.
Always check `env.done` before selecting an action.

For consistency with the Tabular Q baseline, discounting is applied
per learning-agent decision unless an alternative convention is
explicitly defined and justified in the experiment.

At the end of an episode, update the cumulative agent counters:

```python
self.env_steps += env.env_steps
self.decisions += env.decisions
self.episodes += 1

return {
    "moves": env.env_steps,
    "win": int(env.reward == 1),
}
```

Simulated experience, replay-buffer sampling and gradient updates
must not increase the actual environment step counter.

The adapter is not a Gymnasium environment. Algorithms requiring
Gymnasium integration should introduce an appropriate wrapper.

## 4. Register the algorithm

Add a factory to `agents/__init__.py`:

```python
def _make_my_agent(cfg):
    from .my_agent import MyAgent

    return MyAgent(cfg)
```

Register it in the existing `AGENTS` mapping:

```python
"my_agent": _make_my_agent,
```

The factory receives a complete `TrainConfig`, including:

- board size and gate size;
- random seed;
- common training parameters;
- algorithm-specific parameters in `cfg.extra`;
- resolved execution device in `cfg.device`.

Validate algorithm-specific parameters and reject unknown keys.

Keep imports of numerical and neural-network libraries inside
factories or training modules.

Experiment planning must work without importing NumPy or PyTorch,
including on the Eden login node.

To support `training.self_play`, implement `snapshot()`, returning
an independent frozen policy that can be pickled, and add the
algorithm to `SELF_PLAY_CAPABLE_AGENTS`.

## 5. Experiment configuration

Create `configs/experiments/my_agent_quick.yaml`:

```yaml
base: ../base.yaml
name: my_agent_quick

seeds: [0]

training:
  algo: my_agent
  max_env_steps: 10000
  eval_games: 20

  milestones: [1000, 5000, 10000]

  extra:
    learning_rate: 0.001
```

The parameters under `extra` are examples. They must match the
parameters supported by the actual agent implementation.

Keep the shared experiment protocol unchanged when comparing
algorithms. In particular, use consistent evaluation seeds, boards,
environment budgets, opponents and evaluation settings.

The common epsilon schedule is supplied to `train_episode()`.
Algorithms that do not use epsilon-greedy exploration may ignore it.

Use explicit experiment names and separate output directories for
different scientific implementations or experimental conditions.

## 6. Checkpointing

The shared runner handles checkpoint files, resuming, CSV recovery,
run locking and completion markers.

The agent is responsible for serializing all state necessary to
continue training correctly, including, when applicable:

- model parameters;
- target networks;
- optimizer and scheduler state;
- replay buffers;
- unfinished rollout buffers;
- normalization statistics;
- algorithm-specific counters;
- private random number generator states.

The runner restores its own NumPy RNG, but cannot automatically
restore RNGs maintained by the agent or PyTorch.

Prefer device-independent checkpoint representations, so a model
trained on CUDA can also be loaded on a CPU.

Only load pickle checkpoints from trusted sources.

## 7. Metrics

The runner automatically records the shared training and evaluation
metrics.

Agents can optionally expose additional metrics:

```python
def metrics(self):
    return {
        "gradient_updates": self.gradient_updates,
        "simulated_steps": self.simulated_steps,
    }
```

Metric values must be finite numeric scalars.

Useful examples:

- gradient updates;
- replay buffer size;
- simulated environment steps;
- policy loss;
- value loss;
- TD loss;
- policy entropy.

Do not report unsupported measurements as zero. Zero should mean
that the measured quantity is genuinely zero.

The runner stores these optional metrics in `metrics.csv`.

## 8. Execution devices

Supported device requests are:

| Device | Description |
|---|---|
| cpu | CPU execution |
| cuda | NVIDIA GPU |
| mps | Apple Silicon GPU |
| auto | Select a supported available device |

Register an algorithm in `GPU_CAPABLE_AGENTS` only when CUDA
execution is implemented.

Register it in `MPS_CAPABLE_AGENTS` only when MPS execution
is supported.

An agent must explicitly place its tensors and models on the
resolved device. Requesting GPU resources does not automatically
make an algorithm GPU-capable.

Neural-network dependencies must be added through uv, and the
updated lockfile must be committed.

PyTorch is not required by the current Tabular Q baseline.
The neural dependency setup must be validated when the first
neural agent is introduced.

Do not include device-specific results in the same experiment
directory when the device is part of the scientific comparison.

## 9. Local development workflow

Install development and plotting dependencies:

```bash
uv sync --locked --extra dev --group plots
```

Preview the experiment:

```bash
uv run --no-sync scripts/run_experiment.py \
    configs/experiments/my_agent_quick.yaml \
    --output-dir results \
    --dry-run
```

Run one small CPU task:

```bash
uv run --no-sync scripts/run_experiment.py \
    configs/experiments/my_agent_quick.yaml \
    --output-dir results \
    --device cpu \
    --task-id 0
```

Compute the experiment output directory:

```bash
RESULT_DIR="$(uv run --no-sync scripts/run_experiment.py \
    configs/experiments/my_agent_quick.yaml \
    --output-dir results \
    --print-output-dir)"
```

Generate learning curves:

```bash
uv run --no-sync scripts/plot_checkpoint.py \
    --results "$RESULT_DIR" \
    --algo my_agent \
    --boards 4x4 \
    --seeds 0
```

Visualize a trained model:

```bash
uv run --no-sync scripts/play_visual.py \
    --board 4x4 \
    --player1 "$RESULT_DIR/my_agent_4x4_s0/final.pkl" \
    --player2 greedy
```

## 10. Eden cluster

See [Eden workflow](../cluster/EDEN.md) for the initial setup.

Preview a CPU submission on Eden:

```bash
bash cluster/submit.sh \
    00:15:00 \
    configs/experiments/my_agent_quick.yaml \
    --profile cpu \
    --task-id 0 \
    --dry-run
```

Remove `--dry-run` to submit the task when resources are available.

For CUDA-enabled algorithms, select `--profile gpu`.

Do not run actual training on the Eden login node.

## 11. Testing requirements

Before opening a pull request, verify:

- [ ] The agent satisfies the shared interface.
- [ ] All selected actions are legal.
- [ ] Both player perspectives work correctly.
- [ ] Bounces and terminal transitions are handled.
- [ ] Training counters follow the common definitions.
- [ ] Evaluation does not modify training state.
- [ ] Unsupported parameters are rejected.
- [ ] Serialization and restoration work.
- [ ] Interrupted training can be resumed.
- [ ] A small local experiment finishes successfully.
- [ ] Experiment plotting works.
- [ ] A trained model can be loaded for visualization.
- [ ] Accelerator execution is tested if advertised.

Run the complete test suite:

```bash
uv run --no-sync pytest -q
```

## 12. Current scope

The shared infrastructure currently provides:

- Tabular Q-learning as the reference agent;
- decision-to-decision interactions;
- training against random and greedy opponents;
- common evaluation against both opponents;
- experiment management and Slurm arrays;
- checkpoint recovery and reproducibility metadata;
- general agent loading and result visualization.

Shared neural observations, self-play opponent pools, model-based
simulation and neural training implementations are not yet provided.

These components should be introduced alongside algorithms that
actually require them, rather than as unused abstractions.
