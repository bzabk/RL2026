
# Eden cluster workflow

Eden is the Slurm computing cluster of the Faculty of Mathematics
and Information Science, Warsaw University of Technology.

This project supports CPU-based experiments and provides Slurm GPU
resource profiles for agents that implement GPU execution.

## 1. SSH connection

When connecting from outside the faculty network, use the faculty
SSH bastion.

Example `~/.ssh/config`:

```sshconfig
Host mini-bastion
    HostName ssh.mini.pw.edu.pl
    User YOUR_BASTION_LOGIN
    ServerAliveInterval 60
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 4h

Host eden
    HostName eden.mini.pw.edu.pl
    User YOUR_EDEN_LOGIN
    ProxyJump mini-bastion
    ServerAliveInterval 60
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 4h
```

Connect:

```bash
ssh eden
```

Personal usernames and SSH configuration must not be committed.

## 2. First-time setup

On Eden:

```bash
mkdir -p ~/projects
cd ~/projects

git clone https://github.com/bzabk/RL2026.git
cd RL2026

cp .env.example .env
chmod 600 .env
nano .env
```

When testing an algorithm under development, switch to its
published feature branch before installing dependencies.

Set your course-specific Slurm account:

```bash
SBATCH_ACCOUNT=YOUR_COURSE_ACCOUNT
SLURM_PARTITION=student
```

Check your available associations:

```bash
sacctmgr show assoc user="$USER" format=Account%40,Partition%20
```

Optional configuration includes email notifications and shared storage.
See `.env.example`.

Install the Python environment:

```bash
source cluster/env.sh
bash cluster/setup_env.sh
```

Dependencies are installed through the committed `uv.lock`.

The setup script deliberately avoids importing numerical libraries.
The Eden login node and compute nodes may expose different CPU
instruction sets.

Do not run training or the complete test suite on the login node.

## 3. Storage layout

Default layout:

```text
~/projects/RL2026/
    .env
    .venv/
    source code

~/runs/RL2026/
    outputs/
    logs/
```

Each project uses its own `.venv`.

Package caches may be shared between projects. Personal quotas and
course storage limits should be checked before running large experiments.

`TEAM_STORAGE`, `OUTPUT_DIR`, and `LOG_DIR` can override the default
storage layout.

## 4. Updating the repository

```bash
cd ~/projects/RL2026

git pull --ff-only

uv sync --locked --extra dev
```

Do not update the source checkout or its environment while jobs
using that checkout are running or waiting in the queue.

Submitted jobs record the expected Git revision and refuse to start
if the working tree has changed.

## 5. Previewing a submission

```bash
bash cluster/submit.sh \
    00:15:00 \
    configs/experiments/checkpoint_quick.yaml \
    --dry-run
```

Dry runs do not submit jobs or allocate computing resources.

They display the task mapping, configuration hash, output directory,
requested resources, and effective training time limit.

## 6. CPU experiments

Submit one task for a small integration test:

```bash
bash cluster/submit.sh \
    00:15:00 \
    configs/experiments/checkpoint_quick.yaml \
    --task-id 0
```

Submit an entire experiment:

```bash
bash cluster/submit.sh \
    02:00:00 \
    configs/experiments/checkpoint_full.yaml \
    --profile cpu \
    --max-parallel 2
```

Example with custom resources:

```bash
bash cluster/submit.sh \
    12:00:00 \
    configs/experiments/checkpoint_ultra.yaml \
    --profile cpu \
    --cpus 1 \
    --mem 16G \
    --max-parallel 3
```

Each Slurm array task executes one independent training run.

Every submission creates a self-contained snapshot of its experiment
configuration. Later modifications to the original YAML file do not
affect submitted tasks.

## 7. Resource profiles

| Resource | CPU profile | GPU profile |
|---|---:|---:|
| CPUs per task | 1 | 4 |
| Memory per task | 8G | 16G |
| GPUs per task | 0 | 1 |
| Maximum concurrent tasks | 2 | 1 |

The CPU count, memory, and concurrency can be overridden.

GPU allocation:

```bash
bash cluster/submit.sh \
    04:00:00 \
    configs/experiments/YOUR_NEURAL_EXPERIMENT.yaml \
    --profile gpu \
    --max-parallel 1
```

GPU submissions are accepted only for algorithms registered in
`GPU_CAPABLE_AGENTS`.

The CPU profile passes `--device cpu` to the training runner.
The GPU profile passes `--device cuda`.

The Tabular Q-learning baseline is CPU-only. GPU resource allocation
does not by itself implement GPU training.

Neural dependencies must be installed through uv and validated on
the target compute node when a neural agent is introduced.

See the [agent integration guide](../docs/ADDING_AGENT.md) for
instructions on registering supported execution devices.

## 8. Monitoring jobs

```bash
squeue --me
sfree

sacct -j JOB_ID \
    --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList

scancel JOB_ID
```

Check the output logs under:

```text
~/runs/RL2026/logs/submissions/
```

Each submission directory contains its configuration snapshot and
Slurm logs.

Avoid requesting more resources than necessary.

## 9. Checkpoints and resuming

The training runner saves the agent state, random number generator
state, counters, evaluation progress, and CSV file offsets.

The training time limit is shorter than the Slurm time limit,
reserving time for checkpoint serialization.

To resume interrupted tasks, submit the same experiment again:

```bash
bash cluster/submit.sh \
    02:00:00 \
    configs/experiments/checkpoint_full.yaml
```

Compatible interrupted runs are resumed. Completed runs are skipped.

A controlled interruption returns exit code 3, which Slurm may
classify as a failed job. This does not necessarily mean that the
training checkpoint is invalid.

Check the run directory and logs before resubmitting.

## 10. Synchronizing results

Run these commands on your local computer, not on Eden.

Preview synchronization:

```bash
bash cluster/sync_results.sh --dry-run
```

Download configurations, metadata, CSV metrics, and logs:

```bash
bash cluster/sync_results.sh
```

Include models and checkpoints:

```bash
bash cluster/sync_results.sh --all
```

Skip Slurm logs:

```bash
bash cluster/sync_results.sh --no-logs
```

Local destinations:

```text
results/
logs/eden/
```

The synchronization script discovers storage paths from the remote
environment and does not delete local files.

Synchronizing active runs is useful for monitoring, but final
artifact synchronization should be performed after training stops
or completes. Large checkpoints are excluded by default.

## 11. Reproducibility

Each run stores its original training configuration and a history of
training attempts in `meta.json`.

Metadata includes Git revision, Python and package versions, execution
environment, Slurm identifiers, elapsed time, and process peak memory.

Config hashes identify training settings, not source code revisions.
When changing the scientific implementation, use a new experiment
name or output directory to avoid mixing old and new results.

Keep important results backed up outside the cluster.

## 12. Cluster integration checklist

- [x] Dependency installation with uv
- [x] Lightweight experiment planning on the Eden login node
- [x] NumPy compatibility verified on stud-2
- [x] Slurm dry-run configuration
- [x] Remote storage discovery over SSH
- [ ] End-to-end CPU training submission
- [ ] Checkpoint recovery on the shared cluster filesystem
- [ ] GPU execution with a neural agent
