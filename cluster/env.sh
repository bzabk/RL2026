#!/usr/bin/env bash

# Shared project environment.
# Compatible with Bash and Zsh.
# Usage: source cluster/env.sh

if [[ -n "${BASH_VERSION:-}" ]]; then
    _env_file="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION:-}" ]]; then
    _env_file="${(%):-%x}"
else
    echo "Unsupported shell. Use Bash or Zsh." >&2
    return 1
fi

_repo_root="$(cd "$(dirname "$_env_file")/.." && pwd)"

# Personal configuration
if [[ -f "$_repo_root/.env" ]]; then
    set -a
    source "$_repo_root/.env"
    set +a
fi

# SSH and Slurm
export EDEN_SSH_HOST="${EDEN_SSH_HOST:-eden}"
export SLURM_PARTITION="${SLURM_PARTITION:-student}"

if [[ -n "${SBATCH_ACCOUNT:-}" ]]; then
    export SBATCH_ACCOUNT
    export SLURM_ACCOUNT="${SLURM_ACCOUNT:-$SBATCH_ACCOUNT}"
    export SALLOC_ACCOUNT="${SALLOC_ACCOUNT:-$SBATCH_ACCOUNT}"
fi

# Storage
if [[ -n "${TEAM_STORAGE:-}" ]]; then
    umask 0002
    _runs="$TEAM_STORAGE/runs/$USER"
else
    _runs="$HOME/runs/RL2026"
fi

export OUTPUT_DIR="${OUTPUT_DIR:-$_runs/outputs}"
export LOG_DIR="${LOG_DIR:-$_runs/logs}"

# uv
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"

# CPU threading
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

unset _env_file _repo_root _runs