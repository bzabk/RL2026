"""Pętla treningowa odporna na przerwanie joba (checkpointy + --resume).

Układ katalogu runu (``out_dir``)::

    config.json            # pełna konfiguracja + wersja kodu (git) - odtwarzalność
    ckpt.pkl               # ostatni checkpoint (agent + stan RNG + liczniki) - do --resume
    milestone_<N>.pkl      # agent po N krokach środowiska (do E2 / turnieju)
    final.pkl              # agent po zakończeniu
    train.csv              # postęp treningu
    eval.csv               # ewaluacja vs random/greedy (obie strony), w punktach kontrolnych
    done.json              # znacznik "ukończone" (ponowne sbatch nic nie psuje)
"""
from __future__ import annotations

from dataclasses import replace
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from ..agents import make_agent, resolve_agent_device
from ..evaluation.arena import evaluate_vs
from ..game import PaperSoccerGame, parse_board
from ..opponents import GreedyOpponent, RandomOpponent, make_opponent
from ..utils.io import (
    CsvLogger,
    load_pickle,
    restore_csv,
    save_pickle_atomic,
    write_json_atomic,
)
from .run_state import prepare_run, run_lock
from .self_play import SelfPlayParams, SelfPlayPool
from .train_config import TrainConfig
from .metadata import RunMetadata
from .agent_metrics import METRIC_FIELDS, collect_agent_metrics

TRAIN_FIELDS = ["episodes", "env_steps", "decisions", "eps", "avg_moves", "train_win_rate",
                "n_states", "wall_s"]
EVAL_FIELDS = ["algo", "board", "seed", "episodes", "env_steps", "decisions", "train_wall_s",
               "n_states", "opponent", "side", "games", "opening_moves", "wins", "win_rate", "avg_moves",
               "avg_bounces", "reasons"]



def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True, cwd=Path(__file__).parent).strip()
    except Exception:
        return "unknown"


class _StopFlag:
    """SIGTERM/SIGUSR1 (scancel, limit czasu) -> dokończ epizod, zapisz checkpoint, wyjdź."""

    def __init__(self):
        self.set = False
        # Windows has no SIGUSR1.
        names = ("SIGTERM", "SIGUSR1")
        for sig in (getattr(signal, n) for n in names if hasattr(signal, n)):
            try:
                signal.signal(sig, self._handler)
            except (ValueError, OSError):  # np. nie w głównym wątku
                pass

    def _handler(self, signum, frame):
        self.set = True


def train(cfg: TrainConfig) -> str:
    """Execute training and record reproducibility metadata."""
    out = Path(cfg.out_dir)

    with run_lock(out):
        git_rev = _git_rev()

        prepare_run(out, cfg, git_rev)

        # Completed runs remain unchanged.
        if (out / "done.json").exists():
            return _train(cfg)

        metadata = RunMetadata(
            out,
            git_rev,
            requested_device=cfg.device,
        )

        try:
            device = resolve_agent_device(cfg)
            metadata.set_device(device)

            status = _train(
                replace(cfg, device=device)
            )

        except BaseException as exc:
            status = (
                "interrupted"
                if isinstance(exc, KeyboardInterrupt)
                else "failed"
            )

            try:
                metadata.finish(
                    status,
                    error_type=type(exc).__name__,
                )
            except OSError as metadata_error:
                print(
                    "[metadata] Failed to save attempt status: "
                    f"{metadata_error}",
                    flush=True,
                )

            raise

        metadata.finish(status)

        return status


def _train(cfg: TrainConfig) -> str:
    """Internal training loop."""
    out = Path(cfg.out_dir)

    if (out / "done.json").exists():
        print(f"[train] {out} już ukończony - pomijam")
        return "done"

    board = parse_board(cfg.board)
    game = PaperSoccerGame(board[0], board[1], cfg.gate_size)
    agent = make_agent(cfg)
    rng = np.random.default_rng(cfg.seed)
    pool = None
    if cfg.self_play:
        pool = SelfPlayPool(
            SelfPlayParams.from_config(cfg.self_play), agent, cfg.max_env_steps
        )

    wall_before = 0.0
    next_milestone = 0
    ms = sorted(cfg.milestones)

    last_eval = {"steps": -1}
    window_moves = []
    window_wins = []

    ckpt_path = out / "ckpt.pkl"

    if cfg.resume and ckpt_path.exists():
        ck = load_pickle(ckpt_path)

        if "log_offsets" not in ck:
            raise SystemExit(
                f"Legacy checkpoint without CSV offsets: {ckpt_path}. "
                "Keep this run and use a new output directory."
            )

        agent.load_state_dict(ck["agent"])
        rng.bit_generator.state = ck["rng_state"]

        if pool is not None:
            pool.load_state_dict(ck["self_play"])

        wall_before = ck["wall_s"]
        next_milestone = ck["next_milestone"]

        last_eval["steps"] = ck["last_eval_steps"]
        window_moves = ck["window_moves"]
        window_wins = ck["window_wins"]

        restore_csv(
            out / "train.csv",
            ck["log_offsets"]["train"],
        )

        restore_csv(
            out / "eval.csv",
            ck["log_offsets"]["eval"],
        )

        restore_csv(
            out / "metrics.csv",
            ck["log_offsets"].get("metrics", 0),
        )

        print(
            f"[train] resumed: episodes={agent.episodes}, "
            f"env_steps={agent.env_steps}"
        )

    elif not cfg.resume and ckpt_path.exists():
        raise SystemExit(
            f"{ckpt_path} already exists. "
            "Use --resume or a different output directory."
        )

    elif any(
            (out / name).exists()
            for name in ("train.csv", "eval.csv", "metrics.csv", "final.pkl")
    ):
        raise SystemExit(
            f"Training artifacts exist without a checkpoint: {out}. "
            "Use a different output directory."
        )

    train_log = CsvLogger(out / "train.csv", TRAIN_FIELDS)
    eval_log = CsvLogger(out / "eval.csv", EVAL_FIELDS)
    metric_log = CsvLogger(out / "metrics.csv", METRIC_FIELDS)
    opponents = [RandomOpponent(), GreedyOpponent()]
    eval_opponents = [RandomOpponent(), GreedyOpponent()]
    stop = _StopFlag()
    t0 = time.monotonic()

    def wall() -> float:
        return wall_before + (time.monotonic() - t0)

    def log_metrics(phase: str):
        metrics = collect_agent_metrics(agent)

        common = {
            "episodes": agent.episodes,
            "env_steps": agent.env_steps,
            "decisions": agent.decisions,
            "wall_s": round(wall(), 2),
            "phase": phase,
        }

        for name, value in metrics.items():
            metric_log.log({
                **common,
                "metric": name,
                "value": value,
            })

    def save_policy(path: Path):
        # Neural agents skip the replay buffers here: only ckpt.pkl resumes training.
        export = getattr(agent, "policy_state_dict", agent.state_dict)
        save_pickle_atomic(export(), path)

    def save_ckpt():
        log_offsets = {
            "train": train_log.checkpoint_offset(),
            "eval": eval_log.checkpoint_offset(),
            "metrics": metric_log.checkpoint_offset(),
        }

        save_pickle_atomic(
            {
                "checkpoint_version": 2,
                "agent": agent.state_dict(),
                "rng_state": rng.bit_generator.state,
                "self_play": pool.state_dict() if pool is not None else None,
                "wall_s": wall(),
                "next_milestone": next_milestone,
                "last_eval_steps": last_eval["steps"],
                "window_moves": list(window_moves),
                "window_wins": list(window_wins),
                "log_offsets": log_offsets,
            },
            ckpt_path,
        )

    def evaluate(tag_steps: int):
        if last_eval["steps"] == agent.env_steps:   # ten sam stan już ewaluowany (np. milestone = koniec)
            return
        last_eval["steps"] = agent.env_steps
        for opp in eval_opponents:
            for row in evaluate_vs(agent, opp, board, cfg.eval_games, seed=cfg.seed,
                                   gate_size=cfg.gate_size, opening_moves=cfg.eval_opening_moves):
                eval_log.log({"algo": cfg.algo, "board": cfg.board, "seed": cfg.seed,
                              "episodes": agent.episodes, "env_steps": agent.env_steps,
                              "decisions": agent.decisions, "train_wall_s": round(wall(), 2),
                              "n_states": getattr(agent, "n_states", None), **row})
        log_metrics("eval")

        print(f"[eval] env_steps={agent.env_steps} (punkt {tag_steps})", flush=True)

    if not ckpt_path.exists():
        save_ckpt()

    last_ckpt = time.monotonic()
    status = "done"
    decay_steps = max(1.0, cfg.eps_decay_frac * cfg.max_env_steps)
    episodes_this_run = 0

    while agent.env_steps < cfg.max_env_steps:
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * agent.env_steps / decay_steps)
        side = -1 if agent.episodes % 2 == 0 else 1          # równowaga stron
        opp = None
        if pool is not None:
            pool.update(agent)
            opp = pool.draw(rng)
        if opp is None:
            opp = opponents[1] if rng.random() < cfg.greedy_frac else opponents[0]
        info = agent.train_episode(game, opp, side, rng, eps)
        episodes_this_run += 1
        window_moves.append(info["moves"])
        window_wins.append(info["win"])

        if agent.episodes % cfg.log_every == 0:
            train_log.log({"episodes": agent.episodes, "env_steps": agent.env_steps,
                           "decisions": agent.decisions, "eps": round(eps, 4),
                           "avg_moves": round(float(np.mean(window_moves)), 2),
                           "train_win_rate": round(float(np.mean(window_wins)), 4),
                           "n_states": getattr(agent, "n_states", None), "wall_s": round(wall(), 1)})
            log_metrics("train")
            window_moves, window_wins = [], []

        while next_milestone < len(ms) and agent.env_steps >= ms[next_milestone]:
            save_policy(out / f"milestone_{ms[next_milestone]}.pkl")
            evaluate(ms[next_milestone])
            next_milestone += 1

        if time.monotonic() - last_ckpt > cfg.ckpt_every_s:
            save_ckpt()
            last_ckpt = time.monotonic()

        over_limit = cfg.time_limit_min > 0 and (time.monotonic() - t0) > cfg.time_limit_min * 60
        test_stop = cfg.stop_after_episodes and episodes_this_run >= cfg.stop_after_episodes
        if stop.set or over_limit or test_stop:
            status = "stopped"
            break

    if status == "done":
        save_policy(out / "final.pkl")

        evaluate(agent.env_steps)

        save_ckpt()

        write_json_atomic(
            {
                "env_steps": agent.env_steps,
                "episodes": agent.episodes,
                "wall_s": wall(),
                "n_states": getattr(agent, "n_states", None),
            },
            out / "done.json",
        )

    else:
        save_ckpt()

        print(
            f"[train] stopped at env_steps={agent.env_steps}; "
            "use --resume",
            flush=True,
        )

    train_log.close()
    eval_log.close()
    metric_log.close()
    return status
