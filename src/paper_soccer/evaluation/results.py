"""Algorithm-independent experiment result analysis."""

from pathlib import Path
import csv
import json
import math
import statistics as stats


BOARDS = ("4x4", "6x8", "8x10")
OPPONENTS = ("random", "greedy")


def read_run(folder: Path):

    cfg = json.loads(
        (folder / "config.json").read_text()
    )

    done = json.loads(
        (folder / "done.json").read_text()
    )

    algo = cfg["algo"]
    board = cfg["board"]
    seed = int(cfg["seed"])

    milestones = sorted(set(map(int, cfg["milestones"])))
    budget = int(cfg["max_env_steps"])

    if (
        not milestones
        or milestones[-1] != budget
        or min(milestones) <= 0
    ):
        raise ValueError(f"{folder}: invalid milestones")

    expected = {
        (opponent, side)
        for opponent in OPPONENTS
        for side in (-1, 1)
    }

    by_step = {}

    with (folder / "eval.csv").open(newline="") as stream:

        for row in csv.DictReader(stream):

            if (
                row["board"] != board
                or int(row["seed"]) != seed
                or row["algo"] != algo
            ):
                raise ValueError(
                    f"{folder}: CSV does not match config"
                )

            step = int(row["env_steps"])
            key = (row["opponent"], int(row["side"]))

            if key not in expected:
                raise ValueError(
                    f"{folder}: invalid evaluation pair {key}"
                )

            by_step.setdefault(step, {})[key] = row

    final_step = int(done["env_steps"])

    valid_steps = sorted(
        step
        for step, rows in by_step.items()
        if step <= final_step and set(rows) == expected
    )

    if (
        not valid_steps
        or valid_steps[-1] != final_step
        or final_step < budget
    ):
        raise ValueError(
            f"{folder}: final evaluation missing or incomplete"
        )

    x, y = map(int, board.split("x"))
    max_episode = 4 * (x + 1) * (y + 3) + 1

    result = []

    for milestone in milestones:

        actual = next(
            (
                step
                for step in valid_steps
                if step >= milestone
            ),
            None,
        )

        if actual is None:
            raise ValueError(
                f"{folder}: missing evaluation at {milestone}"
            )

        if actual - milestone > max_episode:
            raise ValueError(
                f"{folder}: evaluation too far beyond milestone"
            )

        if milestone == budget and actual != final_step:
            raise ValueError(
                f"{folder}: final milestone does not match done.json"
            )

        rows = by_step[actual]

        states = {
            int(row["n_states"])
            if row.get("n_states") not in (None, "")
            else None
            for row in rows.values()
        }

        if len(states) != 1:
            raise ValueError(
                f"{folder}: inconsistent state counts"
            )

        n_states = states.pop()

        if n_states is not None and n_states < 0:
            raise ValueError(
                f"{folder}: negative state count"
            )

        if algo == "tabular_q" and n_states is None:
            raise ValueError(
                f"{folder}: missing Q-table size"
            )

        decisions = {
            int(row["decisions"])
            for row in rows.values()
        }

        if len(decisions) != 1:
            raise ValueError(
                f"{folder}: inconsistent decision counts"
            )

        decision_count = decisions.pop()

        wall_times = [
            float(row["train_wall_s"])
            for row in rows.values()
        ]

        if any(
            not math.isfinite(value) or value < 0
            for value in wall_times
        ):
            raise ValueError(
                f"{folder}: invalid wall-clock time"
            )

        wall_time = max(wall_times)

        for opponent in OPPONENTS:

            pair = [
                rows[(opponent, side)]
                for side in (-1, 1)
            ]

            games = [int(row["games"]) for row in pair]
            wins = [int(row["wins"]) for row in pair]

            if any(
                g != int(cfg["eval_games"])
                or w < 0
                or w > g
                for g, w in zip(games, wins)
            ):
                raise ValueError(
                    f"{folder}: invalid wins/games"
                )

            if any(
                int(row["opening_moves"])
                != int(cfg["eval_opening_moves"])
                for row in pair
            ):
                raise ValueError(
                    f"{folder}: inconsistent evaluation openings"
                )

            result.append({
                "algo": algo,
                "board": board,
                "seed": seed,
                "milestone": milestone,
                "actual_env_steps": actual,
                "opponent": opponent,
                "wins": sum(wins),
                "games": sum(games),
                "win_rate": sum(wins) / sum(games),
                "n_states": n_states,
                "decisions": decision_count,
                "train_wall_s": wall_time,
            })

    return cfg, result


def signature(cfg):

    keys = (
        "algo",
        "gate_size",
        "max_env_steps",
        "milestones",
        "alpha",
        "gamma",
        "eps_start",
        "eps_end",
        "eps_decay_frac",
        "greedy_frac",
        "eval_games",
        "eval_opening_moves",
    )

    result = {
        key: cfg[key]
        for key in keys
    }

    result["extra"] = cfg.get("extra", {})
    result["self_play"] = cfg.get("self_play", {})

    return result


def load_data(
    root: Path,
    expected_seeds,
    allow_partial=False,
    algo="tabular_q",
    boards=BOARDS,
):
    """Load a single algorithm's completed experimental runs."""

    if not root.is_dir():
        raise ValueError(f"No results directory: {root}")

    records = []
    configs = []
    missing = []

    for board in boards:

        for seed in expected_seeds:

            path = root / f"{algo}_{board}_s{seed}"

            if not (path / "done.json").is_file():
                missing.append(path.name)
                continue

            cfg, rows = read_run(path)

            if (
                cfg["algo"] != algo
                or cfg["board"] != board
                or int(cfg["seed"]) != seed
            ):
                raise ValueError(
                    f"{path}: path/config mismatch"
                )

            configs.append(cfg)
            records.extend(rows)

    if missing:

        print(
            "Missing or incomplete runs:",
            ", ".join(missing),
        )

        if not allow_partial:
            raise ValueError(
                "Complete all runs, or pass --allow-partial"
            )

    if not configs:
        raise ValueError("No completed runs found")

    if any(
        signature(cfg) != signature(configs[0])
        for cfg in configs[1:]
    ):
        raise ValueError(
            "Runs have different experimental configurations"
        )

    revisions = {
        cfg.get("git_rev", "unknown")
        for cfg in configs
    }

    if len(revisions) > 1:
        print(
            "WARNING: different Git revisions:",
            ", ".join(sorted(revisions)),
        )

    return records, configs[0], missing


def summarize(rows):

    if len({row["algo"] for row in rows}) > 1:
        raise ValueError(
            "Summarize one algorithm at a time"
        )

    groups = {}

    for row in rows:

        key = (
            row["board"],
            row["milestone"],
            row["opponent"],
        )

        groups.setdefault(key, []).append(row)

    summary = {}

    for key, group in groups.items():

        rates = [row["win_rate"] for row in group]
        states = [row["n_states"] for row in group]

        wall_times = [
            row["train_wall_s"]
            for row in group
        ]

        decisions = [
            row["decisions"]
            for row in group
        ]

        has_states = all(
            state is not None
            for state in states
        )

        summary[key] = {
            "n_seeds": len(group),
            "mean_win_rate": stats.mean(rates),
            "sd_win_rate": (
                stats.stdev(rates)
                if len(rates) > 1 else None
            ),
            "mean_n_states": (
                stats.mean(states)
                if has_states else None
            ),
            "sd_n_states": (
                stats.stdev(states)
                if has_states and len(states) > 1
                else None
            ),
            "mean_decisions": stats.mean(decisions),
            "mean_train_wall_s": stats.mean(wall_times),
            "sd_train_wall_s": (
                stats.stdev(wall_times)
                if len(wall_times) > 1 else None
            ),
            "min_actual_steps": min(
                row["actual_env_steps"]
                for row in group
            ),
            "max_actual_steps": max(
                row["actual_env_steps"]
                for row in group
            ),
        }

    return summary