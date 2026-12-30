#!/usr/bin/env python3
"""Three checkpoint figures from the existing RL2026 runner's eval.csv files.

Usage (from repository root):
    uv run --with matplotlib python scripts/plot_checkpoint.py
    uv run --with matplotlib python scripts/plot_checkpoint.py --results results/checkpoint_quick

The runner logs actual env_steps after complete episodes, not the requested
milestone. We align seeds by the configured milestone, without interpolation.
Only completed runs are used; incomplete suites need explicit --allow-partial.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, FixedLocator

BOARDS = ('4x4', '6x8', '8x10')
OPPONENTS = ('random', 'greedy')
COLORS = {'random': '#2878B5', 'greedy': '#D97706'}
BOARD_COLORS = {'4x4': '#2878B5', '6x8': '#16856B', '8x10': '#B65B36'}


def read_run(folder: Path):
    cfg = json.loads((folder / 'config.json').read_text())
    done = json.loads((folder / 'done.json').read_text())
    board, seed = cfg['board'], int(cfg['seed'])
    milestones = sorted(set(map(int, cfg['milestones'])))
    budget = int(cfg['max_env_steps'])
    if not milestones or milestones[-1] != budget or min(milestones) <= 0:
        raise ValueError(f'{folder}: expected positive milestones ending at budget')
    if cfg['algo'] != 'tabular_q' or board not in BOARDS:
        raise ValueError(f'{folder}: unexpected algorithm or board')
    # One evaluation consists of four rows: two opponents × two sides.
    # Interrupted runs can contain duplicate rows; keep the last for each key.
    by_step = {}
    with (folder / 'eval.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['board'] != board or int(row['seed']) != seed or row['algo'] != 'tabular_q':
                raise ValueError(f'{folder}: CSV does not match config')
            step = int(row['env_steps'])
            key = (row['opponent'], int(row['side']))
            if key not in {(o, s) for o in OPPONENTS for s in (-1, 1)}:
                raise ValueError(f'{folder}: invalid evaluation opponent/side {key}')
            by_step.setdefault(step, {})[key] = row
    expected = {(o, s) for o in OPPONENTS for s in (-1, 1)}
    final_step = int(done['env_steps'])
    valid_steps = sorted(s for s, rows in by_step.items()
                         if s <= final_step and set(rows) == expected)
    if not valid_steps or valid_steps[-1] != final_step or final_step < budget:
        raise ValueError(f'{folder}: final evaluation missing or incomplete')
    result = []
    for milestone in milestones:
        actual = next((s for s in valid_steps if s >= milestone), None)
        if actual is None:
            raise ValueError(f'{folder}: missing evaluation at {milestone}')
        # An episode can contain at most one move per undirected edge, plus
        # an illegal terminal attempt. Conservative bound for this grid.
        x, y = map(int, board.split('x'))
        max_episode = 4 * (x + 1) * (y + 3) + 1
        if actual - milestone > max_episode:
            raise ValueError(f'{folder}: evaluation too far beyond milestone {milestone}: {actual}')
        if milestone == budget and actual != final_step:
            raise ValueError(f'{folder}: final milestone does not match done.json')
        rows = by_step[actual]
        states = {int(r['n_states']) for r in rows.values()}
        if len(states) != 1:
            raise ValueError(f'{folder}: inconsistent Q-table size at {actual}')
        n_states = states.pop()
        if n_states < 0:
            raise ValueError(f'{folder}: negative Q-table size')
        for opp in OPPONENTS:
            pair = [rows[(opp, side)] for side in (-1, 1)]
            games = [int(r['games']) for r in pair]
            wins = [int(r['wins']) for r in pair]
            if any(g != int(cfg['eval_games']) or w < 0 or w > g
                   for g, w in zip(games, wins)):
                raise ValueError(f'{folder}: invalid wins/games')
            if any(int(r['opening_moves']) != int(cfg['eval_opening_moves']) for r in pair):
                raise ValueError(f'{folder}: evaluation openings differ from config')
            result.append(dict(board=board, seed=seed, milestone=milestone,
                               actual_env_steps=actual, opponent=opp,
                               wins=sum(wins), games=sum(games),
                               win_rate=sum(wins) / sum(games), n_states=n_states))
    return cfg, result


def signature(cfg):
    keys = ('algo', 'gate_size', 'max_env_steps', 'milestones', 'alpha', 'gamma',
            'eps_start', 'eps_end', 'eps_decay_frac', 'greedy_frac',
            'eval_games', 'eval_opening_moves')
    return {k: cfg[k] for k in keys}


def load_data(root: Path, expected_seeds, allow_partial):
    if not root.is_dir():
        raise ValueError(f'No results directory: {root}')
    records, configs, missing = [], [], []
    for board in BOARDS:
        for seed in expected_seeds:
            p = root / f'tabular_q_{board}_s{seed}'
            if not (p / 'done.json').is_file():
                missing.append(p.name)
                continue
            cfg, rows = read_run(p)
            if cfg['board'] != board or int(cfg['seed']) != seed:
                raise ValueError(f'{p}: path/config mismatch')
            configs.append(cfg)
            records.extend(rows)
    if missing:
        print('Missing or incomplete runs:', ', '.join(missing))
        if not allow_partial:
            raise ValueError('Complete all runs, or explicitly pass --allow-partial.')
    if not configs:
        raise ValueError('No completed runs found.')
    if any(signature(c) != signature(configs[0]) for c in configs[1:]):
        raise ValueError('Runs have different experimental configurations.')
    revisions = {c.get('git_rev', 'unknown') for c in configs}
    if len(revisions) > 1:
        print('WARNING: different Git revisions in results:', ', '.join(sorted(revisions)))
    return records, configs[0], missing


def summarize(rows):
    groups = {}
    for r in rows:
        key = (r['board'], r['milestone'], r['opponent'])
        groups.setdefault(key, []).append(r)
    summary = {}
    for key, group in groups.items():
        rates = [r['win_rate'] for r in group]
        states = [r['n_states'] for r in group]
        summary[key] = dict(n_seeds=len(group), mean_win_rate=stats.mean(rates),
                            sd_win_rate=stats.stdev(rates) if len(rates)>1 else None,
                            mean_n_states=stats.mean(states),
                            sd_n_states=stats.stdev(states) if len(states)>1 else None,
                            min_actual_steps=min(r['actual_env_steps'] for r in group),
                            max_actual_steps=max(r['actual_env_steps'] for r in group))
    return summary


def short_number(value, _=None):
    if abs(value) >= 1_000_000:
        return f'{value/1_000_000:g}M'
    if abs(value) >= 1000:
        return f'{value/1000:g}k'
    return f'{value:g}'


def format_steps(ax, milestones):
    ax.set_xscale('log')

    if len(milestones) > 9:
        ticks = [
            m for m in milestones
            if m in (10000, 50000, 200000, 1000000,
                     5000000, 20000000, 50000000, 100000000)
        ]
        ticks = sorted(set(ticks + [milestones[0], milestones[-1]]))
    else:
        ticks = milestones

    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(short_number))
    ax.tick_params(axis='x', which='minor', bottom=False, labelbottom=False)
    ax.set_xlabel('Training environment moves (target milestone)')


def save(fig, directory, name):
    for ext in ('png', 'pdf'):
        fig.savefig(directory / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def make_figures(summary, cfg, directory, incomplete=False):
    milestones = sorted(set(cfg['milestones']))
    boards = [b for b in BOARDS if (b, milestones[-1], 'random') in summary]
    suffix = ' | PARTIAL SUITE' if incomplete else ''
    note = 'Mean over training seeds; shaded bands / error bars: ±1 sample SD (n ≥ 2).'
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': 0.18, 'axes.axisbelow': True})

    # 1. Learning curves: separate panel per board, same scale across panels.
    fig, axes = plt.subplots(1, len(boards), figsize=(5*len(boards), 4.5),
                             sharey=True, squeeze=False, layout='constrained')
    for ax, board in zip(axes[0], boards):
        for opp in OPPONENTS:
            items = [summary[(board, m, opp)] for m in milestones]
            mean = 100*np.array([r['mean_win_rate'] for r in items])
            sd = 100*np.array([r['sd_win_rate'] or 0 for r in items])
            ax.plot(milestones, mean, 'o-', color=COLORS[opp], label=f'vs {opp.title()}')
            if items[0]['n_seeds'] >= 2:
                ax.fill_between(milestones, np.clip(mean-sd, 0, 100),
                                np.clip(mean+sd, 0, 100), color=COLORS[opp], alpha=.15)
        ax.axhline(50, color='0.45', linestyle=':', linewidth=1,
                   label='Random vs Random: expected 50%')
        ax.set_ylim(0, 100)
        ax.set_title(f'{board.replace("x", " × ")} | n={items[0]["n_seeds"]} seeds')
        format_steps(ax, milestones)
    axes[0,0].set_ylabel('Win rate (%)')
    axes[0,-1].legend(loc='best', fontsize=8)
    fig.suptitle('Tabular Q-learning — learning curves'+suffix)
    fig.supxlabel(note, fontsize=9)
    save(fig, directory, '01_learning_curves')

    # 2. Final performance: bars are mean of seed-level, side-balanced rates.
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    x = np.arange(len(boards)); width = .34
    for i, opp in enumerate(OPPONENTS):
        items = [summary[(b, milestones[-1], opp)] for b in boards]
        means = [100*r['mean_win_rate'] for r in items]
        pos = x+(i-.5)*width
        ax.bar(pos, means, width, color=COLORS[opp], label=f'vs {opp.title()}')
        for xx, yy, r in zip(pos, means, items):
            if r['sd_win_rate'] is not None:
                sd = 100*r['sd_win_rate']
                ax.errorbar(xx, yy, yerr=[[min(sd, yy)], [min(sd, 100-yy)]],
                            color='0.15', capsize=3, linewidth=1.2)
            ax.annotate(f'{yy:.1f}%', (xx, yy), xytext=(0, -12 if yy>90 else 5),
                        textcoords='offset points', ha='center', fontsize=9)
    ax.axhline(50, color='0.45', linestyle=':', linewidth=1,
               label='Random vs Random: expected 50%')
    ax.set_xticks(x, [f'{b.replace("x", " × ")}\n(n={summary[(b, milestones[-1], "random")]["n_seeds"]})' for b in boards])
    ax.set_ylim(0, 105); ax.set_ylabel('Win rate (%)'); ax.set_xlabel('Board size')
    ax.set_title(f'Final playing strength after {short_number(milestones[-1])} moves'+suffix)
    ax.legend(loc='best'); fig.supxlabel(note, fontsize=9)
    save(fig, directory, '02_board_scaling')

    # 3. Q-table size: same count for both opponents; use only one to avoid
    # treating repeated copies as independent observations.
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for board in boards:
        items = [summary[(board,m,'random')] for m in milestones]
        mean = np.array([r['mean_n_states'] for r in items])
        sd = np.array([r['sd_n_states'] or 0 for r in items])
        color = BOARD_COLORS[board]
        ax.plot(milestones, mean, 'o-', color=color,
                label=f'{board.replace("x", " × ")} (n={items[0]["n_seeds"]})')
        if items[0]['n_seeds'] >= 2:
            ax.fill_between(milestones, np.maximum(mean-sd,0), mean+sd, color=color, alpha=.15)
    format_steps(ax, milestones); ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(short_number))
    ax.set_ylabel('Number of stored Q-table states')
    ax.set_title('Growth of the Q-table'+suffix); ax.legend()
    fig.supxlabel(note, fontsize=9)
    save(fig, directory, '03_qtable_growth')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results/checkpoint'))
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='Default: 0 1 2 (quick directory: 0)')
    p.add_argument('--allow-partial', action='store_true', help='Use completed runs only')
    args = p.parse_args()
    seeds = sorted(set(args.seeds if args.seeds is not None else
                       ([0] if args.results.name == 'checkpoint_quick' else [0,1,2])))
    try:
        rows, cfg, missing = load_data(args.results, seeds, args.allow_partial)
        summary = summarize(rows)
    except (ValueError, KeyError, OSError) as e:
        p.exit(1, f'ERROR: {e}\n')
    output = args.output or args.results / 'plots'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'per_seed.csv', rows)
    write_csv(output/'summary.csv', [dict(board=b, milestone=m, opponent=o, **r)
                                     for (b,m,o),r in summary.items()])
    make_figures(summary, cfg, output, bool(missing))
    print('\nFinal results (mean ± sample SD across seeds; pp = percentage points):')
    for (board,m,opp), r in summary.items():
        if m != cfg['max_env_steps']:
            continue
        sd = f' ± {100*r["sd_win_rate"]:.1f} pp' if r['sd_win_rate'] is not None else ''
        print(f'{board:>4} vs {opp:6}  {100*r["mean_win_rate"]:5.1f}%{sd}  '
              f'n={r["n_seeds"]}  Q states={r["mean_n_states"]:,.0f}')
    print(f'\nSaved 3 PNGs, 3 PDFs and 2 CSV summaries to {output}')


if __name__ == '__main__':
    main()
