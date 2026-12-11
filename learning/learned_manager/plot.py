"""Learning curves of the learned managers: training-episode achievements vs env steps.

    .venv/bin/python learning/learned_manager/plot.py [--runs learning/learned_manager/logs]

Writes ``curves.png`` (#8: flat, rules), ``curves_prior.png`` (#15: flat
from scratch and from the human-cloned manager), ``curves_groups.png``
(#9: from the adult- vs the child-cloned manager) and ``curves_objectives.png``
(#9: rewarded by an exploration score instead of achievements) in this folder, and prints
per seed the env steps until the smoothed score first reaches 10 and 13. Thin lines: each seed,
smoothed over 10 updates. Thick: the mean of the seeds. Dashed: reference
means from the Q1 table (episode means, one life).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# arm -> colour, end label. Colour follows the arm across figures.
ARMS = {'flat': ('#257de0', 'flat, from scratch'),
        'rules': ('#f47230', 'rules (scripted survival)'),
        'bc': ('#00b894', 'flat, from the human-cloned manager'),
        'bckl': ('#6a4ce2', 'same + KL to it (0.1)'),
        'bcchild': ('#d63384', 'flat, from the child-cloned manager'),
        'entropy': ('#e0a800', 'reward: state entropy'),
        'info_gain': ('#8c564b', 'reward: information gain'),
        'empowerment': ('#00a3a3', 'reward: empowerment')}
FIGURES = {'curves.png': ('flat', 'rules'), 'curves_prior.png': ('flat', 'bc', 'bckl'),
           'curves_groups.png': ('flat', 'bc', 'bcchild'),
           'curves_objectives.png': ('flat', 'entropy', 'info_gain', 'empowerment')}
REFS = [(15.0, 'scripted OaK'), (6.7, 'DQN extrinsic, final'), (5.7, 'adults, per episode')]


def smooth(x: np.ndarray, k: int = 10) -> np.ndarray:
    return np.array([x[max(0, i - k + 1):i + 1].mean() for i in range(len(x))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path(__file__).with_name('logs'))
    a = ap.parse_args()
    for name, arms in FIGURES.items():
        draw(a.runs, arms, Path(__file__).with_name(name))
    print('| arm | to 10 (k steps, per seed) | to 13 | mean score over the first 250k |\n|---|---|---|---|')
    for arm in ARMS:
        cells = [[], [], []]
        for f in sorted(a.runs.glob(f'{arm}_s[0-9].jsonl')):
            recs = [json.loads(line) for line in f.read_text().splitlines()]
            x = np.array([r['step'] for r in recs])
            y = np.array([r['score'] for r in recs])
            ys = smooth(y)
            for c, th in zip(cells, (10, 13)):
                hit = np.flatnonzero(ys >= th)
                c.append(f'{x[hit[0]] / 1000:.0f}' if len(hit) else 'never')
            cells[2].append(f'{y[x <= 250_000].mean():.1f}')
        if cells[0]:
            print(f'| {arm} | ' + ' | '.join(' / '.join(c) for c in cells) + ' |')


def draw(runs: Path, arms, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    ends = []
    grid = np.linspace(0, 1_000_000, 201)
    for arm in arms:
        color, label = ARMS[arm]
        curves = []
        for f in sorted(runs.glob(f'{arm}_s[0-9].jsonl')):
            recs = [json.loads(line) for line in f.read_text().splitlines()]
            x = np.array([r['step'] for r in recs])
            y = smooth(np.array([r['score'] for r in recs]))
            ax.plot(x, y, color=color, lw=0.8, alpha=0.35)
            curves.append(np.interp(grid, x, y, right=np.nan))
        if curves:
            m = np.nanmean(curves, 0)
            ax.plot(grid, m, color=color, lw=2)
            ends.append([m[~np.isnan(m)][-1], label, color])
    ends.sort()
    for k in range(1, len(ends)):   # keep end labels at least 0.7 apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.7)
    for y, label, color in ends:
        ax.annotate('━', (1_000_000, y), xytext=(4, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=9, color=color, annotation_clip=False)
        ax.annotate(label, (1_000_000, y), xytext=(17, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=8, color='#191919', annotation_clip=False)
    for y, label in REFS:
        ax.axhline(y, color='#999999', lw=1, ls='--', zorder=0)
        ax.text(5_000, y + 0.15, label, fontsize=7, color='#666666', va='bottom')
    ax.set_xlim(0, 1_000_000)
    ax.set_ylim(0, 16.5)
    ax.set_xlabel('env steps', color='#666666')
    ax.set_ylabel('achievements per training episode', color='#666666')
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1e6:.2g}M' if v else '0'))
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#cccccc')
    ax.tick_params(colors='#666666', labelsize=8)
    ax.grid(axis='y', color='#eeeeee', lw=0.6)
    fig.subplots_adjust(left=0.08, right=0.74, bottom=0.12, top=0.97)
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
