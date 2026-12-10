"""Learning curves of the learned managers: training-episode achievements vs env steps.

    .venv/bin/python learning/learned_manager/plot.py [--runs learning/learned_manager/logs]

Writes ``learning/learned_manager/curves.png``. Thin lines: each seed,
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
ARMS = {'flat': ('#257de0', 'flat (net picks every option)', -24),
        'rules': ('#f47230', 'rules (scripted survival, net picks goals)', 8)}
REFS = [(15.0, 'scripted OaK'), (6.7, 'DQN extrinsic, final'), (5.7, 'adults, per episode')]


def smooth(x: np.ndarray, k: int = 10) -> np.ndarray:
    return np.array([x[max(0, i - k + 1):i + 1].mean() for i in range(len(x))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=Path(__file__).with_name('logs'))
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    grid = np.linspace(0, 1_000_000, 201)
    for arm, (color, label, dy) in ARMS.items():
        curves = []
        for f in sorted(a.runs.glob(f'{arm}_s[0-9].jsonl')):
            recs = [json.loads(line) for line in f.read_text().splitlines()]
            x = np.array([r['step'] for r in recs])
            y = smooth(np.array([r['score'] for r in recs]))
            ax.plot(x, y, color=color, lw=0.8, alpha=0.35)
            curves.append(np.interp(grid, x, y, right=np.nan))
        if curves:
            m = np.nanmean(curves, 0)
            ax.plot(grid, m, color=color, lw=2)
            i = np.flatnonzero(~np.isnan(m))[-1]
            ax.annotate(label, (grid[i], m[i]), xytext=(-4, dy), textcoords='offset points',
                        ha='right', fontsize=8, color='#191919')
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
    fig.tight_layout()
    out = Path(__file__).with_name('curves.png')
    fig.savefig(out)
    print(out)


if __name__ == '__main__':
    main()
