"""Summarise the dataset: who played, how much, what they reached.

    python -m crafteroak.stats data/humans_in_crafter_data [--agents]
    python -m crafteroak.stats runs/rec --agents     # our recordings (recorder.py)

Reads only file names for the size table (``ach``/``len`` are in the name) and
opens the files for unlock rates and the action distribution.
"""
from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

import numpy as np

from .data import ACHIEVEMENTS, STOCK_ACTIONS, _classify, episode_paths, load_episode, unlocks

_RE = re.compile(r'ach(\d+)-len(\d+)')


def size_table(root: Path, include_agents: bool) -> list[dict]:
    rows = collections.defaultdict(lambda: dict(participants=set(), episodes=0, steps=0, ach=[]))
    for p in episode_paths(root, include_trial=False):
        g, part, _ = _classify(p)
        if not include_agents and g not in ('adult', 'child'):
            continue
        m = _RE.search(p.name)
        r = rows[g]
        r['participants'].add(part); r['episodes'] += 1
        r['steps'] += int(m.group(2)); r['ach'].append(int(m.group(1)))
    out = []
    for g, r in rows.items():
        a = np.array(r['ach'])
        out.append(dict(group=g, participants=len(r['participants']), episodes=r['episodes'],
                        steps=r['steps'], ach_mean=a.mean(), ach_median=float(np.median(a)), ach_max=int(a.max())))
    return out


def unlock_rates(root: Path, group: str) -> tuple[dict[str, float], int, int]:
    hit = collections.Counter(); n = 0; segments = 0
    for ep in (load_episode(p) for p in episode_paths(root, group)):
        n += 1
        ul = unlocks(ep)
        segments += len(ul)
        for name in {k for _, k in ul}:
            hit[name] += 1
    return {k: hit[k] / n for k in ACHIEVEMENTS}, n, segments


def action_dist(root: Path, group: str) -> dict[str, float]:
    c = collections.Counter()
    for p in episode_paths(root, group):
        c.update(load_episode(p).action.tolist())
    tot = sum(c.values())
    return {STOCK_ACTIONS[k]: v / tot for k, v in sorted(c.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--agents', action='store_true', help='include agent logs (DQN, random, our recordings), not only humans')
    args = ap.parse_args()

    print('| group | participants | episodes | steps | achievements/episode (mean / median / max) |')
    print('|---|---|---|---|---|')
    rows = size_table(args.root, args.agents)
    for r in rows:
        print(f"| {r['group']} | {r['participants']} | {r['episodes']} | {r['steps']:,} | "
              f"{r['ach_mean']:.1f} / {r['ach_median']:.0f} / {r['ach_max']} |")

    for g in (r['group'] for r in rows):
        rates, n, segs = unlock_rates(args.root, g)
        print(f'\n{g}: {n} episodes, {segs} achievement-terminated segments')
        print('| achievement | episodes reaching it |')
        print('|---|---|')
        for k, v in sorted(rates.items(), key=lambda kv: -kv[1]):
            if v > 0:
                print(f'| {k} | {100 * v:.1f}% |')
        dist = action_dist(args.root, g)
        print('\naction share: ' + ', '.join(f'{k} {100 * v:.1f}%' for k, v in dist.items()))


if __name__ == '__main__':
    main()
