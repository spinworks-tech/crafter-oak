"""Evaluate each scripted worker from a fresh world where its preconditions hold.

    .venv/bin/python learning/workers/eval_workers.py [--episodes 40] [--seeds 0 1 2] [--jobs 8]

For every worker, ``episodes`` fresh worlds per env seed. The fixture gives the
items the worker needs (and, for ``make_*``, a table 2-3 cells from spawn) by
editing the player's inventory and the world before the first step. Food and
drink (and energy, except for ``wake_up``) are held at max after every step:
keeping the player alive is the manager's job (#2), not the worker's. Health
is never touched, so mobs and lava still kill.

Writes ``results.json`` and prints the markdown table that goes in README.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import crafter  # noqa: E402
from crafteroak.workers import Game, fixture, hold_vitals, make_workers, run  # noqa: E402


def eval_one(args) -> dict:
    name, seed, episodes = args
    env = crafter.Env(seed=seed)
    g = Game(env)
    out = []
    for ep in range(episodes):
        g.reset()
        fixture(g, name)
        w = make_workers(seed=seed * 1000 + ep)[name]
        status, steps = run(g, w, hook=hold_vitals(name))
        out.append(dict(status=status, steps=steps))
    return dict(worker=name, seed=seed, episodes=out)


def table(results: list[dict]) -> str:
    by = collections.defaultdict(list)
    for r in results:
        by[r['worker']].append(r)
    lines = ['| worker | budget | success (seed 0 / 1 / 2) | all | steps to success, median [q1, q3] | failures |',
             '|---|---|---|---|---|---|']
    budgets = {k: w.budget for k, w in make_workers().items()}
    for name in make_workers():
        rs = sorted(by[name], key=lambda r: r['seed'])
        per = [np.mean([e['status'] == 'success' for e in r['episodes']]) for r in rs]
        eps = [e for r in rs for e in r['episodes']]
        ok = [e['steps'] for e in eps if e['status'] == 'success']
        fails = collections.Counter(e['status'] for e in eps if e['status'] != 'success')
        q = np.percentile(ok, [50, 25, 75]) if ok else [np.nan] * 3
        lines.append(
            f"| {name} | {budgets[name]} | {' / '.join(f'{100 * p:.0f}%' for p in per)} | "
            f"{sum(e['status'] == 'success' for e in eps)}/{len(eps)} | "
            f"{q[0]:.0f} [{q[1]:.0f}, {q[2]:.0f}] | "
            f"{', '.join(f'{k} {v}' for k, v in fails.most_common()) or '-'} |")
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--workers', nargs='*', help='subset of worker names')
    ap.add_argument('--out', type=Path, default=Path(__file__).with_name('results.json'))
    a = ap.parse_args()
    names = a.workers or list(make_workers())
    jobs = [(n, s, a.episodes) for n in names for s in a.seeds]
    with Pool(a.jobs) as pool:
        results = pool.map(eval_one, jobs, chunksize=1)
    a.out.write_text(json.dumps(results, indent=1))
    print(table(results))


if __name__ == '__main__':
    main()
