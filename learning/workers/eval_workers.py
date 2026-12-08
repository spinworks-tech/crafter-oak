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
from crafteroak.workers import Game, make_workers, run  # noqa: E402

GIVE = {
    'collect_stone': dict(wood_pickaxe=1),
    'collect_coal': dict(wood_pickaxe=1),
    'collect_iron': dict(wood_pickaxe=1, stone_pickaxe=1),
    'place_table': dict(wood=crafter.constants.place['table']['uses']['wood']),
    'place_furnace': dict(stone=crafter.constants.place['furnace']['uses']['stone']),
    'place_plant': dict(sapling=1),
    'make_wood_pickaxe': dict(wood=1),
    'make_wood_sword': dict(wood=1),
    'make_stone_pickaxe': dict(wood=1, stone=1),
    'defeat_skeleton': dict(wood_pickaxe=1),  # skeletons live in tunnels behind stone
    'wake_up': dict(energy=3),
}
NEEDS_TABLE = {'make_wood_pickaxe', 'make_wood_sword', 'make_stone_pickaxe'}


def _put_table(env) -> None:
    px, py = env._player.pos
    world = env._world
    for r in (2, 3, 4, 5):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                pos = (px + dx, py + dy)
                mat, obj = world[pos]
                if mat in ('grass', 'sand', 'path') and obj is None:
                    world[pos] = 'table'
                    return
    raise RuntimeError('no room for a table')


def _hold(name: str):
    keep = ['food', 'drink'] + ([] if name == 'wake_up' else ['energy'])

    def hook(g: Game) -> None:
        for k in keep:
            g.env._player.inventory[k] = 9
            g.env._player._hunger = g.env._player._thirst = 0
        if name != 'wake_up':
            g.env._player._fatigue = 0
    return hook


def eval_one(args) -> dict:
    name, seed, episodes = args
    env = crafter.Env(seed=seed)
    g = Game(env)
    out = []
    for ep in range(episodes):
        g.reset()
        for k, v in GIVE.get(name, {}).items():
            env._player.inventory[k] = v
        if name in NEEDS_TABLE:
            _put_table(env)
        g.refresh()
        w = make_workers(seed=seed * 1000 + ep)[name]
        status, steps = run(g, w, hook=_hold(name))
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
