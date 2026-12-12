"""#12 fix 1: learned workers trained from scripted-manager start states.

    .venv/bin/python learning/bc_workers/mstart.py > learning/bc_workers/mstart.md

Level 1, per worker, from ``results/``:
* ``mstarts_old.json``: the scripted worker, BC only (drop) and the #6 RL
  nets on the evaluation manager start states (``run.py mstarts``);
* ``rl.json``: the #6 RL nets on the fixture;
* ``rl_mstart.json``: the new nets (``run.py rl --starts manager``) on both.

The rules posted on #12 before the runs: per init, the new arm *helps*
(*hurts*) on a worker if its success on the manager starts is higher (lower)
with Fisher p < 0.05; a fixture drop with p < 0.05 is flagged.

Level 2: ``results/mgr_{old,new}_{bc,scratch}.json`` (``eval_manager.py
--learned``, scripted manager, 40 lives × env seeds 0-2, same run, so lives
pair by world): achievements per life, new − old with a 95% bootstrap CI over
worlds within seed, and reach rates of the depth markers.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import fisher  # noqa: E402

RES = HERE / 'results'
INITS = ('bc', 'scratch')
DEPTH = ('make_wood_pickaxe', 'make_wood_sword', 'collect_stone', 'place_furnace', 'make_stone_pickaxe',
         'collect_coal', 'collect_iron')
B = 2_000


def tally(rows, key=lambda r: r) -> dict:
    t = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        s = key(r)
        if s is not None:
            t[r['worker'], r.get('arm', r.get('which'))][0] += s['success']
            t[r['worker'], r.get('arm', r.get('which'))][1] += s['n']
    return t


def cell(a, b) -> str:
    p = fisher(a[0], a[1], b[0], b[1])
    word = ''
    if p < 0.05:
        word = ' **helps**' if b[0] / b[1] > a[0] / a[1] else ' **hurts**'
    return f'{a[0]} → {b[0]} (p {p:.2g}){word}'


def level1() -> None:
    old_m = tally(json.loads((RES / 'mstarts_old.json').read_text()))
    old_f = tally(json.loads((RES / 'rl.json').read_text()))
    new = json.loads((RES / 'rl_mstart.json').read_text())
    new_m, new_f = tally(new, lambda r: r['mstart']), tally(new)
    names = sorted({w for w, _ in new_m})
    print('## Level 1: success per worker, 120 episodes\n')
    print('Manager starts: the states where the scripted manager calls the worker on the evaluation worlds. '
          'Old = #6 nets (fixture-trained); new = trained from manager starts.\n')
    print('| worker | scripted | BC only | BC+RL, old → new | scratch, old → new | '
          'fixture BC+RL, old → new | fixture scratch, old → new |\n|---|---|---|---|---|---|---|')
    tot = collections.defaultdict(lambda: [0, 0])
    for w in names:
        cells = [f"{old_m[w, 'scripted'][0]}", f"{old_m[w, 'bc/drop'][0]}"]
        for i in INITS:
            cells.append(cell(old_m[w, f'rl/{i}'], new_m[w, i]))
            for k, v in (('old', old_m[w, f'rl/{i}']), ('new', new_m[w, i])):
                tot[i, k][0] += v[0]; tot[i, k][1] += v[1]
        for i in INITS:
            a, b = old_f[w, i], new_f[w, i]
            p = fisher(a[0], a[1], b[0], b[1])
            flag = ' **costs**' if p < 0.05 and b[0] < a[0] else ''
            cells.append(f'{a[0]} → {b[0]}{flag}')
        print(f'| {w} | ' + ' | '.join(cells) + ' |')
    print(f"| all | {sum(old_m[w, 'scripted'][0] for w in names)} | {sum(old_m[w, 'bc/drop'][0] for w in names)} | "
          + ' | '.join(f"{tot[i, 'old'][0]} → {tot[i, 'new'][0]}" for i in INITS) + ' | | |')


def lives(name: str) -> list[dict]:
    return sorted(json.loads((RES / f'mgr_{name}.json').read_text())['episodes'],
                  key=lambda e: (e['seed'], e['episode']))


def level2() -> None:
    rng = np.random.default_rng(0)
    print('\n## Level 2: the scripted manager over each worker set, 40 lives × 3 seeds\n')
    print('| workers | achievements / life, median [q1, q3] | mean | new − old [95% CI] | median length | '
          + ' | '.join(DEPTH) + ' |\n' + '|---' * (5 + len(DEPTH)) + '|')
    for i in INITS:
        old, new = lives(f'old_{i}'), lives(f'new_{i}')
        assert [(e['seed'], e['episode']) for e in old] == [(e['seed'], e['episode']) for e in new]
        ao, an = (np.array([len(e['unlocks']) for e in v]) for v in (old, new))
        seeds = np.array([e['seed'] for e in old])
        idx = np.hstack([rng.choice(np.flatnonzero(seeds == s), size=(B, (seeds == s).sum()))
                         for s in np.unique(seeds)])
        d = (an - ao)[idx].mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        for tag, v, a in (('old', old, ao), ('new', new, an)):
            diff = f'{(an - ao).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]' if tag == 'new' else ''
            reach = [f"{np.mean([k in e['unlocks'] for e in v]):.0%}" for k in DEPTH]
            print(f'| {"BC+RL" if i == "bc" else "scratch"}, {tag} | {np.median(a):.0f} '
                  f'[{np.percentile(a, 25):.0f}, {np.percentile(a, 75):.0f}] | {a.mean():.1f} | {diff} | '
                  f"{np.median([e['length'] for e in v]):.0f} | " + ' | '.join(reach) + ' |')


if __name__ == '__main__':
    level1()
    if (RES / 'mgr_new_bc.json').exists():
        level2()
