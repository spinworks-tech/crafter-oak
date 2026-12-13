"""#12 fix 2: learned workers with the nearest-material summary of the map.

    .venv/bin/python learning/bc_workers/near.py > learning/bc_workers/near.md

Baseline: the fix-1 nets (manager start states, no memory); new: the same arm
with ``--near`` input. Both from ``results/``:

Level 1, per worker: ``rl_mstart.json`` vs ``rl_near_mstart.json``, success on
the 120 evaluation manager starts (*helps*/*hurts* at Fisher p < 0.05, per
init) and on the fixture (a drop at p < 0.05 is flagged *costs*); BC held-out
accuracy from ``bc.json`` vs ``bc_near.json`` (drop mode).

Level 2: ``mgr_new_{bc,scratch}.json`` (fix 1) vs ``mgr_near_{bc,scratch}.json``,
scripted manager, 40 lives × env seeds 0-2, paired by world: achievements per
life with a 95% bootstrap CI over worlds within seed, depth reach rates.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mstart import B, DEPTH, INITS, RES, cell, lives, tally  # noqa: E402
from run import fisher  # noqa: E402


def bc_acc(name: str) -> dict:
    acc = collections.defaultdict(list)
    for r in json.loads((RES / name).read_text()):
        if r.get('mode') == 'drop' and r.get('group') is None:
            acc[r['worker']].append(r['fit']['val_acc'])
    return {w: float(np.mean(v)) for w, v in acc.items()}


def level1() -> None:
    old, new = (json.loads((RES / f).read_text()) for f in ('rl_mstart.json', 'rl_near_mstart.json'))
    old_m, new_m = tally(old, lambda r: r['mstart']), tally(new, lambda r: r['mstart'])
    old_f, new_f = tally(old), tally(new)
    acc0, acc1 = bc_acc('bc.json'), bc_acc('bc_near.json')
    names = sorted({w for w, _ in new_m})
    print('## Level 1: success per worker, 120 episodes\n')
    print('Manager starts as in fix 1. Old = fix-1 nets (no memory); new = the same arm with the '
          'nearest-material summary.\n')
    print('| worker | BC held-out accuracy, old → new | BC+RL, old → new | scratch, old → new | '
          'fixture BC+RL, old → new | fixture scratch, old → new |\n|---|---|---|---|---|---|')
    tot = collections.defaultdict(int)
    for w in names:
        cells = [f'{acc0[w]:.2f} → {acc1[w]:.2f}']
        for i in INITS:
            cells.append(cell(old_m[w, i], new_m[w, i]))
            tot[i, 'old'] += old_m[w, i][0]
            tot[i, 'new'] += new_m[w, i][0]
        for i in INITS:
            a, b = old_f[w, i], new_f[w, i]
            p = fisher(a[0], a[1], b[0], b[1])
            cells.append(f"{a[0]} → {b[0]}{' **costs**' if p < 0.05 and b[0] < a[0] else ''}")
        print(f'| {w} | ' + ' | '.join(cells) + ' |')
    print('| all | | ' + ' | '.join(f"{tot[i, 'old']} → {tot[i, 'new']}" for i in INITS) + ' | | |')


def level2() -> None:
    rng = np.random.default_rng(0)
    print('\n## Level 2: the scripted manager over each worker set, 40 lives × 3 seeds\n')
    print('| workers | achievements / life, median [q1, q3] | mean | near − fix 1 [95% CI] | median length | '
          + ' | '.join(DEPTH) + ' |\n' + '|---' * (5 + len(DEPTH)) + '|')
    for i in INITS:
        old, new = lives(f'new_{i}'), lives(f'near_{i}')
        assert [(e['seed'], e['episode']) for e in old] == [(e['seed'], e['episode']) for e in new]
        ao, an = (np.array([len(e['unlocks']) for e in v]) for v in (old, new))
        seeds = np.array([e['seed'] for e in old])
        idx = np.hstack([rng.choice(np.flatnonzero(seeds == s), size=(B, (seeds == s).sum()))
                         for s in np.unique(seeds)])
        lo, hi = np.percentile((an - ao)[idx].mean(1), [2.5, 97.5])
        for tag, v, a in (('fix 1', old, ao), ('near', new, an)):
            diff = f'{(an - ao).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]' if tag == 'near' else ''
            reach = [f"{np.mean([k in e['unlocks'] for e in v]):.0%}" for k in DEPTH]
            print(f'| {"BC+RL" if i == "bc" else "scratch"}, {tag} | {np.median(a):.0f} '
                  f'[{np.percentile(a, 25):.0f}, {np.percentile(a, 75):.0f}] | {a.mean():.1f} | {diff} | '
                  f"{np.median([e['length'] for e in v]):.0f} | " + ' | '.join(reach) + ' |')


if __name__ == '__main__':
    level1()
    if (RES / 'mgr_near_bc.json').exists():
        level2()
