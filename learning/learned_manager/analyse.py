"""Learned vs scripted manager (#8): scores with paired CIs, deaths, what is missing.

    .venv/bin/python learning/learned_manager/analyse.py

Reads ``results_flat.json`` / ``results_rules.json`` (this folder) and the
scripted manager's ``learning/manager/results.json``. Same 120 evaluation
worlds in every arm (40 per env seed), so differences are paired by world and
resampled within seed.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'learning' / 'prior'))
from compare import ci, human_orders, order, resamples, tv  # noqa: E402
from crafteroak.manager import ORDER  # noqa: E402

ARMS = {'scripted': ROOT / 'learning' / 'manager' / 'results.json',
        'flat': HERE / 'results_flat.json', 'rules': HERE / 'results_rules.json',
        # #15: the human-cloned manager alone, and as PPO's start (with and without KL)
        'bc only': HERE / 'results_bconly.json', 'bc': HERE / 'results_bc.json',
        'bc+kl': HERE / 'results_bckl.json',
        # #9: the same from the manager cloned on children
        'bc only, child': HERE / 'results_bconlychild.json', 'bc, child': HERE / 'results_bcchild.json'}


def score(e: dict, budget: int | None = None) -> int:
    return sum(1 for t in e['unlocks'].values() if budget is None or t < budget)


def main() -> None:
    eps = {k: sorted(json.loads(p.read_text())['episodes'], key=lambda e: (e['seed'], e['episode']))
           for k, p in ARMS.items() if p.exists()}
    rng = np.random.default_rng(0)
    idx = resamples(eps['scripted'], rng)
    adults = human_orders('adult')
    print('| manager | by step 200 | whole life | Δ vs scripted [95% CI] | Δ vs flat [95% CI] | died | '
          'length | opening TV to adults | defeat_zombie choices |')
    print('|---|---|---|---|---|---|---|---|---|')
    for k, es in eps.items():
        s200 = np.array([score(e, 200) for e in es])
        s = np.array([score(e) for e in es])
        d = {}
        for b in ('scripted', 'flat'):
            base = np.array([score(e) for e in eps[b]])
            d[b] = '' if k == b else f'{(s - base).mean():+.1f} {ci((s - base)[idx].mean(1))}'
        picks = sum((collections.Counter(e.get('picks', {})) for e in es), collections.Counter())
        zr = f"{100 * picks['defeat_zombie'] / sum(picks.values()):.1f}%" if picks else ''
        print(f"| {k} | {s200.mean():.1f} | {s.mean():.1f} | {d['scripted']} | {d['flat']} | "
              f"{sum(e['died'] for e in es)}/{len(es)} | {np.median([e['length'] for e in es]):.0f} | "
              f"{tv([order(e) for e in es], adults):.2f} | {zr} |")
    for k, es in eps.items():
        print(f'\n### {k}')
        dead = [e for e in es if e['died']]
        causes = collections.Counter(e['cause'] for e in dead)
        print('death causes:', ', '.join(f'{c} {n}' for c, n in causes.most_common()))
        gap = [e['length'] - max(e['unlocks'].values()) for e in dead if e['unlocks']]
        print(f'steps from last unlock to death: median {np.median(gap):.0f} '
              f'[{np.percentile(gap, 25):.0f}, {np.percentile(gap, 75):.0f}]')
        done15 = [e for e in dead if score(e) >= 15]
        print(f'deaths with >= 15 unlocked: {len(done15)}/{len(dead)}')
        miss = collections.Counter(k2 for e in es for k2 in ORDER if k2 not in e['unlocks'])
        print('missing at the end (episodes):', ', '.join(f'{a} {n}' for a, n in miss.most_common()))


if __name__ == '__main__':
    main()
