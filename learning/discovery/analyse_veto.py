"""#21 verdict: a veto on skills the option model predicts will fail.

    .venv/bin/python learning/discovery/analyse_veto.py > learning/discovery/results_veto.md

Difference in mean achievements per life with a 95% hierarchical bootstrap
(training seed, then lives). Also writes ``results_veto.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'learning'))
from crafteroak import discovery as dv  # noqa: E402
from significance import boot, mean  # noqa: E402

HERE = Path(__file__).parent
HAND = 8.9
ARMS = {'none': 'no veto (the #20 agent)', 'veto0.2': 'veto at evaluation only, threshold 0.2',
        'retrained': 'veto 0.2 and a retrained manager', 'veto0.05': 'veto at evaluation only, 0.05',
        'veto0.5': 'veto at evaluation only, 0.5'}


def main() -> None:
    rng = np.random.default_rng(0)
    runs = [json.loads((ROOT / f'runs/discovery/s{s}/veto.json').read_text()) for s in range(3)]
    keep = ('seed', 'episode', 'length', 'died', 'unlocks', 'picks', 'wins', 'failed_steps')
    (HERE / 'results_veto.json').write_text(json.dumps(
        {k: [{f: e[f] for f in keep} for r in runs for e in r[k]] for k in ARMS}))
    sc = {k: [np.array([e['score'] for e in r[k]]) for r in runs] for k in ARMS}
    print('| arm | mean achievements per life | per seed | choices per life | steps in failed skills | life length |')
    print('|---|---|---|---|---|---|')
    for k, label in ARMS.items():
        eps = [e for r in runs for e in r[k]]
        print(f"| {label} | {mean(sc[k]):.1f} | {' / '.join(f'{c.mean():.1f}' for c in sc[k])} | "
              f"{np.mean([sum(e['picks']) for e in eps]):.1f} | "
              f"{100 * sum(e['failed_steps'] for e in eps) / sum(e['length'] for e in eps):.0f}% | "
              f"{np.mean([e['length'] for e in eps]):.0f} |")
    print()
    for k in ('retrained', 'veto0.2'):
        lo, hi = np.percentile(boot(sc[k], rng) - boot(sc['none'], rng), [2.5, 97.5])
        d = mean(sc[k]) - mean(sc['none'])
        word = 'yes' if lo > 0 else 'no'
        print(f"- {ARMS[k]} minus no veto: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]. **The veto helps: {word}.** "
              f"Share of the gap to the hand-picked agent ({HAND}) closed: {100 * d / (HAND - mean(sc['none'])):.0f}%.")
    print('\n## Achievements reached (share of lives)\n')
    print('| achievement | no veto | veto, evaluation only | veto, retrained manager |\n|---|---|---|---|')
    eps = {k: [e for r in runs for e in r[k]] for k in ARMS}
    for a in sorted(dv.ACHIEVEMENTS, key=lambda a: -sum(a in e['unlocks'] for e in eps['none'])):
        v = [np.mean([a in e['unlocks'] for e in eps[k]]) for k in ('none', 'veto0.2', 'retrained')]
        if any(v):
            print(f'| {a} | ' + ' | '.join(f'{100 * x:.0f}%' for x in v) + ' |')
    print('\n## What the retrained manager chooses\n')
    picks = np.sum([e['picks'] for e in eps['retrained']], 0)
    wins = np.sum([e['wins'] for e in eps['retrained']], 0)
    base = np.sum([e['picks'] for e in eps['none']], 0)
    bw = np.sum([e['wins'] for e in eps['none']], 0)
    print('| skill | share of choices: no veto → retrained | success when chosen: no veto → retrained |\n|---|---|---|')
    for i in np.argsort(-picks)[:14]:
        ok = lambda w, p: f'{100 * w[i] / p[i]:.0f}%' if p[i] else '-'  # noqa: E731
        print(f'| {dv.CANDIDATES[i][0]} | {100 * base[i] / base.sum():.1f}% → {100 * picks[i] / picks.sum():.1f}% | '
              f'{ok(bw, base)} → {ok(wins, picks)} |')


if __name__ == '__main__':
    main()
