"""#22 verdict: worker start states balanced over what the agent holds.

    .venv/bin/python learning/discovery/analyse_balanced.py > learning/discovery/results_balanced.md

Against the #20 agent (same loop, start states only from where the manager
called the skill). Differences use a 95% hierarchical bootstrap (training
seed, then lives). Also writes ``results_balanced.json``.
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
HAND, ROUNDS, SEEDS = 8.9, 4, 3
TOOLS = ('wood_pickaxe', 'stone_pickaxe', 'wood_sword')


def load(folder: str) -> dict:
    return {r: [json.loads((ROOT / f'runs/{folder}/s{s}/round{r}.json').read_text()) for s in range(SEEDS)]
            for r in range(1, ROUNDS + 1)}


def diff(a, b, rng) -> tuple[str, float]:
    lo, hi = np.percentile(boot(a, rng) - boot(b, rng), [2.5, 97.5])
    return f'{mean(a) - mean(b):+.2f} [{lo:+.2f}, {hi:+.2f}]', lo


def main() -> None:
    rng = np.random.default_rng(0)
    bal, uni = load('discovery_bal'), load('discovery')
    keep = ('seed', 'episode', 'length', 'died', 'unlocks', 'picks', 'wins', 'failed_steps')
    (HERE / 'results_balanced.json').write_text(json.dumps(dict(
        episodes=[{k: e[k] for k in keep} for run in bal[ROUNDS] for e in run['episodes']],
        signatures=[run['signatures'] for run in bal[ROUNDS]])))

    def score(runs):
        return [np.array([e['score'] for e in run['episodes']]) for run in runs]

    def has(runs, k):
        return [np.array([float(k in e['unlocks']) for e in run['episodes']]) for run in runs]

    print('## Score after each round\n')
    print('| round | balanced starts | per seed | uniform starts (#20) | per seed |\n|---|---|---|---|---|')
    for r in bal:
        a, b = score(bal[r]), score(uni[r])
        print(f"| {r} | {mean(a):.1f} | {' / '.join(f'{c.mean():.1f}' for c in a)} "
              f"| {mean(b):.1f} | {' / '.join(f'{c.mean():.1f}' for c in b)} |")
    a, b = score(bal[ROUNDS]), score(uni[ROUNDS])
    d, lo = diff(a, b, rng)
    helps = lo > 0
    print(f"\n- balanced minus uniform: {d}. **Balanced starts help: {'yes' if helps else 'no'}.** "
          f'Share of the gap to the hand-picked agent ({HAND}) closed: '
          f'{100 * (mean(a) - mean(b)) / (HAND - mean(b)):.0f}%.')
    sa, sb = has(bal[ROUNDS], 'collect_stone'), has(uni[ROUNDS], 'collect_stone')
    d, lo = diff([100 * x for x in sa], [100 * x for x in sb], rng)
    print(f'- lives that collect stone: {100 * mean(sa):.0f}% against {100 * mean(sb):.0f}%, difference {d} '
          f"points. **They reach past the first tool: {'yes' if helps and lo > 0 else 'no'}.**")
    if not helps:
        print('- By the rule: uniform start states are not what holds the deep skills back either, at this budget.')

    print('\n## Achievements reached (share of lives, final round)\n')
    ea = [e for run in bal[ROUNDS] for e in run['episodes']]
    eb = [e for run in uni[ROUNDS] for e in run['episodes']]
    print('| achievement | balanced starts | uniform starts (#20) |\n|---|---|---|')
    for k in sorted(dv.ACHIEVEMENTS, key=lambda k: -sum(k in e['unlocks'] for e in ea)):
        x, y = np.mean([k in e['unlocks'] for e in ea]), np.mean([k in e['unlocks'] for e in eb])
        if x or y:
            print(f'| {k} | {100 * x:.0f}% | {100 * y:.0f}% |')

    print('\n## Start-state labels found (what the agent held), final round\n')
    print('| seed | labels | labels holding a tool | of those, with fewer than 8 saved states | saved states holding a tool |')
    print('|---|---|---|---|---|')
    for s, run in enumerate(bal[ROUNDS]):
        sig = run['signatures']
        tool = [x for x in sig if any(t in x['holds'] for t in TOOLS)]
        print(f"| {s} | {len(sig)} | {len(tool)} | {sum(x['states'] < 8 for x in tool)} "
              f"| {sum(x['states'] for x in tool)} of {sum(x['states'] for x in sig)} |")
    stone = [sum(x['states'] for x in run['signatures'] if 'stone' in x['holds']) for run in bal[ROUNDS]]
    print(f"\nSaved states holding stone, per seed: {' / '.join(map(str, stone))}.")

    print('\n## Worker training success, final round (3 seeds each)\n')
    print('| skill | balanced starts | uniform starts (#20) | manager\'s choices, balanced | success when chosen |')
    print('|---|---|---|---|---|')
    picks, wins = np.sum([e['picks'] for e in ea], 0), np.sum([e['wins'] for e in ea], 0)
    for i in np.argsort(-picks):
        name = dv.CANDIDATES[i][0]
        row = [' / '.join(f"{100 * run['skills'][name]['success']:.0f}%" for run in runs[ROUNDS]) for runs in (bal, uni)]
        ok = f'{100 * wins[i] / picks[i]:.0f}%' if picks[i] else ''
        print(f'| {name} | {row[0]} | {row[1]} | {100 * picks[i] / picks.sum():.1f}% | {ok} |')
    i = [c[0] for c in dv.CANDIDATES].index('more_stone')
    print(f'\nChoices per life: {picks.sum() / len(ea):.1f} (uniform: '
          f"{np.sum([e['picks'] for e in eb]) / len(eb):.1f}); steps in failed skills: "
          f"{100 * sum(e['failed_steps'] for e in ea) / sum(e['length'] for e in ea):.0f}% (58% for the #20 agent, "
          f'measured in #21). The manager chose more_stone {int(picks[i])} times in {len(ea)} lives.')


if __name__ == '__main__':
    main()
