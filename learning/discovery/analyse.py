"""#20 verdict: skills generated from features against the hand-picked 16.

    .venv/bin/python learning/discovery/analyse.py > learning/discovery/results.md

Difference in mean achievements per life with a 95% hierarchical bootstrap
(training seed or participant, then lives), as ``learning/significance.py``.
Also writes ``results_round<r>.json`` (the evaluation lives of every round).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'learning'))
from crafteroak import discovery as dv  # noqa: E402
from crafteroak.data import _classify, load_episode, unlocks  # noqa: E402
from crafteroak.profiles import select  # noqa: E402
from significance import agent_lives, boot, mean, per_life  # noqa: E402

HERE = Path(__file__).parent
RUNS = ROOT / 'runs' / 'discovery'
HAND = ROOT / 'learning/planning/results_imagine_scratch.json'
ROUNDS, SEEDS = 4, 3


def diff(a, b, rng) -> tuple[str, float, float]:
    lo, hi = np.percentile(boot(a, rng) - boot(b, rng), [2.5, 97.5])
    return f'{mean(a) - mean(b):+.1f} [{lo:+.1f}, {hi:+.1f}]', lo, hi


def main() -> None:
    rng = np.random.default_rng(0)
    rounds = {r: [json.loads((RUNS / f's{s}/round{r}.json').read_text()) for s in range(SEEDS)]
              for r in range(1, ROUNDS + 1)}
    for r, runs in rounds.items():
        (HERE / f'results_round{r}.json').write_text(json.dumps(dict(episodes=[
            {k: e[k] for k in ('seed', 'episode', 'length', 'died', 'unlocks', 'picks', 'wins')}
            for run in runs for e in run['episodes']])))
    gen = {r: per_life(agent_lives(HERE / f'results_round{r}.json')) for r in rounds}
    hand_lives = agent_lives(HAND)
    hand = per_life(hand_lives)
    cl = collections.defaultdict(list)
    for p in select([ROOT / 'data' / 'humans_in_crafter_data'], ['randomagent'], final=0)['randomagent']:
        cl[_classify(p)[1]].append(len(unlocks(load_episode(p), first_only=True)))
    rand = [np.array(v) for v in cl.values()]

    print('## Score after each round\n')
    print('| round | env steps so far | mean achievements per life | per seed | lives ending in death |')
    print('|---|---|---|---|---|')
    for r, runs in rounds.items():
        died = np.mean([e['died'] for run in runs for e in run['episodes']])
        steps = r * (34_000 * dv.N_OPT + 100_000)
        print(f"| {r} | {steps / 1e6:.1f}M | {mean(gen[r]):.1f} | {' / '.join(f'{c.mean():.1f}' for c in gen[r])} "
              f'| {100 * died:.0f}% |')
    print(f"| hand-picked 16 (#18) | 4.9M | {mean(hand):.1f} | {' / '.join(f'{c.mean():.1f}' for c in hand)} | |")
    print(f'| random agent (dataset) | | {mean(rand):.1f} | | |')

    last = gen[ROUNDS]
    d, lo, hi = diff(last, hand, rng)
    word = 'match' if hi >= 0 else 'fall short'
    print(f'\n- generated minus hand-picked: {d}. **Generated skills {word}**'
          + (f' ({100 * mean(last) / mean(hand):.0f}% of the hand-picked score retained).' if hi < 0 else '.'))
    d2, lo2, _ = diff(last, rand, rng)
    print(f"- generated minus random agent: {d2}. **They learn something: {'yes' if lo2 > 0 else 'no'}.**\n")

    print('## Achievements reached (share of lives, final round against hand-picked)\n')
    eps = [e for run in rounds[ROUNDS] for e in run['episodes']]
    heps = [u for lives in hand_lives.values() for u, _ in lives]
    print('| achievement | generated skills | hand-picked skills |\n|---|---|---|')
    for k in sorted(dv.ACHIEVEMENTS, key=lambda k: -sum(k in e['unlocks'] for e in eps)):
        a, b = np.mean([k in e['unlocks'] for e in eps]), np.mean([k in u for u in heps])
        if a or b:
            print(f'| {k} | {100 * a:.0f}% | {100 * b:.0f}% |')

    print('\n## The generated skills in the final round\n')
    picks = np.sum([e['picks'] for e in eps], 0)
    wins = np.sum([e['wins'] for e in eps], 0)
    print(f'Choices per life: {picks.sum() / len(eps):.1f}; life length {np.mean([e["length"] for e in eps]):.0f} steps.\n')
    print('| skill | share of the manager\'s choices | success when chosen | success in worker training (3 seeds) |')
    print('|---|---|---|---|')
    for i in np.argsort(-picks):
        name = dv.CANDIDATES[i][0]
        tr = ' / '.join(f"{100 * run['skills'][name]['success']:.0f}%" for run in rounds[ROUNDS])
        ok = f'{100 * wins[i] / picks[i]:.0f}%' if picks[i] else ''
        print(f'| {name} | {100 * picks[i] / picks.sum():.1f}% | {ok} | {tr} |')


if __name__ == '__main__':
    main()
