"""Does OaK beat DQN and the humans? Mean differences with 95% intervals.

    .venv/bin/python learning/significance.py > learning/significance.md

Two units. *Per life*: achievements in one episode. *Per session*: distinct
achievements over a fixed number of environment steps spread over several
lives, which is how a human participant played (budget = the median
participant's steps in that group). Agents' lives are chained in recorded
order; DQN uses each seed's latest evaluation episodes.

Intervals are hierarchical bootstraps: resample clusters (training seed, or
human participant), then episodes within each cluster.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crafteroak.data import _classify, load_episode, unlocks  # noqa: E402
from crafteroak.profiles import select  # noqa: E402

B = 10_000
RES = ROOT / 'learning'
AGENTS = {  # label: per-episode results (scripted manager or scripted workers fill the other level)
    'learned workers (BC + RL, map summary), hand-written manager': RES / 'bc_workers/results/mgr_near_bc.json',
    'learned workers (scratch, map summary), hand-written manager': RES / 'bc_workers/results/mgr_near_scratch.json',
    'learned manager (RL only), hand-written workers': RES / 'learned_manager/results_flat.json',
    'both learned (#16): workers from human data': RES / 'learned_manager/results_bothbc.json',
    'both learned (#16): workers from scratch': RES / 'learned_manager/results_bothscratch.json',
    'both learned, manager not retrained (diagnostic): human data': RES / 'learned_manager/results_bothbc_zeroshot.json',
    'both learned, manager not retrained (diagnostic): scratch': RES / 'learned_manager/results_bothscratch_zeroshot.json',
    'both hand-written (reference)': RES / 'manager/results.json',
}


def agent_lives(path: Path) -> dict:
    out = collections.defaultdict(list)
    for e in sorted(json.loads(path.read_text())['episodes'], key=lambda e: (e['seed'], e['episode'])):
        out[e['seed']].append((e['unlocks'], e['length']))
    return dict(out)


def logged_lives() -> dict[str, dict]:
    """group -> cluster -> lives; DQN gets every episode, newest first."""
    data = ROOT / 'data' / 'humans_in_crafter_data'
    out = {}
    for g, paths in select([data], ['adult', 'child', 'rewagent'], final=0).items():
        cl = collections.defaultdict(list)
        for p in sorted(paths, key=lambda p: p.name, reverse=g == 'rewagent'):
            ep = load_episode(p)
            cl[_classify(p)[1]].append(({k: t for t, k in unlocks(ep, first_only=True)}, len(ep)))
        out[g] = dict(cl)
    return out


def per_life(clusters: dict) -> list[np.ndarray]:
    return [np.array([len(u) for u, _ in v]) for v in clusters.values()]


def sessions(clusters: dict, budget: float, one: bool = False) -> list[np.ndarray]:
    """Per cluster: distinct achievements in each block of ``budget`` steps."""
    out = []
    for lives in clusters.values():
        got, seen, left = [], set(), budget
        for unlocked, length in lives:
            seen |= {k for k, t in unlocked.items() if t < left}
            left -= length
            if left <= 0:
                got.append(len(seen))
                seen, left = set(), budget
                if one:
                    break
        out.append(np.array(got))
    return out


def boot(clusters: list[np.ndarray], rng) -> np.ndarray:
    means = np.array([rng.choice(c, (B, len(c))).mean(1) for c in clusters])  # (clusters, B)
    pick = rng.integers(len(clusters), size=(len(clusters), B))
    return means[pick, np.arange(B)].mean(0)


def mean(clusters: list[np.ndarray]) -> float:
    return float(np.mean([c.mean() for c in clusters]))


def verdict(a: list[np.ndarray], b: list[np.ndarray], rng) -> str:
    d = mean(a) - mean(b)
    lo, hi = np.percentile(boot(a, rng) - boot(b, rng), [2.5, 97.5])
    word = 'higher' if lo > 0 else 'lower' if hi < 0 else 'no clear difference'
    return f'{d:+.1f} [{lo:+.1f}, {hi:+.1f}] {word}'


def main() -> None:
    rng = np.random.default_rng(0)
    logs = logged_lives()
    agents = {k: agent_lives(p) for k, p in AGENTS.items()}
    steps = {g: float(np.median([sum(n for _, n in v) for v in logs[g].values()])) for g in ('adult', 'child')}
    dqn_final = {k: v[:5] for k, v in logs['rewagent'].items()}

    ref_life = {'DQN': per_life(dqn_final), 'adults': per_life(logs['adult']), 'children': per_life(logs['child'])}
    print('## Per life\n')
    print('| agent | mean [per training seed] | lead over DQN (' + f"{mean(ref_life['DQN']):.1f}) | lead over adults "
          f"({mean(ref_life['adults']):.1f}) | lead over children ({mean(ref_life['children']):.1f}) |")
    print('|---|---|---|---|---|')
    for k, v in agents.items():
        a = per_life(v)
        seeds = ' / '.join(f'{c.mean():.1f}' for c in a)
        print(f'| {k} | {mean(a):.1f} [{seeds}] | ' + ' | '.join(verdict(a, r, rng) for r in ref_life.values()) + ' |')

    for g, name in (('adult', 'adults'), ('child', 'children')):
        budget = steps[g]
        refs = {'DQN': sessions(logs['rewagent'], budget, one=True),
                name: [np.array([len(set().union(*(u for u, _ in lives)))]) for lives in logs[g].values()]}
        print(f'\n## Per session, {budget:,.0f} steps (median of {name})\n')
        print(f"| agent | mean | lead over DQN ({mean(refs['DQN']):.1f}) | lead over {name} ({mean(refs[name]):.1f}) |")
        print('|---|---|---|---|')
        for k, v in agents.items():
            a = sessions(v, budget)
            print(f'| {k} | {mean(a):.1f} | ' + ' | '.join(verdict(a, r, rng) for r in refs.values()) + ' |')


if __name__ == '__main__':
    main()
