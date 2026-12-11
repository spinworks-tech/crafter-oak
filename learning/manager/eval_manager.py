"""Scripted manager (OaK v1): achievements per episode, next to the dataset's rows.

    .venv/bin/python learning/manager/eval_manager.py [--episodes 40] [--seeds 0 1 2] \
        [--data data/humans_in_crafter_data] [--record runs/rec]
    # learned OaK (#11): the same manager over learned workers
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py \
        --learned runs/imitation/rl_mem/bc --name oakbc_mem --record runs/rec --chunks 5 \
        --out learning/manager/results_oakbc_mem.json

``--prior adult|child|uniform`` (#7) replaces the manager's fixed tech-tree
order with goals sampled from ``prior.UnlockPrior`` fitted on that group's
lives (``uniform``: every open goal equally likely).

``--manager DIR --arm flat|rules`` (#8) plays the learned manager
``DIR/<arm>_s<seed>.pt`` (``crafteroak/learned_manager.py``), sampling its
choices; the net trained with seed ``s`` plays on env seed ``s``.

``--learned DIR`` replaces every worker that has a net ``DIR/<name>_s<seed>.pt``
with a ``learned.LearnedWorker`` (scripted start/status/mask, the net's
actions). The net trained with seed ``s`` plays on env seed ``s``.

With ``--record ROOT`` every episode is also saved in the dataset's npz format
under ``ROOT/<name>/seed<s>/`` (default name ``oak_scripted``) (see ``crafteroak/recorder.py``), for
the tools that read human and DQN logs.

Each episode is one life of up to 10,000 steps (the env's limit). The score
at the human budget is read off the same run: achievements whose first
unlock came before step 5,000. The manager stops an episode once all 16
achievements its workers cover are unlocked, since nothing can raise the
score after that.

Reference rows come from the dataset: achievements per episode (from the file
names) for adults, children, the random agent, and the three DQN agents over
all of training and at the final checkpoint only (the last 5 evaluation
episodes of each training seed). For humans, also the union over each
participant's whole session (~5,000 steps), since a human budget spans several
short lives.

Writes ``results.json`` and prints the markdown for README.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import crafter  # noqa: E402
from crafteroak.data import ACHIEVEMENTS, _classify, episode_paths  # noqa: E402
from crafteroak.manager import ORDER, Manager  # noqa: E402
from crafteroak.prior import UnlockPrior  # noqa: E402
from crafteroak.recorder import EpisodeRecorder  # noqa: E402
from crafteroak.workers import ACTIONS, Game  # noqa: E402

BUDGETS = (5_000, 10_000)
_RE = re.compile(r'ach(\d+)-len(\d+)')


def _learned(manager: Manager, nets: Path, seed: int, ep: int, idle: bool = False) -> None:
    import torch
    from crafteroak.learned import LearnedWorker, Policy
    from crafteroak.imitation import obs_dim
    for name, base in list(manager.workers.items()):
        path = nets / f'{name}_s{seed}.pt'
        if not path.exists():
            continue
        state = torch.load(path)
        net = Policy(memory=state['actor.0.weight'].shape[1] == obs_dim(True))
        net.load_state_dict(state)
        manager.workers[name] = LearnedWorker(base, net, seed=seed * 1000 + ep, idle=idle)


def play(args) -> list[dict]:
    seed, start, episodes, record, learned, name, prior, data, mgr, idle = args
    if prior == 'uniform':
        prior = UnlockPrior.uniform()
    elif prior is not None:
        prior = UnlockPrior.from_data(data, prior)
    if learned is not None or mgr is not None:
        import torch
        torch.set_num_threads(1)
    if mgr is not None:
        from crafteroak.learned_manager import LearnedManager, ManagerNet
        mdir, arm = mgr
        net = ManagerNet()
        net.load_state_dict(torch.load(mdir / f'{arm}_s{seed}.pt'))
    env = crafter.Env(seed=seed)
    env._episode = start   # reset() makes world hash((seed, episode + 1)): chunks see the same worlds
    if record is not None:
        env = EpisodeRecorder(env, record / name / f'seed{seed}')
    g = Game(env)
    out = []
    for ep in range(start, start + episodes):
        g.reset()
        if mgr is not None:
            manager = LearnedManager(net, arm, seed=seed * 1000 + ep)
        else:
            manager = Manager(seed=seed * 1000 + ep, prior=prior)
        if learned is not None:
            _learned(manager, learned, seed, ep, idle)
        log = manager.play(g, max_steps=max(BUDGETS))
        exits = collections.Counter(f'{n}:{r}' for n, r, _ in log.options)
        out.append(dict(seed=seed, episode=ep, length=log.length, died=log.died, cause=log.cause,
                        unlocks=log.unlocks, actions={ACTIONS[a]: c for a, c in log.actions.items()},
                        exits=dict(exits), picks=dict(getattr(manager, 'picks', {}))))
    if record is not None:
        env.close()
    return out


def q(xs) -> str:
    xs = np.asarray(xs, float)
    m, a, b = np.percentile(xs, [50, 25, 75])
    return f'{m:.0f} [{a:.0f}, {b:.0f}]'


def reference_rows(data: Path) -> list[tuple[str, list[int]]]:
    groups = collections.defaultdict(list)          # group -> per-episode counts
    by_seed = collections.defaultdict(list)         # (group, seed) -> [(path, count)]
    for p in episode_paths(data):
        g, part, _ = _classify(p)
        n = int(_RE.search(p.name).group(1))
        groups[g].append(n)
        if g in ('rewagent', 'noveldagent', 'aptagent'):
            by_seed[(g, part)].append((p.name, n))
    final = collections.defaultdict(list)
    for (g, _), eps in by_seed.items():
        final[g] += [n for _, n in sorted(eps)[-5:]]  # names start with a timestamp
    name = {'adult': 'adults', 'child': 'children', 'rewagent': 'DQN extrinsic',
            'noveldagent': 'DQN NovelD', 'aptagent': 'DQN APT', 'randomagent': 'random'}
    rows = [(f'{name[g]}, per episode', groups[g]) for g in ('adult', 'child')]
    rows += [(f'{name[g]}, all checkpoints', groups[g]) for g in ('rewagent', 'noveldagent', 'aptagent')]
    rows += [(f'{name[g]}, final checkpoint', final[g]) for g in ('rewagent', 'noveldagent', 'aptagent')]
    rows += [('random, per episode', groups['randomagent'])]
    return rows


def session_union(data: Path, group: str) -> list[int]:
    """Distinct achievements per participant over the whole session."""
    seen = collections.defaultdict(set)
    for p in episode_paths(data, group):
        _, part, _ = _classify(p)
        d = np.load(p, allow_pickle=True)
        for k in ACHIEVEMENTS:
            if d[f'achievement_{k}'][-1] > 0:
                seen[part].add(k)
    return [len(v) for v in seen.values()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--data', type=Path, default=ROOT / 'data' / 'humans_in_crafter_data')
    ap.add_argument('--record', type=Path, help='also save episodes as dataset-format npz under this folder')
    ap.add_argument('--out', type=Path, default=Path(__file__).with_name('results.json'))
    ap.add_argument('--learned', type=Path, help='folder of learned worker nets <name>_s<seed>.pt')
    ap.add_argument('--name', default='oak_scripted', help='agent folder name under --record')
    ap.add_argument('--prior', choices=('adult', 'child', 'uniform'),
                    help='sample tech-tree goals from this unlock-order prior instead of ORDER')
    ap.add_argument('--manager', type=Path, help='folder of learned manager nets <arm>_s<seed>.pt')
    ap.add_argument('--arm', choices=('flat', 'rules'), default='flat')
    ap.add_argument('--idle', action='store_true',
                    help='learned workers may press noop (#9: nets cloned with the idles kept)')
    ap.add_argument('--no-reference', action='store_true', help='skip the dataset reference rows')
    ap.add_argument('--chunks', type=int, default=1, help='processes per seed')
    a = ap.parse_args()

    size = -(-a.episodes // a.chunks)
    jobs = [(s, c, min(size, a.episodes - c), a.record, a.learned, a.name, a.prior, a.data,
             None if a.manager is None else (a.manager, a.arm), a.idle)
            for s in a.seeds for c in range(0, a.episodes, size)]
    with Pool(len(jobs)) as pool:
        eps = [e for r in pool.map(play, jobs) for e in r]
    label = 'scripted OaK' if a.learned is None and a.prior is None and a.manager is None else a.name

    refs = a.data.exists() and not a.no_reference
    ref = reference_rows(a.data) if refs else []
    unions = {g: session_union(a.data, g) for g in ('adult', 'child')} if refs else {}
    a.out.write_text(json.dumps(dict(episodes=eps, reference={k: v for k, v in ref},
                                     session_union=unions), indent=1))

    print('| agent | episodes | achievements, median [q1, q3] | mean | max |')
    print('|---|---|---|---|---|')
    for b in BUDGETS:
        sc = [sum(t < b for t in e['unlocks'].values()) for e in eps]
        per_seed = ' / '.join(
            f"{np.median([x for x, e in zip(sc, eps) if e['seed'] == s]):.0f}" for s in a.seeds)
        print(f'| **{label}, {b:,} steps** (seed medians {per_seed}) | {len(sc)} | {q(sc)} | '
              f'{np.mean(sc):.1f} | {max(sc)} |')
    for label, xs in ref:
        print(f'| {label} | {len(xs)} | {q(xs)} | {np.mean(xs):.1f} | {max(xs)} |')
    for g, xs in unions.items():
        print(f"| {'adults' if g == 'adult' else 'children'}, whole session (union) | "
              f'{len(xs)} participants | {q(xs)} | {np.mean(xs):.1f} | {max(xs)} |')

    n = len(eps)
    print(f'\nunlock rate over {n} episodes, median step of first unlock:')
    print('| achievement | episodes | median step |\n|---|---|---|')
    for k in ORDER:
        ts = [e['unlocks'][k] for e in eps if k in e['unlocks']]
        print(f"| {k} | {100 * len(ts) / n:.0f}% | {np.median(ts) if ts else float('nan'):.0f} |")

    acts = collections.Counter()
    for e in eps:
        acts.update(e['actions'])
    tot = sum(acts.values())
    print('\naction share: ' + ', '.join(f'{k} {100 * v / tot:.1f}%' for k, v in acts.most_common()))
    lengths = [e['length'] for e in eps]
    print(f"episode length {q(lengths)}; died {sum(e['died'] for e in eps)}/{n}: "
          + ', '.join(f'{k} {v}' for k, v in collections.Counter(
              e['cause'] for e in eps if e['died']).most_common()))
    ex = collections.Counter()
    for e in eps:
        ex.update(e['exits'])
    print('option exits: ' + ', '.join(f'{k} {v}' for k, v in ex.most_common(25)))
    picks = collections.Counter()
    for e in eps:
        picks.update(e.get('picks', {}))
    if picks:
        tot = sum(picks.values())
        print(f'\nlearned choices ({tot}, {tot / n:.1f} per episode): '
              + ', '.join(f'{k} {100 * v / tot:.1f}%' for k, v in picks.most_common()))


if __name__ == '__main__':
    main()
