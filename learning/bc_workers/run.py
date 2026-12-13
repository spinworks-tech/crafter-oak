"""Behaviour-cloned vs from-scratch learned workers (#6, Q2 method 1).

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py worlds   # world pools
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc       # BC x 3 noop modes, eval
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --mode drop
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc --memory --modes drop   # #11
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --memory --mode drop
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc --group child --modes keep drop \
        --workers collect_wood ...   # #9: per group, adults matched to the children's segment count
    .venv/bin/python learning/bc_workers/run.py report
    # #12: start states where the scripted manager calls each worker
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py starts
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --mode drop --starts manager
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py mstarts   # old nets on manager starts
    # #12 fix 2: nearest-material summary of the remembered map (rebuild segments.npz first)
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc --near --modes drop
    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --near --mode drop --starts manager

Needs ``runs/imitation/segments.npz`` (``imitation.build_dataset``). Nets and
per-job outputs go to ``runs/imitation/``; summaries to ``results/*.json`` here.

Every worker is evaluated on the same 3 x 40 worlds as the scripted table
(``crafter.Env(seed)`` reset 40 times, seeds 0-2), with the scripted fixture
and vitals held. Training uses 256 other worlds (seeds 1000-1015), reseeded
per episode. Training seed ``s`` is evaluated on the seed-``s`` worlds.

Decision rules, fixed before the runs:

- curve metric: per training episode, ``0.99 ** steps`` on success else 0
  (what PPO maximises: success and speed); AUC = mean over 20 bins of the budget;
- ceiling: final success, 120 vs 120 episodes, Fisher exact p < 0.05;
- speed: BC AUC above scratch in all 3 seed pairs and by >= 0.05 on average
  (below in all 3 and by <= -0.05: slows).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / 'runs' / 'imitation'
HERE = Path(__file__).resolve().parent / 'results'
SEEDS = (0, 1, 2)
MODES = ('drop', 'collapse', 'keep')
GAMMA = 0.99
BINS = 20          # curve bins in the report
FINE = 100         # bins kept in results/rl.json (raw per-episode curves stay in runs/)


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def eval_pool(seed: int) -> list[bytes]:
    return pickle.loads((RUNS / f'worlds_eval_s{seed}.pkl').read_bytes())


def worker_names() -> list[str]:
    from crafteroak.workers import make_workers
    return list(make_workers())


def summarise(ev: dict) -> dict:
    st = [e['status'] for e in ev['episodes']]
    ok = [e['steps'] for e in ev['episodes'] if e['status'] == 'success']
    return dict(success=sum(s == 'success' for s in st), n=len(st), steps=ok,
                fails=dict(collections.Counter(s for s in st if s != 'success')))


# -- worlds -------------------------------------------------------------------

def cmd_worlds(a) -> None:
    from crafteroak.learned import world_pool
    RUNS.mkdir(parents=True, exist_ok=True)
    jobs = [(s, 40) for s in SEEDS] + [(1000 + k, 16) for k in range(16)]
    with Pool(a.jobs) as p:
        res = p.starmap(world_pool, jobs)
    for i, s in enumerate(SEEDS):
        (RUNS / f'worlds_eval_s{s}.pkl').write_bytes(pickle.dumps(res[i]))
    (RUNS / 'worlds_train.pkl').write_bytes(pickle.dumps([w for r in res[len(SEEDS):] for w in r]))


def _collect(args) -> dict:
    from crafteroak.starts import collect
    pool, episodes, seed, cap = args
    return collect(pool, episodes, seed=seed, cap=cap)


def cmd_starts(a) -> None:
    """#12: start states of every worker under the scripted manager.
    Training: 1,024 lives over the 256 training worlds (4 each, fresh
    creatures), at most 1,024 states per worker, split evenly over the jobs.
    Evaluation: 2 lives on each of the 40 worlds of seed s, at most 40 per
    worker, in ``starts_eval_s{s}.pkl``."""
    train = pickle.loads((RUNS / 'worlds_train.pkl').read_bytes())
    jobs = [(train[k::a.jobs], 4 * len(train[k::a.jobs]), 500 + k, -(-1024 // a.jobs))
            for k in range(a.jobs)]
    jobs += [(eval_pool(s), 80, 100 + s, 40) for s in SEEDS]
    with Pool(a.jobs) as p:
        res = p.map(_collect, jobs, chunksize=1)
    merged = collections.defaultdict(list)
    for r in res[:a.jobs]:
        for k, v in r.items():
            merged[k] += v
    (RUNS / 'starts_train.pkl').write_bytes(pickle.dumps(dict(merged)))
    for s, r in zip(SEEDS, res[a.jobs:]):
        (RUNS / f'starts_eval_s{s}.pkl').write_bytes(pickle.dumps(r))
    print('train', {k: len(v) for k, v in merged.items()})
    for s, r in zip(SEEDS, res[a.jobs:]):
        print(f'eval s{s}', {k: len(v) for k, v in r.items()})


def eval_starts(seed: int) -> dict[str, list[bytes]]:
    return pickle.loads((RUNS / f'starts_eval_s{seed}.pkl').read_bytes())


def _ssfx(starts: str) -> str:
    """Suffix for nets and results trained from manager start states (#12)."""
    return '' if starts == 'fixture' else '_mstart'


# -- BC -----------------------------------------------------------------------

def _gsfx(group: str | None) -> str:
    """Suffix for per-group nets and results (#9)."""
    return '' if group is None else f'_{group}'


def _sfx(memory: bool | str) -> str:
    """Suffix for nets and result files of the memory variants (#11, #12 fix 2)."""
    return {False: '', True: '_mem', 'near': '_near'}[memory]


def _segments(wd: dict) -> np.ndarray:
    return np.char.add(np.char.add(wd['episode'].astype(str), '|'), wd['segment'].astype(str))


def bc_job(args) -> dict:
    name, mode, seed, memory, group = args
    torch = _torch()
    from crafteroak import imitation as I
    from crafteroak.learned import Policy, evaluate, train_bc
    from crafteroak.workers import make_workers
    data = I.load_dataset(RUNS / 'segments.npz')
    mask = make_workers()[name].mask
    groups = ('adult', 'child') if group is None else (group,)
    wd = I.worker_data(data, name, mask, mode, groups)
    if group == 'adult':
        # #9: as many adult segments as children have for this worker, a fresh draw per seed
        n_child = len(np.unique(_segments(I.worker_data(data, name, mask, mode, ('child',)))))
        seg = _segments(wd)
        keep = np.random.default_rng(seed).choice(np.unique(seg), n_child, replace=False)
        sel = np.isin(seg, keep)
        wd = {k: (v[sel] if k != 'train_mask' else v) for k, v in wd.items()}
    labels = dict(collections.Counter(I.ACTIONS[k] for k in wd['action']))
    torch.manual_seed(seed)
    net = Policy(memory=memory)
    fit = train_bc(net, wd, seed=seed) if len(wd['action']) else dict(train=0, val=0)
    path = RUNS / f'bc{_sfx(memory)}{_gsfx(group)}' / mode / f'{name}_s{seed}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    idle = group is not None and mode != 'drop'   # #9: per-group nets with idles kept may idle
    ev = evaluate(net, name, eval_pool(seed), seed, idle=idle)
    return dict(worker=name, mode=mode, seed=seed, group=group, idle=idle, fit=fit, labels=labels,
                segments=len(np.unique(_segments(wd))), actions=ev['actions'], **summarise(ev))


def scripted_job(args) -> dict:
    name, seed = args
    from crafteroak.learned import evaluate
    return dict(worker=name, seed=seed, **summarise(evaluate(None, name, eval_pool(seed), seed)))


def cmd_bc(a) -> None:
    HERE.mkdir(exist_ok=True)
    names = a.workers or worker_names()
    jobs = [(n, m, s, a.memory, a.group) for n in names for m in a.modes for s in SEEDS]
    # big datasets first so the pool stays busy
    with Pool(a.jobs) as p:
        res = list(p.imap_unordered(bc_job, sorted(jobs, key=lambda j: j[0] != 'collect_wood'), chunksize=1))
        if not (HERE / 'scripted.json').exists() and a.group is None:
            scripted = p.map(scripted_job, [(n, s) for n in names for s in SEEDS], chunksize=1)
            (HERE / 'scripted.json').write_text(json.dumps(scripted, indent=1))
    (HERE / f'bc{_sfx(a.memory)}{_gsfx(a.group)}.json').write_text(json.dumps(res, indent=1))


# -- RL -----------------------------------------------------------------------

def rl_job(args) -> dict:
    name, arm, seed, mode, steps, memory, starts = args
    torch = _torch()
    from crafteroak.learned import Policy, WorkerEnv, evaluate, ppo
    train = pickle.loads((RUNS / 'worlds_train.pkl').read_bytes())
    tstarts = pickle.loads((RUNS / 'starts_train.pkl').read_bytes())[name] if starts == 'manager' else None
    mstarts = eval_starts(seed).get(name, []) if starts == 'manager' else None
    torch.manual_seed(1000 + seed)
    net = Policy(memory=memory)
    if arm == 'bc':
        net.load_state_dict(torch.load(RUNS / f'bc{_sfx(memory)}' / mode / f'{name}_s{seed}.pt'))
    pool = eval_pool(seed)
    start = summarise(evaluate(net, name, pool, seed))
    extra = {}
    if mstarts is not None:
        extra['mstart_start'] = summarise(evaluate(net, name, pool, seed, starts=mstarts))
    episodes = ppo(net, lambda s: WorkerEnv(name, train, s, memory=memory, starts=tstarts), steps, seed=seed)
    path = RUNS / f'rl{_sfx(memory)}{_ssfx(starts)}' / arm / f'{name}_s{seed}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    ev = evaluate(net, name, pool, seed)
    if mstarts is not None:
        extra['mstart'] = summarise(evaluate(net, name, pool, seed, starts=mstarts))
    return dict(worker=name, arm=arm, seed=seed, mode=mode, memory=memory, starts=starts, budget=steps,
                start=start, curve=[(t, s == 'success', n) for t, s, n in episodes],
                actions=ev['actions'], **summarise(ev), **extra)


def cmd_rl(a) -> None:
    HERE.mkdir(exist_ok=True)
    names = a.workers or worker_names()
    slow = {'collect_iron', 'defeat_zombie', 'defeat_skeleton', 'wake_up', 'collect_coal'}
    jobs = [(n, arm, s, a.mode, a.steps, a.memory, a.starts) for n in names for arm in ('bc', 'scratch')
            for s in SEEDS]
    jobs.sort(key=lambda j: j[0] not in slow)
    out = HERE / f'rl{_sfx(a.memory)}{_ssfx(a.starts)}.json'
    res = json.loads(out.read_text()) if out.exists() and a.workers else []
    keep = [r for r in res if r['worker'] not in names]
    with Pool(a.jobs) as p:
        new = []
        for r in p.imap_unordered(rl_job, jobs, chunksize=1):
            new.append(r)
            print(r['worker'], r['arm'], r['seed'], f"{r['start']['success']}->{r['success']}/{r['n']}", flush=True)
    (RUNS / f'rl_raw{_sfx(a.memory)}{_ssfx(a.starts)}.json').write_text(json.dumps(keep + new))
    out.write_text(json.dumps([compact(r) for r in keep + new]))


def mstart_job(args) -> dict:
    """#12: an existing net (or the scripted worker) on the manager start states."""
    name, which, seed = args
    torch = _torch()
    from crafteroak.learned import Policy, evaluate
    net = None
    if which != 'scripted':
        net = Policy()
        net.load_state_dict(torch.load(RUNS / which / f'{name}_s{seed}.pt'))
    ev = evaluate(net, name, eval_pool(seed), seed, starts=eval_starts(seed).get(name, []))
    return dict(worker=name, which=which, seed=seed, **summarise(ev))


def cmd_mstarts(a) -> None:
    """Scripted workers, BC-only (drop) and the #6 RL nets on the manager start states."""
    names = a.workers or worker_names()
    jobs = [(n, w, s) for n in names for w in ('scripted', 'bc/drop', 'rl/bc', 'rl/scratch') for s in SEEDS]
    with Pool(a.jobs) as p:
        res = p.map(mstart_job, jobs, chunksize=1)
    (HERE / 'mstarts_old.json').write_text(json.dumps(res, indent=1))


def compact(r: dict) -> dict:
    """Replace the per-episode curve with FINE bins of [episodes, successes, sum 0.99**steps]."""
    if 'bins' in r:
        return r
    edges = np.linspace(0, r['budget'], FINE + 1)
    bins = np.zeros((FINE, 3))
    for t, ok, n in r['curve']:
        i = min(int(np.searchsorted(edges, t) - 1), FINE - 1)
        bins[i] += (1, ok, GAMMA ** n * ok)
    out = {k: v for k, v in r.items() if k != 'curve'}
    out['bins'] = bins.tolist()
    return out


# -- report -------------------------------------------------------------------

def _q(x) -> str:
    if not len(x):
        return '-'
    m, a, b = np.percentile(x, [50, 25, 75])
    return f'{m:.0f} [{a:.0f}, {b:.0f}]'


def curve(r: dict) -> np.ndarray:
    """Mean ``GAMMA ** steps * success`` of training episodes per budget bin."""
    b = np.asarray(compact(r)['bins']).reshape(BINS, FINE // BINS, 3).sum(1)
    with np.errstate(invalid='ignore'):
        return np.where(b[:, 0] > 0, b[:, 2] / np.maximum(b[:, 0], 1), np.nan)


def fisher(a: int, n: int, b: int, m: int) -> float:
    """Two-sided Fisher exact p for a/n vs b/m."""
    from math import comb
    k, tot = a + b, n + m

    def p(x):
        return comb(n, x) * comb(m, k - x) / comb(tot, k)
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, k - m), min(k, n) + 1) if p(x) <= p0 * (1 + 1e-9)))


def verdict(bc: list[dict], sc: list[dict]) -> tuple[str, str, float, float]:
    a, n = sum(r['success'] for r in bc), sum(r['n'] for r in bc)
    b, m = sum(r['success'] for r in sc), sum(r['n'] for r in sc)
    pval = fisher(a, n, b, m)
    ceil = 'same' if pval >= 0.05 else ('raises' if a > b else 'lowers')
    by = {r['seed']: np.nanmean(curve(r)) for r in sc}
    diffs = [np.nanmean(curve(r)) - by[r['seed']] for r in bc]
    d = float(np.mean(diffs))
    if all(x > 0 for x in diffs) and d >= 0.05:
        speed = 'faster'
    elif all(x < 0 for x in diffs) and d <= -0.05:
        speed = 'slower'
    else:
        speed = 'same'
    return ceil, speed, pval, d


def cmd_report(a) -> None:
    bc = json.loads((HERE / 'bc.json').read_text())
    scripted = json.loads((HERE / 'scripted.json').read_text())
    names = worker_names()
    by = collections.defaultdict(list)
    for r in bc:
        by[r['worker'], r['mode']].append(r)
    sc_by = collections.defaultdict(list)
    for r in scripted:
        sc_by[r['worker']].append(r)

    def rate(rs):
        return f"{sum(r['success'] for r in rs)}/{sum(r['n'] for r in rs)}" if rs else '-'

    print('### Noop treatment: BC only, success / 120 (and median steps)\n')
    print('| worker | samples (drop / collapse / keep) | val acc (drop) | drop | collapse | keep | scripted |')
    print('|---|---|---|---|---|---|---|')
    tot = collections.Counter()
    for n in names:
        cells = []
        for mode in MODES:
            rs = by[n, mode]
            tot[mode] += sum(r['success'] for r in rs)
            cells.append(f"{rate(rs)} ({_q([s for r in rs for s in r['steps']])})")
        samples = ' / '.join(str(by[n, m][0]['fit']['train'] + by[n, m][0]['fit']['val']) for m in MODES)
        acc = np.mean([r['fit'].get('val_acc', np.nan) for r in by[n, 'drop']])
        print(f"| {n} | {samples} | {acc:.2f} | {' | '.join(cells)} | {rate(sc_by[n])} |")
    print(f"| **all** | | | {tot['drop']} | {tot['collapse']} | {tot['keep']} | "
          f"{sum(r['success'] for r in scripted)} |\n")

    print('### Action histograms, BC only (share of actions in evaluation)\n')
    for mode in MODES:
        lab, act = collections.Counter(), collections.Counter()
        for r in bc:
            if r['mode'] == mode:
                lab.update(r['labels'])
                act.update(r['actions'])
        keys = sorted(set(lab) | set(act), key=lambda k: -lab[k])
        print(f"- {mode}: training labels "
              + ', '.join(f'{k} {100 * lab[k] / sum(lab.values()):.0f}%' for k in keys if lab[k])
              + '; policy ' + ', '.join(f'{k} {100 * act[k] / sum(act.values()):.0f}%' for k in keys if act[k]))
    print()

    runs = {}
    for memory in (False, True):
        path = HERE / f'rl{_sfx(memory)}.json'
        if path.exists():
            runs[memory] = json.loads(path.read_text())
            q2_tables(runs[memory], names, sc_by, rate, 'with memory' if memory else 'reactive (no memory)')
    if len(runs) == 2:
        memory_table(runs[False], runs[True], names, rate)


def _by_arm(rl: list[dict]) -> dict:
    rb = collections.defaultdict(list)
    for r in rl:
        rb[r['worker'], r['arm']].append(r)
    return rb


def memory_table(off: list[dict], on: list[dict], names: list[str], rate) -> None:
    """Per worker and arm: final success and curve AUC without vs with memory."""
    a, b = _by_arm(off), _by_arm(on)
    auc = lambda rs: np.mean([np.nanmean(curve(r)) for r in rs])  # noqa: E731
    print('### Memory effect: reactive vs with memory, same arm, same budget\n')
    print('| worker | BC + RL: success, reactive / memory (Fisher p) | AUC | '
          'scratch: success, reactive / memory (Fisher p) | AUC |')
    print('|---|---|---|---|---|')
    for n in names:
        cells = []
        for arm in ('bc', 'scratch'):
            x, y = a[n, arm], b[n, arm]
            if not x or not y:
                cells += ['-', '-']
                continue
            p = fisher(sum(r['success'] for r in x), sum(r['n'] for r in x),
                       sum(r['success'] for r in y), sum(r['n'] for r in y))
            cells += [f'{rate(x)} / {rate(y)} ({p:.2g})', f'{auc(x):.2f} / {auc(y):.2f}']
        print(f"| {n} | {' | '.join(cells)} |")
    print()


def q2_tables(rl: list[dict], names: list[str], sc_by: dict, rate, label: str) -> None:
    rb = collections.defaultdict(list)
    for r in rl:
        rb[r['worker'], r['arm']].append(r)
    budget = rl[0]['budget']
    print(f'### Q2 method 1, {label}: BC-initialised vs scratch, PPO {budget // 1000}k steps per worker, 3 seeds x 40\n')
    print('| worker | segments | BC only | BC + RL | scratch | steps to success, BC + RL / scratch | '
          'curve AUC, BC + RL / scratch | ceiling (Fisher p) | speed | scripted |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    data = None
    for n in names:
        b, s = rb[n, 'bc'], rb[n, 'scratch']
        if not b or not s:
            continue
        if data is None:
            from crafteroak import imitation as I
            data = I.load_dataset(ROOT / 'runs' / 'imitation' / 'segments.npz')
            segs = collections.Counter(n for n, _, _ in {(w, e, g) for w, e, g in zip(
                data['worker'], data['episode'], data['segment'])})
        ceil, speed, p, d = verdict(b, s)
        auc = lambda rs: np.mean([np.nanmean(curve(r)) for r in rs])  # noqa: E731
        print(f"| {n} | {segs[n]} | {rate([{'success': r['start']['success'], 'n': r['start']['n']} for r in b])} "
              f"| {rate(b)} | {rate(s)} | {_q([x for r in b for x in r['steps']])} / "
              f"{_q([x for r in s for x in r['steps']])} | {auc(b):.2f} / {auc(s):.2f} | {ceil} ({p:.2g}) | "
              f"{speed} ({d:+.2f}) | {rate(sc_by[n])} |")
    print()
    print(f'### Learning curves, {label}: mean 0.99^steps x success per budget bin (5 bins shown), mean of 3 seeds\n')
    print('| worker | arm | ' + ' | '.join(f'{int(budget * (i + 1) / 5 / 1000)}k' for i in range(5)) + ' |')
    print('|---|---|' + '---|' * 5)
    for n in names:
        for arm in ('bc', 'scratch'):
            rs = rb[n, arm]
            if not rs:
                continue
            c = np.nanmean([curve(r) for r in rs], 0).reshape(5, -1)
            print(f"| {n} | {arm} | " + ' | '.join(f'{x:.2f}' for x in np.nanmean(c, 1)) + ' |')
    print()
    act = {arm: collections.Counter() for arm in ('bc', 'scratch')}
    for r in rl:
        act[r['arm']].update(r['actions'])
    for arm, c in act.items():
        tot_ = sum(c.values())
        print(f"- {arm} + RL, evaluation actions: " + ', '.join(f'{k} {100 * v / tot_:.0f}%' for k, v in c.most_common()))
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['worlds', 'starts', 'bc', 'rl', 'mstarts', 'report'])
    ap.add_argument('--jobs', type=int, default=15)
    ap.add_argument('--workers', nargs='*')
    ap.add_argument('--mode', default='drop', choices=MODES)
    ap.add_argument('--steps', type=int, default=300_000)
    ap.add_argument('--memory', action='store_true', help='remembered-map window input (#11)')
    ap.add_argument('--near', action='store_true', help='nearest-material summary of the remembered map (#12 fix 2)')
    ap.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES, help='noop treatments for bc')
    ap.add_argument('--group', choices=('adult', 'child'),
                    help='bc on one group only (#9); adult data is subsampled to the children\'s segment count')
    ap.add_argument('--starts', choices=('fixture', 'manager'), default='fixture',
                    help='rl: train from the fixture (#6) or from scripted-manager start states (#12)')
    a = ap.parse_args()
    if a.near:
        a.memory = 'near'
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    {'worlds': cmd_worlds, 'starts': cmd_starts, 'bc': cmd_bc, 'rl': cmd_rl, 'mstarts': cmd_mstarts,
     'report': cmd_report}[a.stage](a)


if __name__ == '__main__':
    main()
