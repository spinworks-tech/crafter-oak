"""Q4 experiment 1A (#9): manager cloned on children vs cloned on adults, no RL.

    .venv/bin/python learning/learned_manager/groups.py
    .venv/bin/python learning/learned_manager/groups.py --pair \
        'adult workers=oakwadultkeep:learning/bc_workers/results/mgr_adult_keep.json' \
        'child workers=oakwchildkeep:learning/bc_workers/results/mgr_child_keep.json'

Every measure is computed per life from the shared log format
(``load_episode``), the same way for the dataset's humans and for our
recordings (``runs/rec/oakmgrbconly`` and ``runs/rec/oakmgrbconlychild``,
written by ``eval_manager.py --record``). For each measure it prints:

* adults and children (all non-trial lives), and the human gap
  children − adults with a 95% CI from resampling participants within
  each group;
* the adult clone and the child clone (40 lives × env seeds 0-2, the same
  worlds), and the agent gap child − adult paired by world, resampled within
  seed;
* whether the agent gap is *child-like*: it has the human gap's sign and its
  CI excludes 0 (the rule fixed on the issue before the runs).

Repeat share: the share of achievement-counter rises in a life that are not
first unlocks. It is also given within the first 200 steps (a human's median
life), because agents live longer and repeats pile up with time.

Then two checks on where the group difference lives:

* cross-scoring: each clone (``runs/manager/bc_<group>.pt``) on both groups'
  held-out human choices, plus an adult clone refitted on a random
  subsample of adult training choices the size of the children's (5 draws),
  so the comparison is not about data size;
* execution: human steps from one achievement rise to the next, per option
  (median, ratio children/adults with a participant bootstrap).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'learning' / 'prior'))
from compare import ci, tv  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from crafteroak import learned_manager as lm  # noqa: E402
from crafteroak.data import _classify, episode_paths, load_episode, unlocks  # noqa: E402
from crafteroak.manager import ORDER  # noqa: E402
from crafteroak.profiles import profile  # noqa: E402

DATA = ROOT / 'data' / 'humans_in_crafter_data'
REC = ROOT / 'runs' / 'rec'
AGENTS = (('adult clone', 'oakmgrbconly', 'learning/learned_manager/results_bconly.json'),
          ('child clone', 'oakmgrbconlychild', 'learning/learned_manager/results_bconlychild.json'))
DEPTH = ('make_wood_pickaxe', 'collect_stone', 'place_furnace', 'make_stone_pickaxe')
EARLY = 200
B = 2_000


def measures(path: Path) -> dict:
    ep = load_episode(path)
    p = profile(ep)
    rises = unlocks(ep)
    early = [k for t, k in rises if t < EARLY]
    prev, segs = -1, []
    for t, k in rises:
        if k in ORDER:
            segs.append((k, t - prev))
        prev = t
    out = dict(
        achievements=len(p['order']),
        repeat=1 - len(p['order']) / len(rises) if rises else np.nan,
        repeat_early=1 - len(set(early)) / len(early) if early else np.nan,
        rises_per_100=100 * len(rises) / p['length'],
        idle=p['share']['idle'], asleep=p['share']['asleep'],
        revisit=p['revisit'], seen_early=p['seen_early'],
        length=p['length'], died=float(p['died']),
        **{f'reach {k}': float(k in p['order']) for k in DEPTH})
    return dict(m=out, order=p['order'], segs=segs)


def load_humans(group: str, ex) -> tuple[list[str], list[dict]]:
    paths = episode_paths(DATA, group)
    parts = [_classify(p)[1] for p in paths]
    return parts, list(ex.map(measures, paths, chunksize=8))


def load_agent(name: str, results: str, ex) -> list[dict]:
    """Recordings of ``name`` with their results-json episodes, in (seed, episode)
    order. With one process per seed the files sort in episode order, which is
    checked against the lengths; otherwise (``--chunks``) the run cannot be
    paired by world, and this refuses."""
    eps = sorted(json.loads((ROOT / results).read_text())['episodes'], key=lambda e: (e['seed'], e['episode']))
    paths = [p for s in sorted({e['seed'] for e in eps}) for p in sorted((REC / name / f'seed{s}').glob('*.npz'))]
    lengths = [int(re.search(r'-len(\d+)', p.name).group(1)) for p in paths]
    assert lengths == [e['length'] for e in eps], f'{name}: files are not in episode order (run with --chunks 1)'
    res = list(ex.map(measures, paths, chunksize=4))
    for e, r in zip(eps, res):
        r['seed'] = e['seed']
    return res


def nanmean(x: np.ndarray, axis=None):
    return np.nanmean(x, axis=axis)


def human_gap(key, parts_a, ra, parts_c, rc, rng) -> np.ndarray:
    """B resampled (children − adults) means, participants resampled within group."""
    def boot(parts, rs):
        by = collections.defaultdict(list)
        for q, r in zip(parts, rs):
            by[q].append(r['m'][key])
        ids = sorted(by)
        out = np.empty(B)
        for b in range(B):
            pick = rng.choice(len(ids), len(ids))
            out[b] = nanmean(np.concatenate([by[ids[i]] for i in pick]))
        return out
    return boot(parts_c, rc) - boot(parts_a, ra)


def agent_gap(key, ra, rc, rng) -> np.ndarray:
    d = np.array([c['m'][key] - a['m'][key] for a, c in zip(ra, rc)])
    seeds = np.array([r['seed'] for r in ra])
    idx = np.hstack([rng.choice(np.flatnonzero(seeds == s), size=(B, (seeds == s).sum())) for s in np.unique(seeds)])
    return nanmean(d[idx], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', nargs=2, metavar='LABEL=REC:RESULTS',
                    help='the adult-side and child-side agents (default: the two manager clones); '
                         'REC is the folder under runs/rec, RESULTS the results json relative to the repo')
    ap.add_argument('--checks', action='store_true', help='also run cross-scoring and execution (default pair only)')
    a = ap.parse_args()
    agents = AGENTS if a.pair is None else [(lab, *rest.split(':')) for lab, rest in (x.split('=', 1) for x in a.pair)]
    (la, _, _), (lc, _, _) = agents
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor(12) as ex:
        pa, ha = load_humans('adult', ex)
        pc, hc = load_humans('child', ex)
        ra, rc = (load_agent(n, r, ex) for _, n, r in agents)
    keys = list(ha[0]['m'])
    print(f'| measure (mean per life) | adults | children | children − adults [95% CI] | '
          f'{la} | {lc} | child − adult side [95% CI] | child-like? |')
    print('|---|---|---|---|---|---|---|---|')
    for k in keys:
        pct = k not in ('achievements', 'length', 'rises_per_100')
        f = (lambda x: f'{100 * x:.1f}') if pct else (lambda x: f'{x:.1f}')
        fs = (lambda x: f'{100 * x:+.1f}') if pct else (lambda x: f'{x:+.1f}')
        m = lambda rs: nanmean(np.array([r['m'][k] for r in rs]))  # noqa: E731
        hg = human_gap(k, pa, ha, pc, hc, rng)
        gg = agent_gap(k, ra, rc, rng)
        hd, gd = m(hc) - m(ha), m(rc) - m(ra)
        scale = 100 if pct else 1
        lo, hi = np.percentile(gg, [2.5, 97.5])
        hlo, hhi = np.percentile(hg, [2.5, 97.5])
        if not np.isfinite(hd) or hlo <= 0 <= hhi:
            verdict = 'humans do not differ' if np.isfinite(hd) else ''
        elif not np.isfinite(gd) or gd == 0:
            verdict = 'no'
        else:
            verdict = 'yes' if (np.sign(gd) == np.sign(hd) and not lo <= 0 <= hi) else 'no'
        print(f'| {k}{" (%)" if pct else ""} | {f(m(ha))} | {f(m(hc))} | {fs(hd)} '
              f'{ci(scale * hg)} | {f(m(ra))} | {f(m(rc))} | {fs(gd)} {ci(scale * gg)} | {verdict} |')

    orders = {'adults': [r['order'] for r in ha], 'children': [r['order'] for r in hc],
              la: [r['order'] for r in ra], lc: [r['order'] for r in rc]}
    print('\nOpening distance (TV between first-3-unlock distributions):\n')
    print('| | to adults | to children |\n|---|---|---|')
    for k, o in orders.items():
        print(f"| {k} | {tv(o, orders['adults']):.2f} | {tv(o, orders['children']):.2f} |")
    if a.pair is None or a.checks:
        cross_scoring()
        execution(pa, ha, pc, hc, rng)


def cross_scoring() -> None:
    torch.set_num_threads(4)
    mdir = ROOT / 'runs' / 'manager'
    d = {g: dict(np.load(mdir / f'human_{g}.npz')) for g in ('adult', 'child')}
    val = {g: json.loads((mdir / f'bc_{g}.json').read_text())['val_participants'] for g in d}

    def score(net) -> list[str]:
        out = []
        for g in ('adult', 'child'):
            m = np.isin(d[g]['participant'], val[g])
            x, mk, y = (torch.from_numpy(d[g][k][m]) for k in ('obs', 'mask', 'action'))
            with torch.no_grad():
                lg = net.logits(x, mk)
            out.append((-F.cross_entropy(lg, y).item(), (lg.argmax(1) == y).float().mean().item()))
        return out

    rows = {}
    for g in d:
        net = lm.ManagerNet()
        net.load_state_dict(torch.load(mdir / f'bc_{g}.pt'))
        rows[f'{g} clone ({int((~np.isin(d[g]["participant"], val[g])).sum())} training choices)'] = score(net)
    n_child = int((~np.isin(d['child']['participant'], val['child'])).sum())
    a = d['adult']
    is_val = np.isin(a['participant'], val['adult'])
    draws = []
    for rep in range(5):
        keep = np.sort(np.r_[np.random.default_rng(rep).choice(np.flatnonzero(~is_val), n_child, replace=False),
                             np.flatnonzero(is_val)])
        net = lm.ManagerNet()
        lm.train_bc(net, {k: v[keep] for k, v in a.items() if k != 'dropped'}, val['adult'], seed=rep)
        draws.append(score(net))
    rows[f'adult clone, {n_child} training choices (mean of 5 draws)'] = np.mean(draws, 0).tolist()
    print('\nCross-scoring: log-likelihood per choice (accuracy) on held-out participants\n')
    print('| clone | adults held out | children held out |\n|---|---|---|')
    for k, ((la, aa), (lc, ac)) in rows.items():
        print(f'| {k} | {la:.2f} ({100 * aa:.0f}%) | {lc:.2f} ({100 * ac:.0f}%) |')


def execution(pa, ha, pc, hc, rng) -> None:
    def by_part(parts, rs, k):
        by = collections.defaultdict(list)
        for q, r in zip(parts, rs):
            by[q] += [s for kk, s in r['segs'] if kk == k]
        return [np.array(v) for v in by.values() if v]

    def boot(groups):
        return np.array([np.median(np.concatenate([groups[i] for i in rng.choice(len(groups), len(groups))]))
                         for _ in range(1000)])
    print('\nExecution: human steps from the previous achievement rise, per option\n')
    print('| option | adults, median (rises) | children, median (rises) | children / adults [95% CI] |')
    print('|---|---|---|---|')
    for k in ('collect_wood', 'collect_drink', 'collect_sapling', 'place_table', 'make_wood_pickaxe',
              'make_wood_sword', 'collect_stone', 'eat_cow', 'defeat_zombie'):
        ga, gc = by_part(pa, ha, k), by_part(pc, hc, k)
        ma, mc = np.median(np.concatenate(ga)), np.median(np.concatenate(gc))
        r = boot(gc) / boot(ga)
        print(f'| {k} | {ma:.0f} ({sum(map(len, ga))}) | {mc:.0f} ({sum(map(len, gc))}) | '
              f'{mc / ma:.2f} {ci(r, ".2f")} |')


if __name__ == '__main__':
    main()
