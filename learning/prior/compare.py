"""Compare manager arms that differ only in the tech-tree goal order (#7).

    .venv/bin/python learning/prior/compare.py [--base oakorder] oakorder oakuniform oakadult oakchild
    .venv/bin/python learning/prior/compare.py --base oakbcorder oakbcorder oakbcuniform oakbcadult oakbcchild

Each NAME reads ``learning/prior/results_NAME.json`` (from
``eval_manager.py --no-reference --out``). Intervals are 95% percentile
bootstraps (2,000 resamples) over episodes, resampled within each env seed so
every resample keeps 40 per seed. Differences are against ``--base`` on the
same resample indices (the arms play the same worlds, though creature spawns
differ between processes).

Prints markdown:

* achievements per episode at budgets of 200 steps (a human's median life),
  1,000, and the whole episode: median [q1, q3], mean with CI, and the mean
  difference to the base with CI;
* time to first unlock of each achievement: reach rate, and the median over
  all episodes with an unreached achievement counted as never (so the median
  is "never" when fewer than half reach it), with CI;
* order distance: mean normalised edit distance between each episode's
  first-unlock sequence and every human life of a group (whole sequence and
  first 5), as in ``profiles``; the human row is the group to itself.
  A fixed order scores well here: one typical sequence sits closer to
  everyone than a population that varies the way humans do;
* order likelihood: mean log-probability per unlock of each arm's
  first-unlock orders under ``UnlockPrior`` fitted on all lives of a group
  (whole sequence and first 5 unlocks). This one rewards varying like humans.
  The human rows are 5-fold cross-validated by participant. It punishes rare
  unlocks hard (a zombie fight as the first unlock costs ~5 nats);
* opening distance: total variation between the distributions of the first
  3 unlocks (as a sequence) of the arm and of a human group, in [0, 1]. It
  neither rewards a fixed order nor punishes one rare event much. The human
  row splits the group's participants in two halves (mean over 20 splits).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from crafteroak.data import ACHIEVEMENTS, _classify, episode_paths, load_episode, unlocks  # noqa: E402
from crafteroak.manager import ORDER  # noqa: E402
from crafteroak.prior import UnlockPrior  # noqa: E402
from crafteroak.profiles import norm_edit  # noqa: E402

BUDGETS = (200, 1_000, 10_000)
B = 2_000
DATA = ROOT / 'data' / 'humans_in_crafter_data'


def load(name: str) -> list[dict]:
    return json.loads((HERE / f'results_{name}.json').read_text())['episodes']


def resamples(eps: list[dict], rng: np.random.Generator) -> np.ndarray:
    """``B × n`` episode indices, resampled within each seed."""
    seeds = np.array([e['seed'] for e in eps])
    cols = []
    for s in np.unique(seeds):
        idx = np.flatnonzero(seeds == s)
        cols.append(rng.choice(idx, size=(B, len(idx))))
    return np.hstack(cols)


def ci(stat: np.ndarray, fmt: str = '.1f') -> str:
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return f'[{lo:{fmt}}, {hi:{fmt}}]'


def order(e: dict) -> tuple:
    return tuple(k for k, _ in sorted(e['unlocks'].items(), key=lambda kv: (kv[1], ACHIEVEMENTS.index(kv[0]))))


def human_orders(group: str, parts: bool = False):
    out = [(_classify(p)[1], tuple(k for _, k in unlocks(load_episode(p), first_only=True)))
           for p in episode_paths(DATA, group)]
    return out if parts else [o for _, o in out]


def per_unlock_ll(prior: UnlockPrior, seqs: list[tuple], prefix: int | None) -> np.ndarray:
    """Per sequence: (total log-prob, unlocks scored)."""
    return np.array([prior.log_lik([s[:prefix] if prefix else s]) for s in seqs])


def human_cv_ll(lives: list[tuple[str, tuple]], prefix: int | None, folds: int = 5) -> float:
    parts = sorted({q for q, _ in lives})
    tot = n = 0.0
    for f in range(folds):
        test = set(parts[f::folds])
        prior = UnlockPrior.from_orders(o for q, o in lives if q not in test)
        t, k = prior.log_lik(o[:prefix] if prefix else o for q, o in lives if q in test)
        tot += t; n += k
    return tot / n


def dist_to(seqs: list[tuple], ref: list[tuple], prefix: int | None, same: bool = False) -> np.ndarray:
    """Per sequence: mean normalised edit distance to every reference life."""
    cut = (lambda s: s[:prefix]) if prefix else (lambda s: s)
    ref = [cut(r) for r in ref]
    out = []
    for i, s in enumerate(seqs):
        d = [norm_edit(cut(s), r) for j, r in enumerate(ref) if not (same and i == j)]
        out.append(np.mean(d))
    return np.array(out)


def tv(a: list[tuple], b: list[tuple], k: int = 3) -> float:
    pa = collections.Counter(s[:k] for s in a)
    pb = collections.Counter(s[:k] for s in b)
    return 0.5 * sum(abs(pa[x] / len(a) - pb[x] / len(b)) for x in set(pa) | set(pb))


def fmt_t(x: float) -> str:
    return 'never' if not np.isfinite(x) else f'{x:.0f}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--base', help='arm the differences are taken against (default: the first)')
    ap.add_argument('--label', nargs='*', default=[], help='NAME=label pairs for the tables')
    a = ap.parse_args()
    base = a.base or a.names[0]
    label = dict(x.split('=', 1) for x in a.label)
    lab = lambda n: label.get(n, n)  # noqa: E731
    arms = {n: load(n) for n in a.names}
    n_eps = {len(v) for v in arms.values()}
    assert len(n_eps) == 1, n_eps
    rng = np.random.default_rng(0)
    idx = resamples(arms[base], rng)   # same seeds and sizes in every arm

    print('### Achievements per episode\n')
    print('| arm | budget | median [q1, q3] | mean [95% CI] | Δ mean vs base [95% CI] | seed medians |')
    print('|---|---|---|---|---|---|')
    for b in BUDGETS:
        sb = np.array([sum(t < b for t in e['unlocks'].values()) for e in arms[base]], float)
        for n, eps in arms.items():
            sc = np.array([sum(t < b for t in e['unlocks'].values()) for e in eps], float)
            m, q1, q3 = np.percentile(sc, [50, 25, 75])
            boot = sc[idx].mean(1)
            diff = '' if n == base else f'{sc.mean() - sb.mean():+.2f} {ci(sc[idx].mean(1) - sb[idx].mean(1), "+.2f")}'
            seeds = sorted({e['seed'] for e in eps})
            sm = ' / '.join(f"{np.median([x for x, e in zip(sc, eps) if e['seed'] == s]):.0f}" for s in seeds)
            print(f'| {lab(n)} | {b:,} | {m:.0f} [{q1:.0f}, {q3:.0f}] | {sc.mean():.2f} {ci(boot, ".2f")} | {diff} | {sm} |')

    print('\n### Time to first unlock (median step over all episodes, unreached = never) [95% CI]; reach rate\n')
    print('| achievement | ' + ' | '.join(lab(n) for n in arms) + ' |')
    print('|---|' + '---|' * len(arms))
    for k in ORDER:
        cells = []
        for n, eps in arms.items():
            t = np.array([e['unlocks'].get(k, np.inf) for e in eps], float)
            med = np.median(t)
            boot = np.median(t[idx], axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5], method='lower'), np.percentile(boot, [2.5, 97.5], method='higher')
            cells.append(f'{fmt_t(med)} [{fmt_t(lo[0])}, {fmt_t(hi[1])}]; {100 * np.isfinite(t).mean():.0f}%')
        print(f'| {k} | ' + ' | '.join(cells) + ' |')

    if not DATA.exists():
        return
    print('\n### Order distance to human lives (mean normalised edit distance [95% CI])\n')
    lives = {g: human_orders(g, parts=True) for g in ('adult', 'child')}
    humans = {g: [o for _, o in v] for g, v in lives.items()}
    cols = [(g, p) for g in humans for p in (None, 5)]
    print('| arm | ' + ' | '.join(f"to {g}s{', first 5' if p else ''}" for g, p in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for n, eps in arms.items():
        seqs = [order(e) for e in eps]
        cells = []
        for g, p in cols:
            d = dist_to(seqs, humans[g], p)
            cells.append(f'{d.mean():.2f} {ci(d[idx].mean(1), ".2f")}')
        print(f'| {lab(n)} | ' + ' | '.join(cells) + ' |')
    for h in humans:
        cells = []
        for g, p in cols:
            d = dist_to(humans[h], humans[g], p, same=h == g)
            cells.append(f'{d.mean():.2f}')
        print(f'| {h}s (reference) | ' + ' | '.join(cells) + ' |')

    print('\n### Order likelihood under the human prior (mean log-prob per unlock [95% CI]; higher = more human)\n')
    priors = {g: UnlockPrior.from_orders(humans[g]) for g in humans}
    print('| arm | ' + ' | '.join(f"{g} prior{', first 5' if p else ''}" for g, p in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for n, eps in arms.items():
        seqs = [order(e) for e in eps]
        cells = []
        for g, p in cols:
            ll = per_unlock_ll(priors[g], seqs, p)
            boot = ll[idx].sum(1)
            cells.append(f'{ll[:, 0].sum() / ll[:, 1].sum():.2f} {ci(boot[..., 0] / boot[..., 1], ".2f")}')
        print(f'| {lab(n)} | ' + ' | '.join(cells) + ' |')
    for h in humans:
        cells = [f'{human_cv_ll(lives[h], p):.2f}' if h == g else
                 f'{UnlockPrior.from_orders(humans[g]).log_lik(o[:p] if p else o for o in humans[h])[0] / UnlockPrior.from_orders(humans[g]).log_lik(o[:p] if p else o for o in humans[h])[1]:.2f}'
                 for g, p in cols]
        print(f'| {h}s (reference, own group cross-validated) | ' + ' | '.join(cells) + ' |')

    print('\n### Opening distance: total variation between first-3-unlock distributions [95% CI]; lower = more human\n')
    print('| arm | to adults | to children |\n|---|---|---|')
    for n, eps in arms.items():
        seqs = [order(e) for e in eps]
        cells = []
        for g in humans:
            boot = [tv([seqs[i] for i in row], humans[g]) for row in idx[:200]]
            cells.append(f'{tv(seqs, humans[g]):.2f} {ci(np.array(boot), ".2f")}')
        print(f'| {lab(n)} | ' + ' | '.join(cells) + ' |')
    r = np.random.default_rng(1)
    for h in humans:
        cells = []
        for g in humans:
            parts = sorted({q for q, _ in lives[h]})
            vals = []
            for _ in range(20):
                half = set(r.choice(parts, len(parts) // 2, replace=False))
                a_ = [o for q, o in lives[h] if q in half]
                b_ = [o for q, o in lives[g] if q not in half] if g == h else humans[g]
                vals.append(tv(a_, b_))
            cells.append(f'{np.mean(vals):.2f}')
        print(f'| {h}s, half of the participants (reference) | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
