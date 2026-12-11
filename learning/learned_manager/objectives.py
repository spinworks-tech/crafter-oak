"""Q4 experiment 2 (#9): the manager's objective, entropy / information gain /
empowerment / achievements.

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/objectives.py > learning/learned_manager/objectives.md

Each arm is the flat learned manager over scripted workers, trained with
``train.py --objective`` and recorded by ``eval_manager.py --record`` (40
lives × env seeds 0-2). The achievement arm is #8's ``oakflat``. Per life,
from the recording, the same way as for the humans:

* the life's own transition table (``metrics.transition_table``) and its
  three scores: entropy, the count bonus Σ log(1 + N(s, a)) that the
  ``info_gain`` arm maximises, the metric's information gain (that sum's
  increments averaged per transition), and empowerment;
* first-unlock order and the #5 profile measures (``groups.measures``).

Blocks, as in the rules posted on the issue before the runs:

1. manipulation check: each arm's own score per life minus the achievement
   arm's, 95% bootstrap CI over lives resampled within seed;
2. unlock order: TV between first-3-unlock distributions, to adults and to
   children, with CIs from resampling lives within seed, and the
   difference to the achievement arm (independent resamples);
3. curve shapes: participants of 12 consecutive lives (3 per seed); the share
   of the 12-life gain in cumulative entropy and empowerment reached by life 6;
4. descriptive: Q1-style exploration scores (per seed, 25 lives spread over
   its files as one participant, as ``metrics`` does; median over seeds),
   achievements and profile measures.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from groups import DATA, measures  # noqa: E402
from compare import ci, tv  # noqa: E402
from crafteroak import metrics as M  # noqa: E402
from crafteroak.data import _classify, episode_paths, load_episode  # noqa: E402

REC = ROOT / 'runs' / 'rec'
ARMS = {'achievements': 'oakflat', 'entropy': 'oakentropy', 'info_gain': 'oakinfogain',
        'empowerment': 'oakempowerment'}
LABEL = {'achievements': 'achievements (#8)', 'entropy': 'entropy', 'info_gain': 'information gain',
         'empowerment': 'empowerment'}
SCORES = ('entropy', 'count_bonus', 'info_gain', 'empowerment')
OWN = {'entropy': 'entropy', 'info_gain': 'count_bonus', 'empowerment': 'empowerment'}
LIVES, MID = 12, 6
B = 2_000


def life(path: Path) -> dict:
    r = measures(path)
    t = M.transition_table(load_episode(path))
    sa = collections.Counter()
    for (s, a, _), n in t.items():
        sa[s, a] += n
    n = sum(t.values())
    bonus = sum(math.log1p(v) for v in sa.values())
    r['table'] = t
    r['score'] = dict(entropy=M.entropy(t), count_bonus=bonus, info_gain=bonus / n if n else np.nan,
                      empowerment=M.empowerment(t))
    return r


def load_arm(name: str, ex) -> list[dict]:
    out = []
    for s in (0, 1, 2):
        paths = sorted((REC / name / f'seed{s}').glob('*.npz'))
        for r in ex.map(life, paths, chunksize=4):
            r['seed'] = s
            out.append(r)
    return out


def load_humans(group: str, ex) -> list[dict]:
    paths = episode_paths(DATA, group)
    out = list(ex.map(life, paths, chunksize=8))
    for p, r in zip(paths, out):
        r['participant'], r['name'] = _classify(p)[1], p.name
    return out


def human_chunks(rs: list[dict]) -> list[list]:
    """First 12 lives in play order of each participant with at least 12."""
    by = collections.defaultdict(list)
    for r in rs:
        by[r['participant']].append(r)
    return [[r['table'] for r in sorted(v, key=lambda r: r['name'])[:LIVES]] for v in by.values() if len(v) >= LIVES]


def idx(rs: list[dict], rng) -> np.ndarray:
    seeds = np.array([r['seed'] for r in rs])
    return np.hstack([rng.choice(np.flatnonzero(seeds == s), size=(B, (seeds == s).sum())) for s in np.unique(seeds)])


def shares(tables: list) -> tuple[float, float]:
    c = M.participant_curves(tables)
    h, e = c['entropy'], c['empowerment']
    return (h[MID - 1] - h[0]) / (h[-1] - h[0]), (e[MID - 1] - e[0]) / (e[-1] - e[0])


def chunks(rs: list[dict]) -> list[list]:
    out = []
    for s in (0, 1, 2):
        ts = [r['table'] for r in rs if r['seed'] == s]
        out += [ts[i:i + LIVES] for i in range(0, len(ts) - LIVES + 1, LIVES)][:3]
    return out


def _q1(tables: list) -> dict:
    """``metrics``' agent participant: 25 lives spread evenly over the seed's files."""
    keep = np.unique(np.linspace(0, len(tables) - 1, 25).round().astype(int))
    return M.participant_curves([tables[i] for i in keep], curves=False)


def main() -> None:
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor(12) as ex:
        arms = {k: load_arm(v, ex) for k, v in ARMS.items()}
        ha, hc = load_humans('adult', ex), load_humans('child', ex)
        arm_shapes = {k: list(ex.map(shares, chunks(rs))) for k, rs in arms.items()}
        hum_shapes = {g: list(ex.map(shares, human_chunks(rs))) for g, rs in (('adults', ha), ('children', hc))}
        q1 = {k: list(ex.map(_q1, [[r['table'] for r in rs if r['seed'] == s] for s in (0, 1, 2)]))
              for k, rs in arms.items()}
    base = arms['achievements']
    w = print

    w('## 1. Manipulation check: own score per life\n')
    w('| arm | score | arm, mean per life | achievement arm | difference [95% CI] |\n|---|---|---|---|---|')
    ib = idx(base, rng)
    for k, sc in OWN.items():
        rs = arms[k]
        x, y = (np.array([r['score'][sc] for r in v]) for v in (rs, base))
        d = np.nanmean(x[idx(rs, rng)], 1) - np.nanmean(y[ib], 1)
        w(f'| {LABEL[k]} | {sc} | {np.nanmean(x):.2f} | {np.nanmean(y):.2f} | {np.nanmean(x) - np.nanmean(y):+.2f} {ci(d, ".2f")} |')

    w('\n## 2. Opening distance (TV, first 3 unlocks)\n')
    ho, co = [r['order'] for r in ha], [r['order'] for r in hc]
    w('Yardsticks: adult split-half 0.32, children to adults 0.34.\n')
    w('| arm | to adults [95% CI] | to children [95% CI] | minus achievement arm, to adults [95% CI] |\n|---|---|---|---|')
    boot = {}
    for k, rs in arms.items():
        o = [r['order'] for r in rs]
        ii = idx(rs, rng)
        boot[k] = np.array([tv([o[i] for i in row], ho) for row in ii])
        bc = np.array([tv([o[i] for i in row], co) for row in ii[:500]])
        diff = '' if k == 'achievements' else \
            f'{tv(o, ho) - tv([r["order"] for r in base], ho):+.2f} {ci(boot[k] - boot["achievements"], ".2f")}'
        w(f'| {LABEL[k]} | {tv(o, ho):.2f} {ci(boot[k], ".2f")} | {tv(o, co):.2f} {ci(bc, ".2f")} | {diff} |')
    w('\nMost common openings (share of lives):\n')
    for k, rs in arms.items():
        c = collections.Counter(r['order'][:3] for r in rs).most_common(3)
        w(f'- {LABEL[k]}: ' + '; '.join(f'{" → ".join(o)} ({n / len(rs):.0%})' for o, n in c))
    for g, rs in (('adults', ha), ('children', hc)):
        c = collections.Counter(r['order'][:3] for r in rs).most_common(3)
        w(f'- {g}: ' + '; '.join(f'{" → ".join(o)} ({n / len(rs):.0%})' for o, n in c))

    w(f'\n## 3. Curve shapes: share of the {LIVES}-life gain reached by life {MID}\n')
    w('| | participants | entropy share, median | empowerment share, median | entropy > empowerment |\n|---|---|---|---|---|')
    for k, v in list(hum_shapes.items()) + list(arm_shapes.items()):
        v = np.array(v)
        name = LABEL.get(k, k)
        w(f'| {name} | {len(v)} | {np.median(v[:, 0]):.2f} | {np.median(v[:, 1]):.2f} | {(v[:, 0] > v[:, 1]).sum()}/{len(v)} |')

    w('\n## 4. Descriptive\n')
    w('Exploration scores as in the Q1 table: per seed, 25 lives spread over its files as one participant; median over the 3 seeds.\n')
    w('| arm | achievements / life, median [q1, q3] | median length | died | entropy | info gain | empowerment |\n|---|---|---|---|---|---|---|')
    for k, rs in arms.items():
        a = np.array([r['m']['achievements'] for r in rs])
        q = q1[k]
        w(f'| {LABEL[k]} | {np.median(a):.0f} [{np.percentile(a, 25):.0f}, {np.percentile(a, 75):.0f}] | '
          f'{np.median([r["m"]["length"] for r in rs]):.0f} | {sum(r["m"]["died"] for r in rs):.0f}/{len(rs)} | '
          f'{np.median([x["entropy"][-1] for x in q]):.2f} | {np.median([np.nanmean(x["info_gain"]) for x in q]):.2f} | '
          f'{np.median([x["empowerment"][-1] for x in q]):.0f} |')
    w('\nPer life, mean (humans: all non-trial lives):\n')
    keys = list(ha[0]['m'])
    cols = [('adults', ha), ('children', hc)] + [(LABEL[k], rs) for k, rs in arms.items()]
    w('| measure | ' + ' | '.join(c for c, _ in cols) + ' |\n' + '|---' * (len(cols) + 1) + '|')
    for m in keys:
        pct = m not in ('achievements', 'length', 'rises_per_100')
        w(f'| {m}{" (%)" if pct else ""} | ' + ' | '.join(
            f'{(100 if pct else 1) * np.nanmean([r["m"][m] for r in rs]):.1f}' for _, rs in cols) + ' |')
    for sc in SCORES:
        w(f'| {sc}, life table | ' + ' | '.join(
            f'{np.nanmean([r["score"][sc] for r in rs]):.2f}' for _, rs in cols) + ' |')
    w('\nOption picks per life, mean (from the results json):\n')
    picks = {}
    for k in arms:
        f = HERE / ('results_flat.json' if k == 'achievements' else f'results_obj_{k}.json')
        eps = json.loads(f.read_text())['episodes']
        c = collections.Counter()
        for e in eps:
            c.update(e['picks'])
        picks[k] = {o: n / len(eps) for o, n in c.items()}
    opts = sorted({o for p in picks.values() for o in p}, key=lambda o: -max(p.get(o, 0) for p in picks.values()))
    w('| option | ' + ' | '.join(LABEL[k] for k in arms) + ' |\n' + '|---' * (len(arms) + 1) + '|')
    for o in opts:
        w(f'| {o} | ' + ' | '.join(f'{picks[k].get(o, 0):.1f}' for k in arms) + ' |')


if __name__ == '__main__':
    main()
