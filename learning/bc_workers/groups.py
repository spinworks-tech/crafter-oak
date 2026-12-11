"""Q4 per-group workers, level 1 (#9): child- vs adult-cloned workers on their fixtures.

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/groups.py

Reads ``results/bc_adult.json`` and ``results/bc_child.json`` (``run.py bc
--group``: behaviour cloning only, adults subsampled to the children's segment
count, 3 seeds × 40 fixture worlds). Per worker and noop treatment it prints
successes (Fisher exact p), the median steps per success, and the ratio
child / adult with a 95% bootstrap CI (successes resampled within seed).

Next to it, the humans' ratio of mean steps per achievement rise, children /
adults, in total and counting active (non-noop) steps only, from
``runs/imitation/segments.npz``. ``keep`` is to be read against the total, and
``drop`` against the active steps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from run import fisher  # noqa: E402

B = 2_000


def human_ratios() -> dict[str, tuple[float, float]]:
    from crafteroak import imitation as I
    d = I.load_dataset(ROOT / 'runs' / 'imitation' / 'segments.npz')
    noop = d['action'] == I.NOOP
    key = np.char.add(np.char.add(d['episode'].astype(str), '|'), d['segment'].astype(str))
    out = {}
    for w in np.unique(d['worker']):
        m = {}
        for g in ('adult', 'child'):
            s = (d['worker'] == w) & (d['group'] == g)
            _, inv = np.unique(key[s], return_inverse=True)
            m[g] = (np.bincount(inv).mean(), np.bincount(inv, weights=~noop[s]).mean()) if s.any() else (np.nan,) * 2
        out[str(w)] = (m['child'][0] / m['adult'][0], m['child'][1] / m['adult'][1])
    return out


def boot_median(rs: list[dict], rng) -> np.ndarray:
    per_seed = [np.array(r['steps']) for r in rs if r['steps']]
    return np.array([np.median(np.concatenate([rng.choice(x, len(x)) for x in per_seed])) for _ in range(B)])


def main() -> None:
    res = {g: json.loads((HERE / 'results' / f'bc_{g}.json').read_text()) for g in ('adult', 'child')}
    hum = human_ratios()
    rng = np.random.default_rng(0)
    for mode in ('keep', 'drop'):
        print(f'\n### {mode}\n')
        print('| worker | segments per group | success adult / child (of 120) | Fisher p | median steps adult / child | '
              'child / adult [95% CI] | humans: total / active |')
        print('|---|---|---|---|---|---|---|')
        workers = sorted({r['worker'] for r in res['adult']}, key=lambda w: -next(
            r['segments'] for r in res['child'] if r['worker'] == w))
        for w in workers:
            rs = {g: sorted((r for r in res[g] if r['worker'] == w and r['mode'] == mode), key=lambda r: r['seed'])
                  for g in res}
            sa, sc = (sum(r['success'] for r in rs[g]) for g in ('adult', 'child'))
            na, nc = (sum(r['n'] for r in rs[g]) for g in ('adult', 'child'))
            ma, mc = (np.median(sum((r['steps'] for r in rs[g]), [])) if sa and sc else np.nan for g in ('adult', 'child'))
            if sa and sc:
                ratio = boot_median(rs['child'], rng) / boot_median(rs['adult'], rng)
                lo, hi = np.percentile(ratio, [2.5, 97.5])
                cell = f'{mc / ma:.2f} [{lo:.2f}, {hi:.2f}]'
            else:
                cell = '–'
            ht, ha = hum[w]
            print(f"| {w} | {rs['child'][0]['segments']} | {sa} / {sc} | {fisher(sa, na, sc, nc):.3f} | "
                  f'{ma:.0f} / {mc:.0f} | {cell} | {ht:.2f} / {ha:.2f} |')


if __name__ == '__main__':
    main()
