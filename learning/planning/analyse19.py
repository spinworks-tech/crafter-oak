"""#19 verdict: imagined lives vs extra real updates on 10 new seeds (3-12).

    .venv/bin/python learning/planning/analyse19.py > learning/planning/results19.md

Difference in mean achievements per life with a 95% hierarchical bootstrap
(training seed, then lives). The verdict uses the new seeds only; the pooled
line adds seeds 0-2 of #18 and is for information.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'learning'))
sys.path.insert(0, str(Path(__file__).parent))
from analyse import NAMES, lives, row  # noqa: E402
from significance import boot, mean  # noqa: E402


def diff(a, b, rng) -> tuple[str, float, float]:
    lo, hi = np.percentile(boot(a, rng) - boot(b, rng), [2.5, 97.5])
    return f'{mean(a) - mean(b):+.1f} [{lo:+.1f}, {hi:+.1f}]', lo, hi


def main() -> None:
    rng = np.random.default_rng(0)
    for ws in ('scripted', 'scratch'):
        im, ex = lives('imagine10', ws), lives('extra10', ws)
        print(f'## Over {NAMES[ws]}\n')
        print('| manager, 100k steps, seeds 3-12 | mean | per seed | median [q1, q3] |\n|---|---|---|---|')
        print(row('PPO + imagined lives', im))
        print(row('PPO + extra updates on real data', ex))
        d, lo, hi = diff(im, ex, rng)
        above = sum(c.mean() > mean(ex) for c in im)
        word = 'yes' if lo > 0 else 'no, it hurts' if hi < 0 else 'no clear difference at 10 seeds'
        print(f'\n- imagined lives minus extra real updates, new seeds: {d}; {above} of 10 seeds above the '
              f"control's mean. **The model is what helps: {word}.**")
        pooled, _, _ = diff(lives('imagine', ws) + im, lives('extra', ws) + ex, rng)
        print(f'- pooled with seeds 0-2 of #18 (13 seeds, not used for the verdict): {pooled}.\n')


if __name__ == '__main__':
    main()
