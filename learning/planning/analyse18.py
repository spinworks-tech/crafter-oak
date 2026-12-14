"""#18 verdicts: the PPO manager with imagined lives, at 100k env steps.

    .venv/bin/python learning/planning/analyse18.py > learning/planning/results18.md

Same test as ``learning/significance.py``: difference in mean achievements
per life with a 95% hierarchical bootstrap (training seed, then lives).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'learning'))
sys.path.insert(0, str(Path(__file__).parent))
from analyse import FINAL, HERE, NAMES, lives, row  # noqa: E402
from significance import agent_lives, boot, mean, per_life  # noqa: E402


def test(a, b, rng) -> tuple[str, bool, float]:
    lo, hi = np.percentile(boot(a, rng) - boot(b, rng), [2.5, 97.5])
    seeds = all(c.mean() > mean(b) for c in a)
    return (f"{mean(a) - mean(b):+.1f} [{lo:+.1f}, {hi:+.1f}]; every seed above: {'yes' if seeds else 'no'}",
            bool(lo > 0 and seeds), float(hi))


def main() -> None:
    rng = np.random.default_rng(0)
    for ws in ('scratch', 'scripted'):
        im, ex, off = lives('imagine', ws), lives('extra', ws), lives('off', ws)
        final = per_life(agent_lives(FINAL[ws]))
        print(f'## Over {NAMES[ws]}\n')
        print('| manager, 100k steps unless stated | mean | per seed | median [q1, q3] |\n|---|---|---|---|')
        print(row('PPO + imagined lives', im))
        print(row('PPO + extra updates on real data', ex))
        print(row('PPO alone (this trainer)', off))
        print(row('PPO alone (#17 run)', lives('ppo100k', ws)))
        print(row('PPO, 1M steps', final))
        for m in ('imagine', 'extra', 'off'):
            print(row(f'greedy evaluation (not used for the verdict): {m}', lives(f'{m}greedy', ws)))
        t1, faster, _ = test(im, off, rng)
        t2, model, _ = test(im, ex, rng)
        t3, _, hi = test(im, final, rng)
        t4, _, _ = test(ex, off, rng)
        print(f"\n- imagined lives minus PPO alone: {t1}. **Imagination learns faster: {'yes' if faster else 'no'}.**")
        print(f"- imagined lives minus extra real updates: {t2}. **The model is what helps: "
              f"{'yes' if faster and model else 'no'}.**")
        print(f"- imagined lives at 100k minus PPO at 1M: {t3}. **Matches PPO at 1M in a tenth of the steps: "
              f"{'yes' if faster and hi >= 0 else 'no'}.**")
        print(f'- extra real updates minus PPO alone (not in the rules): {t4}.\n')

    print('## Training curves (mean training score of the 3 seeds)\n')
    print('| workers | arm | 20k | 40k | 60k | 80k | 100k |\n|---|---|---|---|---|---|---|')
    for ws in ('scratch', 'scripted'):
        for m in ('imagine', 'extra', 'off'):
            cells = []
            for hi in range(20_000, 100_001, 20_000):
                v = []
                for s in range(3):
                    r = [json.loads(l) for l in (ROOT / f'runs/plan18/{m}_{ws}/flat_s{s}.jsonl').open()]
                    v.append(np.mean([x['score'] for x in r if hi - 20_000 < x['step'] <= hi + 4_000][-5:]))
                cells.append(f'{np.mean(v):.1f}')
            print(f'| {ws} | {m} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
