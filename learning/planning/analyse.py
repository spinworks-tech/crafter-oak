"""#17 verdicts: planning vs PPO at 100k steps, vs PPO at 1M, vs planning off.

    .venv/bin/python learning/planning/analyse.py > learning/planning/results.md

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
from significance import agent_lives, boot, mean, per_life  # noqa: E402

HERE = Path(__file__).parent
FINAL = {'scratch': ROOT / 'learning/learned_manager/results_bothscratch.json',
         'scripted': ROOT / 'learning/learned_manager/results_flat.json'}
NAMES = {'scratch': 'learned workers (scratch, #16)', 'scripted': 'hand-written workers (#8)'}


def lives(name: str, ws: str) -> list[np.ndarray]:
    return per_life(agent_lives(HERE / f'results_{name}_{ws}.json'))


def diff(a, b, rng) -> tuple[str, bool]:
    lo, hi = np.percentile(boot(a, rng) - boot(b, rng), [2.5, 97.5])
    return f'{mean(a) - mean(b):+.1f} [{lo:+.1f}, {hi:+.1f}]', lo > 0


def row(label: str, a) -> str:
    x = np.concatenate(a)
    m, q1, q3 = np.percentile(x, [50, 25, 75])
    return f"| {label} | {mean(a):.1f} | {' / '.join(f'{c.mean():.1f}' for c in a)} | {m:.0f} [{q1:.0f}, {q3:.0f}] |"


def main() -> None:
    rng = np.random.default_rng(0)
    for ws in ('scratch', 'scripted'):
        plan, off = lives('plan', ws), lives('noplan', ws)
        ppo_s, ppo_g = lives('ppo100k', ws), lives('ppo100kgreedy', ws)
        ppo, mode = (ppo_s, 'sampled') if mean(ppo_s) >= mean(ppo_g) else (ppo_g, 'greedy')
        final = per_life(agent_lives(FINAL[ws]))
        print(f'## Over {NAMES[ws]}\n')
        print('| manager | mean | per seed | median [q1, q3] |\n|---|---|---|---|')
        print(row('planning, 100k steps', plan))
        print(row('planning off, 100k steps', off))
        print(row('PPO, 100k steps, sampled', ppo_s))
        print(row('PPO, 100k steps, greedy', ppo_g))
        print(row('PPO, 1M steps', final))
        d1, up1 = diff(plan, ppo, rng)
        seeds = all(c.mean() > mean(ppo) for c in plan)
        d2, _ = diff(plan, final, rng)
        lo2 = float(d2.split('[')[1].split(',')[0])
        hi2 = float(d2.split(', ')[1].rstrip(']'))
        d3, up3 = diff(plan, off, rng)
        seeds3 = all(c.mean() > mean(off) for c in plan)
        faster = up1 and seeds
        print(f'\n- planning minus PPO at 100k ({mode}, the better PPO evaluation): {d1}; every seed above: '
              f"{'yes' if seeds else 'no'}. **Planning learns faster: {'yes' if faster else 'no'}.**")
        print(f"- planning at 100k minus PPO at 1M: {d2}. **Matches PPO in a tenth of the steps: "
              f"{'yes' if faster and hi2 >= 0 else 'no'}.**")
        print(f"- planning minus planning off: {d3}; every seed above: {'yes' if seeds3 else 'no'}. "
              f"**The model helps this learner: {'yes' if up3 and seeds3 else 'no clear difference'}.**\n")

    print('## Model accuracy on lives it did not train on (30 per seed, 3 seeds pooled)\n')
    for ws in ('scratch', 'scripted'):
        reps = [json.loads((ROOT / f'runs/plan17/plan_{ws}/model_s{s}.json').read_text()) for s in range(3)]
        print(f'Over {NAMES[ws]}:\n')
        print('| option | uses | success: seen / predicted | steps: seen / predicted | ends the life: seen / predicted |')
        print('|---|---|---|---|---|')
        for k in reps[0] | reps[1] | reps[2]:
            rs = [r[k] for r in reps if k in r]
            n = sum(r['n'] for r in rs)
            w = lambda f: sum(r[f] * r['n'] for r in rs) / n  # noqa: E731
            print(f"| {k} | {n} | {100 * w('ok'):.0f}% / {100 * w('ok_pred'):.0f}% | {w('steps'):.0f} / "
                  f"{w('steps_pred'):.0f} | {100 * w('end'):.1f}% / {100 * w('end_pred'):.1f}% |")
        print()


if __name__ == '__main__':
    main()
