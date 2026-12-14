"""Train a planning manager (#17): Q-learning over options, with an option model.

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/planning/train.py --seed 0 \
        [--no-plan] [--workers runs/imitation/rl_near_mstart/scratch] [--steps 100000] [--out runs/plan]

Writes ``OUT/flat_s<seed>.pt`` (the value net, read by ``eval_manager.py
--manager OUT``), ``OUT/model_s<seed>.pt``, ``OUT/flat_s<seed>.jsonl`` (one
line per training life) and ``OUT/model_s<seed>.json``: the model's
predictions against what happened in 30 further lives it did not train on.

``--no-plan`` is the ablation: the same learner on real transitions only.

``--ppo imagine|extra|off`` (#18) trains the PPO manager instead: with further
updates on lives imagined through the model, on the real batch again, or with
no further updates.
Training worlds are the 256 of ``runs/imitation/worlds_train.pkl``, as for
the PPO manager.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crafteroak import planning as pl  # noqa: E402
from crafteroak.workers import Game  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=100_000)
    ap.add_argument('--no-plan', action='store_true')
    ap.add_argument('--ppo', choices=('imagine', 'extra', 'off'),
                    help='#18: the PPO manager, with imagined lives, extra real updates, or neither')
    ap.add_argument('--workers', type=Path, help='folder of learned worker nets <name>_s<seed>.pt')
    ap.add_argument('--worker-seed', type=int, help='training seed of the worker nets (default: --seed)')
    ap.add_argument('--worlds', default=str(ROOT / 'runs' / 'imitation' / 'worlds_train.pkl'))
    ap.add_argument('--out', type=Path, default=ROOT / 'runs' / 'plan')
    ap.add_argument('--holdout', type=int, default=30, help='lives for the model report')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pool = pickle.loads(Path(a.worlds).read_bytes())
    workers = None if a.workers is None else (
        str(a.workers), a.seed if a.worker_seed is None else a.worker_seed)
    tag = f'flat_s{a.seed}'
    logf = (a.out / f'{tag}.jsonl').open('w')
    t0, recent = time.time(), []

    def log(rec: dict) -> None:
        rec['secs'] = round(time.time() - t0)
        logf.write(json.dumps(rec) + '\n')
        logf.flush()
        recent.append(rec['score'])
        if 'update' in rec:
            print(f"{tag} step {rec['step']} upd {rec['update']} score {rec['score']:.2f} "
                  f"ent {rec.get('entropy', 0):.2f} {rec['secs']}s", flush=True)
        elif rec['life'] % 20 == 0:
            print(f"{tag} step {rec['step']} life {rec['life']} score(20) {np.mean(recent[-20:]):.2f} "
                  f"eps {rec['eps']} {rec['secs']}s", flush=True)

    if a.ppo:
        net, model = pl.train_ppo(a.seed, pool, a.steps, mode=a.ppo, workers=workers, log=log)
        torch.save(net.state_dict(), a.out / f'{tag}.pt')
        if a.ppo != 'imagine':
            print('done', flush=True)
            return
        torch.save(model.state_dict(), a.out / f'model_s{a.seed}.pt')
    else:
        net, model = pl.train(a.seed, pool, a.steps, plan=not a.no_plan, workers=workers, log=log)
        torch.save(net.state_dict(), a.out / f'{tag}.pt')
        torch.save(model.state_dict(), a.out / f'model_s{a.seed}.pt')

    if not a.holdout:
        print('done', flush=True)
        return
    rng = np.random.default_rng(10_000 + a.seed)
    g, trs = Game(None), []
    if not a.ppo:
        net.eps = 0.05
    for _ in range(a.holdout):
        env = pickle.loads(pool[int(rng.integers(len(pool)))])
        env._world.random = np.random.RandomState(int(rng.integers(2 ** 31 - 1)))
        trs.append(pl.play_episode(net, g, env, int(rng.integers(2 ** 31 - 1)), workers)[0])
    tr = {k: np.concatenate([t[k] for t in trs]) for k in trs[0]}
    (a.out / f'model_s{a.seed}.json').write_text(json.dumps(pl.model_report(model, tr), indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
