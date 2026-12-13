"""Train a learned manager (#8) with PPO on achievement reward only.

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/train.py \
        --arm flat --seed 0 [--steps 1000000] [--actors 2] [--out runs/manager]

``--init NET --kl B`` (#15) starts from a saved manager net (the
human behaviour-cloned manager, ``bc.py``) and adds ``B * KL(pi || NET)``.

``--objective entropy|info_gain|empowerment --scale C`` (#9, Q4 experiment 2)
replaces the achievement reward with C times the rise in that exploration
score of the life's transition table (``crafteroak/intrinsic.py``). The log's
``score`` stays achievements; ``gain`` is the mean life's score.

Writes ``OUT/<arm>_s<seed>.pt`` (also ``..._<k>k.pt`` every ``--save-every``
steps) and ``OUT/<arm>_s<seed>.jsonl``, one line per update: env steps,
training-episode scores, lengths, deaths, choice histogram, losses.

``--workers DIR`` (#16) trains the manager over learned workers instead of the
scripted ones, so that both policies are learned.

Episodes start from the 256 training worlds of ``learning/bc_workers``
(``runs/imitation/worlds_train.pkl``, env seeds 1000-1015), never the
evaluation worlds, with fresh creature RNG each time. Workers are the scripted
ones from #1, so the result measures the manager alone.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crafteroak import learned_manager as lm  # noqa: E402

POOL: list[bytes] = []


def _init(path: str) -> None:
    POOL[:] = pickle.loads(Path(path).read_bytes())


def _rollout(args):
    state, arm, seed, steps, gamma, objective, scale, workers = args
    return lm.rollout((state, arm, POOL, seed, steps, gamma, objective, scale, workers))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('flat', 'rules'), required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=1_000_000)
    ap.add_argument('--per-update', type=int, default=4_000, help='env steps per PPO update')
    ap.add_argument('--actors', type=int, default=2)
    ap.add_argument('--gamma', type=float, default=0.999, help='per env step')
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=3, help='critic-only updates at the start')
    ap.add_argument('--save-every', type=int, default=250_000)
    ap.add_argument('--init', type=Path, help='start the actor from this net (#15: the human BC net)')
    ap.add_argument('--kl', type=float, default=0.0, help='weight of KL(pi || init net)')
    ap.add_argument('--objective', choices=('achievements', 'entropy', 'info_gain', 'empowerment'),
                    default='achievements')
    ap.add_argument('--scale', type=float, default=1.0, help='reward multiplier (intrinsic objectives)')
    ap.add_argument('--workers', type=Path,
                    help='folder of learned worker nets <name>_s<seed>.pt to choose among (#16)')
    ap.add_argument('--worlds', default=str(ROOT / 'runs' / 'imitation' / 'worlds_train.pkl'))
    ap.add_argument('--out', type=Path, default=ROOT / 'runs' / 'manager')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    net = lm.ManagerNet()
    prior = None
    if a.init is not None:
        net.load_state_dict(torch.load(a.init))
        prior = lm.ManagerNet()
        prior.load_state_dict(torch.load(a.init))
        prior.eval()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    tag = f'{a.arm}_s{a.seed}'
    logf = (a.out / f'{tag}.jsonl').open('w')
    rng = np.random.default_rng(a.seed)
    step, update, next_save, t0 = 0, 0, a.save_every, time.time()
    with Pool(a.actors, initializer=_init, initargs=(a.worlds,)) as pool:
        while step < a.steps:
            state = {k: v.clone() for k, v in net.state_dict().items()}
            jobs = [(state, a.arm, int(rng.integers(2 ** 31 - 1)), a.per_update // a.actors, a.gamma,
                     a.objective, a.scale, None if a.workers is None else (str(a.workers), a.seed))
                    for _ in range(a.actors)]
            eps = [e for r in pool.map(_rollout, jobs) for e in r]
            step += sum(e['length'] for e in eps)
            st = lm.update(net, opt, eps, actor=update >= a.warmup, prior=prior, kl=a.kl)
            update += 1
            picks = collections.Counter()
            for e in eps:
                picks.update(e['picks'])
            rec = dict(step=step, update=update, episodes=len(eps), secs=round(time.time() - t0),
                       score=float(np.mean([e['score'] for e in eps])),
                       gain=float(np.mean([e['gain'] for e in eps])),
                       length=float(np.mean([e['length'] for e in eps])),
                       died=float(np.mean([e['died'] for e in eps])),
                       causes=dict(collections.Counter(e['cause'] for e in eps if e['died'])),
                       picks=dict(picks), **st)
            logf.write(json.dumps(rec) + '\n')
            logf.flush()
            print(f"{tag} step {step} upd {update} score {rec['score']:.2f} gain {rec['gain']:.2f} len {rec['length']:.0f} "
                  f"died {rec['died']:.2f} ent {st.get('entropy', 0):.2f} {rec['secs']}s", flush=True)
            if step >= next_save:
                torch.save(net.state_dict(), a.out / f'{tag}_{next_save // 1000}k.pt')
                next_save += a.save_every
    torch.save(net.state_dict(), a.out / f'{tag}.pt')


if __name__ == '__main__':
    main()
