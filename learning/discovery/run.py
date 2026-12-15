"""Skills generated from features (#20): the whole training loop for one seed.

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/discovery/run.py --seed 0 [--out runs/discovery]

Each round trains every candidate skill's worker, then a fresh PPO manager
with imagined lives over all of them, then plays the evaluation worlds.
Start states for the next round's workers are saved while the manager
trains. Writes, under ``OUT/s<seed>/``: ``round<r>.json`` (per-skill training
success, the manager's training curve, evaluation lives), the nets of the
last round, and ``learning/discovery/results_round<r>_s<seed>.json`` is
assembled by ``analyse.py`` from these.
"""
from __future__ import annotations

import argparse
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
from crafteroak import discovery as dv  # noqa: E402
from crafteroak import planning as pl  # noqa: E402
from crafteroak.learned import Policy, ppo  # noqa: E402
from crafteroak.starts import snapshot  # noqa: E402
from crafteroak.workers import Game  # noqa: E402


def train_worker(args):
    index, state, pools, own, steps, seed = args
    torch.set_num_threads(1)
    shared, balanced = pickle.loads(Path(pools).read_bytes())
    net = Policy(memory='near')
    if state is not None:
        net.load_state_dict(state)
    eps = ppo(net, lambda s: dv.FeatureEnv(index, shared, own, s, balanced), steps, seed=seed)
    tail = eps[-200:]
    return index, net.state_dict(), dict(
        episodes=len(eps), success=float(np.mean([s == 'success' for _, s, _ in tail])) if tail else 0.0,
        steps=float(np.mean([n for _, _, n in tail])) if tail else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--worker-steps', type=int, default=34_000, help='per worker per round')
    ap.add_argument('--manager-steps', type=int, default=100_000, help='per round')
    ap.add_argument('--procs', type=int, default=5)
    ap.add_argument('--eval', type=int, default=40, help='evaluation lives per round')
    ap.add_argument('--balanced', action='store_true',
                    help='#22: worker starts balanced over inventory signatures, kept across rounds')
    ap.add_argument('--eval-seed', type=int, help='seed of the evaluation worlds (default: --seed)')
    ap.add_argument('--out', type=Path, default=ROOT / 'runs' / 'discovery')
    a = ap.parse_args()
    out = a.out / f's{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train_worlds = pickle.loads((ROOT / 'runs/imitation/worlds_train.pkl').read_bytes())
    eval_worlds = pickle.loads((ROOT / f'runs/imitation/worlds_eval_s{a.seed if a.eval_seed is None else a.eval_seed}.pkl').read_bytes())
    t0 = time.time()

    g = Game(None)
    shared = []
    for w in train_worlds:          # round 1: fresh worlds
        g.attach(pickle.loads(w))
        shared.append(snapshot(g))
    own: list[list[bytes]] = [[] for _ in range(dv.N_OPT)]
    states: list = [None] * dv.N_OPT
    by_sig: dict | None = {} if a.balanced else None
    pools = out / 'pools.pkl'

    for r in range(1, a.rounds + 1):
        pools.write_bytes(pickle.dumps((shared, list(by_sig.values()) if by_sig else None)))
        jobs = [(i, states[i], str(pools), own[i], a.worker_steps, a.seed * 10_000 + r * 100 + i)
                for i in range(dv.N_OPT)]
        skills = {}
        with Pool(a.procs) as pool:
            for i, state, st in pool.imap_unordered(train_worker, jobs):
                states[i] = state
                skills[dv.CANDIDATES[i][0]] = st
        print(f's{a.seed} round {r} workers trained {round(time.time() - t0)}s', flush=True)
        workers = []
        for s in states:
            net = Policy(memory='near')
            net.load_state_dict(s)
            workers.append(net)

        sink = dv.Starts(seed=a.seed * 100 + r, by_sig=by_sig)
        curve = []

        def log(rec: dict) -> None:
            curve.append(dict(step=rec['step'], score=rec['score'], length=rec['length']))
            print(f"s{a.seed} round {r} manager step {rec['step']} score {rec['score']:.2f} "
                  f"len {rec['length']:.0f} {round(time.time() - t0)}s", flush=True)

        net, model = pl.train_ppo(
            a.seed * 100 + r, train_worlds, a.manager_steps, mode='imagine', log=log, make=dv.make_nets,
            episode=lambda n, gg, env, s: dv.episode(n, gg, env, s, workers, sink))
        shared, own = sink.shared, sink.own

        lives = []
        for i, w in enumerate(eval_worlds[:a.eval]):
            _, info = dv.episode(net, g, pickle.loads(w), a.seed * 1000 + i, workers)
            lives.append(dict(seed=a.seed, episode=i, **info))
        score = float(np.mean([e['score'] for e in lives]))
        print(f's{a.seed} round {r} evaluation {score:.2f} {round(time.time() - t0)}s', flush=True)
        sigs = None if by_sig is None else [
            dict(holds=[k for k, v in zip([k for k in dv.ITEMS if k not in dv.VITALS], s) if v], states=len(v))
            for s, v in by_sig.items()]
        (out / f'round{r}.json').write_text(json.dumps(dict(skills=skills, curve=curve, episodes=lives,
                                                            signatures=sigs)))
        torch.save(net.state_dict(), out / 'manager.pt')
        torch.save(model.state_dict(), out / 'model.pt')
        torch.save(states, out / 'workers.pt')
    pools.unlink()
    print('done', flush=True)


if __name__ == '__main__':
    main()
