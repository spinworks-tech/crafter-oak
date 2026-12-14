"""#21: the option model as a stand-in for start conditions.

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/discovery/veto.py --seed 0

Loads the round-4 nets of ``run.py`` (``runs/discovery/s<seed>/``) and plays
the evaluation worlds with: no veto; a veto on skills the model gives less
than 0.2 chance of success (also 0.05 and 0.5); and a manager retrained for
100k steps under the 0.2 veto. Writes ``runs/discovery/s<seed>/veto.json``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crafteroak import discovery as dv  # noqa: E402
from crafteroak import planning as pl  # noqa: E402
from crafteroak.learned import Policy  # noqa: E402
from crafteroak.workers import Game  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval-seed', type=int)
    ap.add_argument('--steps', type=int, default=100_000)
    ap.add_argument('--eval', type=int, default=40)
    ap.add_argument('--runs', type=Path, default=ROOT / 'runs' / 'discovery')
    a = ap.parse_args()
    torch.set_num_threads(1)
    d = a.runs / f's{a.seed}'
    net, model = dv.make_nets()
    net.load_state_dict(torch.load(d / 'manager.pt'))
    model.load_state_dict(torch.load(d / 'model.pt'))
    workers = []
    for s in torch.load(d / 'workers.pt'):
        w = Policy(memory='near')
        w.load_state_dict(s)
        workers.append(w)
    es = a.seed if a.eval_seed is None else a.eval_seed
    worlds = pickle.loads((ROOT / f'runs/imitation/worlds_eval_s{es}.pkl').read_bytes())[:a.eval]
    train_worlds = pickle.loads((ROOT / 'runs/imitation/worlds_train.pkl').read_bytes())
    g = Game(None)

    def evaluate(manager, veto) -> list[dict]:
        return [dict(seed=a.seed, episode=i, **dv.episode(manager, g, pickle.loads(w), a.seed * 1000 + i,
                                                          workers, veto=veto)[1])
                for i, w in enumerate(worlds)]

    out = {'none': evaluate(net, None)}
    for th in (0.2, 0.05, 0.5):
        out[f'veto{th}'] = evaluate(net, dv.make_veto(model, th))
        print(f"s{a.seed} veto {th}: {np.mean([e['score'] for e in out[f'veto{th}']]):.2f} "
              f"(none {np.mean([e['score'] for e in out['none']]):.2f})", flush=True)

    veto = dv.make_veto(model, 0.2)

    def make():
        n, m = dv.make_nets()
        m.veto = veto
        return n, m

    new, _ = pl.train_ppo(a.seed * 100 + 21, train_worlds, a.steps, mode='imagine', make=make,
                          episode=lambda n, gg, env, s: dv.episode(n, gg, env, s, workers, veto=veto),
                          log=lambda r: print(f"s{a.seed} retrain step {r['step']} score {r['score']:.2f}", flush=True))
    out['retrained'] = evaluate(new, veto)
    print(f"s{a.seed} retrained: {np.mean([e['score'] for e in out['retrained']]):.2f}", flush=True)
    torch.save(new.state_dict(), d / 'manager_veto.pt')
    (d / 'veto.json').write_text(json.dumps(out))
    print('done', flush=True)


if __name__ == '__main__':
    main()
