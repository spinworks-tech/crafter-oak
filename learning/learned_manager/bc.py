"""Behaviour-clone the manager on human option choices (#15).

    CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/bc.py [--group adult]

Builds ``crafteroak.learned_manager.human_choices`` (cached in
``runs/manager/human_<group>.npz``), holds out 20% of the participants, fits
``ManagerNet``'s actor with masked cross-entropy, and prints held-out
log-likelihood and accuracy against two baselines: uniform over the open
options, and the human choice frequencies restricted to the open options.

Writes ``runs/manager/bc_<group>.pt`` (a whole ``ManagerNet``; the critic is
untrained) for ``train.py --init``, and copies it as
``runs/manager_bconly/flat_s{0,1,2}.pt`` (adults; other groups
``runs/manager_bconly_<group>``) so ``eval_manager.py --manager DIR --arm flat``
plays the cloned policy with no RL.
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crafteroak import learned_manager as lm  # noqa: E402
from crafteroak.manager import ORDER  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', default='adult')
    ap.add_argument('--data', type=Path, default=ROOT / 'data' / 'humans_in_crafter_data')
    ap.add_argument('--out', type=Path, default=ROOT / 'runs' / 'manager')
    a = ap.parse_args()
    torch.set_num_threads(4)
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / f'human_{a.group}.npz'
    if cache.exists():
        d = dict(np.load(cache))
    else:
        d = lm.human_choices(a.data, a.group)
        np.savez_compressed(cache, **d)
    parts = sorted(set(d['participant'].tolist()))
    rng = np.random.default_rng(0)
    val = set(rng.choice(parts, max(1, len(parts) // 5), replace=False).tolist())
    print(f"{len(d['action'])} choices from {len(parts)} participants "
          f"({int(d['dropped'])} dropped: option could not start); held out: {sorted(val)}")
    net = lm.ManagerNet()
    res = lm.train_bc(net, d, val)
    print(json.dumps(res, indent=1))
    with torch.no_grad():
        is_val = np.isin(d['participant'], list(val))
        lg = net.logits(torch.from_numpy(d['obs'][is_val]), torch.from_numpy(d['mask'][is_val]))
        pred = torch.distributions.Categorical(logits=lg).probs.mean(0).numpy()
    human = collections.Counter(d['action'][is_val].tolist())
    n = sum(human.values())
    print('\n| option | human share (held out) | cloned policy, mean probability |\n|---|---|---|')
    for i in np.argsort(-pred):
        print(f'| {ORDER[i]} | {100 * human[i] / n:.1f}% | {100 * pred[i]:.1f}% |')
    path = a.out / f'bc_{a.group}.pt'
    torch.save(net.state_dict(), path)
    only = a.out.parent / ('manager_bconly' if a.group == 'adult' else f'manager_bconly_{a.group}')
    only.mkdir(exist_ok=True)
    for s in range(3):
        shutil.copy(path, only / f'flat_s{s}.pt')
    (a.out / f'bc_{a.group}.json').write_text(json.dumps(res | dict(val_participants=sorted(val))))


if __name__ == '__main__':
    main()
