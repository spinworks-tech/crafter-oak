"""Run with: CUDA_VISIBLE_DEVICES= .venv/bin/python tests/test_discovery.py  (no pytest needed)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak import discovery as dv  # noqa: E402
from crafteroak.learned import Policy, world_pool  # noqa: E402
from crafteroak.starts import snapshot  # noqa: E402
from crafteroak.workers import A, MAT, Game, make_workers, run  # noqa: E402

torch.set_num_threads(1)
POOL = world_pool(0, 1)


def test_candidates_are_generated_from_the_state():
    names = [c[0] for c in dv.CANDIDATES]
    assert len(names) == len(set(names)) == dv.N_OPT == 33
    assert 'more_wood' in names and 'face_table' in names and 'face_zombie' in names
    assert not any('player' in n for n in names)


def test_the_faced_tile_is_the_one_do_acts_on():
    """Walk to a tree with the scripted worker: just before the wood arrives
    the faced tile must be a tree, and 'more_wood' must fire on that step."""
    g = Game(pickle.loads(POOL[0]))
    g.attach(g.env)
    w = make_workers(0)['collect_wood']
    more, face = dv.FeatureOption(dv.CANDIDATES.index(('more_wood', 'inv', 'wood'))), None
    more.start(g)
    assert w.start(g) is None
    for _ in range(300):
        was = dv.faced(g)
        g.step(w.act(g))
        if more.status(g) == 'success':
            face = was
            break
    assert face == MAT['tree'], face


def test_a_face_skill_fires_on_the_change_only():
    g = Game(pickle.loads(POOL[0]))
    g.attach(g.env)
    i = [c[0] for c in dv.CANDIDATES].index('face_grass')
    opt = dv.FeatureOption(i, budget=5)
    opt.start(g)
    opt.prev = MAT['grass']                      # already facing it: no success without a change
    g.sem[g.ahead()] = MAT['grass']
    assert dv.FeatureOption.status(opt, g) is None
    opt.prev = MAT['sand']
    assert opt.status(g) == 'success'


def test_budget_exit():
    g = Game(pickle.loads(POOL[0]))
    g.attach(g.env)
    opt = dv.FeatureOption([c[0] for c in dv.CANDIDATES].index('more_diamond'), budget=3)
    opt.start(g)
    out = None
    for _ in range(3):
        g.step(A['noop'])
        out = opt.status(g)
    assert out == 'budget', out


def test_a_life_gives_consistent_transitions_and_start_states():
    net, _ = dv.make_nets()
    workers = [Policy(memory='near') for _ in range(dv.N_OPT)]
    sink = dv.Starts(seed=0, shared=4, own=2)
    g = Game(None)
    tr, info = dv.episode(net, g, pickle.loads(POOL[0]), 0, workers, sink)
    n = len(tr['action'])
    assert n == sum(info['picks']) and all(len(v) == n for v in tr.values())
    assert tr['obs'].shape == (n, dv.OBS_DIM) and np.all((tr['obs'] >= 0) & (tr['obs'] <= 1))
    assert tr['steps'].sum() == info['length'] and tr['reward'].sum() == info['score'] == len(info['unlocks'])
    assert tr['ok'].sum() == sum(info['wins'])
    assert 1 <= len(sink.shared) <= 4 and all(len(o) <= 2 for o in sink.own)
    env = dv.FeatureEnv(0, sink.shared, [], seed=0)
    assert env.reset().shape == (workers[0].actor[0].in_features,)
    _, r, s = env.step(A['noop'])
    assert r in (0.0, 1.0) and s in (None, 'success', 'dead')


def test_veto_closes_unlikely_skills_and_never_all_of_them():
    _, model = dv.make_nets()
    x = torch.rand(5, dv.OBS_DIM)
    assert dv.make_veto(model, 0.0)(x).all()
    shut = dv.make_veto(model, 1.1)(x)
    assert shut.shape == (5, dv.N_OPT) and (shut.sum(-1) >= 1).all() and not shut.all()
    p = torch.sigmoid(model.p_ok(x[:, None, :].expand(5, dv.N_OPT, dv.OBS_DIM),
                                 torch.eye(dv.N_OPT).expand(5, dv.N_OPT, dv.N_OPT)))
    assert (shut.float().argmax(-1) == p.argmax(-1)).all()      # the likeliest stays open
    net, _ = dv.make_nets()
    g = Game(None)
    tr, info = dv.episode(net, g, pickle.loads(POOL[0]), 0, [Policy(memory='near')] * dv.N_OPT,
                          veto=dv.make_veto(model, 0.5))
    assert tr['mask'][np.arange(len(tr['action'])), tr['action']].all()
    assert 0 <= info['failed_steps'] <= info['length']


def test_balanced_starts_keep_rare_holdings_and_env_draws_from_them():
    g = Game(pickle.loads(POOL[0]))
    g.attach(g.env)
    by_sig = {}
    sink = dv.Starts(seed=0, shared=2, own=2, by_sig=by_sig, per_sig=3)
    for _ in range(10):
        sink(0, g)                                   # ten states holding nothing
    g.env._player.inventory['wood_pickaxe'] = 1
    g.refresh()
    sink(0, g)                                       # one holding a pickaxe
    assert len(by_sig) == 2 and sorted(len(v) for v in by_sig.values()) == [1, 3]
    assert len(sink.shared) == 2
    env = dv.FeatureEnv(0, sink.shared, [], seed=0, balanced=list(by_sig.values()))
    held = []
    for _ in range(40):
        env.reset()
        held.append(env.g.inv['wood_pickaxe'])
    assert 10 <= sum(held) <= 30, sum(held)          # about half, though 1 state in 11 holds it


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
