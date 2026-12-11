"""Run with: .venv/bin/python tests/test_learned.py  (needs the train extra: torch)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak import imitation as I  # noqa: E402
from crafteroak import learned as L  # noqa: E402
from crafteroak.workers import ACTIONS, A, make_workers, run  # noqa: E402

torch.set_num_threads(1)
POOL = L.world_pool(0, 2)


def test_mask_holds_even_if_net_prefers_masked():
    net = L.Policy()
    with torch.no_grad():  # make noop and sleep by far the likeliest
        net.actor[-1].bias.zero_()
        net.actor[-1].bias[A['noop']] = 50
        net.actor[-1].bias[A['sleep']] = 40
    we = L.WorkerEnv('collect_wood', POOL)
    we.reset(0)
    w = L.LearnedWorker(make_workers()['collect_wood'], net)
    for _ in range(50):
        a = w.act(we.g)
        assert ACTIONS[a] not in ('noop', 'sleep'), ACTIONS[a]
        we.g.step(a)


def test_idle_opens_noop_only():
    """#9: idle=True lets a net cloned with idles press noop, and nothing else
    masked; the base worker's mask is left alone."""
    net = L.Policy()
    with torch.no_grad():
        net.actor[-1].bias.zero_()
        net.actor[-1].bias[A['noop']] = 50
        net.actor[-1].bias[A['sleep']] = 40
    we = L.WorkerEnv('collect_wood', POOL)
    we.reset(0)
    base = make_workers()['collect_wood']
    w = L.LearnedWorker(base, net, idle=True)
    acts = {ACTIONS[w.act(we.g)] for _ in range(20)}
    assert acts == {'noop'}, acts
    assert not base.mask[A['noop']]
    assert not L.LearnedWorker(base, net).mask[A['noop']]


def test_env_reward_only_on_success():
    we = L.WorkerEnv('place_table', POOL, reseed=False)
    we.reset(0)
    assert we.g.inv['wood'] >= 1  # fixture gave the wood
    rewards, s = [], None
    scripted = make_workers()['place_table']
    scripted.start(we.g)
    while s is None:
        _, r, s = we.step(scripted.act(we.g))
        rewards.append(r)
    assert s == 'success' and rewards[-1] == 1 and sum(rewards) == 1, (s, rewards)


def test_bc_fits_a_rule():
    # facing left -> move_left, otherwise do: BC must pick it up from the face bit
    rng = np.random.default_rng(0)
    n = 600
    face = rng.integers(0, 5, n)
    wd = dict(view=np.ones((n, 9, 7), np.uint8),
              inv=rng.integers(0, 9, (n, 16)).astype(np.uint8), face=face,
              action=np.where(face == 0, A['move_left'], A['do']),
              episode=np.array([f'e{i % 30}' for i in range(n)]),
              train_mask=make_workers()['collect_wood'].mask)
    fit = L.train_bc(L.Policy(), wd, epochs=15)
    assert fit['val_acc'] > 0.95, fit


def test_ppo_and_evaluate_run():
    net = L.Policy()
    eps = L.ppo(net, lambda s: L.WorkerEnv('place_table', POOL, s), 256, n_envs=2, horizon=128,
                critic_warmup=1)
    assert eps and all(s in ('success', 'budget', 'dead', 'precondition') for _, s, _ in eps)
    ev = L.evaluate(net, 'place_table', POOL)
    assert len(ev['episodes']) == 2 and 'noop' not in ev['actions']
    # the scripted worker through the same path
    assert all(e['status'] == 'success' for e in L.evaluate(None, 'place_table', POOL)['episodes'])


def test_memory_net_and_manager_hooks():
    net = L.Policy(memory=True)
    we = L.WorkerEnv('collect_stone', POOL, memory=True)
    o = we.reset(0)
    assert o.shape == (I.obs_dim(True),)
    w = L.LearnedWorker(make_workers()['make_wood_pickaxe'], net)
    w.budget = 7                       # the manager caps budgets; status must see it
    assert w.base.budget == 7 and w.budget == 7
    assert callable(w._at)             # the manager asks the scripted worker for table cells
    wd = dict(view=np.ones((40, 9, 7), np.uint8), mem=np.zeros((40, I.MEM, I.MEM), np.uint8),
              inv=np.zeros((40, 16), np.uint8), face=np.zeros(40, np.int64),
              action=np.full(40, A['do']), episode=np.array([f'e{i % 8}' for i in range(40)]),
              train_mask=make_workers()['collect_wood'].mask)
    assert L.train_bc(net, wd, epochs=1, min_steps=5)['val'] > 0


def test_learned_worker_runs_in_run():
    we = L.WorkerEnv('collect_drink', POOL)
    we.reset(1)
    w = L.LearnedWorker(make_workers()['collect_drink'], L.Policy(), seed=3)
    status, steps = run(we.g, w, hook=we.hook)
    assert status in ('success', 'budget', 'dead'), status
    assert sum(w.counts.values()) == steps


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
