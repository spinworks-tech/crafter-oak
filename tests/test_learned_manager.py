"""Run with: CUDA_VISIBLE_DEVICES= .venv/bin/python tests/test_learned_manager.py  (no pytest needed)."""
import collections
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crafter  # noqa: E402
from crafteroak import learned_manager as lm  # noqa: E402
from crafteroak.learned import LearnedWorker, Policy, swap_workers, world_pool  # noqa: E402
from crafteroak.manager import ORDER  # noqa: E402
from crafteroak.workers import Game  # noqa: E402

torch.set_num_threads(1)


def test_mask_and_obs_at_reset():
    g = Game(crafter.Env(seed=0))
    g.reset()
    m = lm.LearnedManager(lm.ManagerNet(), 'flat', seed=0)
    mask = m.mask(g)
    ok = {k for k, v in zip(ORDER, mask) if v}
    # nothing to place, make or mine with; energy full, so no sleep
    assert ok == {'collect_wood', 'collect_sapling', 'collect_drink', 'eat_cow',
                  'defeat_zombie', 'defeat_skeleton'}, ok
    obs = lm.manager_obs(g, mask, collections.Counter(), None, False)
    assert obs.shape == (lm.OBS_DIM,) and obs.dtype == np.float32
    assert np.all((obs >= 0) & (obs <= 1)), obs


def test_rollout_rewards_add_up_to_the_score():
    pool = world_pool(0, 1)
    state = lm.ManagerNet().state_dict()
    for arm in ('flat', 'rules'):
        eps = lm.rollout((state, arm, pool, 0, 1, 0.999))
        assert len(eps) == 1
        e = eps[0]
        n = len(e['action'])
        assert n > 0 and e['obs'].shape == (n, lm.OBS_DIM)
        assert all(e['mask'][i, a] for i, a in enumerate(e['action']))
        # every achievement after the first learned choice is some choice's reward
        assert e['reward'].sum() <= e['score'] and e['reward'].min() >= 0
        assert np.all((e['discount'] > 0) & (e['discount'] <= 1))
        assert sum(e['picks'].values()) == n


def test_intrinsic_rewards_add_up_to_the_life_score():
    """#9: with an exploration objective, a flat life's rewards sum to
    ``scale`` times that score of its table (the first choice is at step 0)."""
    pool = world_pool(0, 1)
    state = lm.ManagerNet().state_dict()
    for kind in ('entropy', 'info_gain', 'empowerment'):
        e = lm.rollout((state, 'flat', pool, 0, 1, 0.999, kind, 2.0))[0]
        # any transition raises the count bonus; entropy is 0 if a short
        # untrained life only ever acts from one state (spawns vary by process)
        assert e['gain'] > 0 or kind != 'info_gain', kind
        assert abs(e['reward'].sum() - 2.0 * e['gain']) < 1e-3 * max(1.0, e['gain']), kind


def test_flat_never_preempts():
    g = Game(crafter.Env(seed=0))
    g.reset()
    g.env._player.inventory['food'] = 1   # urgent: the scripted rule would preempt
    g.refresh()
    flat = lm.LearnedManager(lm.ManagerNet(), 'flat')
    rules = lm.LearnedManager(lm.ManagerNet(), 'rules')
    rules.refilling, rules.until = None, {}
    assert not flat._preempt(g, 'collect_wood')
    assert rules._preempt(g, 'collect_wood')
    assert rules.choose(g) == 'eat_cow'


def test_zero_step_exits_are_masked_until_time_moves():
    g = Game(crafter.Env(seed=0))
    g.reset()
    m = lm.LearnedManager(lm.ManagerNet(), 'flat', seed=0)
    first = m.goal(g)
    assert first in ORDER
    # same env step again: the option exited at once, so it is masked
    assert not m.mask(g)[ORDER.index(first)]
    g.step(0)
    assert m.mask(g)[ORDER.index(first)] or m.workers[first].start(g) is not None


def test_gae_smdp_discount():
    ep = dict(action=np.zeros(2, np.int64), reward=np.array([1, 2], np.float32),
              discount=np.array([0.5, 0.25], np.float32), value=np.zeros(2, np.float32))
    adv, ret = lm.gae(ep, lam=1.0)
    assert np.allclose(ret, [1 + 0.5 * 2, 2]), ret


def test_log_choices_match_the_live_game():
    """Record a scripted-manager game, rebuild the choices from the file, and
    compare with ``manager_obs`` of the live game at the same step. Failure
    counts and the last option are not compared (the logs have no failures;
    the live snapshot has no history), nor the remembered map (the live one
    also holds the reset view, which the logs drop)."""
    import tempfile
    from crafteroak.data import load_episode, unlocks
    from crafteroak.manager import Manager
    from crafteroak.recorder import EpisodeRecorder
    from crafteroak.workers import make_workers
    with tempfile.TemporaryDirectory() as tmp:
        env = EpisodeRecorder(crafter.Env(seed=0, length=300), Path(tmp) / 'oaktest' / 'seed0')
        g = Game(env)
        g.reset()
        live, step = {}, Game.step
        ws = make_workers()

        def snap(self, a):
            step(self, a)
            mask = np.array([ws[k].start(self) is None for k in ORDER])
            live[self.t] = lm.manager_obs(self, mask, collections.Counter(), None, False)
        Game.step = snap
        try:
            Manager(seed=0).play(g)
        finally:
            Game.step = step
        env.close()
        ep = load_episode(env.paths[0])
    d = lm.log_choices(ep)
    rises = [k for _, k in unlocks(ep) if k in ORDER]
    assert d['dropped'] == 0 and [ORDER[a] for a in d['action']] == rises
    starts = [0] + [t for t, k in unlocks(ep) if k in ORDER][:-1]
    n = lm.N_OPT
    same = np.r_[0:16 + 2 * n, 81 + 2 * len(lm._MAP):lm.OBS_DIM]   # inv, unlocked, mask; creatures, time
    for obs, i in zip(d['obs'], starts):
        assert np.allclose(obs[same], live[i + 1][same]), (i, np.flatnonzero(~np.isclose(obs, live[i + 1])))



def test_rollout_over_learned_workers():
    """#16: with a folder of nets, the options' actions come from the nets."""
    with tempfile.TemporaryDirectory() as d:
        for name in ORDER:
            torch.save(Policy().state_dict(), Path(d) / f'{name}_s0.pt')
        m = lm.LearnedManager(lm.ManagerNet(), 'flat', seed=0)
        swap_workers(m, d, 0, 0)
        assert all(isinstance(w, LearnedWorker) for w in m.workers.values())
        state = lm.ManagerNet().state_dict()
        e = lm.rollout((state, 'flat', world_pool(0, 1), 0, 1, 0.999, 'achievements', 1.0, (d, 0)))[0]
        assert e['length'] > 0 and len(e['action']) > 0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
