"""Run with: .venv/bin/python tests/test_imitation.py  (no pytest needed).

The observation a learned worker gets in the env must be the one behaviour
cloning saw in the logs. Play a live env through our recorder, read the file
back with the dataset loader, and compare the log-side observation (facing
read from the sprite's arrow) with ``game_obs`` step by step, across a night
and a sleep.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crafter  # noqa: E402
from crafteroak import imitation as I  # noqa: E402
from crafteroak.data import ACHIEVEMENTS, INVENTORY, Episode, load_episode  # noqa: E402
from crafteroak.metrics import facing_dirs  # noqa: E402
from crafteroak.recorder import EpisodeRecorder  # noqa: E402
from crafteroak.workers import ACTIONS, A, Game, remember  # noqa: E402


def test_log_obs_matches_live():
    with tempfile.TemporaryDirectory() as tmp:
        env = EpisodeRecorder(crafter.Env(seed=5, length=420), Path(tmp) / 'x' / 'seed0')
        g = Game(env)
        g.reset()
        rng = np.random.default_rng(1)
        live = [I.game_obs(g)]
        moves = [A['move_left'], A['move_right'], A['move_up'], A['move_down'], A['do']]
        for t in range(420):
            if t == 260:
                env._player.inventory['energy'] = 2
            a = A['sleep'] if t >= 260 else int(rng.choice(moves))
            g.step(a)
            if g.dead:
                env._player.health = 9
            live.append(I.game_obs(g))
            if g.done:
                break
        env.save()
        ep = load_episode(env.paths[0])
    face = facing_dirs(ep.image)
    n = len(ep)
    asleep = differ = 0
    mem = np.zeros((64, 64), np.uint8)
    for i in range(n):
        view, inv, f, live_mem = live[i + 1]   # live[0] is the reset state, dropped by the loader
        assert (I.view_ids(ep.semantic[i], ep.player_pos[i]) == view).all(), i
        assert (ep.inventory[i] == inv).all(), i
        assert face[i] == f, (i, face[i], f)
        asleep += f == 4
        # memory replayed from the logs = live memory, except cells the live
        # game saw only in the reset view (the logs keep no reset semantic map)
        remember(mem, ep.semantic[i], ep.player_pos[i])
        log_mem = I.mem_crop(mem, ep.player_pos[i])
        bad = log_mem != live_mem
        assert (log_mem[bad] == 0).all(), i
        differ += bad.sum()
    assert asleep > 50, asleep  # the sleep (and its darkened frames) was covered
    assert differ < n * 10, differ  # only the edge strip of the reset view


def test_view_edges():
    sem = np.arange(64 * 64, dtype=np.int64).reshape(64, 64) % 7 + 1
    v = I.view_ids(sem, (0, 0))
    assert v.shape == (9, 7)
    assert (v[:4] == 0).all() and (v[:, :3] == 0).all()
    assert (v[4:, 3:] == sem[:5, :4]).all()
    v = I.view_ids(sem, (30, 40))
    assert (v == sem[26:35, 37:44]).all()
    m = I.mem_crop(sem.astype(np.uint8), (0, 63))
    assert m.shape == (I.MEM, I.MEM)
    assert (m[:7] == I.OFF_MAP).all() and (m[:, 8:] == I.OFF_MAP).all()
    assert (m[7:, :8] == sem[:8, 56:]).all()


def test_features():
    view = np.zeros((2, 9, 7), np.uint8)
    view[1, 4, 3] = I.N_IDS - 1
    inv = np.full((2, 16), 9, np.uint8)
    f = I.features(view, inv, np.array([0, 4]))
    assert f.shape == (2, I.OBS_DIM)
    mem = np.full((2, I.MEM, I.MEM), I.OFF_MAP, np.uint8)
    fm = I.features(view, inv, np.array([0, 4]), mem)
    assert fm.shape == (2, I.obs_dim(True)) and (fm[:, :I.OBS_DIM] == f).all()
    assert fm[:, I.OBS_DIM:].sum(1).tolist() == [I.MEM * I.MEM] * 2
    assert fm[0, I.OBS_DIM + I.OFF_MAP] == 1
    assert f[:, :63 * I.N_IDS].sum(1).tolist() == [63, 63]
    assert f[1, (4 * 7 + 3) * I.N_IDS + I.N_IDS - 1] == 1
    assert f[0, -5] == 1 and f[1, -1] == 1 and f[:, -5:].sum() == 2


def _episode(actions, unlock_at):
    """Synthetic episode: ``unlock_at`` = {step: achievement}."""
    T = len(actions)
    ach = np.zeros((T, len(ACHIEVEMENTS)), np.int64)
    for t, name in unlock_at.items():
        ach[t:, ACHIEVEMENTS.index(name)] += 1
    img = np.zeros((T, 64, 64, 3), np.uint8)
    return Episode(path=Path('x.npz'), group='adult', participant='p', is_trial=False,
                   image=img, semantic=np.ones((T, 64, 64), np.uint8),
                   player_pos=np.full((T, 2), 32), action=np.asarray(actions),
                   reward=np.zeros(T), achievements=ach,
                   inventory=np.zeros((T, len(INVENTORY)), np.int64))


def test_segments_and_noop():
    # stock indices: 0 noop, 1 move_left, 5 do, 8 place_table
    acts = [5, 0, 0, 5, 1, 0, 8, 5, 0, 0, 0, 5]
    ep = _episode(acts, {3: 'collect_wood', 6: 'place_table', 11: 'collect_wood'})
    s = I.episode_samples(ep)
    # first segment drops step 0 (no observation before it)
    assert s['worker'].tolist() == ['collect_wood'] * 3 + ['place_table'] * 3 + ['collect_wood'] * 5
    assert s['segment'].tolist() == [0] * 3 + [1] * 3 + [2] * 5
    env_noop = ACTIONS.index('noop')
    assert (s['action'][[0, 1]] == env_noop).all()
    ep_id = np.zeros(len(s['action']))
    drop = I.noop_keep(s['action'], ep_id, s['segment'], 'drop')
    coll = I.noop_keep(s['action'], ep_id, s['segment'], 'collapse')
    assert drop.sum() == 11 - 6
    # runs: [n,n] seg0, [n] seg1, [n,n,n] seg2 -> one noop each
    assert coll.sum() == 11 - 3
    assert I.noop_keep(s['action'], ep_id, s['segment'], 'keep').all()

    # worker_data drops masked labels (place_table in collect_wood) except noop if kept
    data = dict(s, group=np.array(['adult'] * 11), episode=np.array(['e'] * 11))
    mask = np.array([a in ('move_left', 'move_right', 'move_up', 'move_down', 'do') for a in ACTIONS])
    wd = I.worker_data(data, 'collect_wood', mask, 'drop')
    assert (wd['action'] != env_noop).all() and len(wd['action']) == 3
    wd = I.worker_data(data, 'collect_wood', mask, 'keep')
    assert len(wd['action']) == 8 and wd['train_mask'][env_noop] and not mask[env_noop]


def test_near_summary_points_at_the_nearest_remembered_cell():
    """#12 fix 2: per id, [known, dx/16, dy/16, distance/32], walking distance, clipped."""
    from crafteroak.workers import MAT
    mem = np.zeros((64, 64), np.uint8)
    mem[10:20, 10:20] = MAT['grass']
    mem[13, 12] = MAT['coal']                 # 3 right, 2 up: distance 5
    mem[18, 18] = MAT['coal']                 # farther: distance 14
    mem[60, 10] = MAT['iron']                 # 50 right: offset and distance clip
    f = I.near_summary(mem, (10, 14)).reshape(-1, 4)
    assert f.shape == (I.NEAR_IDS, 4) and I.obs_dim('near') == I.OBS_DIM + I.NEAR_DIM
    assert np.allclose(f[MAT['coal']], [1, 3 / 16, -2 / 16, 5 / 32])
    assert np.allclose(f[MAT['iron']], [1, 1, -4 / 16, 1])
    assert np.allclose(f[MAT['grass']], [1, 0, 0, 0])
    assert np.allclose(f[0], [1, -1 / 16, 0, 1 / 32])  # never seen: just left of the patch
    assert (f[MAT['diamond']] == 0).all()             # nothing remembered: all zero
    x = I.features(np.zeros((1, 9, 7), np.uint8), np.zeros((1, 16)), np.array([0]), near=f.ravel()[None])
    assert x.shape == (1, I.obs_dim('near')) and np.allclose(x[0, I.OBS_DIM:], f.ravel())


def test_policy_from_state_restores_every_input_kind():
    from crafteroak.learned import Policy
    for kind in (False, True, 'near'):
        net = Policy.from_state(Policy(memory=kind).state_dict())
        assert net.memory == kind


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
