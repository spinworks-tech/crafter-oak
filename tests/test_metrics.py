"""Run with: .venv/bin/python tests/test_metrics.py  (no pytest needed)."""
import collections
import sys
import tempfile
from pathlib import Path

import crafter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak import metrics as M
from crafteroak.data import load_episode
from crafteroak.recorder import EpisodeRecorder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'humans_in_crafter_data'


def h2(p):
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def test_channel_capacity():
    assert abs(M.channel_capacity(np.array([[.9, .1], [.1, .9]])) - (1 - h2(.1))) < 1e-5
    assert abs(M.channel_capacity(np.eye(3)) - np.log2(3)) < 1e-5
    assert M.channel_capacity(np.array([[.5, .5], [.5, .5]])) < 1e-6
    assert M.channel_capacity(np.array([[1.0, 0]])) == 0.0


def test_entropy_and_info_gain():
    s, t = (1,), (2,)
    table = collections.Counter({(s, 5, t): 3, (t, 5, s): 1})
    p = np.array([.75, .25])
    assert abs(M.entropy(table) - -(p * np.log(p)).sum()) < 1e-12
    before = collections.Counter({(s, 5, s): 1})        # same (s, a), other s'
    want = (np.log(1 + 1 + 3) - np.log(1 + 1) + np.log(1 + 1) - np.log(1)) / 4
    assert abs(M.info_gain(table, before) - want) < 1e-12
    assert np.isnan(M.info_gain(collections.Counter(), before))


def dense_empowerment(table):
    """Paper definition, unreduced: every state, all ACTIONS, untried -> uniform over all states."""
    states = sorted({s for s, _, _ in table} | {s2 for _, _, s2 in table})
    idx = {s: i for i, s in enumerate(states)}
    S = len(states)
    n = np.zeros((S, len(M.ACTIONS), S))
    for (s, a, s2), c in table.items():
        n[idx[s], M.ACTIONS.index(a), idx[s2]] += c
    total = 0.0
    for i in range(S):
        if n[i].sum() == 0:
            continue
        rows = [r / r.sum() if r.sum() else np.full(S, 1 / S) for r in n[i]]
        total += M.channel_capacity(np.array(rows))
    return total


def test_empowerment_reduction():
    """The (tried + 1) x (seen + 1) channel gives the same capacity as the full one."""
    rng = np.random.default_rng(0)
    for trial in range(20):
        table = collections.Counter()
        for _ in range(rng.integers(5, 60)):
            s, s2 = (int(rng.integers(12)),), (int(rng.integers(12)),)
            table[s, M.ACTIONS[rng.integers(3 if trial % 2 else 8)], s2] += int(rng.integers(1, 4))
        assert abs(M.empowerment(table) - dense_empowerment(table)) < 1e-4, trial
    # a deterministic state with 2 distinct outcomes and 6 untried actions is ~1 bit
    table = collections.Counter({((0,), 5, (1,)): 4, ((0,), 6, (2,)): 2})
    assert 1 < M.empowerment(table) < 1.2


def test_facing_on_live_env():
    """The arrow-pixel facing matches the env's own player.facing, asleep aside."""
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        env = EpisodeRecorder(crafter.Env(seed=5, length=400), Path(tmp) / 'oak_test' / 'seed5')
        env.reset()
        dirs, asleep = [], []
        for _ in range(400):
            a = int(rng.choice([1, 2, 3, 4, 5, 5, 6]))     # moves, do, some sleep
            _, _, done, _ = env.step(a)
            dirs.append(tuple(env._player.facing))
            asleep.append(env._player.sleeping)
            if done:
                break
        env.close()
        ep = load_episode(env.paths[0])
    dirs, asleep = np.array(dirs), np.array(asleep)
    sem = np.pad(ep.semantic, ((0, 0), (1, 1), (1, 1)))
    xy = ep.player_pos + 1 + dirs
    truth = sem[np.arange(len(ep)), xy[:, 0], xy[:, 1]]
    got = M.facing(ep)
    assert asleep.sum() > 5 and (~asleep).sum() > 100
    assert (got[~asleep] == truth[~asleep]).all(), np.nonzero(got[~asleep] != truth[~asleep])
    assert (got[asleep] == M.SLEEPING).all()


def test_cli_on_recordings():
    with tempfile.TemporaryDirectory() as tmp:
        rec = Path(tmp) / 'oak_test' / 'seed1'
        env = EpisodeRecorder(crafter.Env(seed=1, length=150), rec)
        rng = np.random.default_rng(2)
        for _ in range(3):
            env.reset()
            done = False
            while not done:
                _, _, done, _ = env.step(int(rng.integers(13)))
        env.close()
        parts = M.participants(Path(tmp), None, False, 25)
        assert list(parts) == [('oak', 'seed1')] and len(parts['oak', 'seed1']) == 3
        r = M._score((parts['oak', 'seed1'], True))
        assert len(r['entropy']) == 3 and len(r['empowerment']) == 3
        assert r['entropy'][-1] > 0 and r['empowerment'][-1] > 0


def test_agent_subsampling():
    if not DATA.is_dir():
        print('  (dataset not present, skipped)')
        return
    parts = M.participants(DATA, ['rewagent'], False, 25)
    paths = parts['rewagent', 'seed0']
    assert len(parts) == 13 and len(paths) == 25
    all_paths = sorted((DATA / 'gameplay_logs/AI/rewagent_fullview_dataset/seed0').glob('*.npz'))
    assert paths[0] == all_paths[0] and paths[-1] == all_paths[-1]


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
