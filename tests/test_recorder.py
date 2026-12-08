"""Run with: .venv/bin/python tests/test_recorder.py  (no pytest needed).

Round trip: play with ``EpisodeRecorder``, read the files back with the
dataset loader and ``stats``, and compare them array by array with what stock
Crafter's recorder (which wrote the dataset's agent logs) produces for the
same seed and actions.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import crafter  # noqa: E402
from crafter.recorder import EpisodeRecorder as StockRecorder  # noqa: E402
from crafteroak import stats  # noqa: E402
from crafteroak.data import (_NAME_RE, ACHIEVEMENTS, INVENTORY, STOCK_ACTIONS,  # noqa: E402
                             episode_paths, load_episode, stock_to_env)
from crafteroak.recorder import EpisodeRecorder  # noqa: E402

ENV_ACTIONS = list(crafter.constants.actions)


def play(env, actions, record_infos=None):
    env.reset()
    for a in actions:
        _, _, done, info = env.step(int(a))
        if record_infos is not None:
            record_infos.append(info)
        if done:
            break


def main() -> None:
    rng = np.random.default_rng(0)
    actions = rng.integers(len(ENV_ACTIONS), size=60)
    actions[:len(ENV_ACTIONS)] = np.arange(len(ENV_ACTIONS))  # every action at least once

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rec_dir = tmp / 'rec' / 'oak_test' / 'seed3'

        # 1. Env ends the episode (length 60): saved on done. Stock's recorder
        # wraps ours on the same env, so both record the very same steps (two
        # same-seed envs can diverge: creature balancing iterates a set, #10).
        env = EpisodeRecorder(crafter.Env(seed=3, length=60), rec_dir)
        stock = StockRecorder(env, tmp / 'stock')
        infos = []
        play(stock, actions, infos)
        assert len(env.paths) == 1 and len(infos) == 60
        ours_raw = dict(np.load(env.paths[0], allow_pickle=False))
        stock_raw = dict(np.load(next((tmp / 'stock').glob('*.npz')), allow_pickle=False))

        # Same keys, dtypes and shapes as stock Crafter's files, same values
        # except the action column, which is in stock 17-way indices.
        assert ours_raw.keys() == stock_raw.keys(), ours_raw.keys() ^ stock_raw.keys()
        for k in stock_raw:
            assert ours_raw[k].dtype == stock_raw[k].dtype, (k, ours_raw[k].dtype, stock_raw[k].dtype)
            assert ours_raw[k].shape == stock_raw[k].shape, k
            if k != 'action':
                assert np.array_equal(ours_raw[k], stock_raw[k]), k
        assert [STOCK_ACTIONS[a] for a in ours_raw['action'][1:]] == [ENV_ACTIONS[a] for a in actions]
        assert ours_raw['action'][0] == 0 and ours_raw['discount'][0] == 0
        assert not ours_raw['done'][:-1].any() and ours_raw['done'][-1]

        # The loader reads it like any agent log.
        ep = load_episode(env.paths[0])
        assert (ep.group, ep.participant, ep.is_trial) == ('oak', 'seed3', False)
        assert len(ep) == 60
        assert np.array_equal(stock_to_env(ep.action), actions), 'stock_to_env is the only remap back'
        for t, info in enumerate(infos):
            assert np.array_equal(ep.player_pos[t], info['player_pos'])
            assert np.array_equal(ep.semantic[t], info['semantic'])
            assert ep.reward[t] == info['reward']
            assert list(ep.achievements[t]) == [info['achievements'][k] for k in ACHIEVEMENTS]
            assert list(ep.inventory[t]) == [info['inventory'][k] for k in INVENTORY]
        m = _NAME_RE.search(env.paths[0].name)
        assert int(m['ach']) == ep.n_unlocked and int(m['len']) == len(ep)

        # 2. Agent stops early: saved on the next reset, and on close.
        env.reset()
        for a in actions[:7]:
            env.step(int(a))
        env.reset()  # writes the 7-step episode
        for a in actions[:4]:
            env.step(int(a))
        env.close()  # writes the 4-step episode
        env.close()  # nothing new to write
        assert [len(load_episode(p)) for p in env.paths] == [60, 7, 4]
        short = dict(np.load(env.paths[2]))
        assert short['done'][-1] and short['discount'][-1] == 1, 'ended like a time limit, not a death'

        # 3. Three episodes in the same second: distinct names, sorted in recording order.
        assert len(set(env.paths)) == 3
        assert episode_paths(tmp / 'rec') == sorted(env.paths) == env.paths
        other = EpisodeRecorder(crafter.Env(seed=3, length=60), rec_dir)  # a second writer, same folder
        play(other, actions)
        assert other.paths[0].name != env.paths[0].name and len(list(rec_dir.glob('*.npz'))) == 4

        # 4. stats runs on the folder unchanged; actions come out by stock name.
        (row,) = stats.size_table(tmp / 'rec', include_agents=True)
        assert (row['group'], row['participants'], row['episodes'], row['steps']) == ('oak', 1, 4, 131)
        rates, n, _ = stats.unlock_rates(tmp / 'rec', 'oak')
        assert n == 4 and all(0 <= v <= 1 for v in rates.values())
        dist = stats.action_dist(tmp / 'rec', 'oak')
        assert set(dist) == set(ENV_ACTIONS) and abs(sum(dist.values()) - 1) < 1e-9

        # 5. Against a real agent log, if the dataset is here: same keys and dtypes.
        data = ROOT / 'data' / 'humans_in_crafter_data'
        if data.exists():
            ref = np.load(episode_paths(data, 'rewagent')[0])
            assert set(ref.files) == set(ours_raw)
            for k in ref.files:
                assert ref[k].dtype == ours_raw[k].dtype, k
                assert ref[k].shape[1:] == ours_raw[k].shape[1:], k
            print('matched a dataset agent log')
    print('ok')


if __name__ == '__main__':
    main()
