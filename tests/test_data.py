"""Run with: .venv/bin/python tests/test_data.py  (no pytest needed)."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak.data import (ACHIEVEMENTS, INVENTORY, STOCK_ACTIONS, episode_paths,
                             load_episode, stock_to_env, unlocks)

SIMPLE_ACTIONS = ['noop', 'move_left', 'move_right', 'move_up', 'move_down', 'do', 'sleep',
                  'place_table', 'place_furnace', 'place_plant', 'make_wood_pickaxe',
                  'make_stone_pickaxe', 'make_wood_sword']


def make_episode(path: Path, T: int = 5) -> None:
    n = T + 1  # reset record + T steps
    d = dict(image=np.zeros((n, 64, 64, 3), np.uint8), semantic=np.zeros((n, 64, 64), np.uint8),
             player_pos=np.zeros((n, 2), np.int64), reward=np.zeros(n), done=np.array([False] * n, dtype=object),
             discount=np.ones(n), action=np.array([0, 5, 5, 14, 8, 0]))
    for k in ACHIEVEMENTS:
        d[f'achievement_{k}'] = np.zeros(n, np.int64)
    for k in INVENTORY:
        d[f'ainventory_{k}'] = np.zeros(n, np.int64)
    # wood collected at step 1 (after reset) and again at step 2; sword at step 3
    d['achievement_collect_wood'][:] = [0, 1, 2, 2, 2, 2]
    d['achievement_make_wood_sword'][:] = [0, 0, 0, 1, 1, 1]
    path.parent.mkdir(parents=True)
    np.savez(path, **d)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_episode(root / 'gameplay_logs/humans/adults_scored_dataset/part3_actual/20211214T151558-ach2-len5.npz')
        make_episode(root / 'gameplay_logs/humans/adults_scored_dataset/part3_trial/20211214T151000-ach2-len5.npz')
        make_episode(root / 'gameplay_logs/humans/kids_scored_dataset/m7_actual/20211214T151558-ach2-len5.npz')
        make_episode(root / 'gameplay_logs/AI/rewagent_fullview_dataset/seed1/20230613T010321-ach2-len5.npz')

        assert len(episode_paths(root)) == 3, 'trial skipped by default'
        assert len(episode_paths(root, include_trial=True)) == 4
        assert len(episode_paths(root, group='child')) == 1
        assert len(episode_paths(root, group='rewagent')) == 1

        ep = load_episode(episode_paths(root, group='adult')[0])
        assert (ep.group, ep.participant, ep.is_trial) == ('adult', 'part3', False)
        assert len(ep) == 5, 'reset record dropped'
        assert ep.action_names == ['do', 'do', 'make_wood_sword', 'place_table', 'noop']
        assert ep.n_unlocked == 2
        assert unlocks(ep) == [(0, 'collect_wood'), (1, 'collect_wood'), (2, 'make_wood_sword')]
        assert unlocks(ep, first_only=True) == [(0, 'collect_wood'), (2, 'make_wood_sword')]

        kid = load_episode(episode_paths(root, group='child')[0])
        assert (kid.group, kid.participant) == ('child', 'm7')
        agent = load_episode(episode_paths(root, group='rewagent')[0])
        assert (agent.group, agent.participant) == ('rewagent', 'seed1')

        remapped = stock_to_env(ep.action, SIMPLE_ACTIONS)
        assert [SIMPLE_ACTIONS[a] for a in remapped] == ep.action_names
        try:
            stock_to_env([STOCK_ACTIONS.index('make_iron_sword')], SIMPLE_ACTIONS)
        except ValueError:
            pass
        else:
            raise AssertionError('iron sword is not in simple-crafter')
    print('ok')


if __name__ == '__main__':
    main()
