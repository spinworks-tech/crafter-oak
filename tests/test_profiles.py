"""Run with: .venv/bin/python tests/test_profiles.py  (no pytest needed).

Checks the per-episode profile pieces on hand-made sequences, and the death
classifier against the live env: the zombie, arrow and lava code is wrapped
to log which one actually hurt the player on the fatal step.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import crafter  # noqa: E402
from crafter import objects  # noqa: E402
from crafteroak import profiles  # noqa: E402
from crafteroak.data import episode_paths, load_episode  # noqa: E402
from crafteroak.recorder import EpisodeRecorder  # noqa: E402

DATA = ROOT / 'data' / 'humans_in_crafter_data'
ENV_ACTIONS = list(crafter.constants.actions)


def test_edit_distance():
    ed = profiles.edit_distance
    assert ed((), ()) == 0 and ed(('a',), ()) == 1
    assert ed(tuple('kitten'), tuple('sitting')) == 3
    assert ed(('wood', 'table', 'pick'), ('wood', 'pick', 'table')) == 2
    assert profiles.norm_edit((), ()) == 0.0
    assert profiles.norm_edit(('a', 'b'), ('a',)) == 0.5
    seqs = [('a', 'b'), ('a', 'b'), ('b', 'a')]
    # within-group: pairs (0,1)=0, (0,2)=1, (1,2)=1
    assert abs(profiles.order_distance(seqs, seqs) - 2 / 3) < 1e-12
    assert profiles.order_distance(seqs, seqs, prefix=1) == 2 / 3


def test_seen_cells():
    assert profiles.seen_cells(np.array([[32, 32]])).sum() == 9 * 7
    assert profiles.seen_cells(np.array([[0, 0]])).sum() == 5 * 4          # clipped at the corner
    assert profiles.seen_cells(np.array([[32, 32], [33, 32]])).sum() == 10 * 7


def test_profile_on_live_env():
    """Shares sum to 1, asleep is counted, and positions/revisits follow the moves."""
    with tempfile.TemporaryDirectory() as tmp:
        env = EpisodeRecorder(crafter.Env(seed=2, length=80), Path(tmp) / 'oak_test' / 'seed2')
        env.reset()
        env._player.inventory['energy'] = 3    # so that sleep takes
        idx = {a: i for i, a in enumerate(ENV_ACTIONS)}
        script = ['move_left', 'move_right', 'move_left', 'move_right', 'noop', 'do', 'sleep'] + ['noop'] * 73
        for a in script:
            _, _, done, _ = env.step(idx[a])
            if done:
                break
        env.close()
        ep = load_episode(env.paths[0])
    p = profiles.profile(ep)
    assert abs(sum(p['share'].values()) - 1) < 1e-9
    assert p['share']['asleep'] > 0.5, p['share']          # slept from step 7 on (no hit at energy 3 by day)
    assert p['share']['move'] == 4 / len(ep)
    pos = ep.player_pos
    moved = int((pos[1:] != pos[:-1]).any(1).sum())
    assert p['moved'] == moved
    if moved == 4:                                         # left, right, left, right: last 3 land on known cells
        assert p['revisit'] == 3 / 4 and p['cells'] == 2
    assert p['cause'] == 'alive' and not p['died']


def _watch_damage(log):
    """Wrap Zombie/Arrow/lava so each hit on the player appends its source to ``log``.

    A hit counts even when health does not drop: the drain may already have
    taken the player to 0 earlier in the same step.
    """
    z_up, a_up, p_move = objects.Zombie.update, objects.Arrow.update, objects.Player._move

    def zombie(self):
        cool = self.cooldown
        z_up(self)
        if self.cooldown == 5 and cool != 5:      # the attack branch just fired
            log.append('zombie')

    def arrow(self):
        _, obj = self.world[self.pos + self.facing]
        a_up(self)
        if isinstance(obj, objects.Player):
            log.append('arrow')

    def move(self, direction):
        p_move(self, direction)
        if self.world[self.pos][0] == 'lava':
            log.append('lava')

    objects.Zombie.update, objects.Arrow.update, objects.Player._move = zombie, arrow, move
    return lambda: setattr(objects.Zombie, 'update', z_up) or setattr(objects.Arrow, 'update', a_up) \
        or setattr(objects.Player, '_move', p_move)


def test_death_cause_on_live_env():
    """On random-play deaths, the classifier agrees with the logged source of the fatal hit."""
    rng = np.random.default_rng(0)
    # noop-heavy random play, with extra sleep so night-time zombie deaths happen
    p = np.full(len(ENV_ACTIONS), 1.0)
    p[ENV_ACTIONS.index('noop')] = 6
    p[ENV_ACTIONS.index('sleep')] = 3
    p /= p.sum()
    confusion = {}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(60):
            log = []
            restore = _watch_damage(log)
            try:
                env = EpisodeRecorder(crafter.Env(seed=seed, length=3000), Path(tmp) / 'oak_test' / f'seed{seed}')
                env.reset()
                done = False
                while not done:
                    log.clear()
                    _, _, done, _ = env.step(int(rng.choice(len(ENV_ACTIONS), p=p)))
                env.close()
            finally:
                restore()
            ep = load_episode(env.paths[0])
            assert ep.inventory[-1, 0] == 0, 'random play should die before 3000 steps'
            truth = set(log)
            pred = profiles.death_cause(ep)
            confusion[pred, tuple(sorted(truth))] = confusion.get((pred, tuple(sorted(truth))), 0) + 1
            # The prediction must name a source that hit on the fatal step (the
            # drain counts as hitting whenever a vital was at 0).
            if 'lava' in truth:
                assert pred == 'lava', (seed, pred, truth)
            elif not truth:   # the drain alone (a zombie may stand by on cooldown)
                assert pred in ('vitals', 'zombie or vitals'), (seed, pred, truth)
            elif pred == 'zombie or vitals':
                assert 'zombie' in truth, (seed, pred, truth)
            else:
                assert pred in truth or (pred == 'vitals' and (ep.inventory[-2, 1:4] == 0).any() and
                                         ep.inventory[-2, 0] == 1), (seed, pred, truth)
    print('  pred, true source -> episodes:', dict(sorted(confusion.items())))


def test_dqn_final_checkpoint():
    if not DATA.is_dir():
        print('  (dataset not present, skipped)')
        return
    sel = profiles.select([DATA], ['rewagent', 'adult'])
    assert len(sel['rewagent']) == 13 * profiles.FINAL_EPISODES
    assert len(sel['adult']) == len(episode_paths(DATA, 'adult'))
    # the kept ones are each seed's last five, by timestamp
    seed0 = sorted(p for p in episode_paths(DATA, 'rewagent') if p.parent.name == 'seed0')
    assert set(seed0[-5:]) <= set(sel['rewagent']) and seed0[-6] not in sel['rewagent']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            print(name)
            fn()
    print('ok')
