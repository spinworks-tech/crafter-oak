"""Run with: .venv/bin/python tests/test_intrinsic.py"""
import math
import sys
import tempfile
from pathlib import Path

import crafter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak import metrics as M  # noqa: E402
from crafteroak.data import load_episode  # noqa: E402
from crafteroak.intrinsic import KINDS, TrackedGame  # noqa: E402
from crafteroak.manager import Manager  # noqa: E402
from crafteroak.recorder import EpisodeRecorder  # noqa: E402


def _life(kind: str, tmp: str, max_steps: int = 600):
    env = EpisodeRecorder(crafter.Env(seed=0), tmp)
    env.reset()
    g = TrackedGame(env, kind)
    g.attach(env)
    Manager(seed=0).play(g, max_steps=max_steps)
    env.close()
    return g, M.transition_table(load_episode(env.paths[-1]))


def test_live_table_matches_the_log():
    """The table built live from the env equals the one ``metrics`` builds
    from the recorded file (facing from pixels, stock actions, gains)."""
    with tempfile.TemporaryDirectory() as tmp:
        g, table = _life('entropy', tmp)
    assert sum(table.values()) > 50, sum(table.values())
    assert g.objective.table == table


def test_returns_are_the_scores():
    with tempfile.TemporaryDirectory() as tmp:
        for kind in KINDS:
            g, table = _life(kind, tmp, max_steps=400)
            if kind == 'entropy':
                assert abs(g.gained - M.entropy(table)) < 1e-9
            elif kind == 'info_gain':
                sa = {}
                for (s, a, _), n in table.items():
                    sa[s, a] = sa.get((s, a), 0) + n
                assert abs(g.gained - sum(math.log1p(n) for n in sa.values())) < 1e-9
            else:
                assert abs(g.gained - M.empowerment(table)) < 1e-9


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
