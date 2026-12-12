"""Run with: .venv/bin/python tests/test_starts.py  (needs the train extra: torch)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crafteroak import learned as L  # noqa: E402
from crafteroak.starts import collect, restore, snapshot  # noqa: E402
from crafteroak.workers import Game, make_workers  # noqa: E402

POOL = L.world_pool(0, 1)
STARTS = collect(POOL, 1, seed=0, cap=8)


def test_every_saved_state_can_start_its_worker():
    assert 'make_wood_pickaxe' in STARTS and 'collect_wood' in STARTS, list(STARTS)
    g = Game(None)
    for name, blobs in STARTS.items():
        assert 0 < len(blobs) <= 8
        for b in blobs:
            restore(g, b)
            assert make_workers()[name].start(g) is None, name


def test_restore_round_trip():
    """Map memory, step count and the world come back as saved."""
    g, h = Game(None), Game(None)
    b = STARTS['make_wood_pickaxe'][0]
    restore(g, b)
    restore(h, snapshot(g))
    assert g.t == h.t > 0
    assert np.array_equal(g.mem, h.mem) and g.mem.any()
    assert np.array_equal(g.sem, h.sem) and tuple(g.pos) == tuple(h.pos)
    assert g.inv == h.inv


def test_worker_env_uses_the_saved_states():
    we = L.WorkerEnv('make_wood_pickaxe', POOL, seed=0, starts=STARTS['make_wood_pickaxe'])
    we.reset()
    assert we.g.t > 0   # a fixture start is at step 0
    ev = L.evaluate(None, 'make_wood_pickaxe', POOL, starts=STARTS['make_wood_pickaxe'])
    assert len(ev['episodes']) == len(STARTS['make_wood_pickaxe'])
    assert all(e['status'] == 'success' for e in ev['episodes'])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
