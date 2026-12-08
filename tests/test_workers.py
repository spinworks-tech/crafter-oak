"""Run with: .venv/bin/python tests/test_workers.py  (no pytest needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crafter  # noqa: E402
from crafteroak.workers import ACTIONS, Game, make_workers, run  # noqa: E402


def test_masks():
    ws = make_workers()
    assert len(ws) == 16, sorted(ws)
    for name, w in ws.items():
        allowed = {ACTIONS[i] for i, ok in enumerate(w.mask) if ok}
        assert 'noop' not in allowed, name
        assert ('sleep' in allowed) == (name == 'wake_up'), name
        own = {a for a in allowed if a.startswith(('place_', 'make_'))}
        assert own == ({name} if name.startswith(('place_', 'make_')) else set()), (name, own)
        assert {'move_left', 'move_right', 'move_up', 'move_down', 'do'} <= allowed, name


def test_preconditions():
    g = Game(crafter.Env(seed=0))
    g.reset()
    ws = make_workers()
    assert run(g, ws['make_wood_pickaxe'])[0] == 'precondition'  # no wood, no table
    assert run(g, ws['collect_stone'])[0] == 'precondition'      # no pickaxe
    assert run(g, ws['wake_up'])[0] == 'precondition'            # energy is full


def test_tech_chain():
    """wood x5 -> table -> wood pickaxe -> stone, each ending on its own counter."""
    g = Game(crafter.Env(seed=0))
    g.reset()
    ws = make_workers()
    for _ in range(5):
        status, steps = run(g, ws['collect_wood'])
        assert status == 'success', status
    before = dict(g.ach)
    for name in ('place_table', 'make_wood_pickaxe', 'collect_stone'):
        status, steps = run(g, ws[name])
        assert status == 'success', (name, status, steps)
        assert g.ach[name] == before[name] + 1, name


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
