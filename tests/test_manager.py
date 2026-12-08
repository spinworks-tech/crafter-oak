"""Run with: .venv/bin/python tests/test_manager.py  (no pytest needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crafter  # noqa: E402
from crafteroak.manager import ORDER, Manager  # noqa: E402
from crafteroak.workers import A, Game  # noqa: E402


def test_plays_the_tech_tree():
    # simple-crafter creature dynamics differ between processes (set order), so
    # judge a median over a few games, not one game.
    scores = []
    for seed in range(3):
        g = Game(crafter.Env(seed=seed))
        g.reset()
        log = Manager(seed=seed).play(g, max_steps=2000)
        scores.append(log.score())
        assert A['noop'] not in log.actions
        u = log.unlocks
        for a, b in [('collect_wood', 'place_table'), ('place_table', 'make_wood_pickaxe'),
                     ('make_wood_pickaxe', 'collect_stone'), ('collect_stone', 'make_stone_pickaxe'),
                     ('make_stone_pickaxe', 'collect_iron')]:
            if b in u:
                assert u[a] < u[b], (a, b, u)
        assert set(u) <= set(ORDER) | {'eat_plant'}, sorted(u)
    assert sorted(scores)[1] >= 10, scores


def test_budget_is_respected():
    g = Game(crafter.Env(seed=1))
    g.reset()
    log = Manager(seed=1).play(g, max_steps=50)
    assert log.length <= 50, log.length
    assert all(t < 50 for t in log.unlocks.values())


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
