"""Run with: .venv/bin/python tests/test_prior.py  (no pytest needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crafter  # noqa: E402
from crafteroak.manager import ORDER, Manager  # noqa: E402
from crafteroak.prior import UnlockPrior  # noqa: E402
from crafteroak.workers import Game  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / 'data' / 'humans_in_crafter_data'


def test_probs_are_a_distribution_over_open_goals():
    p = UnlockPrior.from_orders([['collect_wood', 'place_table', 'make_wood_sword']] * 5)
    for done in ([], ['collect_wood'], ['collect_wood', 'eat_plant'], ORDER[:-1], ORDER):
        d = p.probs(done)
        assert set(d) == set(ORDER) - set(done), d
        if d:
            assert abs(sum(d.values()) - 1) < 1e-9
            assert min(d.values()) > 0


def test_exact_counts_dominate_and_back_off():
    orders = [['collect_wood', 'place_table', 'make_wood_sword']] * 20 + [['collect_sapling']] * 2
    p = UnlockPrior.from_orders(orders)
    assert max(p.probs([]), key=p.probs([]).get) == 'collect_wood'
    after_table = p.probs(['collect_wood', 'place_table'])
    assert max(after_table, key=after_table.get) == 'make_wood_sword'
    # an unseen set falls back on the hazards: sapling was the next unlock in
    # 2 of the 22 states where it was open, iron never.
    unseen = p.probs(['defeat_zombie'])
    assert unseen['collect_sapling'] > unseen['collect_iron']
    # eat_plant is not a goal and not part of the state
    assert p.probs(['collect_wood', 'eat_plant']) == p.probs(['collect_wood'])


def test_uniform():
    d = UnlockPrior.uniform().probs(['collect_wood'])
    assert np.allclose(list(d.values()), 1 / 15)


def test_ranking_is_a_permutation_and_follows_probs():
    p = UnlockPrior.from_orders([['collect_wood']] * 50)
    rng = np.random.default_rng(0)
    r = p.ranking([], rng)
    assert sorted(r) == sorted(ORDER)
    firsts = [p.ranking([], rng)[0] for _ in range(300)]
    share = firsts.count('collect_wood') / 300
    assert abs(share - p.probs([])['collect_wood']) < 0.08, share


def test_human_prior_beats_uniform_on_held_out_lives():
    if not DATA.exists():
        print('  skipped: no dataset')
        return
    from crafteroak.data import _classify, episode_paths, load_episode, unlocks
    by = {}
    for path in episode_paths(DATA, 'adult'):
        by.setdefault(_classify(path)[1], []).append(
            [k for _, k in unlocks(load_episode(path), first_only=True)])
    parts = sorted(by)
    train = [o for q in parts[::2] for o in by[q]]
    test = [o for q in parts[1::2] for o in by[q]]
    ll, n = UnlockPrior.from_orders(train).log_lik(test)
    llu, _ = UnlockPrior.uniform().log_lik(test)
    assert ll / n > llu / n + 0.5, (ll / n, llu / n)


def test_manager_follows_the_prior():
    # A prior that puts collect_sapling first: the manager's first unlock
    # should be the sapling, not the wood ORDER starts with.
    p = UnlockPrior.from_orders([['collect_sapling', 'collect_wood']] * 200)
    g = Game(crafter.Env(seed=0))
    g.reset()
    log = Manager(seed=0, prior=p).play(g, max_steps=300)
    first = min(log.unlocks, key=log.unlocks.get)
    assert first == 'collect_sapling', log.unlocks


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
