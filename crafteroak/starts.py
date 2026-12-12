"""Start states where the scripted manager calls each worker (#12).

Learned workers were trained from the evaluation fixture (``workers.fixture``:
items given, a table 2-5 cells away). Under the manager they are called from
very different states, with the table up to 25 steps away, and the crafting
workers fail there. ``collect`` plays the scripted manager over a pool of
worlds and saves the game every time an option starts: the env, the
remembered map and the step count, as one compressed pickle. ``restore``
puts such a state into a ``Game``.

Per worker, at most ``cap`` states are kept, a uniform sample of all the
starts seen (reservoir sampling), so a worker called eight times per episode
is not over-represented within its own set.
"""
from __future__ import annotations

import collections
import pickle
import zlib

import numpy as np

from .manager import Manager
from .workers import Game


def snapshot(g: Game) -> bytes:
    return zlib.compress(pickle.dumps((g.env, g.mem, g.t)), 1)


def restore(g: Game, blob: bytes, rng: np.random.Generator | None = None) -> None:
    """Load a saved state into ``g``. With ``rng``, the creatures get a fresh
    random stream (same world, different spawns and moves)."""
    env, mem, t = pickle.loads(zlib.decompress(blob))
    if rng is not None:
        env._world.random = np.random.RandomState(int(rng.integers(2 ** 31 - 1)))
    g.attach(env)
    g.mem[:] = mem
    g.t = t
    g.refresh()


def collect(pool: list[bytes], episodes: int, seed: int = 0, cap: int = 1024,
            reseed: bool = True, max_steps: int = 10_000) -> dict[str, list[bytes]]:
    """Play the scripted manager ``episodes`` times over ``pool`` (world
    ``i % len(pool)``) and return up to ``cap`` start states per worker."""
    rng = np.random.default_rng(seed)
    kept: dict[str, list[bytes]] = collections.defaultdict(list)
    seen: collections.Counter = collections.Counter()
    g = Game(None)
    for i in range(episodes):
        env = pickle.loads(pool[i % len(pool)])
        if reseed:
            env._world.random = np.random.RandomState(int(rng.integers(2 ** 31 - 1)))
        g.attach(env)
        m = Manager(seed=int(rng.integers(2 ** 31 - 1)))
        for name, w in m.workers.items():
            def start(g, _orig=w.start, _name=name):
                reason = _orig(g)
                if reason is None:
                    seen[_name] += 1
                    n = seen[_name]
                    if len(kept[_name]) < cap:
                        kept[_name].append(snapshot(g))
                    else:
                        j = int(rng.integers(n))
                        if j < cap:
                            kept[_name][j] = snapshot(g)
                return reason
            w.start = start
        m.play(g, max_steps=max_steps)
    return dict(kept)
