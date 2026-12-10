"""Manager prior from the human unlock order (#7, Q2 method 2).

``P(next achievement | achievements already unlocked)``, estimated from the
first unlocks of each human life. Humans log no intentions, so "attempted
next" is read as "unlocked next": a goal a human tried and gave up on leaves
no trace.

Unlocked sets get sparse after a few steps (446 adult lives, 2^16 sets), so the
estimate backs off:

    p(a | S) ∝ c(S, a) + β · h(a | S) + ε

* ``c(S, a)``: lives that had exactly ``S`` unlocked and unlocked ``a`` next.
* ``h(a | S)``: a's *hazard*, the share of times ``a`` came next among all
  states (any ``S'``) where ``a`` was still open, renormalised over the
  achievements open in ``S``. It keeps which goals humans take up early and
  which late, without the exact set.
* ``ε``: a floor, so the manager can still reach what humans never did
  (iron, skeletons) once everything they did is done.

Only the achievements a manager can target (``manager.ORDER``) are modelled,
as goals and as the state ``S``; other unlocks (``eat_plant``, 2% of adult
lives) are ignored. ``UnlockPrior.uniform()`` is the
no-knowledge baseline.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .data import episode_paths, load_episode, unlocks
from .manager import ORDER


class UnlockPrior:
    def __init__(self, goals: Sequence[str] = ORDER, beta: float = 5.0, eps: float = 0.01):
        self.goals = list(goals)
        self.beta, self.eps = beta, eps
        self.exact: dict[frozenset, collections.Counter] = collections.defaultdict(collections.Counter)
        self.next = collections.Counter()   # a came next
        self.open = collections.Counter()   # a was open when something came next
        self.lives = 0

    # -- fitting -------------------------------------------------------------
    def add(self, order: Iterable[str]) -> None:
        """One life's first unlocks, in order."""
        self.lives += 1
        done: set[str] = set()
        for a in order:
            if a not in self.goals or a in done:
                continue
            self.exact[frozenset(done)][a] += 1
            self.next[a] += 1
            for b in self.goals:
                if b not in done:
                    self.open[b] += 1
            done.add(a)

    @classmethod
    def from_orders(cls, orders: Iterable[Iterable[str]], **kw) -> 'UnlockPrior':
        p = cls(**kw)
        for o in orders:
            p.add(o)
        return p

    @classmethod
    def from_data(cls, root: str | Path, group: str, **kw) -> 'UnlockPrior':
        return cls.from_orders(([k for _, k in unlocks(load_episode(p), first_only=True)]
                                for p in episode_paths(root, group)), **kw)

    @classmethod
    def uniform(cls, goals: Sequence[str] = ORDER) -> 'UnlockPrior':
        return cls(goals, beta=0.0, eps=1.0)

    # -- querying ------------------------------------------------------------
    def probs(self, done: Iterable[str]) -> dict[str, float]:
        """``P(a | done)`` over the goals not in ``done``; empty when none are left."""
        done = set(done)
        cand = [a for a in self.goals if a not in done]
        if not cand:
            return {}
        c = self.exact.get(frozenset(done & set(self.goals)), {})
        h = np.array([self.next[a] / self.open[a] if self.open[a] else 0.0 for a in cand])
        h = h / h.sum() if h.sum() > 0 else np.full(len(cand), 1 / len(cand))
        w = np.array([c.get(a, 0) for a in cand], float) + self.beta * h + self.eps
        w /= w.sum()
        return dict(zip(cand, w.tolist()))

    def ranking(self, done: Iterable[str], rng: np.random.Generator) -> list[str]:
        """The open goals in a random order drawn from ``probs`` (sampling
        without replacement): the first is the goal, the rest are fallbacks
        when it is blocked."""
        p = self.probs(done)
        if not p:
            return []
        names = list(p)
        w = np.array(list(p.values()))
        # Gumbel top-k: argsort of log w + Gumbel noise samples a ranking without replacement.
        keys = np.log(w) + rng.gumbel(size=len(w))
        return [names[i] for i in np.argsort(-keys)]

    def log_lik(self, orders: Iterable[Iterable[str]]) -> tuple[float, int]:
        """Total log-probability of held-out first-unlock orders, and the number of steps scored."""
        tot, n = 0.0, 0
        for order in orders:
            done: set[str] = set()
            for a in order:
                if a in self.goals and a not in done:
                    tot += float(np.log(self.probs(done)[a]))
                    n += 1
                    done.add(a)
        return tot, n
