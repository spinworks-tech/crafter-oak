"""The paper's exploration scores as a manager reward (#9, Q4 experiment 2).

``Objective(kind)`` keeps one life's transition table, built exactly as
``metrics.transition_table`` builds it from a log (state = facing cell, 12
item counts, status gains; only non-move, non-noop actions; stock action
indices). ``total`` is the life's score so far. The manager's reward for a
choice is how much ``total`` rose until the next choice, so a life's return
is its score, and there is nothing to farm beside the metric:

- ``entropy``: entropy of the life's state marginal, nats (``metrics.entropy``).
- ``info_gain``: ``sum log(1 + N(s, a))`` over the life's table, the
  numerator of ``metrics.info_gain`` with an empty history. The metric
  divides by the number of transitions; a per-transition reward cannot, so
  this is the count bonus that the metric averages.
- ``empowerment``: ``metrics.empowerment`` of the life's table, bits. Every
  state's untried-action row depends on the number of states, so the table
  is solved whole when read (about 10 ms for a life's table), which happens
  once per manager choice.

``TrackedGame`` is a ``workers.Game`` that feeds every env step into an
``Objective``; ``gained`` is the life's score so far.
"""
from __future__ import annotations

import collections
import math

from .data import INVENTORY, STOCK_ACTIONS
from .metrics import MOVES, SLEEPING, empowerment
from .workers import Game

KINDS = ('entropy', 'info_gain', 'empowerment')
_ITEMS = INVENTORY[4:]
_STATUS = INVENTORY[:4]


def live_state(g: Game) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """(facing id, items, raw status) as ``metrics.states`` reads them from a log."""
    if g.sleeping:
        face = SLEEPING
    else:
        x, y = int(g.pos[0]) + g.facing[0], int(g.pos[1]) + g.facing[1]
        inside = 0 <= x < g.sem.shape[0] and 0 <= y < g.sem.shape[1]
        face = int(g.sem[x, y]) if inside else 0
    return (face, tuple(int(g.inv.get(k, 0)) for k in _ITEMS),
            tuple(int(g.inv.get(k, 0)) for k in _STATUS))


def key(before, action: int, after) -> tuple[tuple, int, tuple]:
    """The ``metrics.transition_table`` key of one step (stock ``action``)."""
    gain = tuple(max(b - a, 0) for a, b in zip(before[2], after[2]))
    return ((before[0], *before[1], *gain), action, (after[0], *after[1], 0, 0, 0, 0))


class Objective:
    def __init__(self, kind: str):
        assert kind in KINDS, kind
        self.kind = kind
        self.table: collections.Counter = collections.Counter()
        self._marg: collections.Counter = collections.Counter()   # entropy: state counts
        self._n, self._nlogn = 0, 0.0                             # their sum, sum of n log n
        self._sa: collections.Counter = collections.Counter()     # info gain: N(s, a)
        self._total = 0.0
        self._dirty = False

    def add(self, k: tuple[tuple, int, tuple]) -> None:
        s, a, _ = k
        self.table[k] += 1
        if self.kind == 'entropy':
            m = self._marg[s]
            self._nlogn += (m + 1) * math.log(m + 1) - (m * math.log(m) if m else 0.0)
            self._marg[s] = m + 1
            self._n += 1
            self._total = math.log(self._n) - self._nlogn / self._n
        elif self.kind == 'info_gain':
            n = self._sa[s, a]
            self._sa[s, a] = n + 1
            self._total += math.log1p(n + 1) - math.log1p(n)
        else:
            self._dirty = True

    @property
    def total(self) -> float:
        """The life's score so far; empowerment is solved when read."""
        if self._dirty:
            self._total, self._dirty = empowerment(self.table), False
        return self._total


_TO_STOCK: list[int] | None = None


class TrackedGame(Game):
    """``Game`` that scores every step with ``Objective(kind)``."""

    def __init__(self, env, kind: str):
        self.kind = kind
        super().__init__(env)

    def attach(self, env) -> None:
        global _TO_STOCK
        if _TO_STOCK is None:
            _TO_STOCK = [STOCK_ACTIONS.index(n) for n in env.action_names]
        super().attach(env)
        self.objective = Objective(self.kind)

    @property
    def gained(self) -> float:
        return self.objective.total

    def step(self, action: int) -> None:
        before = live_state(self)
        super().step(action)
        a = _TO_STOCK[action]
        if a > MOVES:
            self.objective.add(key(before, a, live_state(self)))
