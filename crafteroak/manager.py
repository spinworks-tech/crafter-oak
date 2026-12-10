"""Scripted tech-tree manager (OaK v1) over the workers in ``workers.py``.

Each time a worker ends, the manager picks the next one:

1. **Survival.** Drink, food or energy at or below ``low`` starts a refill
   (``collect_drink``, ``eat_cow``, ``wake_up``). A refill repeats until the
   value is back to ``full``.
2. **Threat.** A zombie within ``threat`` cells (and health to fight it):
   ``defeat_zombie``. It is coming anyway, and it is an achievement.
3. **Cheap sleep.** ``wake_up`` not yet unlocked, energy below max and full
   daylight: sleep now, while it takes ~11 steps and zombies are few.
4. **Tech tree.** The first achievement in ``ORDER`` not yet unlocked
   (or, with a ``prior``, in a ranking drawn from it; see below),
   resolved through its inputs: ``make_stone_pickaxe`` with no stone asks for
   ``collect_stone``, which without a pickaxe asks for
   ``make_wood_pickaxe``, which with no table within ``table_reach`` steps asks
   for ``place_table``, which asks for wood.

A running worker is preempted when a vital falls to ``urgent`` or a zombie
comes within 2 cells, unless the worker is that remedy or the player is
asleep. A worker that fails waits ``cooldown * failures`` steps before it is
offered again. With nothing left to unlock, the episode ends. The manager
gets no reward and no shaping. Its only signal is the achievement counters
the workers terminate on.

With ``prior`` (a ``prior.UnlockPrior``) the fixed ``ORDER`` in step 4 becomes
a ranking sampled from ``P(next | unlocked)``. It is redrawn only when the
set of unlocked achievements changes, so the manager keeps its sampled goal
until something unlocks, and works down the ranking while the goal is blocked
(cooling down, or the health rule for fights). Steps 1-3 are unchanged.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

import numpy as np
from crafter import constants

from .workers import OBJ, Game, make_workers, plan

ORDER = [
    'collect_wood', 'place_table', 'make_wood_pickaxe', 'make_wood_sword',
    'collect_sapling', 'place_plant', 'collect_drink', 'eat_cow',
    'collect_stone', 'make_stone_pickaxe', 'place_furnace', 'collect_coal',
    'wake_up', 'collect_iron', 'defeat_zombie', 'defeat_skeleton',
]

_T = constants.place['table']['uses']['wood']
# achievement -> (items it consumes or needs in the inventory, needs a table nearby)
NEEDS: dict[str, tuple[dict[str, int], bool]] = {
    'place_table': ({'wood': _T}, False),
    'place_furnace': (dict(constants.place['furnace']['uses']), False),
    'place_plant': ({'sapling': 1}, False),
    'make_wood_pickaxe': (dict(constants.make['wood_pickaxe']['uses']), True),
    'make_wood_sword': (dict(constants.make['wood_sword']['uses']), True),
    'make_stone_pickaxe': (dict(constants.make['stone_pickaxe']['uses']), True),
    'collect_stone': ({'wood_pickaxe': 1}, False),
    'collect_coal': ({'wood_pickaxe': 1}, False),
    'collect_iron': ({'stone_pickaxe': 1}, False),
    'defeat_skeleton': ({'wood_pickaxe': 1}, False),  # skeletons are behind stone
}
# item -> achievement whose worker produces it
SOURCE = {'wood': 'collect_wood', 'stone': 'collect_stone', 'sapling': 'collect_sapling',
          'wood_pickaxe': 'make_wood_pickaxe', 'stone_pickaxe': 'make_stone_pickaxe'}
REFILL = {'drink': 'collect_drink', 'food': 'eat_cow', 'energy': 'wake_up'}


@dataclass
class EpisodeLog:
    unlocks: dict[str, int] = field(default_factory=dict)  # achievement -> step of first unlock
    options: list[tuple[str, str, int]] = field(default_factory=list)  # (worker, exit, steps)
    actions: collections.Counter = field(default_factory=collections.Counter)
    length: int = 0
    died: bool = False
    cause: str = ''  # if died: lava, zombie, arrow, or the vitals at 0 (e.g. 'food+energy')

    def score(self, budget: int | None = None) -> int:
        return sum(1 for t in self.unlocks.values() if budget is None or t < budget)


def death_cause(g: Game) -> str:
    """Best guess from the last observation."""
    if g.env._world[g.pos][0] == 'lava':
        return 'lava'
    near = [(k, abs(x - g.pos[0]) + abs(y - g.pos[1])) for (x, y), k in g.objects.items()]
    if any(k == OBJ['zombie'] and d <= 1 for k, d in near):
        return 'zombie'
    if any(k in (OBJ['skeleton'], OBJ['arrow']) and d <= 5 for k, d in near):
        return 'arrow'
    empty = [k for k in ('food', 'drink', 'energy') if g.inv[k] == 0]
    return '+'.join(empty) or 'unknown'


class Manager:
    low = {'drink': 4, 'food': 4, 'energy': 3}     # start a refill
    urgent = {'drink': 2, 'food': 2, 'energy': 1}  # interrupt whatever is running
    full = {'drink': 9, 'food': 9, 'energy': 9}    # refill until
    threat = 4
    table_reach = 25
    cooldown = 150

    def __init__(self, seed: int = 0, prior=None):
        self.workers = make_workers(seed)
        self.budgets = {k: w.budget for k, w in self.workers.items()}
        self.prior = prior
        self.rng = np.random.default_rng(seed)
        self._ranked: tuple[frozenset, list[str]] | None = None

    def targets(self, g: Game) -> list[str]:
        """Step 4's candidates, best first."""
        if self.prior is None:
            return ORDER
        done = frozenset(k for k, v in g.ach.items() if v)
        if self._ranked is None or self._ranked[0] != done:
            self._ranked = (done, self.prior.ranking(done, self.rng))
        return self._ranked[1]

    # -- choosing ------------------------------------------------------------
    def _available(self, g: Game, name: str) -> bool:
        return g.t >= self.until.get(name, 0)

    def _table_near(self, g: Game) -> bool:
        w = self.workers['make_wood_pickaxe']
        path = plan(g, lambda c: w._at(g, c))
        return path is not None and len(path) <= self.table_reach

    def resolve(self, g: Game, target: str, depth: int = 0) -> str | None:
        """The worker to run next on the way to ``target``, or None if blocked."""
        if depth > 6:
            return None
        items, table = NEEDS.get(target, ({}, False))
        items = dict(items)
        need_table = table and not self._table_near(g)
        if need_table:
            items['wood'] = items.get('wood', 0) + _T
        for item, n in items.items():
            if g.inv[item] < n:
                return self.resolve(g, SOURCE[item], depth + 1)
        if need_table:
            return 'place_table' if self._available(g, 'place_table') else None
        return target if self._available(g, target) else None

    def _interrupt(self, g: Game) -> str | None:
        """The worker that must run now, if any. ``choose`` starts with it and a
        running worker is preempted when it names a different one, so the two
        can never disagree and hand control back and forth."""
        # A zombie this close cannot be outrun (it moves on 90% of steps).
        if self._zombie_near(g, 2):
            return 'defeat_zombie'
        urgent = [k for k, name in REFILL.items()
                  if g.inv[k] <= self.urgent[k] and self._available(g, name)]
        k = self.refilling
        if k and g.inv[k] < self.full[k] and self._available(g, REFILL[k]):
            # Finish a refill, unless another vital is urgent and this one is
            # already out of danger.
            if not [u for u in urgent if u != k] or g.inv[k] <= self.low[k]:
                return REFILL[k]
        if urgent:
            self.refilling = urgent[0]
            return REFILL[urgent[0]]
        return None

    def choose(self, g: Game) -> str | None:
        return self.rules(g) or self.goal(g)

    def rules(self, g: Game) -> str | None:
        """Steps 1-3: survival, threat, cheap sleep."""
        name = self._interrupt(g)
        if name:
            return name
        for k, name in REFILL.items():
            if g.inv[k] <= self.low[k] and self._available(g, name):
                self.refilling = k
                return name
        self.refilling = None
        if self._zombie_near(g, self.threat) and g.inv['health'] >= 4:
            return 'defeat_zombie'
        if (not g.ach['wake_up'] and g.inv['energy'] < 9 and g.env._world.daylight > 0.7
                and self._available(g, 'wake_up')):
            return 'wake_up'
        return None

    def goal(self, g: Game) -> str | None:
        """Step 4: the tech tree."""
        for target in self.targets(g):
            if g.ach[target]:
                continue
            if target in ('defeat_zombie', 'defeat_skeleton') and g.inv['health'] < 5:
                continue
            name = self.resolve(g, target)
            if name is not None:
                return name
        return None

    def _zombie_near(self, g: Game, r: int) -> bool:
        return any(k == OBJ['zombie'] and abs(x - g.pos[0]) + abs(y - g.pos[1]) <= r
                   for (x, y), k in g.objects.items())

    def _preempt(self, g: Game, name: str) -> bool:
        if g.sleeping:  # actions are ignored while asleep anyway
            return False
        other = self._interrupt(g)
        return other is not None and other != name

    # -- playing -------------------------------------------------------------
    def play(self, g: Game, max_steps: int = 10_000) -> EpisodeLog:
        """Play one episode from the current state (call ``g.reset()`` first)."""
        log = EpisodeLog()
        self._ranked = None
        self.until: dict[str, int] = {}
        self.fails = collections.Counter()
        self.refilling = None
        seen = {k for k, v in g.ach.items() if v}
        idle = 0
        while not g.done and not g.dead and g.t < max_steps:
            name = self.choose(g)
            if name is None:
                if all(g.ach[k] for k in ORDER):
                    break
                # Everything useful is cooling down: hunt, which explores.
                name = 'defeat_zombie' if g.inv['health'] >= 5 else 'collect_drink'
            w = self.workers[name]
            reason = w.start(g)
            steps0 = g.t
            if reason is None:
                w.budget = min(self.budgets[name], max_steps - g.t)
                while True:
                    reason = w.status(g)
                    if reason:
                        break
                    if g.t > steps0 and self._preempt(g, name):
                        reason = 'preempted'
                        break
                    a = w.act(g)
                    if a is None:
                        reason = 'stuck'
                        break
                    g.step(a)
                    log.actions[a] += 1
                    for k, v in g.ach.items():
                        if v and k not in seen:
                            seen.add(k)
                            log.unlocks[k] = g.t - 1
            log.options.append((name, reason, g.t - steps0))
            if reason not in ('success', 'preempted'):
                self.fails[name] += 1
                self.until[name] = g.t + self.cooldown * self.fails[name]
            idle = idle + 1 if g.t == steps0 else 0
            if idle > 50:  # nothing can even start; should not happen
                break
        log.length = g.t
        log.died = g.dead
        if g.dead:
            log.cause = death_cause(g)
        return log
