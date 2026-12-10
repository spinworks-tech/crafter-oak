"""Scripted achievement workers (options) for simple-crafter.

One worker per achievement the env can produce. Each worker

* starts only if its preconditions hold (``Worker.start`` returns a reason
  otherwise),
* acts through an action mask: ``move_*`` and ``do`` everywhere, a
  ``place_*`` / ``make_*`` action only inside its own worker, ``sleep`` only
  inside ``wake_up``, ``noop`` nowhere,
* terminates with ``'success'`` when its achievement counter rises, or with a
  failure exit: ``'dead'``, ``'budget'``, ``'precondition'`` (a required item
  or the table is gone), ``'stuck'`` (nothing to go to and nothing left to
  explore) or ``'episode_end'``.

The scripted policy is: shortest path on the *remembered* map to a cell next
to the nearest tile of the needed kind, face it, act. The map is what the
9x7 local view has shown so far (``Game.mem``), not the env's global semantic
map; with nothing known, the worker walks to the nearest unexplored edge.
With a pickaxe, stone/coal (wood pickaxe) and iron (stone pickaxe) are
treated as passable at the cost of one extra ``do``, so workers tunnel.

``Game`` reads the env's private ``_sem_view``/``_player`` only for the fields
``env.step`` already puts in ``info`` (semantic map, position, inventory,
achievements) plus ``facing`` and ``sleeping``, which are visible in the
image (player sprite, greyed-out view). Nothing else is taken from the env.
"""
from __future__ import annotations

import heapq
from typing import Callable

import numpy as np

import crafter
from crafter import constants

ACTIONS = list(constants.actions)
A = {name: i for i, name in enumerate(ACTIONS)}
MOVES = {(-1, 0): A['move_left'], (1, 0): A['move_right'],
         (0, -1): A['move_up'], (0, 1): A['move_down']}
DIRS = tuple(MOVES)

# Semantic ids: 0 is "unknown" in the memory map (the world never uses it).
MAT = {name: i + 1 for i, name in enumerate(constants.materials)}
_OBJ_NAMES = ['player', 'cow', 'zombie', 'skeleton', 'arrow', 'plant']  # crafter.Env order
OBJ = {name: len(MAT) + 1 + i for i, name in enumerate(_OBJ_NAMES)}
WALKABLE = frozenset(MAT[m] for m in constants.walkable)  # lava excluded on purpose
VIEW = (9, 7)  # local view in cells (9x9 minus two item rows)


class Game:
    """Env wrapper that keeps the remembered map and the player's state."""

    def __init__(self, env: crafter.Env):
        self.env = env

    def reset(self) -> None:
        self.env.reset()
        self.attach(self.env)

    def attach(self, env: crafter.Env) -> None:
        """Start from ``env`` as it stands (already reset, e.g. a saved world)."""
        self.env = env
        self.mem = np.zeros(self.env._area, np.uint8)
        self.t = 0
        self.done = False
        self.refresh()

    def refresh(self) -> None:
        """Re-read the state (also after a test fixture edits the world)."""
        p = self.env._player
        self.sem = self.env._sem_view()
        self.pos = np.array(p.pos)
        self.inv = dict(p.inventory)
        self.ach = dict(p.achievements)
        self.facing = tuple(int(v) for v in p.facing)
        self.sleeping = bool(p.sleeping)
        self._look()

    def step(self, action: int) -> None:
        _, _, done, info = self.env.step(action)
        self.t += 1
        self.done = bool(done)
        self.refresh()

    @property
    def dead(self) -> bool:
        return self.inv['health'] <= 0

    def _look(self) -> None:
        self.objects = remember(self.mem, self.sem, self.pos)

    def in_view(self, xy) -> bool:
        (px, py), (w, h) = self.pos, VIEW
        return abs(xy[0] - px) <= w // 2 and abs(xy[1] - py) <= h // 2

    def ahead(self) -> tuple[int, int]:
        return int(self.pos[0] + self.facing[0]), int(self.pos[1] + self.facing[1])

    def blocked(self, xy) -> bool:
        """Something other than us stands on ``xy`` (as last seen)."""
        return xy in self.objects and self.objects[xy] != OBJ['player']

    def diggable(self) -> dict[int, int]:
        """Materials we can tunnel through, with their extra cost."""
        out = {}
        if self.inv['wood_pickaxe']:
            out[MAT['stone']] = out[MAT['coal']] = 1
        if self.inv['stone_pickaxe']:
            out[MAT['iron']] = 1
        return out


def remember(mem: np.ndarray, sem: np.ndarray, pos) -> dict[tuple[int, int], int]:
    """Write the 9x7 view of ``sem`` around ``pos`` into ``mem`` (in place).

    ``mem`` holds material ids, 0 where never seen. Returns the objects in
    view, ``{(x, y): id}``. Pure, so the logs can replay it (``imitation``).
    """
    (px, py), (w, h) = (int(pos[0]), int(pos[1])), VIEW
    x0, x1 = max(px - w // 2, 0), min(px + w // 2 + 1, mem.shape[0])
    y0, y1 = max(py - h // 2, 0), min(py + h // 2 + 1, mem.shape[1])
    win = sem[x0:x1, y0:y1]
    old = mem[x0:x1, y0:y1]
    is_obj = win > len(MAT)
    # An object hides the material under it: keep what we knew, else assume
    # the material that kind of object stands on.
    # Arrows also fly over water and lava, so under an arrow stays unknown.
    under = np.where(win == OBJ['skeleton'], MAT['path'],
                     np.where(win == OBJ['arrow'], 0, MAT['grass']))
    mem[x0:x1, y0:y1] = np.where(is_obj, np.where(old > 0, old, under), win)
    return {tuple(int(c) for c in xy): int(sem[tuple(xy)])
            for xy in np.argwhere(is_obj) + (x0, y0)}


def _inside(xy, shape) -> bool:
    return 0 <= xy[0] < shape[0] and 0 <= xy[1] < shape[1]


def plan(g: Game, goal: Callable[[tuple[int, int]], bool], dig: bool = True
         ) -> list[tuple[int, int]] | None:
    """Cheapest path from the player to a standing cell where ``goal`` holds.

    Cells must be known and walkable (or diggable, at cost 2) and free of
    objects. Returns the cells after the start, ``[]`` if already there,
    ``None`` if no known cell satisfies ``goal``.
    """
    start = (int(g.pos[0]), int(g.pos[1]))
    extra = g.diggable() if dig else {}
    dist = {start: 0}
    prev: dict = {}
    heap = [(0, start)]
    while heap:
        d, c = heapq.heappop(heap)
        if d > dist[c]:
            continue
        if goal(c):
            path = []
            while c != start:
                path.append(c)
                c = prev[c]
            return path[::-1]
        for dx, dy in DIRS:
            n = (c[0] + dx, c[1] + dy)
            if not _inside(n, g.mem.shape) or g.blocked(n):
                continue
            m = int(g.mem[n])
            if m in WALKABLE:
                nd = d + 1
            elif m in extra:
                nd = d + 1 + extra[m]
            else:
                continue
            if nd < dist.get(n, 1 << 30):
                dist[n] = nd
                prev[n] = c
                heapq.heappush(heap, (nd, n))
    return None


def _neighbours(c):
    return [(c[0] + dx, c[1] + dy) for dx, dy in DIRS]


def frontier_goal(g: Game):
    """Standing cells next to an unexplored one."""
    shape = g.mem.shape

    def goal(c):
        return any(_inside(n, shape) and g.mem[n] == 0 for n in _neighbours(c))
    return goal


def step_along(g: Game, path: list[tuple[int, int]]) -> int:
    """Action for the first cell of ``path``: dig it if solid, else move."""
    nxt = path[0]
    d = (nxt[0] - int(g.pos[0]), nxt[1] - int(g.pos[1]))
    if int(g.mem[nxt]) not in WALKABLE and g.facing == d:
        return A['do']
    return MOVES[d]


def face_and(g: Game, target: tuple[int, int], action: int) -> int:
    d = (target[0] - int(g.pos[0]), target[1] - int(g.pos[1]))
    return action if g.facing == d else MOVES[d]


class Worker:
    """Base option: termination on the achievement counter, budget, mask."""

    name: str = ''
    budget: int = 300
    own: tuple[str, ...] = ()  # primitive actions only this worker may use

    def __init__(self, budget: int | None = None, seed: int = 0):
        if budget is not None:
            self.budget = budget
        self.rng = np.random.default_rng(seed)
        allowed = {'move_left', 'move_right', 'move_up', 'move_down', 'do', *self.own}
        self.mask = np.array([a in allowed for a in ACTIONS])
        self._explore: tuple[int, int] | None = None

    # -- interface ---------------------------------------------------------
    def start(self, g: Game) -> str | None:
        """Begin the option. Returns a failure reason if it cannot start."""
        self.t0 = g.t
        self.count0 = g.ach[self.name]
        self._explore = None
        return None if self.ready(g) else 'precondition'

    def status(self, g: Game) -> str | None:
        """None while running, else the exit: success or a failure reason."""
        if g.ach[self.name] > self.count0:
            return 'success'
        if g.dead:
            return 'dead'
        if g.done:
            return 'episode_end'
        if not self.ready(g):
            return 'precondition'
        if g.t - self.t0 >= self.budget:
            return 'budget'
        return None

    def act(self, g: Game) -> int | None:
        """Next primitive action, or None if stuck."""
        a = self.policy(g)
        if a is not None:
            assert self.mask[a], f'{self.name} emitted masked action {ACTIONS[a]}'
        return a

    # -- to override -------------------------------------------------------
    def ready(self, g: Game) -> bool:
        return True

    def policy(self, g: Game) -> int | None:
        raise NotImplementedError

    # -- shared behaviour ---------------------------------------------------
    def explore(self, g: Game) -> int | None:
        """Walk to the nearest unexplored edge, keeping the goal until seen."""
        if self._explore is not None and g.mem[self._explore] != 0:
            self._explore = None
        if self._explore is None:
            path = plan(g, frontier_goal(g))
            if not path:
                return self._wander(g)
            c = path[-1]
            self._explore = next(n for n in _neighbours(c)
                                 if _inside(n, g.mem.shape) and g.mem[n] == 0)
        target = self._explore
        path = plan(g, lambda c: abs(c[0] - target[0]) + abs(c[1] - target[1]) <= 1)
        if path is None:
            self._explore = None
            return self._wander(g)
        if not path:
            self._explore = None
            return self._wander(g)
        return step_along(g, path)

    def _wander(self, g: Game) -> int | None:
        free = [d for d in DIRS if _inside(np.add(g.pos, d), g.mem.shape)
                and int(g.mem[tuple(np.add(g.pos, d))]) in WALKABLE
                and not g.blocked(tuple(int(v) for v in np.add(g.pos, d)))]
        if not free:
            return None
        return MOVES[free[self.rng.integers(len(free))]]

    def go_and(self, g: Game, is_target: Callable[[tuple[int, int]], bool], action: int,
               cells=None) -> int | None:
        """Stand next to the nearest target cell, face it, ``action``.

        ``cells``: every cell that can be a target (``is_target`` still
        filters them). Same result, but the planner tests set membership
        instead of four neighbours per cell, and skips the search when no
        target is known (a full-map Dijkstra per step otherwise)."""
        for n in _neighbours((int(g.pos[0]), int(g.pos[1]))):
            if _inside(n, g.mem.shape) and is_target(n):
                return face_and(g, n, action)
        if cells is None:
            path = plan(g, lambda c: any(_inside(n, g.mem.shape) and is_target(n)
                                         for n in _neighbours(c)))
        else:
            stand = {n for t in cells if is_target(t) for n in _neighbours(t)}
            path = plan(g, stand.__contains__) if stand else None
        if path:
            return step_along(g, path)
        return self.explore(g)


def _has(g: Game, needs: dict[str, int]) -> bool:
    return all(g.inv[k] >= v for k, v in needs.items())


class Collect(Worker):
    """``do`` on a material tile: tree, water, stone, coal, iron, grass."""
    material = ''

    def __init__(self, material: str, budget: int | None = None, seed: int = 0):
        self.material = material
        self.name = f'collect_{next(iter(constants.collect[material]["receive"]))}'
        self.needs = dict(constants.collect[material]['require'])
        super().__init__(budget, seed)

    def ready(self, g):
        return _has(g, self.needs)

    def policy(self, g):
        m = MAT[self.material]
        return self.go_and(g, lambda c: g.mem[c] == m and not g.blocked(c), A['do'],
                           cells=map(tuple, np.argwhere(g.mem == m).tolist()))


class Hunt(Worker):
    """Face a creature and hit it until the counter rises."""

    def __init__(self, name: str, creature: str, budget: int | None = None, seed: int = 0):
        self.name, self.creature = name, creature
        super().__init__(budget, seed)

    def policy(self, g):
        kind = OBJ[self.creature]
        return self.go_and(g, lambda c: g.objects.get(c) == kind, A['do'], cells=list(g.objects))

    def explore(self, g):
        # Creatures move: re-pick the frontier often so we keep scanning.
        if g.t % 20 == 0:
            self._explore = None
        a = super().explore(g)
        # Walled in with everything reachable explored: creatures still come
        # to us, so hold position (hitting whatever is ahead) instead of quitting.
        return A['do'] if a is None else a


class Place(Worker):
    """Place a table, furnace or plant on the tile ahead."""

    def __init__(self, item: str, budget: int | None = None, seed: int = 0):
        self.item = item
        self.name = f'place_{item}'
        self.own = (self.name,)
        info = constants.place[item]
        self.needs = dict(info['uses'])
        self.where = frozenset(MAT[m] for m in info['where'])
        super().__init__(budget, seed)

    def ready(self, g):
        return _has(g, self.needs)

    def _ok(self, g, xy):
        return _inside(xy, g.mem.shape) and int(g.mem[xy]) in self.where and not g.blocked(xy)

    def policy(self, g):
        if self._ok(g, g.ahead()):
            return A[self.name]
        # Step onto a free neighbour so the tile beyond it is ahead; prefer
        # directions where that tile is placeable.
        p = (int(g.pos[0]), int(g.pos[1]))
        steps = [d for d in DIRS if self._ok(g, (p[0] + d[0], p[1] + d[1]))
                 and int(g.mem[p[0] + d[0], p[1] + d[1]]) in WALKABLE]
        good = [d for d in steps if self._ok(g, (p[0] + 2 * d[0], p[1] + 2 * d[1]))]
        pick = good or steps
        if pick:
            return MOVES[pick[self.rng.integers(len(pick))]]
        return self.go_and(g, lambda c: self._ok(g, c), A[self.name])  # walk to open ground


class Make(Worker):
    """Craft at a table: stand within one cell (8-neighbourhood) of it."""

    def __init__(self, item: str, budget: int | None = None, seed: int = 0):
        self.item = item
        self.name = f'make_{item}'
        self.own = (self.name,)
        info = constants.make[item]
        self.needs = dict(info['uses'])
        self.near = [MAT[m] for m in info['nearby']]
        super().__init__(budget, seed)

    def ready(self, g):
        return _has(g, self.needs) and all((g.mem == m).any() for m in self.near)

    def _at(self, g, c):
        x, y = c
        if x < 1 or y < 1:
            # World.nearby slices [x-1:x+2]; at x=0 or y=0 that starts at -1 and
            # comes back empty, so the env never sees a table from the top/left edge.
            return False
        box = g.mem[x - 1:x + 2, y - 1:y + 2]
        return all((box == m).any() for m in self.near)

    def policy(self, g):
        p = (int(g.pos[0]), int(g.pos[1]))
        if self._at(g, p):
            return A[self.name]
        path = plan(g, lambda c: self._at(g, c))
        return step_along(g, path) if path else None


class WakeUp(Worker):
    """Sleep until energy is full; the env then counts ``wake_up``.

    A sleeping player takes 7 damage per zombie hit and cannot react until
    hurt, so before lying down: deal with threats in view (hit a zombie,
    step away from a skeleton), then walk to a nearby dead end, a cell with
    at most one walkable neighbour and no tunnel floor close by, because
    zombies chase greedily and rarely find the one way in.
    """
    name = 'wake_up'
    own = ('sleep',)
    budget = 300
    search = 30  # max path length to a sleeping spot

    def start(self, g):
        reason = super().start(g)
        self._spot = None
        # Can only fall asleep with energy below max; once asleep, keep going.
        if reason is None and g.inv['energy'] >= constants.items['energy']['max']:
            return 'precondition'
        return reason

    def ready(self, g):
        return True

    def _exposure(self, g, c) -> int:
        open_ = sum(1 for n in _neighbours(c)
                    if _inside(n, g.mem.shape) and int(g.mem[n]) in WALKABLE | {0})
        x, y = c
        box = g.mem[max(x - 3, 0):x + 4, max(y - 3, 0):y + 4]
        return open_ + 2 * int((box == MAT['path']).any())

    def policy(self, g):
        if g.sleeping:
            return A['sleep']
        p = (int(g.pos[0]), int(g.pos[1]))
        near = {xy: k for xy, k in g.objects.items()
                if abs(xy[0] - p[0]) + abs(xy[1] - p[1]) <= 6}
        zombies = [xy for xy, k in near.items() if k == OBJ['zombie']]
        if zombies:
            self._spot = None
            return self.go_and(g, lambda c: g.objects.get(c) == OBJ['zombie'], A['do'],
                               cells=list(g.objects))
        skel = [xy for xy, k in near.items() if k == OBJ['skeleton']]
        if skel:
            self._spot = None
            free = [d for d in DIRS if _inside((p[0] + d[0], p[1] + d[1]), g.mem.shape)
                    and int(g.mem[p[0] + d[0], p[1] + d[1]]) in WALKABLE
                    and not g.blocked((p[0] + d[0], p[1] + d[1]))]
            if free:
                far = max(free, key=lambda d: min(abs(p[0] + d[0] - s[0]) + abs(p[1] + d[1] - s[1])
                                                  for s in skel))
                return MOVES[far]
        if self._spot is None:
            self._spot = p
            for level in range(1, self._exposure(g, p)):
                path = plan(g, lambda c: self._exposure(g, c) <= level, dig=False)
                if path and len(path) <= self.search:
                    self._spot = path[-1]
                    break
        if self._spot != p:
            path = plan(g, lambda c: c == self._spot, dig=False)
            if path:
                return step_along(g, path)
            self._spot = p
        return A['sleep']


def make_workers(seed: int = 0) -> dict[str, Worker]:
    """All 16 workers, keyed by achievement name."""
    ws: list[Worker] = [
        Collect('tree', seed=seed), Collect('grass', seed=seed), Collect('water', seed=seed),
        Collect('stone', seed=seed), Collect('coal', budget=500, seed=seed),
        Collect('iron', budget=1000, seed=seed),
        Place('table', budget=50, seed=seed), Place('furnace', budget=50, seed=seed),
        Place('plant', budget=100, seed=seed),
        Make('wood_pickaxe', budget=100, seed=seed), Make('wood_sword', budget=100, seed=seed),
        Make('stone_pickaxe', budget=100, seed=seed),
        Hunt('eat_cow', 'cow', seed=seed),
        Hunt('defeat_zombie', 'zombie', budget=1000, seed=seed),
        Hunt('defeat_skeleton', 'skeleton', budget=1500, seed=seed),
        WakeUp(seed=seed),
    ]
    return {w.name: w for w in ws}


def run(g: Game, w: Worker, hook: Callable[[Game], None] | None = None) -> tuple[str, int]:
    """Run ``w`` to termination. ``hook`` is called after every step."""
    reason = w.start(g)
    if reason:
        return reason, 0
    t0 = g.t
    while True:
        s = w.status(g)
        if s:
            return s, g.t - t0
        a = w.act(g)
        if a is None:
            return 'stuck', g.t - t0
        g.step(a)
        if hook:
            hook(g)


# -- evaluation fixture ------------------------------------------------------
# A worker is judged from a fresh world where its preconditions hold: give the
# items it needs (and, for make_*, a table near spawn), then hold food, drink
# and energy (except in wake_up) at max, because survival is the manager's job.

GIVE = {
    'collect_stone': dict(wood_pickaxe=1),
    'collect_coal': dict(wood_pickaxe=1),
    'collect_iron': dict(wood_pickaxe=1, stone_pickaxe=1),
    'place_table': dict(wood=constants.place['table']['uses']['wood']),
    'place_furnace': dict(stone=constants.place['furnace']['uses']['stone']),
    'place_plant': dict(sapling=1),
    'make_wood_pickaxe': dict(wood=1),
    'make_wood_sword': dict(wood=1),
    'make_stone_pickaxe': dict(wood=1, stone=1),
    'defeat_skeleton': dict(wood_pickaxe=1),  # skeletons live in tunnels behind stone
    'wake_up': dict(energy=3),
}
NEEDS_TABLE = {'make_wood_pickaxe', 'make_wood_sword', 'make_stone_pickaxe'}


def _put_table(env) -> None:
    px, py = env._player.pos
    world = env._world
    for r in (2, 3, 4, 5):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                pos = (px + dx, py + dy)
                mat, obj = world[pos]
                if mat in ('grass', 'sand', 'path') and obj is None:
                    world[pos] = 'table'
                    return
    raise RuntimeError('no room for a table')


def fixture(g: Game, name: str) -> None:
    """Edit the freshly reset world so worker ``name`` can start."""
    for k, v in GIVE.get(name, {}).items():
        g.env._player.inventory[k] = v
    if name in NEEDS_TABLE:
        _put_table(g.env)
    g.refresh()


def hold_vitals(name: str) -> Callable[[Game], None]:
    """Step hook keeping food and drink (and energy, except in wake_up) at max."""
    keep = ['food', 'drink'] + ([] if name == 'wake_up' else ['energy'])

    def hook(g: Game) -> None:
        for k in keep:
            g.env._player.inventory[k] = 9
            g.env._player._hunger = g.env._player._thirst = 0
        if name != 'wake_up':
            g.env._player._fatigue = 0
    return hook
