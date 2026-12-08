# Scripted achievement workers (#1)

One option per achievement simple-crafter can produce, in
[`crafteroak/workers.py`](../../crafteroak/workers.py). This folder holds the
evaluation (`eval_workers.py`) and its raw output (`results.json`).

## What a worker is

| piece | rule |
|---|---|
| termination | success when the worker's own counter in `achievements` rises |
| failure exits | `dead`, `budget`, `precondition` (item or table missing at start or lost), `stuck` (nothing reachable to go to or explore), `episode_end` |
| action mask | `move_*` and `do` everywhere; `place_*`/`make_*` only in their own worker; `sleep` only in `wake_up`; `noop` nowhere (asserted on every action) |
| state | what the 9×7 local view has shown so far (`Game.mem`), creatures currently in view, inventory, facing. Not the env's global semantic map |
| policy | Dijkstra on the remembered map to a cell next to the nearest target, face it, act. Unknown cells are impassable; with nothing known, go to the nearest unexplored edge. With a pickaxe, stone/coal (and iron with a stone pickaxe) cost one extra `do`, so workers tunnel |

Kinds: `Collect` (tree, grass→sapling, water, stone, coal, iron), `Place`
(table, furnace, plant: step until a placeable tile is ahead), `Make` (stand
within the 3×3 around a table), `Hunt` (cow, zombie, skeleton: chase and hit),
`WakeUp` (fight or step away from threats in view, walk up to 30 steps to the
least exposed cell, preferring a dead end away from tunnel floor, then sleep).

## Evaluation

```
.venv/bin/python learning/workers/eval_workers.py --episodes 40 --seeds 0 1 2
```

Each episode is a fresh world (`crafter.Env(seed)`, reset 40 times). The
fixture gives what the worker needs and nothing else: the pickaxe for
stone/coal/iron (plus a wood pickaxe for iron and skeletons, to tunnel), the
wood/stone/sapling a place or make costs, a table 2–5 cells from spawn for
`make_*`, energy 3 for `wake_up`. Food, drink and energy (except in
`wake_up`) are held at max after every step, because keeping the player fed
is the manager's job (#2). Health is never touched.

## Results (2026-12-08, 40 episodes × 3 seeds)

| worker | budget | success (seed 0 / 1 / 2) | all | steps to success, median [q1, q3] | failures |
|---|---|---|---|---|---|
| collect_wood | 300 | 100% / 100% / 100% | 120/120 | 6 [5, 7] | - |
| collect_sapling | 300 | 100% / 100% / 100% | 120/120 | 8 [4, 14] | - |
| collect_drink | 300 | 100% / 100% / 100% | 120/120 | 19 [10, 24] | - |
| collect_stone | 300 | 100% / 100% / 100% | 120/120 | 14 [10, 31] | - |
| collect_coal | 500 | 100% / 98% / 95% | 117/120 | 27 [17, 48] | dead 3 |
| collect_iron | 1000 | 100% / 98% / 85% | 113/120 | 64 [26, 119] | dead 7 |
| place_table | 50 | 100% / 100% / 100% | 120/120 | 1 [1, 1] | - |
| place_furnace | 50 | 100% / 100% / 100% | 120/120 | 1 [1, 1] | - |
| place_plant | 100 | 100% / 100% / 100% | 120/120 | 1 [1, 1] | - |
| make_wood_pickaxe | 100 | 100% / 100% / 100% | 120/120 | 3 [3, 3] | - |
| make_wood_sword | 100 | 100% / 100% / 100% | 120/120 | 3 [3, 3] | - |
| make_stone_pickaxe | 100 | 100% / 100% / 100% | 120/120 | 3 [3, 3] | - |
| eat_cow | 300 | 100% / 100% / 100% | 120/120 | 14 [10, 20] | - |
| defeat_zombie | 1000 | 82% / 88% / 80% | 100/120 | 36 [22, 317] | budget 12, dead 8 |
| defeat_skeleton | 1500 | 100% / 98% / 90% | 115/120 | 56 [32, 97] | dead 5 |
| wake_up | 300 | 90% / 82% / 82% | 102/120 | 72 [70, 74] | dead 18 |

Measured before three small worker fixes made during #2 (crafting refused on
the map's top/left edge, where the env cannot see a table; cells under arrows
left unknown; a bounds check in `WakeUp`). Each only removes a failure case.

## Failure modes

- **`wake_up` deaths (18/120).** A sleeping player takes 7 per zombie hit and
  only wakes when hurt; at 2 HP it loses the fight that follows. Sleeping
  wherever energy ran out gave 2/5 in a first check; walking to a dead end
  first brought it to 82–85%. The rest are episodes with no sheltered cell
  within 30 steps. Choosing *when* and *where* to sleep (by day, near cover)
  is a manager decision for #2. The real fix, walling yourself in, needs
  `place_stone`, which this env removes.
- **`defeat_zombie` budget (12/120).** Zombies are scarce by day (the spawn
  target is ~0 at full daylight); the long q3 (317 steps) is waiting for
  night. Walled-in hunters hold position and hit what is ahead instead of
  quitting, which turned 4 `stuck` exits into `budget`.
- **Cave deaths (coal, iron, skeleton: 3–7/120).** Skeleton arrows and
  zombies at tunnel mouths while digging. Lava is never planned onto.
- **Fixture caveat.** Vitals are held, so these rates are upper bounds on
  what the same workers will do inside a full episode, where the manager has
  to interleave `eat_cow`/`collect_drink`/`wake_up`.
