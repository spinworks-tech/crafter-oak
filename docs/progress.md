# Progress

Newest first. One entry per finished piece of work: what was built, the
numbers it produced, and what it leaves for the next step. Full tables and
failure analysis live with the run in `learning/`; this page is the summary.

## 2026-12-08 — Scripted achievement workers ([#1](https://github.com/spinworks-tech/crafter-oak/issues/1))

**Built.** [`crafteroak/workers.py`](../crafteroak/workers.py): 16 options, one
per achievement the env can produce. Each terminates when its own achievement
counter rises, or exits on `dead`, `budget`, `precondition`, `stuck` or
`episode_end`. Masks: `place_*`/`make_*` only in their own option, `sleep`
only in `wake_up`, `noop` nowhere. The scripted policy plans on the map
remembered from the 9×7 local view, not the global semantic map, so it sees
what a human sees; it explores the nearest unknown edge when nothing useful
is known and tunnels through stone once it has a pickaxe.

**Evaluated.** Each worker from a fresh world where its preconditions hold,
40 episodes × 3 seeds, food/drink/energy held at max (survival is the
manager's job). Details: [`learning/workers/`](../learning/workers/README.md).

| worker | success / 120 | median steps |
|---|---|---|
| collect_wood, collect_sapling, collect_drink, collect_stone | 120 | 6 / 8 / 19 / 14 |
| place_table, place_furnace, place_plant | 120 | 1 |
| make_wood_pickaxe, make_wood_sword, make_stone_pickaxe | 120 | 3 |
| eat_cow | 120 | 14 |
| collect_coal | 117 | 27 |
| defeat_skeleton | 115 | 56 |
| collect_iron | 113 | 64 |
| wake_up | 102 | 72 |
| defeat_zombie | 100 | 36 |

**Learned.**

- Sleeping is the dangerous option: a sleeping player takes 7 per zombie hit
  and only wakes when hurt. Sleeping where energy ran out killed 3 of 5 in a
  first check; walking to a dead end first raised success to ~85%. Without
  `place_stone` there is no way to wall in, so when and where to sleep has to
  be a manager decision.
- Zombies are scarce by day, so `defeat_zombie` is mostly waiting for night
  (q3 of 317 steps; 12/120 run out of budget).
- Rates are upper bounds for full episodes, since vitals were held.

**Next.** [#2](https://github.com/spinworks-tech/crafter-oak/issues/2): scripted
tech-tree manager over these workers, with survival preemption, and the first
OaK row of the Q1 table.

## 2026-12-04 — Dataset loader and summary

Loader, unlock segmentation, stock→env action remap and the dataset tables
in the [README](../README.md#the-dataset). No agent yet.
