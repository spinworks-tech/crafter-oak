# 3. Scripted OaK: the ceiling of the option set

*2026-12-08 · issues [#1](https://github.com/spinworks-tech/crafter-oak/issues/1),
[#2](https://github.com/spinworks-tech/crafter-oak/issues/2) ·
[← groundwork](02-groundwork.md) · [learned workers →](04-learned-workers.md)*

Before anything is learned, this chapter sets the reference point for Q1:
how far the options structure gets when both levels are written by hand with
full knowledge of the game's rules.

## Sixteen workers (#1)

[`crafteroak/workers.py`](../../crafteroak/workers.py) implements one
option per reachable achievement. Each terminates when its own achievement
counter rises, or gives up when the player dies, its step budget runs out,
a required item is missing, or nothing useful is reachable. A crafting
button can be pressed only by the option for that item, and no option may
idle (`noop`). Each worker plans on a map it remembers from the 9×7 view,
not on the game's full internal map, so it knows only what a player has
seen.

Each worker was first tested alone, starting with the items it needs and
with food, drink and energy kept full (keeping them full is the manager's
job). All 16 succeed in at least 100 of 120 runs; the weakest are
`defeat_zombie` (100) and `wake_up` (102). Two observations from this stage
shaped the design:

- **Sleep placement is a manager-level decision.** A sleeping player takes
  7 damage per zombie hit and wakes only when hurt. Sleeping in place
  killed 3 of 5 in a first check; walking to a dead end first raised
  success to about 85%. Without `place_stone` the agent cannot wall itself
  in, so when and where to sleep cannot be decided inside the option.
- Zombies are scarce by day, so `defeat_zombie` often means waiting for
  night (a quarter of its successes take more than 317 steps, and 12 of 120
  runs exhaust their budget).

## The tech-tree manager (#2)

[`crafteroak/manager.py`](../../crafteroak/manager.py) walks the tech tree
in dependency order, refills vitals early, fights zombies that approach,
and sleeps once per day. One design constraint was found early: choosing a
goal and interrupting one must follow a single rule. With two separate
rules, two urgent needs (say food and drink) interrupted each other
indefinitely, and half of the first test episodes starved.

## The first benchmark result (Q1)

| agent | achievements per life, median [q1, q3] |
|---|---|
| **scripted OaK** | **16 [15, 16]** — all 16 in 87/120 episodes |
| DQN extrinsic, final checkpoint | 7 [6, 8] |
| adults, per life / per session | 5 [4, 7] / 12 [11, 14] |
| children | 4 [2, 6] / 10 [8, 11] |
| random | 3 [1, 3] |

![Scripted OaK unlocking all 16](../media/scripted_oak_16.gif)

*Clip: one median-length scripted-OaK life, start to finish. The title
counts unlocks (`N/22`); the caption line names each new achievement.
The phases are visible in order: wood and tools, stone, furnace, night
fights, then the coal and iron tunnels.*

The ceiling is the option set, not the manager: the agent reaches 16 of
the 17 achievements this environment allows (`eat_plant` has no worker),
with a median episode of 598 steps. Remaining deaths are mostly skeleton
arrows in tunnels during the last goals.

## Behavioural comparison

On the chapter 2 measures, scripted OaK is not human-like. It matches
adults on entropy (4.95) and has twice their empowerment (570), but its
information gain is at the DQN level (0.16, against 0.41 for humans): it
does things the same way each time and rarely tries anything whose outcome
it does not know. Its opening is the single most common adult one (wood,
table, pickaxe), but it plays it every time, whereas adults vary, so its
opening distance is large (TV 0.82, against 0.31 between two halves of the
adults). It never idles, spends 20% of its steps asleep, and dies to arrows
where humans die fighting zombies.

This row must be read as an upper reference, not as a learning result: the
workers were given the game's rules, and the humans had no instructions.

Two defects in the environment were also found at this stage and affect all
later runs: crafting silently fails on the map's top and left edges, and
runs with the same random seed differ between processes.

The next chapter removes the hand-written knowledge from one level. Can the
workers be learned, and does human data help?
[Chapter 4](04-learned-workers.md).
