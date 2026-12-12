# 3. Scripted OaK: the ceiling of the option set

*2026-12-08 · issues [#1](https://github.com/spinworks-tech/crafter-oak/issues/1),
[#2](https://github.com/spinworks-tech/crafter-oak/issues/2) ·
[← groundwork](02-groundwork.md) · [learned workers →](04-learned-workers.md)*

Before any learning, this chapter establishes the reference point: the
score of the options structure with full game knowledge, both levels
hand-written.

## Sixteen workers (#1)

[`crafteroak/workers.py`](../../crafteroak/workers.py) implements one
option per reachable achievement. Each terminates when its own achievement
counter rises, or exits on dead, budget, precondition or stuck. Crafting
actions are masked everywhere except in their own option; `noop` is masked
everywhere. The policy plans on a map remembered from the 9×7 view, not on
the global semantic map, so its information is limited to what a human
player sees.

Evaluated in isolation with vitals held (survival is the manager's
responsibility), 14 of 16 workers succeed in at least 100 of 120 runs; the
weakest are `wake_up` (102) and `defeat_zombie` (100). Two observations
from this stage shaped the later design:

- **Sleep placement is a manager-level decision.** A sleeping player takes
  7 damage per zombie hit and wakes only when hurt. Sleeping in place
  killed 3 of 5 in a first check; walking to a dead end first raised
  success to about 85%. Without `place_stone` the agent cannot wall itself
  in, so when and where to sleep cannot be decided inside the option.
- Zombies are scarce by day, so `defeat_zombie` consists mostly of waiting
  for night (q3 at 317 steps; 12 of 120 runs exhaust their budget).

## The tech-tree manager (#2)

[`crafteroak/manager.py`](../../crafteroak/manager.py) walks the tech tree
in dependency order, refills vitals early, fights zombies that approach,
and sleeps once per day. A design constraint found early: goal selection
and preemption must be a single rule. With two separate rules, two low
vitals interrupt each other indefinitely; half of the first test episodes
starved this way.

## The first Q1 row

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

On the chapter 2 measures, scripted OaK is not human-like. It has
adult-level entropy (4.95) and twice adult empowerment (570), but
information gain at the DQN level (0.16, against 0.41 for humans): it does
not try actions whose outcome it already knows, and such actions are what
the score rewards in humans. Its unlock opening is closer to the adult
average than adults are to each other (TV 0.55 vs 0.62), because it plays
the modal human opening every time; a population that varies, as humans
do, scores worse on such a measure than a fixed policy. The rest of its
profile is far from human: 0% idle, 20% asleep, and it dies to arrows
rather than zombies.

Two caveats apply. The workers encode the game's rules while the humans
had no instructions, so this row is an upper reference, not a learning
result. Two environment defects were also found at this stage: crafting
silently fails on the map's top and left edges (`World.nearby` slices from
−1), and runs of the same seed differ across processes.

The next chapter removes the game knowledge at the worker level: can the
workers be learned, and does human data help?
[Chapter 4](04-learned-workers.md).
