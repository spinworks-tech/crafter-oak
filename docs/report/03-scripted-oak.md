# 3. Scripted OaK: the ceiling of the option set

*2026-12-08 · issues [#1](https://github.com/spinworks-tech/crafter-oak/issues/1),
[#2](https://github.com/spinworks-tech/crafter-oak/issues/2) ·
[← groundwork](02-groundwork.md) · [learned workers →](04-learned-workers.md)*

Before learning anything, establish the ceiling: what do options plus full
game knowledge buy? Both levels hand-written.

## Sixteen workers (#1)

[`crafteroak/workers.py`](../../crafteroak/workers.py): one option per
reachable achievement. Each terminates when its own achievement counter
rises, or exits on dead / budget / precondition / stuck. Crafting actions are
masked everywhere except their own option; `noop` is masked everywhere. The
policy plans on a map *remembered from the 9×7 view* — it sees only what a
human sees, no global-map cheating.

Evaluated in isolation with vitals held (survival is the manager's job), 14
of 16 workers succeed in 100+ of 120 runs; the hardest are `wake_up` (102)
and `defeat_zombie` (100). Lessons that shaped everything after:

- **Sleeping is the dangerous option.** A sleeping player takes 7 damage per
  zombie hit and wakes only when hurt. Sleeping on the spot killed 3 of 5;
  walking to a dead end first raised success to ~85%. With no `place_stone`
  you cannot wall yourself in, so *when and where* to sleep is a manager
  decision, not a worker one.
- Zombies are scarce by day, so `defeat_zombie` is mostly waiting for night.

## The tech-tree manager (#2)

[`crafteroak/manager.py`](../../crafteroak/manager.py) walks the tech tree in
dependency order, refills vitals early, fights zombies that come close, and
sleeps once by day. The key design lesson: **choosing and preempting must be
one rule** — with two rules, two low vitals interrupt each other forever, and
half the first test episodes starved exactly that way.

## The first Q1 row

| agent | achievements per life, median [q1, q3] |
|---|---|
| **scripted OaK** | **16 [15, 16]** — all 16 in 87/120 episodes |
| DQN extrinsic, final checkpoint | 7 [6, 8] |
| adults, per life / per session | 5 [4, 7] / 12 [11, 14] |
| children | 4 [2, 6] / 10 [8, 11] |
| random | 3 [1, 3] |

![Scripted OaK unlocking all 16](../media/scripted_oak_16.gif)

*How to read this clip: one median-length scripted-OaK life, start to
finish. The title counts unlocks (`N/22`); the yellow line names each new
achievement as it lands. Watch the phases: wood and tools in the first
seconds, then stone, then the furnace, then the night fights and the coal
and iron tunnels — the tech tree walked in dependency order.*

The ceiling is the option set, not the manager: 16 of the 17 achievements
this env allows (`eat_plant` has no worker), median episode 598 steps.
Remaining deaths are mostly skeleton arrows in tunnels while chasing the last
goal.

## How human does it look? Not very.

On the exploration metrics (chapter 2's ruler), scripted OaK has adult-level
entropy (4.95) and *twice* adult empowerment (570) — but information gain at
the DQN level (0.16, humans 0.41). It never tries an action it knows does
nothing, and trying such actions is precisely what that score rewards in
humans. Its unlock *opening* is more adult than adults are to each other
(TV 0.55 vs 0.62), because it plays the modal human opening every time —
a first warning that "closest to the human average" and "human-like" are not
the same thing. Nothing else in its profile looks human: 0% idle, 20% asleep,
and it dies to arrows, not zombies.

Two caveats stated up front: the workers encode the rules while humans had no
instructions, so this row is an upper reference, not a learning result; and
the env itself bit us twice (crafting silently fails on the map's top/left
edge; same-seed runs differ across processes).

Now take the game knowledge away: can the workers be *learned*, and does
human data help? [Chapter 4](04-learned-workers.md).
