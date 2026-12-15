# Skills generated from features (#20, 2026-12-14)

**Question.** Every agent so far used 16 skills taken from the game's
achievement list, each with a hand-written success test, start condition and
set of allowed buttons, and workers trained from start states made by the
hand-written manager. What is left when all of that is replaced by skills
generated mechanically from what the agent observes?

**Answer: 59% of the score.** The generated agent averages 5.2 achievements per
life, against 8.9 for the hand-picked one at the same 4.9M training steps, and
2.5 for a random agent. It learns the easy half of the game and none of the
half that needs a pickaxe. The rules were posted on
[#20](https://github.com/spinworks-tech/crafter-oak/issues/20) before the runs.

![Score per round against the hand-picked skills, and which achievements are reached](../../docs/media/charts/discovery.png)

## Method

- **33 candidate skills** (`crafteroak/discovery.py`). One per inventory entry,
  "make this count go up" (16, including health, food, drink, energy, and
  entries that cannot rise in this game). One per kind of thing the agent can
  face, "make the tile in front of me become this" (17).
- **Nothing per skill is hand-written.** No start condition, all 13 buttons,
  one budget of 200 steps.
- **Four rounds**, with no hand-written manager anywhere
  (`learning/discovery/run.py`). In each round every skill's worker trains with
  PPO for 34k steps (reward 1 on its own success), then a fresh PPO manager with
  imagined lives (#18) trains for 100k steps over all 33 workers, rewarded for
  new achievements only. The states where that manager started skills become
  the next round's worker start states.
- **Comparison.** The round-4 agent against the hand-picked agent of #18 (PPO
  manager with imagined lives over the 16 scratch workers), same 3 seeds, 40
  evaluation lives each, same total of 4.9M env steps.

```sh
runs/discovery/run.sh
.venv/bin/python learning/discovery/analyse.py > learning/discovery/results.md
```

## Results

| | env steps | mean achievements per life | per seed |
|---|---|---|---|
| generated skills, round 1 | 1.2M | 4.6 | 4.4 / 4.5 / 4.9 |
| round 2 | 2.4M | 4.4 | 4.3 / 4.5 / 4.4 |
| round 3 | 3.7M | 5.0 | 5.8 / 4.9 / 4.2 |
| round 4 | 4.9M | 5.2 | 5.5 / 5.2 / 5.0 |
| hand-picked skills (#18) | 4.9M | 8.9 | 8.5 / 9.5 / 8.7 |
| random agent (dataset) | | 2.5 | |

Verdicts by the rules (95% bootstrap intervals):

- **Generated minus hand-picked: −3.7 [−4.6, −2.7]. They fall short**, keeping
  59% of the score.
- **Generated minus random: +2.8 [+2.3, +3.3]. They learn something.**

For reference, DQN averages 6.7 and adults 5.8 per life, so this agent is below
both.

## What it learned and what it did not

Full tables: [results.md](results.md).

- **The shallow skills come out well.** Raising the wood, sapling and energy
  counts and facing a plant, a tree, water or a table succeed 75-96% of the
  time when the manager calls them. Wood, sapling, plant, table and waking up
  are reached about as often as with hand-picked skills.
- **The chain breaks at the first tool.** The wood pickaxe is made in 15% of
  lives (hand-picked: 78%) and the sword in 26% (82%). Their workers succeed in
  12-42% and 8-26% of training episodes.
- **Nothing behind the pickaxe is learned.** Stone is collected in 2% of lives
  (71%), and no furnace or stone pickaxe is ever made. A worker for "more
  stone" only gets a reward from a start state where the agent already holds a
  pickaxe, and the managers of the earlier rounds rarely produce one.
- **Drinking is mostly lost** (30% against 86%). The "more drink" worker
  succeeds in training but the manager calls it in 0.4% of its choices.
- **The manager gets few decisions.** It makes 7.7 choices per life, where the
  hand-picked one makes about 19. A failed skill runs for 200 steps, most of a
  life.
- **It spends about 7% of its choices on skills that never succeed**
  (diamond, iron, iron sword).
- **More rounds helped little:** 4.6 after the first, 5.2 after the fourth.

## What this does not show

The design does not separate the cost of the generated skill set from the cost
of losing start conditions, button restrictions and the hand-written manager's
start states (#12 showed start states alone moved the hand-picked agent from 7
to 10). The 200-step budget, the four rounds and the manager's observation are
still hand-chosen, and the features come from the game's symbolic state.

# Can the option model stand in for start conditions? (#21, 2026-12-14)

**Answer: it removes most of the wasted steps, and the score barely moves.**
A skill was vetoed wherever the agent's option model gave it less than a 20%
chance of success. Workers are those of #20, unchanged. Rules:
[#21](https://github.com/spinworks-tech/crafter-oak/issues/21).

| arm (3 seeds × 40 lives) | mean achievements per life | choices per life | steps spent in failed skills |
|---|---|---|---|
| no veto (the #20 agent) | 5.1 | 7.3 | 58% |
| veto at evaluation only | 4.9 | 13.0 | 24% |
| veto and a manager retrained with it (100k steps) | 5.7 | 16.9 | 35% |
| hand-picked skills (#18) | 8.9 | 19.1 | |

- **Retrained with the veto minus no veto: +0.6 [−0.1, +1.2]. By the rule the
  veto does not help.** It closes 15% of the gap to the hand-picked agent.
- **Veto at evaluation only: −0.2 [−0.8, +0.4].** Thresholds of 0.05 and 0.5
  give 4.9 and 5.1.
- **What changed.** The manager gets more than twice as many choices, and the
  share of steps lost in failed skills falls from 58% to 24-35%. With the
  retrained manager drinking recovers (28% → 68% of lives) and the wood
  pickaxe is made more often (18% → 28%).
- **What did not.** Stone stays at 5% of lives, and no furnace or stone pickaxe
  is made. The freed steps go mostly to cheap skills that add no achievement:
  "face grass" takes 21% of the retrained manager's choices.

So wasted failures were real but were not what holds the generated skills
back. What remains of the three candidate causes in #20 is the workers
themselves: the skills behind the first tool are never learned, because their
workers almost never start from a state that contains the tool.

Full tables: [results_veto.md](results_veto.md). Run with
`runs/discovery/veto.sh`, then `learning/discovery/analyse_veto.py`.

# Do balanced start states teach the deep skills? (#22, 2026-12-15)

**Answer: the workers learn them, the agent does not use them, and the score
does not move.** Everything is #20 except where workers start. Each saved
state is labelled by which items the agent holds; up to 64 states are kept per
label across rounds; half of a worker's starts pick a label at random, then a
state with it. A state holding a pickaxe is then practised from as often as an
empty-handed one, and no skill is told which item it needs. Rules:
[#22](https://github.com/spinworks-tech/crafter-oak/issues/22).

![Worker training success and achievements reached, balanced against uniform starts](../../docs/media/charts/balanced.png)

| after round | balanced starts | start states as met (#20) |
|---|---|---|
| 1 | 4.3 | 4.6 |
| 2 | 4.6 | 4.4 |
| 3 | 4.7 | 5.0 |
| 4 | 5.0 | 5.2 |

- **Balanced minus #20: −0.2 [−0.9, +0.5] achievements per life. By the rule
  balanced starts do not help.**
- **Stone is collected in 6% of lives against 2%: +4 points [−3, +12].** Not
  clearly more, so the second rule fails too.
- **The workers did learn.** In training, "more stone" succeeds in 37% of
  attempts (46 / 28 / 38% by seed) against 3% in #20, rising every round from
  0%. "Face furnace" goes from 0% to 13%, "more coal" from 0% to 7%, "more
  stone pickaxe" from 0% to 3%. Half of these attempts start from a balanced
  state, so the figure says the skill works *when the agent holds a pickaxe*,
  not from anywhere.
- **The manager never calls it.** In 120 evaluation lives the manager chose
  "more stone" 0 times. A fresh manager is trained for 100k steps each round,
  and from the states it actually reaches (a wood pickaxe in 20% of lives) the
  skill almost never pays within that budget.
- **Cost.** Shallow skills got slightly worse (drinking 60-77% in training
  against 74-88%), choices per life fell from 7.7 to 5.3, and 70% of steps are
  spent in skills that fail (58% for the #20 agent).
- **Labels.** 26 to 35 labels per seed, 22 to 31 of them holding a tool; 42 to
  70 saved states hold stone. 9 to 16 of the tool labels have fewer than 8
  states, the weak spot named before the run: such a label gets a full share
  of starts from a handful of states.

So the worker was one bottleneck and it can be removed, but removing it alone
changes nothing: a skill that works only after another skill has succeeded is
invisible to a manager that is retrained from nothing for 100k steps. The
order of skills has to be found by the manager, and its training (not the
workers') is now the limit.

Full tables: [results_balanced.md](results_balanced.md). Run with
`runs/discovery_bal/run.sh` (`run.py --balanced`), then
`learning/discovery/analyse_balanced.py`.
