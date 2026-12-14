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
