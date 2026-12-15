# 5. The manager: human order as prior, and learning it from reward

*2026-12-10 · issues [#7](https://github.com/spinworks-tech/crafter-oak/issues/7),
[#8](https://github.com/spinworks-tech/crafter-oak/issues/8),
[#15](https://github.com/spinworks-tech/crafter-oak/issues/15) ·
[← learned workers](04-learned-workers.md) · [children vs adults →](06-children-vs-adults.md)*

Chapter 4 changed the workers and kept the manager. This chapter does the
reverse: the manager changes, over the **hand-written workers**, in three
experiments, and the last section then puts a learned manager over the learned
workers.

1. use the order in which humans do things as a fixed rule (#7);
2. learn the manager from reward alone (#8);
3. start that learning from the human choices (#15).

## The human order as a fixed policy (#7)

[`crafteroak/prior.py`](../../crafteroak/prior.py) estimates, from every
human life, which achievement people go for next given what they already
have. On lives held out from the estimate it predicts far better than
guessing (log-likelihood −1.37 per step against −2.55). This human order
replaces the scripted manager's tech-tree order; its other rules (eating,
fighting, sleeping) are unchanged.

The result is a good model of people and a bad way to play. It costs 1.3
achievements per life and does no better than picking goals at random. The
reason: humans almost never reached the goals deep in the tunnels, so their
order cannot say that the dangerous ones (iron, skeletons) should come last.
The agent goes for them early, and when an arrow kills it there, 2.3-2.5 safe
goals are still undone.

![Tunnel death under the prior](../media/prior_tunnel_death.gif)

*Clip: the same world under both orders, the last stretch of the
adult-prior life. Left, the adult-prior agent pursues a skeleton early
and is killed by its arrow; the closing caption lists the safe goals left
undone. Right, the tech-tree agent at the same steps.*

What it does change is the opening: the distance to the adults' first three
achievements (TV, chapter 2) falls from 0.82 to 0.42.

![Opening under the human prior](../media/prior_opening.gif)

*Clip: the same world until each side's third unlock. The caption line
accumulates the opening as the TV measure sees it. Left, the tech-tree
order; right, goals sampled from the adult unlock order.*

This run also settled how to compare orders. An earlier measure, the average
difference between pairs of lives (edit distance), rates an agent that always
plays the most common opening as closer to adults than adults are to each
other. Comparing the whole *spread* of openings, as TV does, avoids this.

## A manager learned from reward alone (#8)

[`crafteroak/learned_manager.py`](../../crafteroak/learned_manager.py) is a
small neural network that chooses among the 16 workers, trained with RL. The
only reward is one point per new achievement: no hints and no penalty for
dying. Training uses 1M environment steps, the same budget as DQN.

Two variants were trained. In **flat**, the network makes every choice. In
**rules kept**, the hand-written survival rules (eat, drink, sleep, fight)
stay in charge and the network chooses only the goals.

| manager | achievements / life | died |
|---|---|---|
| scripted tech tree | 16 [15, 16] | 36/120 |
| learned, rules kept | 15 [14, 16] | 67/120 |
| learned, flat | 15 [14, 15] | 110/120 |
| DQN extrinsic, same budget | 7 [6, 8] | |

Given the workers, reward alone brings a manager within 0.5-1.3
achievements (on average) of the hand-written one. That is double DQN's score
in DQN's budget, but not a like-for-like comparison, since the workers carry
the game knowledge. Two failures of the flat manager are informative:

- **It never learns to fight zombies.** Early attempts, made without breaking
  off to eat or drink, kill the agent. Within 100k steps every training run
  stops choosing `defeat_zombie` and never tries it again: an option that
  costs something before it first pays off gets dropped for good.
- **It stops keeping itself alive once there is nothing left to score.** 66 of
  its 110 deaths come with 15 achievements unlocked, and 59 with a vital
  (food, drink or energy) at zero. By the reward, nothing is lost. A
  human-like agent needs a reason to stay alive that counting achievements
  does not give.

![Learned manager climbing](../media/learned_manager_climb.gif)

*Clip: one flat-manager life up to its last unlock; the title counts
unlocks, the caption line names each new one. The opening is sapling,
then plant: the cheapest pair, which no human plays first.*

![Dying once there is nothing left to gain](../media/learned_manager_after_done.gif)

*Clip: the same life after its last unlock. The caption now counts steps
since anything was gained; the agent stops eating and sleeping and runs
its vitals to zero.*

Its opening is also further from the adults' (TV 0.95): RL discovers that
taking a sapling and planting it are two quick points.

## The human order as the learner's initialisation (#15)

Here the human data is a starting point that learning may move away from. The
manager network is first trained to imitate 8,800 adult goal choices (it
predicts 67% of held-out choices), and the RL of #8 is then run from there. A
last variant adds a penalty for drifting away from the imitated choices (a KL
term, weight 0.1).

| arm | steps to 10 achievements (per seed) | final / life | opening TV to adults |
|---|---|---|---|
| scratch (#8 flat) | 183k, 171k, 191k | 15 [14, 15] | 0.95 |
| imitation only, no RL | — | 7 [4, 9] | **0.34** |
| imitation, then RL | **110k, 68k, 147k** | 15 [14, 15] | 0.93 |
| imitation, then RL with the penalty | 104k, 184k, 116k | 14 [11, 15] | 0.63 |

![The cloned manager's opening](../media/clone_opening.gif)

*Clip: the same world, two managers over the same scripted workers.
Left, the network cloned on adult choices with no RL, opening the human
way. Right, the manager learned from scratch, opening with sapling and
plant. The caption line accumulates each side's first three unlocks.*

Three results:

1. **The human start speeds early learning.** It reaches 10 achievements in
   about 40% fewer steps, in every run, but ends at the same score. Humans
   show the early, repeated choices; they rarely reached the late game, where
   the learner spends most of its budget.
2. **Without the penalty, RL erases the human behaviour.** The final opening
   is as far from the adults' as when starting from nothing, and
   `defeat_zombie` is dropped in the same way. The penalty keeps the opening
   closer (TV 0.63) at a cost of 1.6 achievements: the conflict between human
   choices and reward seen in #7, now with a price.
3. **Imitation alone gives the most human-like agent in this report.** With no
   RL at all it scores as much as DQN (7), its openings are nearly as close to
   the adults' as two halves of the adults are to each other (0.34 against
   0.31), and it reaches information gain 0.35 (humans
   0.41).

Imitation reproduces adult behaviour well enough to ask what it reproduces
for each age group separately: [chapter 6](06-children-vs-adults.md).

## Both levels learned (#16, 12-13)

The learned manager of #8 (flat: no hand-written rules) was trained again, for
1M steps, choosing among the learned workers of chapter 4. Neither policy is
hand-written. The rules for judging it were posted on
[#16](https://github.com/spinworks-tech/crafter-oak/issues/16) before the runs.

| manager over learned workers | workers from human data | workers from scratch |
|---|---|---|
| hand-written manager | 10.7 | 8.2 |
| learned on hand-written workers, moved over unchanged | 8.8 | 7.2 |
| **trained on these workers (#16)** | **9.3** | **9.6** |
| entropy / information gain / empowerment (#16) | 4.66 / 0.27 / 483 | 4.98 / 0.27 / 572 |

(Mean achievements per life; DQN 6.7, adults 5.8.)

- **It beats DQN and the adults** by the rule, per life and per equal-step
  session (front page).
- **Human data no longer helps the score.** Under the hand-written manager the
  workers cloned from humans were ahead by 2.5; with a learned manager the two
  worker sets are level (difference −0.3, interval −1.7 to +1.1).
- **Training the manager on its own workers matters** mostly for the scratch
  set (7.2 → 9.6).
- **It learns a narrow game.** It almost never chooses `defeat_skeleton`, the
  scratch variant also almost never `eat_cow`, and all 120 lives end in death.

## Option models and planning (#17, 12-13)

Everything above learns the manager by trial and error. OaK proposes more: the
agent should learn a *model* of each option (what it leads to and how long it
takes) and *plan* with those models, and so need less experience. This was
tested with the options already built. The rules were posted on
[#17](https://github.com/spinworks-tech/crafter-oak/issues/17) before the runs.

The model predicts, for any option from the manager's view, whether it will
succeed, the achievements gained, the steps taken, whether the life ends and
what the manager will see next. The planning manager learns a value for each
option. Each real choice teaches the value of the option taken; the model then
supplies an imagined outcome for every other option that could have started in
the same state. With planning off, only the real choices are used. All three
managers get 100k steps, a tenth of the PPO manager's budget.

![Planning at 100k steps against PPO at 100k and 1M](../media/charts/planning.png)

*Figure: mean achievements per life. Dots are the three training seeds.*

| difference in mean achievements | over learned workers | over hand-written workers |
|---|---|---|
| planning − PPO, both at 100k steps | −0.1 [−0.9, +0.8] | −3.6 [−4.8, −2.3] |
| planning − planning off | +1.6 [+0.7, +2.5] | +0.2 [−1.4, +1.6] |

- **Planning did not learn faster than PPO**, in either worker set.
- **The model is accurate.** Its predicted success rates and durations match
  lives it did not train on, except for options the agent rarely tried.
- **The value learner is the weak part.** In evaluation, 80-88% of its choices
  are `collect_drink`, which is free next to water; it does not separate
  options whose values are nearly tied.
- **The model looks only one choice ahead** and only from states already
  visited, so it cannot shorten the search for deep achievements.

This is a negative result for one cheap form of planning, not for option
models. Details: [learning/planning](../../learning/planning/README.md).

## Imagined lives for the PPO manager (#18, 12-14)

The model of #17 was kept and the learner changed. The PPO manager trains on
its real play as before. After each real update it also takes four updates on
*imagined lives*: short rollouts through the option model, each starting from
a state the agent really visited and running for up to 8 choices. A control arm
takes the same four extra updates on the real data instead, to check that any
gain comes from the model and not from updating more. Rules:
[#18](https://github.com/spinworks-tech/crafter-oak/issues/18).

![PPO with imagined lives at 100k steps against the other arms](../media/charts/imagined.png)

*Figure: mean achievements per life. Dots are the three training seeds.*

| difference in mean achievements, 100k steps | over learned workers | over hand-written workers |
|---|---|---|
| imagined lives − PPO alone | +2.5 [+1.3, +3.6] | +2.9 [+1.3, +4.3] |
| imagined lives − extra real updates | +1.0 [−0.1, +2.2] | +1.6 [−0.0, +3.1] |
| imagined lives at 100k − PPO alone at 1M | −0.7 [−1.8, +0.5] | −1.2 [−2.7, +0.2] |

- **The manager learns faster with imagined lives**, in both worker sets and
  every seed: 8.9 against 6.4 over learned workers, 12.5 against 9.7 over
  hand-written ones.
- **In a tenth of the steps it is not clearly behind PPO at 1M** (9.6 and
  13.7), though its means are lower.
- **The model accounts for about half of the gain; updating more gives the
  rest.** With three seeds the model's share was not clear (intervals reaching
  zero). Repeated on ten new seeds
  ([#19](https://github.com/spinworks-tech/crafter-oak/issues/19)), imagined
  lives beat the extra-updates control by +2.4 [+1.4, +3.4] over hand-written
  workers and +1.5 [+0.7, +2.2] over learned workers, ahead in all ten seeds
  both times.
- **The earlier PPO manager was under-trained on its data.** The control shows
  that the manager of #8 and #16 could have learned faster with no model at
  all.

Details: [learning/planning](../../learning/planning/README.md#imagined-lives-for-the-ppo-manager-18-2026-12-14).

## Skills generated from features (#20 to #22, 12-14 and 12-15)

Every agent above chooses among 16 skills taken from the game's achievement
list. Each has a hand-written success test, a start condition and a restricted
set of buttons, and its worker trained from start states made by the
hand-written manager. This experiment removes all of that. The rules were
posted on [#20](https://github.com/spinworks-tech/crafter-oak/issues/20)
before the runs.

33 candidate skills are generated mechanically from the agent's observation:
one per inventory entry ("make this count go up") and one per kind of thing it
can face ("make the tile in front of me become this"). Any skill can start
anywhere and press any button, and each gets 200 steps. Workers and manager
train in four alternating rounds: the workers from start states the previous
round's manager visited, then a new manager (PPO with imagined lives) over all
33 workers. The total is 4.9M steps, the same as the hand-picked agent it is
compared with.

![Score per round against the hand-picked skills, and which achievements are reached](../media/charts/discovery.png)

*Figure: left, mean achievements per life after each round (dots: training
seeds). Right, how often each achievement is reached in the final round.*

- **The generated skills keep 59% of the score:** 5.2 achievements per life
  against 8.9 (difference −3.7, interval −4.6 to −2.7). That is above a random
  agent (2.5) and below DQN (6.7) and adults (5.8).
- **The easy half of the game is learned.** Wood, sapling, plant, table and
  sleep are reached about as often as with hand-picked skills.
- **The chain breaks at the first tool.** A wood pickaxe is made in 15% of
  lives against 78%. Stone, the furnace and the stone pickaxe are almost never
  reached: their workers are only rewarded from a state where the agent
  already holds a pickaxe, and such states are rare.
- **A failed skill costs most of a life.** With no start conditions, the
  manager gets about 8 choices per life instead of 19.

The experiment does not separate what the generated skill set costs from what
the loss of start conditions, button restrictions and hand-made start states
costs. One of these was then tested alone
([#21](https://github.com/spinworks-tech/crafter-oak/issues/21)): the option
model was used as a learned start condition, closing any skill it gave less
than a 20% chance of success. The share of steps lost in failed skills fell
from 58% to 35% and the manager's choices per life rose from 7 to 17, but the
score moved only from 5.1 to 5.7 (+0.6, interval −0.1 to +1.2), which does not
pass the rule. Missing start conditions are therefore not the main cost. The
skills behind the first tool are still not learned.

A second cause was then tested alone ([#22](https://github.com/spinworks-tech/crafter-oak/issues/22)): where the workers start.
Saved states were labelled by what the agent held, and half of each worker's
starts were drawn evenly over the labels, so a state with a pickaxe was
practised from as often as an empty-handed one.

![Balanced start states: worker training success and achievements reached](../media/charts/balanced.png)

The workers learned: "more stone" succeeded in 37% of training attempts against
3%, and the furnace and coal skills rose from 0%. The agent did not improve:
5.0 achievements per life against 5.2 (−0.2, interval −0.9 to +0.5), and stone
in 6% of lives against 2% (+4 points, interval −3 to +12). In 120 evaluation
lives the manager never chose "more stone". A skill that only works after
another skill has succeeded does not pay from the states a freshly trained
manager reaches, so it is not picked. The limit has moved from the workers to
how the manager finds an order of skills. Details: [learning/discovery](../../learning/discovery/README.md).
