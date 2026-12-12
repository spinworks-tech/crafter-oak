# 5. The manager: human order as prior, and learning it from reward

*2026-12-10 · issues [#7](https://github.com/spinworks-tech/crafter-oak/issues/7),
[#8](https://github.com/spinworks-tech/crafter-oak/issues/8),
[#15](https://github.com/spinworks-tech/crafter-oak/issues/15) ·
[← learned workers](04-learned-workers.md) · [children vs adults →](06-children-vs-adults.md)*

One day, three experiments, one arc: the human unlock order as a **fixed
policy** fails; a manager **learned from reward alone** nearly matches the
hand-written one; and the human order as that learner's **starting point** is
where the prior finally earns its keep.

## The human order as a fixed policy (#7)

[`crafteroak/prior.py`](../../crafteroak/prior.py): `P(next achievement |
unlocked set)`, estimated from every human life's first unlocks (held-out
−1.37 nats per unlock vs −2.55 uniform). Swapped in for the scripted
manager's tech-tree order, all other rules unchanged.

Verdict: **a good model of people, a bad policy.** It costs 1.3 achievements
per life with scripted workers and is statistically no better than picking
goals uniformly at random. The reason is instructive: humans never reached
the late tunnel goals, so the prior cannot know to leave the dangerous ones
(iron, skeletons) for last — and the same arrow deaths now cost 2.3-2.5
unfinished safe goals.

![Tunnel death under the prior](../media/prior_tunnel_death.gif)

*How to read this clip: the same world under both orders, the last stretch
of the adult-prior life. Left, the adult-prior agent is underground chasing
a skeleton early (the human order never learned to fear it) and takes the
arrow; the closing caption lists the safe goals it never got to. Right, the
tech-tree agent at the same steps, calmly working through them.*

What it does buy is a human opening: TV of the first three unlocks to adults
falls from 0.82 to 0.42 (adults to each other: 0.31).

![Opening under the human prior](../media/prior_opening.gif)

*How to read this clip: the same world until each side's third unlock. The
yellow line accumulates the opening (first three unlocks) as the TV measure
sees it. Left, the tech-tree order; right, goals sampled from the adult
unlock order — the right side's opening is the human one.*

A methods lesson from this run: mean edit distance favours a fixed modal
order over a population that *varies* like humans do — compare orders by
their distributions, or the most rigid agent looks the most human.

## A manager learned from reward alone (#8)

[`crafteroak/learned_manager.py`](../../crafteroak/learned_manager.py): a
masked actor-critic MLP over 94 features picks among the 16 scripted
workers; semi-MDP PPO; reward = number of new achievements, **no shaping, no
death penalty**. Trained for 1M env steps — exactly the DQN budget.

| manager | achievements / life | died |
|---|---|---|
| scripted tech tree | 16 [15, 16] | 36/120 |
| learned, rules kept | 15 [14, 16] | 67/120 |
| learned, flat | 15 [14, 15] | 110/120 |
| DQN extrinsic, same budget | 7 [6, 8] | |

Given the options, reward alone gets within 0.5–1.3 achievements of the
hand-ordered tree — double DQN's score in DQN's budget (the workers carry the
game knowledge, so not like for like). Two failures are the story:

- **The flat manager never learns `defeat_zombie`.** Early hunts without
  preemption kill; the option is abandoned within 100k steps in every seed
  and never retried. An option that kills you before it ever pays is pruned
  forever.
- **With no death penalty it dies right after its last reachable unlock** —
  66 of 110 deaths with 15 unlocked. The return is correct that nothing is
  lost. A human-like will to live needs a reason a per-episode count does
  not give.

![Learned manager climbing](../media/learned_manager_climb.gif)

*How to read this clip: one flat-manager life up to its last unlock; the
title counts unlocks, the yellow line names each new one. Note the opening:
sapling, then plant — the cheapest pair, which no human plays first.*

![Dying once there is nothing left to gain](../media/learned_manager_after_done.gif)

*How to read this clip: the same life after its last unlock. The yellow
counter now counts steps since anything was gained — the agent wanders,
never eats or sleeps again, and runs itself to zero. With no death penalty
and nothing left to score, the return is indifferent, and it shows.*

And its opening is *less* human than the scripted one (TV 0.95): the return
discovers sapling → plant, the cheapest pair, which no human bothers with.

## The human order as the learner's starting point (#15)

Third attempt at the same prior, now injected the soft way: clone the manager
net on 8,800 adult option choices (held-out −1.06 nats, 67% accuracy — far
above the −2.00 of bare choice frequencies), then run #8's PPO from it.

| arm | steps to 10 achievements (per seed) | final / life | opening TV to adults |
|---|---|---|---|
| scratch (#8 flat) | 183k, 171k, 191k | 15 [14, 15] | 0.95 |
| cloned, no RL | — | 7 [4, 9] | **0.34** |
| PPO from cloned | **110k, 68k, 147k** | 15 [14, 15] | 0.93 |
| from cloned + KL 0.1 | 104k, 184k, 116k | 14 [11, 15] | 0.63 |

![The cloned manager's opening](../media/clone_opening.gif)

*How to read this clip: the same world, two managers over the same scripted
workers. Left, the net cloned on adult choices with no RL at all — it opens
the human way. Right, the manager PPO learned from scratch — it opens with
the cheap sapling-and-plant trick. The yellow line accumulates each side's
first three unlocks.*

Three findings:

1. **The prior speeds the early game ~40% in every seed** and changes nothing
   late — it knows the cheap repeated choices; the late game, where scratch
   spends its budget, humans rarely reached.
2. **Unconstrained RL erases it.** The final policy's opening is as un-human
   as scratch's, and `defeat_zombie` drops out the same way. Keeping the
   prior alive with a KL term preserves a half-human opening at a cost of
   1.6 achievements — the same humanness-vs-return conflict #7 found, now
   with a price tag.
3. **The clone alone is the most human-like agent of the project**: DQN's
   score (7) with zero environment training, an opening as close to adults
   as adults are to each other (0.34 vs 0.31), and information gain 0.35
   against the humans' 0.41.

With adult cloning understood, the natural question: does cloning *children*
produce a child? [Chapter 6](06-children-vs-adults.md).
