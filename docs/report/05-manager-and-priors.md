# 5. The manager: human order as prior, and learning it from reward

*2026-12-10 · issues [#7](https://github.com/spinworks-tech/crafter-oak/issues/7),
[#8](https://github.com/spinworks-tech/crafter-oak/issues/8),
[#15](https://github.com/spinworks-tech/crafter-oak/issues/15) ·
[← learned workers](04-learned-workers.md) · [children vs adults →](06-children-vs-adults.md)*

Three experiments on the manager level: the human unlock order as a fixed
policy (#7), a manager learned from reward alone (#8), and the human
order as that learner's initialisation (#15).

## The human order as a fixed policy (#7)

[`crafteroak/prior.py`](../../crafteroak/prior.py) estimates
`P(next achievement | unlocked set)` from every human life's first
unlocks (held-out −1.37 nats per unlock against −2.55 for uniform). It
replaces the scripted manager's tech-tree order; every other rule is
unchanged.

The result: a good model of people and a bad policy. It costs 1.3
achievements per life with scripted workers and is statistically
indistinguishable from sampling goals uniformly. The mechanism: humans
never reached the late tunnel goals, so the prior cannot encode that the
dangerous goals (iron, skeletons) belong last, and the same arrow deaths
now cost 2.3-2.5 unfinished safe goals.

![Tunnel death under the prior](../media/prior_tunnel_death.gif)

*Clip: the same world under both orders, the last stretch of the
adult-prior life. Left, the adult-prior agent pursues a skeleton early
and is killed by its arrow; the closing caption lists the safe goals left
undone. Right, the tech-tree agent at the same steps.*

What the prior does change is the opening: total variation of the first
three unlocks to adults falls from 0.82 to 0.42 (adults to each other:
0.31).

![Opening under the human prior](../media/prior_opening.gif)

*Clip: the same world until each side's third unlock. The caption line
accumulates the opening as the TV measure sees it. Left, the tech-tree
order; right, goals sampled from the adult unlock order.*

One methodological point from this run: mean edit distance favours a
fixed modal order over a population that varies as humans do. Orders must
be compared by their distributions (TV), or a fixed agent measures as
more human than the humans.

## A manager learned from reward alone (#8)

[`crafteroak/learned_manager.py`](../../crafteroak/learned_manager.py)
implements a masked actor-critic MLP over 94 features that selects among
the 16 scripted workers, trained with semi-MDP PPO. The reward is the
number of new achievements, with no shaping and no death penalty.
Training budget: 1M environment steps, equal to the DQN budget.

| manager | achievements / life | died |
|---|---|---|
| scripted tech tree | 16 [15, 16] | 36/120 |
| learned, rules kept | 15 [14, 16] | 67/120 |
| learned, flat | 15 [14, 15] | 110/120 |
| DQN extrinsic, same budget | 7 [6, 8] | |

Given the options, reward alone brings a manager within 0.5-1.3
achievements of the hand-ordered tree: double DQN's score in DQN's
budget, though not a like-for-like comparison, since the workers carry
the game knowledge. Two failure modes are informative:

- **The flat manager never learns `defeat_zombie`.** Early hunts without
  preemption kill the agent; the option is abandoned within 100k steps in
  every seed and never retried. An option whose cost precedes its first
  payoff is pruned permanently.
- **Without a death penalty, the agent dies shortly after its last
  reachable unlock**: 66 of its 110 deaths occur with 15 unlocked, 59
  with vitals at zero. The return is correct that nothing further is
  lost. A human-like agent needs a reason to stay alive that a
  per-episode count does not provide.

![Learned manager climbing](../media/learned_manager_climb.gif)

*Clip: one flat-manager life up to its last unlock; the title counts
unlocks, the caption line names each new one. The opening is sapling,
then plant: the cheapest pair, which no human plays first.*

![Dying once there is nothing left to gain](../media/learned_manager_after_done.gif)

*Clip: the same life after its last unlock. The caption now counts steps
since anything was gained; the agent stops eating and sleeping and runs
its vitals to zero.*

The learned opening is also less human than the scripted one (TV 0.95):
the return discovers the cheap sapling-plant pair.

## The human order as the learner's initialisation (#15)

The same prior, injected softly: the manager network is cloned on 8,800
adult option choices (held-out −1.06 nats, 67% accuracy, against −2.00
for the bare choice frequencies), and the PPO of #8 is run from that
initialisation.

| arm | steps to 10 achievements (per seed) | final / life | opening TV to adults |
|---|---|---|---|
| scratch (#8 flat) | 183k, 171k, 191k | 15 [14, 15] | 0.95 |
| cloned, no RL | — | 7 [4, 9] | **0.34** |
| PPO from cloned | **110k, 68k, 147k** | 15 [14, 15] | 0.93 |
| from cloned + KL 0.1 | 104k, 184k, 116k | 14 [11, 15] | 0.63 |

![The cloned manager's opening](../media/clone_opening.gif)

*Clip: the same world, two managers over the same scripted workers.
Left, the network cloned on adult choices with no RL, opening the human
way. Right, the manager learned from scratch, opening with sapling and
plant. The caption line accumulates each side's first three unlocks.*

Three results:

1. **The prior accelerates the early phase by about 40% in every seed**
   (steps to 10 achievements) and does not affect the late phase or the
   final score. It encodes the cheap repeated choices; the late game,
   where scratch spends its budget, is territory humans rarely reached.
2. **Unconstrained RL removes the prior.** The final policy's opening is
   as far from adults as scratch's, and `defeat_zombie` drops out the
   same way. Retaining the prior with a KL term keeps the opening at
   TV 0.63 at a cost of 1.6 achievements: the same conflict between human
   choices and the return as in #7, now with its cost measured.
3. **The clone alone is the most human-like agent in this report**: DQN's
   score (7) with no environment training, an opening as close to adults
   as adults are to each other (0.34 vs 0.31), and information gain 0.35
   against the humans' 0.41.

With adult cloning characterised, the next chapter applies the same
procedure per group: [chapter 6](06-children-vs-adults.md).
