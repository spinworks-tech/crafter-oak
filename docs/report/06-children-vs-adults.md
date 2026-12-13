# 6. Children vs adults: locating the difference

*2026-12-11 · issue [#9](https://github.com/spinworks-tech/crafter-oak/issues/9),
experiments 1 and 2 ·
[← the manager](05-manager-and-priors.md) · [findings →](07-findings.md)*

The paper's human result is that adults out-explore children. Q4 asks
whether an agent can be made to behave like either group, and, through the
attempt, where the difference between them lies. The two-level agent helps,
because choosing goals (manager) and carrying them out (workers) can be
copied from each group separately. Experiment 1a does this for the manager,
1b for the workers. Experiment 2 asks instead whether rewarding the manager
for exploring produces either group.

## Experiment 1a: do children choose different goals?

A manager was trained to imitate the 3,586 children's goal choices, as #15
did for adults. If children chose differently, this child manager should get
less far, die sooner and open differently. It does none of these clearly: it
gets 0.5 achievements per life fewer than the adult manager (95% interval
−1.2 to 0.1; between the humans the gap is −1.6), it opens like an adult, and
of the six measures on which children and adults significantly differ it
reproduces one. The most direct test: a manager trained on *adults* predicts
children's choices at least as well as a manager trained on children does
(log-likelihood per choice −1.03 against −1.05, with equal amounts of data).

Children therefore choose like adults. Their different mix of choices
derives from the states they reach, not from different preferences.

![Child clone vs adult clone](../media/clone_child_vs_adult.gif)

*Clip: the same world, whole lives, manager cloned on children (left) vs
on adults (right), no RL. A typical pair: same opening, one achievement
apart at death. If children selected goals differently, the panels would
diverge; they do not.*

RL is also indifferent to the group: PPO from the child clone reaches the
same final score at the same speed as from the adult clone.

## Experiment 1b: do children carry goals out differently?

The difference must then be in execution. In the human logs, children take
1.25 times as many steps as adults to collect a piece of wood, but only 1.10
times counting just the steps with a button pressed: much of the slowness is
idling. Workers were therefore imitated per group with idling kept (the
worker may press nothing), using equal amounts of data from each group. The
table compares the difference between the human groups with the difference
between the two fully imitated agents:

| | humans: children − adults | agents: child-data − adult-data |
|---|---|---|
| idle share | +5.3 pts | **+5.4 pts [3.1, 7.6]** (37.2% vs 42.6%; humans 38.4% vs 43.8%) |
| achievements per life | −1.6 | −0.2 |
| life length | −23 steps | +6 |

![Idle share, child-cloned vs adult-cloned agent](../media/both_child_vs_adult_idle.gif)

*Clip: manager and workers both cloned per group, idles kept, same
world. The caption line is a running count of the share of steps spent
idle; the left (child-data) figure stays about 5 points above the right
throughout the life, matching the human gap.*

![Idle share: the human adult→child gap next to the cloned agents'](../media/charts/idle_transfer.png)

*Figure: the adult-data → child-data shift in idle share, for humans
(orange) and for the fully cloned agents (aqua). The two shifts are
nearly identical.*

Idling is what imitation carries over from children to agent, and at the same
size as in the humans. It does not explain why children get less far: the
extra idling leaves the rate of new achievements and the length of life
unchanged, and lives end the same way. So neither level, imitated from equal
data, reproduces the children's shallower and shorter lives. One caveat
limits this: imitation-only workers get the agent just 3-5 achievements and
never to the deeper ones, leaving little room for a difference in depth to
show.

## Experiment 2: exploration objectives for the manager

The second way to steer the agent: instead of rewarding the learned manager
for achievements, reward it for one of the paper's exploration scores,
computed as it plays. No human data is used.

| reward | achievements / life | opening TV to adults | most common opening |
|---|---|---|---|
| achievements (#8) | 15 | 0.95 | sapling → plant → wood |
| **entropy** | 7 | **0.56** | **wood → table → sword (49%)** |
| information gain | 7 | 0.78 | drink → wood → wake up |
| empowerment | 9 | 0.60 | wood → drink → table |
| (adults) | 5 | 0.32 between halves | wood → table → sword (21%) |

Three results:

1. **An entropy reward produces the adult opening with no human data.**
   Its two most common openings are the adults' two most common, in the
   same order, though it plays them in 83% of lives against the adults'
   34%: the goals are right, the variability is not.
2. **Every exploration objective reduces the score from 15 to 7-9**, and
   each loops on what inflates its own measure: wood counts (entropy),
   drinking and sleeping (information gain), both (empowerment). No reward
   moves the agent closer to children than to adults, so they do not explain
   the group difference either.
3. **The shapes of the paper's curves come from the scores themselves.** The
   paper observes that entropy levels off over a session while empowerment
   keeps growing. The same happens for every agent here, including one that
   has stopped learning, so it says little about how the explorer behaves.

![Entropy-rewarded manager opening like an adult](../media/objective_entropy_opening.gif)

*Clip: the first 90 steps of a manager rewarded by state entropy (left)
and one rewarded by achievements (right), each a median life with its
arm's most common opening. Left plays wood → table → sword, the adults'
most common opening, with no human data; right plays sapling → plant →
wood.*

Experiment 3 (the children's transcribed goal utterances as labels for
the manager's choices) remains open. The cross-cutting conclusions are
collected in [chapter 7](07-findings.md).
