# 6. Children vs adults: locating the difference

*2026-12-11 · issue [#9](https://github.com/spinworks-tech/crafter-oak/issues/9),
experiments 1 and 2 ·
[← the manager](05-manager-and-priors.md) · [findings →](07-findings.md)*

The paper's human result is that adults out-explore children. Q4 asks
whether an agent can be steered to either profile, and, through the
attempt, where the difference between the groups lies. The options
architecture separates goal selection (manager) from execution (workers),
and the two levels give different answers.

## Experiment 1a: the manager cloned per group

The #15 procedure applied to the 3,586 children's choices. If children
selected goals differently, a child-cloned manager should play shallower,
die sooner, and open differently. It does not: the child clone loses only
0.5 achievements per life (CI [−1.2, 0.1]; the human gap is −1.6), opens
like an adult, and reproduces 1 of 6 human gaps. The sharpest test is
cross-scoring: an adult clone predicts held-out children's choices at
least as well as a child clone does (−1.03 vs −1.05 nats per choice, with
matched data).

Children therefore choose like adults. Their different mix of choices
derives from the states they reach, not from different preferences.

![Child clone vs adult clone](../media/clone_child_vs_adult.gif)

*Clip: the same world, whole lives, manager cloned on children (left) vs
on adults (right), no RL. A typical pair: same opening, one achievement
apart at death. If children selected goals differently, the panels would
diverge; they do not.*

RL is also indifferent to the group: PPO from the child clone reaches the
same final score at the same speed as from the adult clone.

## Experiment 1b: the workers cloned per group

The difference must then be in execution. In the human logs, children
take 1.25× the steps per wood, but only 1.10× counting active steps;
most of the slowdown is idling. Workers were cloned per group with the
idles kept (the worker may press `noop`), adults subsampled to the
children's data size:

| | humans: children − adults | both levels cloned per group |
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

Idling is the component of the child signature that cloning transfers,
and it transfers at the human magnitude. It does not explain the
shallowness: achievement rises per 100 steps and life length are
unchanged by the extra idling, and lives end the same way. Neither cloned
level reproduces the children's lower depth or shorter lives from matched
data; whatever produces those is in neither the choice stream nor the
idling. A caveat: BC-only workers cap the agent at 3-5 achievements with
0% on the depth markers, so depth differences have little room to appear
(see #12, chapter 4).

## Experiment 2: exploration objectives for the manager

The second steering mechanism: the learned manager's achievement reward
is replaced by each of the paper's exploration scores, computed online on
the life's own transition table. Verdict criteria were posted before the
runs.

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
   drinking and sleeping (information gain), both (empowerment). No
   objective moves an agent closer to children than to adults, so the
   objectives do not explain the group difference.
3. **The paper's curve shapes are properties of the scores, not of the
   explorer.** The finding that entropy plateaus while empowerment grows
   steadily reproduces in every arm, including a frozen
   achievement-trained policy.

![Entropy-rewarded manager opening like an adult](../media/objective_entropy_opening.gif)

*Clip: the first 90 steps of a manager rewarded by state entropy (left)
and one rewarded by achievements (right), each a median life with its
arm's most common opening. Left plays wood → table → sword, the adults'
most common opening, with no human data; right plays sapling → plant →
wood.*

Experiment 3 (the children's transcribed goal utterances as labels for
the manager's choices) remains open. The cross-cutting conclusions are
collected in [chapter 7](07-findings.md).
