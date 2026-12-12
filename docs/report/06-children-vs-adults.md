# 6. Children vs adults: where the difference actually lives

*2026-12-11 · issue [#9](https://github.com/spinworks-tech/crafter-oak/issues/9),
experiments 1 and 2 ·
[← the manager](05-manager-and-priors.md) · [findings →](07-findings.md)*

The paper's human result: adults out-explore children. Q4 asks whether an
agent can be steered to either profile — and in trying, where the difference
between the groups actually lives. The options architecture turns out to be
the right instrument, because it splits *what to do next* (manager) from
*how it gets done* (workers), and the two levels give opposite answers.

## Experiment 1a: clone the manager per group

The #15 recipe, run on the 3,586 children's choices. If children choose
goals differently, the child-cloned manager should play shallower, die
sooner, open differently.

It doesn't. The child clone loses only 0.5 achievements per life (humans:
−1.6), opens like an adult, and reproduces 1 of 6 human gaps. The sharpest
test is cross-scoring: **an adult clone predicts held-out children's choices
at least as well as a child clone does** (−1.03 vs −1.05 nats, data matched).

> **Children choose like adults.** Their different mix of choices comes from
> the different states they reach, not from different preferences.

![Child clone vs adult clone](../media/clone_child_vs_adult.gif)

*How to read this clip: the same world, whole lives, manager cloned on
children (left) vs on adults (right), no RL. A typical pair: same opening,
nearly the same unlock count, one achievement apart at death. If children
chose differently, these two panels would diverge — they don't.*

And PPO doesn't care either: starting from the child clone reaches the same
final score at the same speed.

## Experiment 1b: clone the workers per group

So the difference must be execution. In the human logs, children take 1.25×
the steps per wood — but only 1.10× counting *active* steps. Most of the
child slowdown is idling. Clone the workers per group **with the idles
kept** (the worker may press `noop`), adults subsampled to the children's
data size:

| | humans: children − adults | both levels cloned per group |
|---|---|---|
| idle share | +5.3 pts | **+5.4 pts [3.1, 7.6]** (37.2% vs 42.6%; humans 38.4% vs 43.8%) |
| achievements per life | −1.6 | −0.2 |
| life length | −23 steps | +6 |

![Idle share, child-cloned vs adult-cloned agent](../media/both_child_vs_adult_idle.gif)

*How to read this clip: manager and workers both cloned per group, idles
kept, same world. The yellow line is a running count of the share of steps
spent idle — watch the left (child-data) number sit ~5 points above the
right throughout the life, the same gap the humans show.*

![Idle share: the human adult→child gap next to the cloned agents'](../media/charts/idle_transfer.png)

*The aggregate behind the clip: the arrows are the adult-data → child-data
shift, for humans (orange) and for the fully cloned agents (aqua). The two
arrows are almost the same arrow.*

**Idling is the child signature that cloning transfers, at the human level.**
But it is not the mechanism of shallowness: the idling agent climbs just as
fast per 100 steps and lives just as long. Neither cloned level reproduces
the children's lower depth or shorter lives from matched data — whatever
makes a child shallower is not in the choice stream and not in the idling.

## Experiment 2: swap the manager's objective

The other steering wheel: replace the learned manager's achievement reward
with each of the paper's own exploration scores, computed live on the life's
own transition table. Verdict rules posted before the runs.

| reward | achievements / life | opening TV to adults | most common opening |
|---|---|---|---|
| achievements (#8) | 15 | 0.95 | sapling → plant → wood |
| **entropy** | 7 | **0.56** | **wood → table → sword (49%)** |
| information gain | 7 | 0.78 | drink → wood → wake up |
| empowerment | 9 | 0.60 | wood → drink → table |
| (adults) | 5 | 0.32 between halves | wood → table → sword (21%) |

Three results, one per level of surprise:

1. **An entropy reward produces the adult opening from zero human data.**
   Its two most common openings are the adults' two most common, in order —
   though it plays them in 83% of lives where adults manage 34%: the right
   goals, too rigidly.
2. **Every exploration objective costs half the score** (15 → 7-9) and loops
   on whatever inflates it: wood counts (entropy), drinking and sleeping
   (information gain), both (empowerment). And none moves an agent nearer
   children than adults — the objectives don't explain the group difference.
3. **The paper's curve shapes aren't about the explorer.** "Entropy plateaus
   while empowerment grows steadily" reproduces in every arm — including a
   frozen achievement-trained policy. The shapes are properties of the
   scores, not of intrinsic motivation.

![Entropy-rewarded manager opening like an adult](../media/objective_entropy_opening.gif)

*How to read this clip: the first 90 steps of a manager rewarded by state
entropy (left) and one rewarded by achievements (right), each a median life
with its arm's most common opening. The yellow line accumulates the opening:
left plays wood → table → sword — the adults' most common opening, reached
with no human data — while right plays sapling → plant → wood, the
cheapest.*

Experiment 3 — the children's transcribed goal utterances as labels for the
manager's choices — is still open. On to what all this adds up to:
[chapter 7](07-findings.md).
