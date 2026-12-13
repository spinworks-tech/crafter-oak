# 8. Open problems

*[← findings](07-findings.md) · [back to the front page](README.md)*

What remains unanswered, in approximate order of expected leverage.

## Workers that hold up under the manager ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12))

The largest known gap, now half closed. Training from the manager's own start
states (chapter 4) lifted the agent from 7 to 10 achievements per life. What
remains is giving the workers a memory of the map in a form that helps: the
first attempt made them worse. Candidates are a convolutional network over the
map, or the direction and distance to each material. The workers furthest
behind the scripted ones all need it: iron (34 against 120 successes of 120),
skeletons (40 against 116) and zombies (42 against 90). Stronger workers
would also sharpen the children-adults depth test, which currently uses
imitation-only workers too weak for a difference to show.

## Both levels learned at once

The learned manager has only run over hand-written workers, and the learned
workers only under the hand-written manager (chapter 7, finding 1). An agent
with both learned is the first Q1 row that would contain no hand-written game
strategy.

## Q4 experiment 3: the goal utterances ([#9](https://github.com/spinworks-tech/crafter-oak/issues/9))

The dataset includes the children's transcribed, timestamped goal
statements ("I want to make a sword"), so far unused. Used as labels for
the manager's option choice, they test whether a manager trained to
predict the stated goal explores more, as goal-directed self-talk
correlated with achievements for the children.

## Q2 method 3: options from the data

Both injection methods so far kept the hand-designed option set and
added human data to it. The third method derives the options themselves
from the data: cluster human segments and let the clusters define the
workers. If the tech-tree decomposition is what carries the agent
(finding 1), this tests whether humans use the same decomposition.

## Smaller items

- **A fully human-seeded agent**: the cloned manager over BC workers, as
  one agent, profiled against the Q3 tables.
- **Step-matched exploration scores**: scripted OaK's empowerment lead
  is partly episode length (about 650 vs 220 steps), and empowerment
  sums over states seen; the comparison should be length-controlled
  before the number is quoted.
- **A survival term**: finding 7 shows a per-episode achievement count
  gives no reason to stay alive. The question is the smallest term that
  produces human-like survival without becoming exploitable shaping.
- **The unexplained child gap**: neither cloned level reproduces the
  children's lower depth or shorter lives (finding 8). The cause,
  whether perception, planning horizon or motor control, is not in the
  choice stream; the goal utterances (experiment 3) are the next place
  to look.
