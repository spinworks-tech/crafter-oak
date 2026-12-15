# 8. Open problems

*[← findings](07-findings.md) · [back to the front page](README.md)*

What remains unanswered, in approximate order of expected leverage.

## Workers that hold up under the manager ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12))

Both planned fixes are done (chapter 4). Training from the manager's own start
states lifted the agent from 7 to 10 achievements per life, and a compact
summary of the remembered map took it to 12, against 16 for hand-written
workers. What remains is fights and iron: skeletons (19 against 116 successes
of 120 for the human-initialised arm, which the map summary made worse),
zombies (49 against 90) and iron (45 against 120). Stronger workers would
also sharpen the children-adults depth test, which still uses imitation-only
workers trained on the fixture, too weak for a difference to show.

## Planning beyond where the agent has been

A learned model of the options speeds up the manager (chapter 5, #18, #19). So
far the imagined lives are short (8 choices) and start only from states the
agent has already visited. A model could do more by imagining from states not
yet visited, which is where the search for deep achievements is slow. The model
is also still a model of hand-picked options.

## Generated skills that reach past the first tool ([#20](https://github.com/spinworks-tech/crafter-oak/issues/20), [#21](https://github.com/spinworks-tech/crafter-oak/issues/21), [#22](https://github.com/spinworks-tech/crafter-oak/issues/22))

Skills generated from features keep 59% of the hand-picked score and stop at
the wood pickaxe (chapter 5). Missing start conditions are not the main cause:
a veto from the option model removes most wasted steps and closes 15% of the
gap. Untrained deep workers are not the whole cause either: with start states
balanced over what the agent holds, "more stone" is learned (37% of training
attempts against 3%) and the score does not move, because the manager never
calls it. The open problem is now the manager. It is trained from nothing for
100k steps each round, and a skill that pays only after another skill has
succeeded looks worthless from the states it reaches. Candidate fixes: keep
the manager across rounds instead of restarting it; give it many more steps
once the workers are trained; start its imagined lives from the balanced
states, so the model shows it what a pickaxe makes possible; combine with the
veto of #21, which frees steps. Choosing which candidates to keep is also
untouched: all 33 are trained equally, including ones that never succeed.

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
- **A survival term**: finding 8 shows a per-episode achievement count
  gives no reason to stay alive. The question is the smallest term that
  produces human-like survival without becoming exploitable shaping.
- **The unexplained child gap**: neither cloned level reproduces the
  children's lower depth or shorter lives (finding 9). The cause,
  whether perception, planning horizon or motor control, is not in the
  choice stream; the goal utterances (experiment 3) are the next place
  to look.
