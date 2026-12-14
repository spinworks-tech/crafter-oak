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

## How much the option model itself is worth ([#18](https://github.com/spinworks-tech/crafter-oak/issues/18))

Training the PPO manager on imagined lives makes it learn faster, but about
half of the gain also comes from updating more on real data (chapter 5). The
model's own share, +1.0 to +1.6 achievements, is not settled with three seeds.
More seeds would settle it. Two further uses of the model are untried: longer
imagined lives, and imagined lives that start from states the agent has not
visited, which is where a model could shorten the search for deep achievements.

## Skills that nobody designed

Both levels can now be learned (chapter 5), but the 16 options themselves, their
success tests and their start conditions are hand-picked from the game's
achievement counters. Discovering them is the largest step missing from the OaK
loop. A first test is to segment
the human recordings without the achievement labels and see how many of the 16
skills come back.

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
