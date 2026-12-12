# 8. Open threads

*[← findings](07-findings.md) · [back to the agenda](README.md)*

What the week leaves unanswered, in rough order of leverage.

## Workers that hold up under the manager ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12))

Still the biggest known gap, now half closed. **Fix 1 is done (12-12):**
the workers are retrained from the states where the manager calls them, which
lifts the whole agent from 7 to 10 achievements per life and stone pickaxes
from 9% to 32% of lives (chapter 4). **Fix 2 remains:** a map encoding that
doesn't collapse. Chapter 4 showed that the flat one-hot window makes
everything worse; the candidates are a conv encoder or direction-and-distance
features. The workers still furthest from scripted all need the map: iron
(34 vs 120 of 120), skeletons (40 vs 116) and zombies (42 vs 90). This is
also the prerequisite for a sharper Q4 depth test: the per-group workers are
still BC-only and fixture-trained, capped too low for child-vs-adult depth
differences to show.

## Q4 experiment 3: the goal utterances ([#9](https://github.com/spinworks-tech/crafter-oak/issues/9))

The dataset's untouched treasure: children's transcribed, timestamped goal
statements ("I want to make a sword"). As labels for the manager's option
choice: does a manager trained to predict the *stated* goal explore more, as
goal-directed self-talk correlated with achievements for the children?

## Q2 method 3: options from the data

Both injection methods so far kept the hand-designed option set and poured
human data into it. The third method discovers the options themselves:
cluster human segments and let the clusters define the workers. If the
tech-tree decomposition is the thing doing the work (finding 1), this is the
test of whether humans carry the same decomposition.

## Smaller threads

- **A fully human-seeded agent**: the cloned manager over BC workers, as one
  agent, profiled against the Q3 table.
- **Step-matched exploration scores**: scripted OaK's empowerment lead is
  partly episode length (650 vs 220 steps); the comparison should be
  length-controlled before the number is quoted.
- **A reason to stay alive**: finding 7 says a per-episode achievement count
  gives none; what minimal term buys human-like survival without becoming
  farmable shaping?
- **The unexplained child gap**: neither cloned level reproduces children's
  lower depth or shorter lives (finding 8). Whatever it is — perception,
  planning horizon, motor control — it is not in the choice stream, and the
  utterances (experiment 3) are the next place to look.
