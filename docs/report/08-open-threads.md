# 8. Open threads

*[← findings](07-findings.md) · [back to the agenda](README.md)*

What the week leaves unanswered, in rough order of leverage.

## Workers that hold up under the manager ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12))

The single biggest known gap. Learned workers are trained from states where
their preconditions comfortably hold, then fail under the manager from the
states it actually calls them in — the make_* workers press recipes with the
table out of range, capping the whole agent at 5-6 achievements and 0% stone
pickaxes. Train from manager-visited states, and find a map encoding that
doesn't collapse (chapter 4 showed the flat one-hot window makes everything
worse; candidates are a conv encoder or direction-and-distance features).
This is also the prerequisite for a sharper Q4 depth test: with BC-only
workers capped so low, child-vs-adult depth differences have no room to show.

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
