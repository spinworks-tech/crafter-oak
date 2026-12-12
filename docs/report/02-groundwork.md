# 2. Groundwork: one ruler for humans and agents

*2026-12-04 → 12-08 · issues [#3](https://github.com/spinworks-tech/crafter-oak/issues/3),
[#4](https://github.com/spinworks-tech/crafter-oak/issues/4),
[#5](https://github.com/spinworks-tech/crafter-oak/issues/5) ·
[← background](01-background.md) · [scripted OaK →](03-scripted-oak.md)*

Nothing in this project means anything unless our agents and the paper's
humans are measured by the same code on the same log format. Three pieces
made that true.

## A recorder in the dataset's own format (#3)

[`crafteroak/recorder.py`](../../crafteroak/recorder.py) wraps the env and
writes npz files byte-compatible with the dataset's agent logs: same keys,
dtypes, compression, zeroed reset record, and stock Crafter's 17-way action
indices. Every analysis written for the humans then reads our agents for
free, as just another group. A test records the same seed and actions through
ours and stock Crafter's recorder and checks every array matches.

## The paper's metrics, ported and verified (#4)

[`crafteroak/metrics.py`](../../crafteroak/metrics.py) reimplements entropy,
information gain and empowerment on the loader, checked to be *identical* to
the reference code on sample episodes — with one deliberate exception. The
shipped `empowerment.py` hands Blahut–Arimoto the transposed channel and
near-zero rows for untried actions, where the paper's text says uniform; we
follow the text. Every ordering the paper states then reproduces on our
numbers:

| group | entropy | information gain | empowerment |
|---|---|---|---|
| random | 1.77 | 0.14 | 39 |
| APT | 3.00 | 0.14 | 93 |
| NovelD | 3.64 | 0.20 | 151 |
| extrinsic DQN | 3.78 | 0.18 | 188 |
| children | 3.88 | **0.40** | 80 |
| adults | **4.96** | **0.41** | **269** |

Adults top everything; children match adults on information gain; APT is the
worst agent on everything. The one score where humans are *far* ahead of all
agents is information gain — trying actions whose outcome you don't know yet.
Hold that thought; it comes back in every later chapter.

![The three exploration scores per group, side by side](../media/charts/exploration_metrics.png)

*The same table as a picture (scripted OaK added from chapter 3, as a
preview). The middle panel is the story: on entropy and empowerment an agent
can match or beat adults, but no agent of any kind approaches the humans'
information gain.*

## Behaviour profiles: where agents stop looking human (#5)

[`crafteroak/profiles.py`](../../crafteroak/profiles.py) computes, for any
group: unlock order, time allocation (idle/sleep/move/do/craft), spatial
behaviour (revisits, map seen), and cause of death. Death classification was
validated the hard way: 600 of 600 instrumented random-play deaths correctly
attributed, which required three fixes (an arrow deletes itself on the frame
it kills you, so the killer is only visible one frame earlier).

| | adults | children | DQN extrinsic | random |
|---|---|---|---|---|
| idle | 38% | 45% | 2% | 42% |
| asleep | 0% | 0% | 17% | 19% |
| failing recipe presses | 2% | 2% | 19% | 20% |
| revisit rate | 0.18 | 0.19 | 0.37 | 0.47 |
| main death | zombie 67% | zombie 64% | vitals 51% | vitals 46% |

![Behaviour profile per group: idle, asleep, failing recipes, revisits](../media/charts/behaviour_profile.png)

*Four of the profile measures side by side. Humans (orange) idle and never
sleep; agents (blue) do the reverse, and waste a fifth of their presses on
recipes that cannot fire. Scripted OaK (aqua, from chapter 3) is its own
kind of inhuman: zero idle, 20% asleep.*

The six divergences, each with a suspected cause:

1. **Opening** (reward): DQN opens sapling → plant, the cheapest unlocks;
   humans open wood → table → tools.
2. **Sleep** (reward + budget): DQN sleeps 17% of steps; the median human never sleeps.
3. **Death** (reward): humans die fighting zombies around step 200; DQN dies
   of thirst at steps 340–410 — the exact timeline of a drink meter it never
   learns to refill.
4. **Failed recipes** (perception + reward): DQN wastes a fifth of its steps
   pressing crafts that cannot fire.
5. **Back and forth** (perception): DQN revisits cells twice as often as
   humans yet sees *less* of the map — despite humans idling 40% of the time.
6. **Idling** (budget): the signature of real-time human play.

This table is Q3's backbone: every agent built after this gets a row in it.

![Adult opening vs agent opening](../media/opening_adult_vs_oak.gif)

*How to read this clip: left is a real adult's first minutes, right is
scripted OaK (chapter 3) on its own world; the yellow line under each title
shows unlocks as they land. Both play the same opening — wood, table,
pickaxe — but the agent needs a fraction of the steps: by the time the human
has the pickaxe, the agent is several achievements ahead.*

Next: the first agent to profile — hand-written options at full strength,
in [chapter 3](03-scripted-oak.md).
