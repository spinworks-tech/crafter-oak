# 2. Groundwork: a common measurement pipeline

*2026-12-04 → 12-08 · issues [#3](https://github.com/spinworks-tech/crafter-oak/issues/3),
[#4](https://github.com/spinworks-tech/crafter-oak/issues/4),
[#5](https://github.com/spinworks-tech/crafter-oak/issues/5) ·
[← background](01-background.md) · [scripted OaK →](03-scripted-oak.md)*

The comparisons in this report require that agents and the paper's humans
be measured by the same code on the same log format. Three components
establish that.

## A recorder in the dataset's format (#3)

[`crafteroak/recorder.py`](../../crafteroak/recorder.py) wraps the
environment and writes npz files compatible with the dataset's agent logs:
same keys, dtypes, compression, zeroed reset record, and stock Crafter's
17-way action indices. Every analysis written for the humans then reads
recorded agents as an additional group without modification. A test
records the same seed and action sequence through this recorder and stock
Crafter's and checks that every array matches.

## The paper's metrics, ported and verified (#4)

[`crafteroak/metrics.py`](../../crafteroak/metrics.py) reimplements
entropy, information gain and empowerment on the loader, verified to be
identical to the reference code on sample episodes, with one deliberate
exception: the shipped `empowerment.py` passes Blahut–Arimoto the
transposed channel and near-zero rows for untried actions, where the
paper's text specifies uniform; the implementation here follows the text.
Every ordering the paper states reproduces on these numbers:

| group | entropy | information gain | empowerment |
|---|---|---|---|
| random | 1.77 | 0.14 | 39 |
| APT | 3.00 | 0.14 | 93 |
| NovelD | 3.64 | 0.20 | 151 |
| extrinsic DQN | 3.78 | 0.18 | 188 |
| children | 3.88 | **0.40** | 80 |
| adults | **4.96** | **0.41** | **269** |

Adults lead on all three scores; children match adults on information
gain; APT is the weakest agent on all three. The only score on which
humans are far ahead of every agent is information gain, which rewards
trying actions whose outcome is not yet known. This gap recurs in every
later chapter.

![The three exploration scores per group, side by side](../media/charts/exploration_metrics.png)

*Figure: the table above as a chart, with scripted OaK (chapter 3) added.
On entropy and empowerment an agent can match or exceed adults; no agent
of any kind approaches the humans' information gain.*

## Behaviour profiles (#5)

[`crafteroak/profiles.py`](../../crafteroak/profiles.py) computes, for any
group: unlock order, time allocation (idle, asleep, moving, acting,
crafting), spatial behaviour (revisits, share of map seen), and cause of
death. Death classification was validated against an instrumented
environment: 600 of 600 random-play deaths were correctly attributed,
which required three fixes (for example, an arrow deletes itself on the
frame it kills, so the cause is only visible one frame earlier).

| | adults | children | DQN extrinsic | random |
|---|---|---|---|---|
| idle | 38% | 45% | 2% | 42% |
| asleep | 0% | 0% | 17% | 19% |
| failing recipe presses | 2% | 2% | 19% | 20% |
| revisit rate | 0.18 | 0.19 | 0.37 | 0.47 |
| main death | zombie 67% | zombie 64% | vitals 51% | vitals 46% |

![Behaviour profile per group: idle, asleep, failing recipes, revisits](../media/charts/behaviour_profile.png)

*Figure: four of the profile measures. Humans (orange) idle and do not
sleep; the agents (blue) sleep, rarely idle, and spend a fifth of their
presses on recipes that cannot fire. Scripted OaK (aqua, chapter 3)
diverges in its own way: zero idle, 20% asleep.*

The six largest divergences, each with a suspected cause:

1. **Opening** (reward): DQN opens with sapling and plant, the cheapest
   unlocks; humans open with wood, table, tools.
2. **Sleep** (reward + budget): DQN sleeps 17% of steps; the median human
   never sleeps.
3. **Death** (reward): humans die fighting zombies around step 200; DQN
   dies of thirst at steps 340-410, the timeline of a drink meter it never
   refills, or of arrows.
4. **Failed recipes** (perception + reward): DQN spends 19% of steps on
   crafting actions that cannot fire.
5. **Revisiting** (perception): DQN revisits cells at twice the human rate
   yet covers less of the map, despite the humans idling 40% of the time.
6. **Idling** (budget): the signature of real-time human play.

Every agent built in the following chapters receives a row in these
tables.

![Adult opening vs agent opening](../media/opening_adult_vs_oak.gif)

*Clip: left, a real adult's first minutes; right, scripted OaK
(chapter 3) on its own world. The caption line under each title lists
unlocks as they occur. Both play the same opening (wood, table, pickaxe);
the agent needs a fraction of the steps.*

The next step is the first agent to profile: hand-written options, in
[chapter 3](03-scripted-oak.md).
