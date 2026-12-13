# OaK in Crafter: options agents and human priors on the Lidayan et al. benchmark

A technical report on the work in this repository between 2026-12-04 and
2026-12-13. The running log behind it is
[docs/progress.md](../progress.md); full tables accompany each run under
[learning/](../../learning/).

## Abstract

Lidayan et al. (PNAS 2026) had adults, children and three DQN agents
explore a simplified version of the survival game Crafter, and found that
humans out-explore the agents. This report puts an *options* agent on the
same benchmark. Its skills ("get wood", "make a pickaxe") are separate
sub-policies called workers, and a manager decides which one runs, after
the OaK (*Options and Knowledge*) architecture in Sutton's Alberta Plan.
Four questions are addressed.

- **Score.** With both levels hand-written, the agent reaches 16
  achievements per life, against 7 for DQN and 5 for adults. Learning the
  manager alone (hand-written workers kept) gives 15 within DQN's training
  budget. Learning the workers alone (hand-written manager kept) gives 12,
  above DQN but with 4.8 times DQN's environment steps plus human data. An
  agent with both levels learned has not been run.
- **Human data.** It speeds learning of skills that consist of finding and
  approaching something, and of the manager's early progress. It makes the
  agent's opening moves human-like. Where the agent is made to keep
  following it against what the reward favours, the score drops.
- **Behaviour.** Matching the humans' score does not make an agent behave
  like them.
- **Children vs adults.** In this data the two groups choose goals the same
  way and differ in how they carry them out. The largest part of that
  difference that cloning reproduces is time spent idle.

## How the agent is built

![The manager picks an option; the option's worker presses buttons until it succeeds or fails](../media/charts/oak_architecture.png)

*Figure: the two levels of the agent. The example strip at the bottom is
illustrative, not a recorded episode.*

The **manager** works on a slow timescale: it chooses a goal and waits. A
**worker** works on the fast one: it presses one button per step until its
goal is reached or it gives up, and control returns to the manager. A
worker together with its stopping rule is an *option*. Each level can be
hand-written or learned independently of the other, and most experiments in
this report change one level while holding the other fixed.

## Research questions

The work is organised around four questions, referred to as Q1 to Q4
throughout the report and in the figure titles.

| | name | question | where |
|---|---|---|---|
| **Q1** | benchmark | Does an options agent reach more achievements than the paper's DQN agents, and than adults, at comparable training budgets? | chapters 3-5 |
| **Q2** | human priors | What does seeding the agent with human play gain, and what does it cost? Three injection methods: (1) initialising the workers by behaviour cloning, (2) using the human unlock order as the manager's prior, (3) discovering the option set from the data (not started). | chapters 4, 5 |
| **Q3** | behaviour | Score aside, does the agent play like a person, and where does it diverge? | chapters 2, 3, 5 |
| **Q4** | adults vs children | Can the agent be steered toward an adult-like or a child-like player, and what produces the difference? | chapter 6 |

The full specification of each question, with its measure and the condition
for calling it answered, is on the
[wiki](https://github.com/spinworks-tech/crafter-oak/wiki/Research-Questions).

![Achievements per life: every agent and human group, median and quartiles](../media/charts/q1_achievements.png)

*Figure: the benchmark comparison (Q1). Achievements per life for every agent
and human group, median with quartiles. Aqua: this project's agents. Blue: the paper's baselines.
Orange: humans. Chapters 3-5 build the aqua agents.*

## The methods in the figure

Every agent plays under the same conditions: one life of up to 10,000
steps in a procedurally generated world, a new world each episode. The rows
differ in which level selects goals, which level executes them, and which
levels are learned rather than hand-written.

| row | goal selection (manager) | execution (workers) | learned | human data |
|---|---|---|---|---|
| **scripted OaK** | hand-written tech-tree rules | hand-written, one option per achievement | nothing; both levels encode the game's rules, so this row is an upper reference, not a learning result | none |
| **learned manager (flat)** | PPO-trained network over the 16 scripted workers (1M env steps, reward = new achievements, no shaping) | hand-written | goal selection | none |
| **learned OaK, BC + RL workers** | hand-written tech-tree rules | per-worker networks, behaviour-cloned from the human segments ending in each achievement, then fine-tuned with PPO from manager-visited start states | execution | 136k human state–action pairs initialise the workers |
| **learned OaK, scratch workers** | hand-written tech-tree rules | per-worker networks, PPO from random initialisation, same budget and masks | execution | none |
| **DQN extrinsic** | none; a single flat policy maps pixels to actions, trained 1M steps on achievement reward (the paper's agent, final checkpoint) | — | everything | none |
| **DQN NovelD / APT** | as above, with an added intrinsic bonus: novelty (NovelD) or state-space coverage (APT) | — | everything | none |
| **random** | uniform random actions | — | nothing | none |
| **adults / children** | human play, real time, no instructions, ~20 minutes per participant | — | — | are the data |

"Scripted" therefore means hand-written: both the 16 skills and the rules
that order them encode full knowledge of the game, and that row measures
what the options structure plus game knowledge is worth, not what an agent
can learn. Each of the other aqua rows replaces exactly one of the two
hand-written levels with a learned one, and the drop in score measures what
the hand-written version of that level contributed.
The human rows are per life; over a whole session of roughly 5,000 steps
(several lives), adults reach 12 achievements and children 10.

## Chapters

Read them in order: each builds on the one before. The order is also
chronological with one exception. The worker retraining of 12-12 (#12) is
reported in chapter 4, next to the workers it fixes, although the work in
chapters 5 and 6 was done before it.

| # | chapter | period | issues | question |
|---|---|---|---|---|
| 1 | [Background: the paper, the environment, the plan](01-background.md) | 2026-12-04 | — | motivation and definitions |
| 2 | [Groundwork: loader, metrics, recorder, behaviour profiles](02-groundwork.md) | 12-04 → 12-08 | #3 #4 #5 | a common measurement pipeline for humans and agents (Q3) |
| 3 | [Scripted OaK: workers and the tech-tree manager](03-scripted-oak.md) | 12-08 | #1 #2 | the value of options plus game knowledge (Q1) |
| 4 | [Learned workers: behaviour cloning vs from scratch](04-learned-workers.md) | 12-09, 12-12, 12-13 | #6 #11 #12 | the value of human data at the worker level (Q2 method 1) |
| 5 | [The manager: human order as prior, and learning it from reward](05-manager-and-priors.md) | 12-10 | #7 #8 #15 | the value of human data at the manager level (Q1, Q2 method 2) |
| 6 | [Children vs adults: per-group cloning and the manager's objective](06-children-vs-adults.md) | 12-11 | #9 | the source of the adult-child difference (Q4) |
| 7 | [Findings](07-findings.md) | — | — | cross-cutting conclusions |
| 8 | [Open problems](08-open-threads.md) | — | #12 #9 | what remains unanswered |

## TL;DR: does OaK beat DQN and the humans?

Status on 2026-12-13.

**Not yet as a learned agent.** The options agent scores significantly more
achievements than both DQN and the humans, but every version that has been
run has at least one of its two levels written by hand with knowledge of the
game's rules. An agent with both levels learned has not been run, so there is
no evidence either way on whether the OaK architecture beats them unaided.

**How to read the comparison.** A *lead* is our agent's average number of
achievements minus the other player's average. A positive lead means our
agent is ahead.

![Our agent averages 10.7, DQN 6.7 and adults 5.8; the leads are the gaps](../media/charts/lead_explained.png)

Averages from a limited number of games are uncertain, so each lead comes with
a 95% interval, the range the true lead plausibly lies in. In the chart below,
each dot is a lead and its bar is that interval. A bar that stays to the right
of the zero line means our agent is clearly ahead.

![Every lead over DQN and over adults, with intervals; all lie right of zero](../media/charts/leads.png)

The same numbers as tables. *Per life* is one game until death. *Per session*
is explained above the second table.

| agent | what is hand-written | per life | lead over DQN (6.7) | lead over adults (5.8) |
|---|---|---|---|---|
| learned workers, from human data | manager | 10.7 | +4.0 [+2.8, +5.2] | +4.9 [+3.7, +6.1] |
| learned workers, from scratch | manager | 8.2 | +1.5 [+0.2, +2.8] | +2.4 [+1.0, +3.7] |
| learned manager | workers | 13.7 | +7.0 [+5.9, +8.1] | +7.9 [+6.8, +9.0] |
| reference, nothing learned | both | 15.0 | +8.3 [+7.4, +9.2] | +9.2 [+8.2, +10.2] |

Humans restart several times in a session, so one life understates them. Over
the same number of steps as a typical adult session (about 4,400), counting
each achievement once:

| agent | what is hand-written | per session | lead over DQN (10.8) | lead over adults (12.1) |
|---|---|---|---|---|
| learned workers, from human data | manager | 14.7 | +4.0 [+3.2, +4.8] | +2.6 [+1.6, +3.7] |
| learned workers, from scratch | manager | 14.0 | +3.2 [+1.8, +4.4] | +1.9 [+0.3, +3.3] |
| learned manager | workers | 15.9 | +5.1 [+4.6, +5.7] | +3.8 [+2.9, +4.7] |

The agents are also ahead of children, per life and per session.

**Why this is not a like-for-like win:**

- **Game knowledge.** The hand-written level encodes the rules. The humans had
  no instructions, and DQN was given none. Even the "learned workers" were
  given one sub-goal and reward per achievement, restrictions on which buttons
  each may press, and training start states produced by the hand-written
  manager.
- **Input.** Our agents read the screen as a grid of named objects plus the
  inventory. DQN learns from pixels.
- **Experience.** The learned workers used 4.8M training steps, against 1M for
  DQN and a few thousand for a person. On learning speed the humans win by a
  wide margin.
- **Behaviour.** A higher score is not human-like play ([finding
  6](07-findings.md)).
- **Few training runs.** The learned agents have 3 training seeds each. All
  seeds are above the DQN and adult means, but intervals from 3 seeds are
  rough.

**What would settle it:** run the learned manager over the learned workers,
and compare that agent in the same way.

Method and full tables, including children:
[learning/significance.md](../../learning/significance.md), produced by
[learning/significance.py](../../learning/significance.py).

## Conventions

- Each chapter states the question, the method, the numbers, and the
  interpretation, in that order. Charts carry the aggregate comparisons;
  the GIF clips in [docs/media](../media/) each show a single example
  episode, slowed to roughly 4-7 frames per second, with a caption stating
  what the panels show.
- Chart colors are consistent throughout: **aqua** for this project's
  agents, **blue** for the paper's baselines (the DQN family and random),
  **orange** for humans. In worker-level charts the same split marks
  human-initialised (orange) against randomly initialised (blue) arms.
- All comparisons are medians and quartiles over at least 40 episodes × 3
  seeds, with verdict criteria fixed on the corresponding GitHub issue
  before the runs.
