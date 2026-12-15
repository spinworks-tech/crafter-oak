# OaK in Crafter: options agents and human priors on the Lidayan et al. benchmark

A technical report on the work in this repository between 2026-12-04 and
2026-12-14. The running log behind it is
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
  above DQN but with 4.8 times DQN's environment steps plus human data. With
  both levels learned it averages about 9.5, still above DQN and adults, on
  5.8 times DQN's steps.
- **Human data.** It speeds learning of skills that consist of finding and
  approaching something, and of the manager's early progress. It makes the
  agent's opening moves human-like. Once both levels are learned, it no
  longer raises the score. Where the agent is made to keep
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
| **both levels learned** | PPO-trained network over the learned workers (1M env steps) | the learned workers above, BC + RL or scratch | goal selection and execution | only in the BC + RL variant |
| **DQN extrinsic** | none; a single flat policy maps pixels to actions, trained 1M steps on achievement reward (the paper's agent, final checkpoint) | — | everything | none |
| **DQN NovelD / APT** | as above, with an added intrinsic bonus: novelty (NovelD) or state-space coverage (APT) | — | everything | none |
| **random** | uniform random actions | — | nothing | none |
| **adults / children** | human play, real time, no instructions, ~20 minutes per participant | — | — | are the data |

"Scripted" therefore means hand-written: both the 16 skills and the rules
that order them encode full knowledge of the game, and that row measures
what the options structure plus game knowledge is worth, not what an agent
can learn. The other aqua rows replace one or both hand-written levels with
learned ones, and the drop in score measures what the hand-written version
contributed.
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
| 5 | [The manager: human order as prior, and learning it from reward](05-manager-and-priors.md) | 12-10, 12-13 to 12-15 | #7 #8 #15 #16 #17 #18 #19 #20 #21 #22 | the value of human data at the manager level; both levels learned; option models and planning; generated skills (Q1, Q2 method 2) |
| 6 | [Children vs adults: per-group cloning and the manager's objective](06-children-vs-adults.md) | 12-11 | #9 | the source of the adult-child difference (Q4) |
| 7 | [Findings](07-findings.md) | — | — | cross-cutting conclusions |
| 8 | [Open problems](08-open-threads.md) | — | #12 #9 #20 #22 | what remains unanswered |

## TL;DR: does OaK beat DQN and the humans?

Status on 2026-12-13.

**Yes on score, under our test conditions; not on equal terms.** An agent
whose manager and workers are both learned, with no human data, averages 9.6
achievements per life against 6.7 for DQN and 5.8 for adults. Given the same
number of steps as an adult session, it collects 14.0 against adults' 12.1.
Both differences pass the rule fixed before the run ([#16](https://github.com/spinworks-tech/crafter-oak/issues/16)): the 95%
interval is above zero and every training seed is above the comparator.

**How to read the comparison.** A *lead* is our agent's average number of
achievements minus the other player's average. A positive lead means our
agent is ahead.

![Our agent averages 9.6, DQN 6.7 and adults 5.8; the leads are the gaps](../media/charts/lead_explained.png)

Averages from a limited number of games are uncertain, so each lead comes with
a 95% interval, the range the true lead plausibly lies in. In the chart below,
each dot is a lead and its bar is that interval. A bar that stays to the right
of the zero line means our agent is clearly ahead.

![Every lead over DQN and over adults, with intervals; all lie right of zero](../media/charts/leads.png)

The same numbers as tables. *Per life* is one game until death. *Per session*
is explained above the second table.

| agent | what is hand-written | per life | lead over DQN (6.7) | lead over adults (5.8) |
|---|---|---|---|---|
| **both levels learned, from human data** | neither policy | 9.3 | +2.6 [+1.1, +3.9] | +3.5 [+2.0, +4.9] |
| **both levels learned, no human data** | neither policy | 9.6 | +2.9 [+1.9, +3.9] | +3.8 [+2.7, +4.8] |
| learned workers, from human data | manager | 10.7 | +4.0 [+2.8, +5.2] | +4.9 [+3.7, +6.1] |
| learned workers, from scratch | manager | 8.2 | +1.5 [+0.2, +2.8] | +2.4 [+1.0, +3.7] |
| learned manager | workers | 13.7 | +7.0 [+5.9, +8.1] | +7.9 [+6.8, +9.0] |
| reference, nothing learned | both | 15.0 | +8.3 [+7.4, +9.2] | +9.2 [+8.2, +10.2] |

Humans restart several times in a session, so one life understates them. Over
the same number of steps as a typical adult session (about 4,400), counting
each achievement once:

| agent | what is hand-written | per session | lead over DQN (10.8) | lead over adults (12.1) |
|---|---|---|---|---|
| **both levels learned, from human data** | neither policy | 13.8 | +3.1 [+2.2, +4.0] | +1.7 [+0.7, +2.9] |
| **both levels learned, no human data** | neither policy | 14.0 | +3.2 [+1.9, +4.3] | +1.9 [+0.4, +3.2] |
| learned workers, from human data | manager | 14.7 | +4.0 [+3.2, +4.8] | +2.6 [+1.6, +3.7] |
| learned workers, from scratch | manager | 14.0 | +3.2 [+1.8, +4.4] | +1.9 [+0.4, +3.2] |
| learned manager | workers | 15.9 | +5.1 [+4.5, +5.7] | +3.8 [+2.9, +4.7] |
| reference, nothing learned | both | 16.0 | +5.2 [+4.8, +5.8] | +3.9 [+3.1, +4.7] |

The agents are also ahead of children, per life and per session.

**Why this is not a like-for-like win:**

- **Without the hand-designed skills the lead disappears.** With skills
  generated from observed features, no start conditions and no hand-made start
  states, the agent averages 5.2, below DQN and adults
  ([chapter 5](05-manager-and-priors.md), #20). Teaching its deep skills
  from balanced start states leaves the score at 5.0, because the manager
  does not learn to call them (#22).
- **The skills were designed by hand.** "Neither policy" means no decision
  rule was hand-written. People still chose the 16 skills, the test for each
  one's success, when each may start and which buttons it may press. The
  workers were also trained from start states produced by the hand-written
  manager.
- **Input.** Our agents read the screen as a grid of named objects plus the
  inventory. DQN learns from pixels.
- **Experience.** The fully learned agent used 5.8M training steps (4.8M for
  the workers, 1M for the manager), against 1M for DQN and a few thousand for
  a person. On learning speed the humans win by a wide margin.
- **Behaviour.** A higher score is not human-like play ([finding
  7](07-findings.md)). The fully learned agent dies in every episode and
  almost never fights a skeleton.
- **Planning is only a first step.** The agents in these tables learn by trial
  and error. Training the manager on lives imagined through a learned model of
  its options gets most of the 1M-step score in 100k steps. About half of
  that gain comes from the model and half from updating more
  ([chapter 5](05-manager-and-priors.md), #17-#19).
- **Few training runs.** There are 3 training seeds per agent, and only 2
  adult-length sessions per seed. The session lead over adults is the weakest
  result here.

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
  before the runs. The leads in the TL;DR are the exception: differences of
  means with 95% bootstrap intervals.
