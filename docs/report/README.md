# OaK in Crafter: options agents and human priors on the Lidayan et al. benchmark

A technical report on the work in this repository between 2026-12-04 and
2026-12-12. Chapters are ordered chronologically, which here coincides with
logical order: each piece of work is a prerequisite for the next. The
numbers in the chapters are final. The running log they come from is
[docs/progress.md](../progress.md); full tables accompany each run under
[learning/](../../learning/).

## Abstract

Lidayan et al. (PNAS 2026) compared adults, children and three DQN agents
in a simplified Crafter environment and found that humans out-explore the
agents. This report addresses two questions on their benchmark: how an
options agent performs there (OaK, after Sutton's *Options and Knowledge*
architecture from the Alberta Plan: temporally extended skills with
termination conditions, selected by a manager; chapter 1 defines the term),
and what the released human recordings contribute as a prior. Results to
date: hand-written options reach the environment's ceiling of 16
achievements per life, against 7 for DQN and 5 for adults; a manager
trained by reinforcement learning alone over those options reaches 15
within DQN's training budget; with the skills learned as well, the agent
reaches 10 once its workers are trained from the states the manager calls
them in, still above DQN. Human data accelerates learning on tasks that
consist of locating and approaching a target, makes the opening sequence
human-like, and reduces score whenever it is retained against the return.
Finally, the children in the dataset select goals the same way the adults
do; the groups differ in execution, and the largest transferable component
of that difference is idling.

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
Orange: humans. Chapters 3-5 construct the aqua rows from top to bottom.*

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
can learn. Each aqua row below it replaces one hand-written level with a
learned one, and the drop in score measures what that level contributed.
The human rows are per life; over a whole session of roughly 5,000 steps
(several lives), adults reach 12 achievements and children 10.

## Chapters

| # | chapter | period | issues | question |
|---|---|---|---|---|
| 1 | [Background: the paper, the environment, the plan](01-background.md) | 2026-12-04 | — | motivation and definitions |
| 2 | [Groundwork: loader, metrics, recorder, behaviour profiles](02-groundwork.md) | 12-04 → 12-08 | #3 #4 #5 | a common measurement pipeline for humans and agents (Q3) |
| 3 | [Scripted OaK: workers and the tech-tree manager](03-scripted-oak.md) | 12-08 | #1 #2 | the value of options plus game knowledge (Q1) |
| 4 | [Learned workers: behaviour cloning vs from scratch](04-learned-workers.md) | 12-09, 12-12 | #6 #11 #12 | the value of human data at the worker level (Q2 method 1) |
| 5 | [The manager: human order as prior, and learning it from reward](05-manager-and-priors.md) | 12-10 | #7 #8 #15 | the value of human data at the manager level (Q1, Q2 method 2) |
| 6 | [Children vs adults: per-group cloning and the manager's objective](06-children-vs-adults.md) | 12-11 | #9 | the source of the adult-child difference (Q4) |
| 7 | [Findings](07-findings.md) | — | — | cross-cutting conclusions |
| 8 | [Open problems](08-open-threads.md) | — | #12 #9 | what remains unanswered |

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
