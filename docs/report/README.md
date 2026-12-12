# OaK in Crafter: options agents meet the human exploration benchmark

A long-form report of everything done in this project between 2026-12-04 and
2026-12-12, for readers who want more than the tweet threads. Chapters are in
chronological order, which here is also logical order: each piece of work was
a prerequisite for the next. Numbers in the chapters are final; the running
log they come from is [docs/progress.md](../progress.md), and full tables live
with each run under [learning/](../../learning/).

## Abstract

Lidayan et al. (PNAS 2026) had adults, children and three DQN agents play a
simplified Crafter, and found humans out-explore the agents. We asked two
questions on their benchmark: what does an **options agent** do there — OaK,
after Sutton's *Options and Knowledge* architecture from the Alberta Plan:
small terminating skills under a manager (chapter 1 unpacks the term) — and
what do the **human recordings** buy as a prior? Answers so far: hand-written
options hit the game's ceiling (16 achievements per life, against DQN's 7
and the adults' 5); a manager *learned* from reward alone over those options
nearly matches that (15) in DQN's own budget; with the skills learned too,
the agent reaches 10 once its workers are trained from the states the
manager actually calls them in, still above DQN. Human data speeds learning
wherever the task is finding and approaching something, makes the opening
human-like, and costs score whenever it is held against the reward's will.
And the children in the dataset turn out to choose like the adults — what
differs is execution, mostly idling.

![Achievements per life: every agent and human group, median and quartiles](../media/charts/q1_achievements.png)

*The journey in one chart: achievements per life for every row of the Q1
table. Aqua is ours, blue the paper's baselines, orange the humans. Black
lines are quartiles. Chapters 3-5 build the aqua rows top to bottom.*

## The methods in the chart

Every agent plays the same game: one life, up to 10,000 steps, a fresh
procedurally generated world each episode. What differs is who chooses the
goals, who executes them, and what was learned rather than written by hand.

| row | the chooser (manager) | the skills (workers) | what is learned | human data |
|---|---|---|---|---|
| **scripted OaK** | hand-written tech-tree rules | hand-written, one per achievement | nothing — both levels engineered with full knowledge of the game's rules; the upper reference, not a learning result | none |
| **learned manager (flat)** | a PPO-trained network picks which scripted worker runs (1M env steps, reward = new achievements, no shaping) | hand-written | the choosing | none |
| **learned OaK, BC + RL workers** | hand-written tech-tree rules | networks, behaviour-cloned from the human play segments ending in each achievement, then fine-tuned with PPO from the states the manager calls them in | the skills | yes — 136k human state–action pairs seed the workers |
| **learned OaK, scratch workers** | hand-written tech-tree rules | networks, PPO from a random start, same budget and masks | the skills | none |
| **DQN extrinsic** | no decomposition — one flat policy maps pixels to button presses, trained 1M steps on achievement reward (the paper's agent, final checkpoint) | — | everything | none |
| **DQN NovelD / APT** | as above, with an intrinsic bonus added: novelty crossings (NovelD) or state-space coverage (APT) | — | everything | none |
| **random** | uniform random button presses | — | nothing | none |
| **adults / children** | people playing in real time, no instructions, ~20 minutes each | — | — | they *are* the data |

So yes — "scripted" means hand-made: a programmer wrote both the 16 skills
and the rules that order them, and that row measures what the options
*structure* plus game knowledge is worth, not what an agent can learn. Each
aqua row below it replaces one hand-written level with a learned one, and
the score drop measures what that level knew. The human rows are per life;
over a whole ~5,000-step session (several lives), adults reach 12 and
children 10.

## Chapters

| # | chapter | period | issues | question |
|---|---|---|---|---|
| 1 | [Background: the paper, the environment, the plan](01-background.md) | 2026-12-04 | — | why this project exists |
| 2 | [Groundwork: loader, metrics, recorder, behaviour profiles](02-groundwork.md) | 12-04 → 12-08 | #3 #4 #5 | can we measure humans and agents on one ruler? (Q3) |
| 3 | [Scripted OaK: workers and the tech-tree manager](03-scripted-oak.md) | 12-08 | #1 #2 | what do options + game knowledge buy? (Q1) |
| 4 | [Learned workers: behaviour cloning vs from scratch](04-learned-workers.md) | 12-09, 12-12 | #6 #11 #12 | what does human data buy a skill? (Q2 method 1) |
| 5 | [The manager: human order as prior, and learning it from reward](05-manager-and-priors.md) | 12-10 | #7 #8 #15 | what does human data buy the chooser? (Q1, Q2 method 2) |
| 6 | [Children vs adults: cloning per group, and the manager's objective](06-children-vs-adults.md) | 12-11 | #9 | what makes a child play like a child? (Q4) |
| 7 | [Findings: what we claim after one week](07-findings.md) | — | — | the cross-cutting conclusions |
| 8 | [Open threads](08-open-threads.md) | — | #12 #9 | what is not answered yet |

## How to read it

- Each chapter opens with what was at stake, then what was built, then the
  numbers, then what they mean. Charts carry the aggregate comparisons; the
  GIF clips from [docs/media](../media/) each show *one* example episode of
  the behaviour, slowed to roughly 4-7 frames a second, with an italic line
  underneath saying what to watch for.
- In every chart the colors mean the same thing: **aqua** our OaK agents,
  **blue** the paper's baselines (DQN family, random), **orange** humans. In
  worker charts the same split marks human-seeded (orange) vs blank-slate
  (blue) arms.
- All comparisons are medians and quartiles over ≥ 40 episodes × 3 seeds,
  with verdict rules fixed on the GitHub issue *before* the runs.
- The four research questions (Q1 benchmark, Q2 human priors, Q3 behaviour,
  Q4 adults vs children) are defined precisely on the
  [wiki](https://github.com/spinworks-tech/crafter-oak/wiki/Research-Questions).
