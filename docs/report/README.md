# crafter-oak: the journey so far — agenda

A long-form report of everything done in this project between 2026-12-04 and
2026-12-11, for readers who want more than the tweet threads. Chapters are in
chronological order, which here is also logical order: each piece of work was
a prerequisite for the next. Numbers in the chapters are final; the running
log they come from is [docs/progress.md](../progress.md), and full tables live
with each run under [learning/](../../learning/).

## The one-paragraph version

Lidayan et al. (PNAS 2026) had adults, children and three DQN agents play a
simplified Crafter, and found humans out-explore the agents. We asked: what
does an **options agent** do on the same benchmark — OaK, after Sutton's
*Options and Knowledge* architecture from the Alberta Plan: small
terminating skills under a manager (chapter 1 unpacks the term) —, and what do the **human recordings** buy as a prior?
Answers so far: hand-written options hit the game's ceiling (16 achievements
vs DQN's 7 and adults' 5 per life); a manager *learned* from reward over
those options nearly matches that (15) in DQN's budget; learned workers,
once trained from the states the manager calls them in, give 10, above DQN;
human data speeds
learning where tasks are about finding things, makes the opening human-like,
and costs score whenever it is kept against the reward's will; and children
turn out to choose like adults — what differs is execution, mostly idling.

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
  numbers, then what they mean. GIFs from [docs/media](../media/) illustrate
  the behaviours the numbers describe.
- All comparisons are medians and quartiles over ≥ 40 episodes × 3 seeds,
  with verdict rules fixed on the GitHub issue *before* the runs — a
  convention carried over from the sibling project
  [gta1-gym](https://github.com/spinworks-tech/gta1-gym).
- The four research questions (Q1 benchmark, Q2 human priors, Q3 behaviour,
  Q4 adults vs children) are defined precisely on the
  [wiki](https://github.com/spinworks-tech/crafter-oak/wiki/Research-Questions).
