# 1. Background: the paper, the environment, the plan

*2026-12-04 · commit `e2c55f9` · [next chapter →](02-groundwork.md)*

## The paper

Lidayan et al., *Intrinsically motivated humans and agents in open-world
exploration* (PNAS 2026), put adults, children and three DQN agents
(extrinsic reward, NovelD, APT) into a simplified Crafter with no
instructions, and scored everyone on achievements and on three exploration
measures: state entropy, information gain, and empowerment. Headline: adults
out-explored children, and both out-explored every agent at 1M training
steps. Crucially, they released the raw logs — every action, position,
inventory and achievement, per step, for every human and agent episode
(2.4 GB of npz files).

## The environment

`simple-crafter`: a 64×64 procedurally generated survival world seen through
a 9×9 window. 13 actions, 22 achievements of which 17 are reachable here
(no iron tools, no stone placing — those actions were removed). You chop
wood, build tables, craft pickaxes, mine stone and coal, fight zombies and
skeletons, manage food, drink and energy, and die a lot. Episodes cap at
10,000 steps; a median human life is ~200.

Humans played in real time, which matters later: 41-47% of logged human
actions are `noop` — people thinking, not pressing.

## What "OaK" means: options, and the Alberta Plan

**OaK** is Richard Sutton's shorthand for **Options and Knowledge**, the
agent architecture he has been sketching in recent talks as the long-range
goal of the [Alberta Plan for AI Research](https://arxiv.org/abs/2208.11173)
(Sutton, Bowling & Pilarski, 2022) — a twelve-step roadmap for understanding
intelligence through continual reinforcement learning from experience, whose
later steps are exactly temporal abstraction: discover subtasks, learn
options that solve them, learn *models* of those options, and plan with the
models.

An **option** (Sutton, Precup & Singh, 1999) is a temporally extended
action: a policy plus a termination condition, so the agent can decide at
the level of "get wood" rather than "press left". In the full OaK vision the
loop is open-ended: the agent *discovers* features of its state worth
caring about, poses the subtask of attaining each one, learns an option per
subtask, distills what each option does into predictive knowledge, and plans
over that knowledge — abstraction built from experience, all the way up.

This project implements a deliberately cut-down slice of that vision,
carried over from our sibling project
[gta1-gym](https://github.com/spinworks-tech/gta1-gym): the "features worth
attaining" are *given*, not discovered — Crafter's achievement counters —
so there is one **worker** option per achievement, each terminating the
moment its counter rises, under a **manager** that picks which worker runs
and when to interrupt it (a choice we later learn with semi-MDP methods,
chapter 5, rather than plan with option models). Dense signals are allowed
only inside a worker behind a checkable termination test; the manager gets
no shaping it could farm. The question is what this structure buys against
flat DQN on a benchmark where humans are the reference — and the human logs
make it a two-way street: the options frame is also a lens for reading how
*people* decompose the game.

## The four questions

1. **Q1 benchmark.** Does an OaK agent beat the paper's DQNs, and adults, at
   comparable budgets?
2. **Q2 human priors.** What does seeding the agent with human play buy, and
   what does it cost? Three injection points: worker initialisation, manager
   prior, option discovery.
3. **Q3 behaviour.** Score aside, does the agent *play like* a person, and
   where exactly does it diverge?
4. **Q4 adults vs children.** Can the agent be steered to play adult-like or
   child-like, and does that explain the human difference?

## First contact with the data

The opening commit was a loader and a statistics pass, which surfaced the
traps everything later had to respect:

- The logs use stock Crafter's 17 action indices; the env has 13. Remap by
  name, once, in one place.
- Record 0 of each file is the reset frame; drop it.
- Humans never make iron tools. The deepest common unlocks are the stone
  pickaxe (10% of adult episodes) and the furnace (6%). Any human prior is a
  *shallow* prior.
- Children and adults are disjoint sets of people; agent logs are 13 seeds ×
  5 evaluation episodes every 20k steps.
- Compare per **life** (one episode) and per **session** (a participant's
  ~5,000 steps), because humans respawn and agents are usually scored per
  episode. Adults: 5 achievements per life, 12 per session.

With the data readable and its traps catalogued, the next step was a shared
ruler: metrics and a recorder so our agents and the humans produce logs the
same code can score. That is [chapter 2](02-groundwork.md).
