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

### Why Crafter is hard

Crafter (Hafner, 2021) was designed as a compact stress test of exactly the
abilities flat RL is worst at, and the simplified variant keeps all of them:

- **Sparse, deep rewards.** Achievements sit on a tech tree: a stone pickaxe
  needs wood → table → wood pickaxe → stone → back to the table, dozens of
  correct steps in order, with nothing along the way saying you are on the
  right track. Credit assignment has to span the whole chain.
- **Partial observability.** The agent sees a 9×9 window of a 64×64 world.
  Resources it has walked past are off-screen; doing anything deliberate
  requires some form of memory or search.
- **Procedural generation.** Every episode is a new map, so nothing can be
  memorised by position — policies must be general over layouts.
- **Competing drives.** Food, drink and energy decay while you explore, and
  night brings zombies and skeleton arrows. Every step spent on the tech
  tree is a step not spent surviving; dying resets all progress within the
  life.

A random agent unlocks about 3 of the cheapest achievements. This difficulty
profile — long dependent chains under survival pressure, no intermediate
reward — is precisely the shape of problem temporal abstraction is supposed
to address, which is why it is a natural testbed for the OaK ideas below.

### The baseline: why DQN, and why it is a strong one

The paper's agents are built on **DQN** (Mnih et al., 2015): learn a neural
network that estimates the value of each action from pixels, act greedily on
it, and stabilise the learning with experience replay and a target network.
DQN is the canonical model-free baseline for good reason — it was the first
agent to reach human-level play across dozens of Atari games from raw pixels
with one architecture and no game knowledge, and a decade of descendants has
made it a tuned, well-understood workhorse. The paper strengthens it further
with the standard cure for sparse rewards, intrinsic bonuses: **NovelD**
(reward for crossing into novel states) and **APT** (reward for state-space
coverage), alongside the plain extrinsic version.

It is also, by design, *flat*: one policy, one timescale, every decision at
the level of a single button press. On Crafter that shows. In 1M steps the
best variant (extrinsic) reaches 7 achievements per life — the front of the
tech tree — and the behavioural analysis in chapter 2 shows how: it never
learns to refill its drink meter, wastes a fifth of its steps on recipes that
cannot fire, and dies of neglect. The baseline is strong; the problem is
shaped against it.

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

### Why OaK fits Crafter

Crafter's difficulty profile and the options recipe are almost mirror images
of each other. The game's sparse, deep reward becomes dense and shallow once
cut at the achievements: "get wood" succeeds or fails within tens of steps,
so each worker faces a short-horizon task with a crisp success signal, and
the brutal credit-assignment problem shrinks to the manager's much smaller
one — ordering 16 options rather than 10,000 button presses. The competing
drives (tech tree vs survival) stop being a single policy's internal
conflict and become the manager's explicit scheduling decision. And the
achievement counters hand us, for free, the one thing the full OaK vision
still has to discover for itself: a set of features worth attaining, each
with a checkable termination test. Crafter is, in effect, an OaK problem
with the subtask-discovery step already done.

This project implements that deliberately cut-down slice of the vision: the
"features worth attaining" are *given*, not discovered — the achievement
counters —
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
