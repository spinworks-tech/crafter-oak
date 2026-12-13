# 1. Background: the paper, the environment, the plan

*2026-12-04 · commit `e2c55f9` · [next chapter →](02-groundwork.md)*

## The paper

Lidayan et al., *Intrinsically motivated humans and agents in open-world
exploration* (PNAS 2026), had adults, children and three DQN agents
(extrinsic reward, NovelD, APT) play a simplified Crafter with no
instructions, and scored all groups on achievements and on three
exploration measures: state entropy, information gain, and empowerment.
Their result: adults out-explored children, and both out-explored every
agent at 1M training steps. They also released the raw logs: every action,
position, inventory and achievement, per step, for every human and agent
episode (2.4 GB of npz files).

## The environment

`simple-crafter` is a 64×64 procedurally generated survival world observed
through a small window. It has 13 actions and 22 achievements, of which 17
are reachable in this variant (the iron-tool and stone-placing actions were
removed). An *achievement* is a first-time event such as collecting wood or
making a sword; the game counts them, and the count is the score used here. Play consists of collecting wood, building tables, crafting
pickaxes, mining stone and coal, fighting zombies and skeletons, and
keeping food, drink and energy above zero. Episodes are capped at 10,000
steps; the median human life is about 200.

The image the player sees is 9×9 cells, but two rows of it show the
inventory, so the visible part of the world is 9×7. The humans played in
real time, which matters later: 41-47% of logged human actions are `noop`
(no button pressed).

## Properties of the dataset

The first commit was a loader and a statistics pass. They established
constraints that all later work had to respect:

- The logs use stock Crafter's 17 action indices; the environment has 13.
  Actions are remapped by name, once, in one place.
- Record 0 of each file is the reset frame and is dropped.
- Humans never make iron tools. The deepest common unlocks are the stone
  pickaxe (10% of adult episodes) and the furnace (6%). Any human prior is
  therefore a shallow prior.
- Children and adults are disjoint sets of people; agent logs are 13 seeds
  × 5 evaluation episodes every 20k steps.
- Comparisons are made per **life** (one episode) and per **session** (a
  participant's ~5,000 steps), because humans respawn while agents are
  usually scored per episode. Adults: 5 achievements per life, 12 per
  session.

## Why Crafter is hard

Crafter (Hafner, 2021) was designed as a compact test of the abilities
flat RL handles worst, and the simplified variant keeps all of them:

- **Sparse, deep rewards.** Achievements form a tech tree: a stone pickaxe
  requires wood, a table, a wood pickaxe, stone, and a return to the
  table, dozens of correct steps in order with no intermediate reward.
  Credit assignment must span the whole chain.
- **Partial observability.** The agent sees a 9×7 window of a 64×64 world.
  Resources it has passed are off-screen, so deliberate behaviour requires
  some form of memory or search.
- **Procedural generation.** Every episode is a new map, so nothing can be
  memorised by position; policies must generalise over layouts.
- **Competing drives.** Food, drink and energy decay during exploration,
  and night brings zombies and skeleton arrows. Steps spent on the tech
  tree are steps not spent on survival, and death ends the life's
  progress.

A random agent unlocks about 3 of the cheapest achievements. Long
dependent chains under survival pressure, with no intermediate reward, is
the class of problem temporal abstraction is intended for, which makes
Crafter a natural testbed for the OaK ideas below.

## The baseline: DQN

Reinforcement learning (RL) trains an agent from reward alone, by trial and
error. The paper's agents are built on DQN (Mnih et al., 2015): a neural network
estimates the value of each action from pixels, the agent acts greedily on
the estimate, and learning is stabilised with experience replay and a
target network. DQN is the standard model-free baseline: it was the first
agent to reach human-level play across dozens of Atari games from raw
pixels with a single architecture and no game knowledge, and a decade of
follow-up work has made it well understood and well tuned. The paper adds
the usual remedy for sparse rewards, an intrinsic bonus, in two variants:
NovelD (reward for reaching novel states) and APT (reward for state-space
coverage), alongside the plain extrinsic version.

DQN is also flat by construction: one policy, one timescale, every
decision at the level of a single button press. On Crafter this limit is
visible. In 1M steps the best variant (extrinsic) reaches 7 achievements
per life, the front of the tech tree, and the behavioural analysis in
chapter 2 shows the mechanism: it never learns to refill its drink meter,
spends a fifth of its steps on recipes that cannot fire, and dies with its
vitals at zero. The baseline is strong; the problem is of the class it
handles worst.

## The alternative: options and OaK

**OaK** is Richard Sutton's shorthand for *Options and Knowledge*, the
agent architecture he has described in recent talks as the long-range goal
of the [Alberta Plan for AI Research](https://arxiv.org/abs/2208.11173)
(Sutton, Bowling & Pilarski, 2022), a twelve-step research program for
understanding intelligence through continual reinforcement learning from
experience. The plan's later steps concern temporal abstraction: discover
subtasks, learn options that solve them, learn models of those options,
and plan with the models.

An **option** (Sutton, Precup & Singh, 1999) is a temporally extended
action: a *policy* (a rule for which button to press in each situation)
together with a *termination condition* (a rule for when to stop), so that
the agent can decide at the level of "get wood" rather than "press left". In the
full OaK architecture the loop is open-ended: the agent discovers features
of its state worth attaining, poses the subtask of attaining each one,
learns an option per subtask, distills what each option does into
predictive knowledge, and plans over that knowledge, so that abstraction
is constructed from experience rather than given.

### Why options fit Crafter

Cutting the game at its achievements addresses each difficulty above. The
long, sparsely rewarded chain becomes a set of short tasks: "get wood"
succeeds or fails within tens of steps, and reports which. What remains for
the top level is ordering 16 such tasks, not 10,000 button presses. The
competing drives stop being a conflict inside one policy and become an
explicit scheduling decision ("drink now, mine later"). And the achievement
counters supply what the full OaK architecture would otherwise have to
discover: a list of things worth attaining, each with a checkable test of
success. Crafter is therefore an OaK problem with the discovery step
already solved.

## What this project implements

That reduced form of the architecture:

- one **worker** option per achievement, which stops when its counter rises
  (or when it cannot continue);
- a **manager** that selects which worker runs and when to interrupt it.

![The two levels of the agent](../media/charts/oak_architecture.png)

*Figure: the manager, the workers and the game. The example strip is
illustrative.*

The full architecture would plan with learned models of the options; this
project does not. The manager is instead hand-written, or trained with RL
adapted to decisions that last a variable number of steps (semi-MDP PPO,
chapter 5). Any intermediate reward belongs inside a worker; the manager is
rewarded only for achievements, so that there is nothing for it to game.

The aim is to measure what this structure adds over flat DQN on a benchmark
where humans are the reference. The options frame also works in the other
direction, as a way to analyse how people break the game into goals.

## The four research questions

Referred to as Q1-Q4 from here on.

1. **Q1 benchmark.** Does an OaK agent exceed the paper's DQNs, and the
   adults, at comparable budgets?
2. **Q2 human priors.** What does seeding the agent with human play gain,
   and what does it cost? The data can enter in three places: the workers'
   starting weights, the manager's preferences, or the choice of options.
3. **Q3 behaviour.** Score aside, does the agent play like a person, and
   where does it diverge?
4. **Q4 adults vs children.** Can the agent be steered toward an
   adult-like or child-like profile, and does that explain the human
   difference?

The first requirement for answering any of them is a measurement pipeline
that scores agents and humans in the same way. That is
[chapter 2](02-groundwork.md).
