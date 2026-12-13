# Learned manager on achievement reward only (#8)

A manager net chooses which of the 16 scripted workers from
[#1](../workers/README.md) runs next. It is trained with PPO for 1M env steps
(the paper's DQN budget) on one reward: the number of new achievements. There is
no shaping and no death penalty. The workers stay scripted, so the result
measures the manager alone. Code:
[`crafteroak/learned_manager.py`](../../crafteroak/learned_manager.py),
[`train.py`](train.py), evaluation through
[`eval_manager.py --manager`](../manager/eval_manager.py).

## Setup

- **Choice.** At every option exit, a masked categorical over the 16 options.
  An option is masked if `Worker.start` refuses it (missing inputs, energy
  full), or if it just exited without taking a step, so the manager cannot
  stall. Achievements already unlocked are *not* masked, because wood, stone
  and drink are needed again.
- **Observation** (94 numbers): inventory, which of the 16 are unlocked, the
  start mask, failures per option, the last option and whether it unlocked
  something, whether each of 9 materials is on the remembered map and how
  far, distance to and count of zombies, skeletons, cows and arrows in view,
  daylight, sleeping, and time.
- **Two arms.**
  - **flat:** the net makes every choice. A running option ends only on its
    own exit (success, failure, budget); nothing preempts it.
  - **rules:** the scripted manager's steps 1-3 stay (refill vitals, fight a
    zombie within 4, cheap sleep, and the preemption they share). The net
    replaces step 4, the tech-tree order and its dependency resolution.
    This arm tests goal ordering alone.
- **Episodes.** One life, up to 10,000 steps, ending early once all 16
  are unlocked. They start from the 256 training worlds of #6 (env seeds
  1000-1015, fresh creature RNG each time), never the evaluation worlds.
- **PPO.** Semi-MDP: each choice is discounted by `0.999 ** steps it took`,
  λ = 0.95, 4,000 env steps per update, 2 actor processes, minibatch 64,
  4 epochs, entropy 0.01, 3 critic-only warm-up updates. Separate 2×256
  actor and critic MLPs. About 30k choices in 1M steps.
- **Cost.** 1M steps took 23 min (flat) and 27-28 min (rules) per seed on two
  cores, after a worker speed-up made for this issue (`go_and` plans to a
  precomputed set of standing cells and skips the search when no target is
  known; 186 → ~400 steps/s, same paths; checked step by step in
  `tests/test_workers.py`).

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/train.py --arm flat --seed 0
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --manager runs/manager \
    --arm flat --name oakflat --record runs/rec --chunks 2 --out learning/learned_manager/results_flat.json
.venv/bin/python learning/learned_manager/analyse.py
.venv/bin/python learning/learned_manager/plot.py
```

## Q1 row (2026-12-10)

40 episodes × 3 seeds on the evaluation worlds (the same ones the scripted
manager is scored on). The net trained with seed *s* plays env seed *s*.
Choices are sampled, not greedy. Exploration scores are from `crafteroak.metrics` on the
recordings (25 episodes per seed), and the scripted row is from its recording
in the same format.

| agent | achievements / life, median [q1, q3] | mean | entropy | info gain | empowerment |
|---|---|---|---|---|---|
| scripted OaK | 16 [15, 16] | 15.0 | 4.84 | 0.15 | 541 |
| **learned manager, rules** (seed medians 16 / 15 / 15) | **15 [14, 16]** | 14.6 | 5.59 | 0.24 | 1051 |
| **learned manager, flat** (15 / 15 / 15) | **15 [14, 15]** | 13.7 | 5.34 | 0.34 | 699 |
| DQN extrinsic, final checkpoint | 7 [6, 8] | 6.7 | 3.78 | 0.18 | 188 |
| adults, per episode / whole session | 5 [4, 7] / 12 [11, 14] | 5.7 | 4.96 | 0.41 | 269 |

Paired by world, resampled within seed (`analyse.py`):

| manager | mean by step 200 | mean, whole life | Δ vs scripted [95% CI] | died | median length | opening TV to adults |
|---|---|---|---|---|---|---|
| scripted | 11.4 | 15.0 | | 36/120 | 598 | 0.83 |
| rules | 11.5 | 14.6 | −0.5 [−1.0, 0.1] | 67/120 | 632 | 0.92 |
| flat | 11.5 | 13.7 | −1.3 [−1.9, −0.7] | 110/120 | 387 | 0.95 |

![learning curves](curves.png)

Training-episode achievements against env steps. Thin lines: seeds;
thick: their mean. Training worlds, so not the same numbers as the table.

## Option-choice histogram (evaluation, learned choices only)

| option | flat | rules |
|---|---|---|
| collect_drink | 22.6% | 0.3% |
| collect_wood | 17.3% | 25.4% |
| collect_stone | 7.2% | 9.7% |
| collect_coal | 6.9% | 7.1% |
| eat_cow | 6.4% | 0.2% |
| defeat_skeleton | 5.4% | 10.6% |
| place_furnace | 5.0% | 8.7% |
| collect_iron | 4.7% | 9.2% |
| make_wood_sword | 4.7% | 6.1% |
| collect_sapling | 3.6% | 4.5% |
| wake_up | 3.5% | 0.3% |
| place_plant | 3.3% | 4.0% |
| place_table | 3.3% | 4.9% |
| make_wood_pickaxe | 3.1% | 4.3% |
| make_stone_pickaxe | 3.1% | 4.4% |
| defeat_zombie | 0.0% (1 of 4,293) | 0.3% |
| choices per episode | 35.8 | 26.6 |

No option takes over. In the rules arm the net leaves refills and zombies to
the scripted rules (under 0.5% each) and spends its choices on the tech tree.
The flat net takes on the refills itself: a quarter of its choices are
drink, 6% cows, 3.5% sleep.

## What was learned

- **A learned manager reaches the scripted level within the DQN's budget.**
  Both arms get a median of 15 per life against DQN's 7, from the same 1M
  steps of achievement reward. The gap to the hand-ordered tech tree is
  0.5 achievements (rules; CI touches 0) and 1.3 (flat). Most of what the
  hand-written manager knows can be learned from the reward in 1M steps,
  given the options. The workers still carry the game knowledge, so this
  is not a like-for-like comparison with DQN, which learns from pixels.
- **It learns a different opening.** Both nets start with `collect_sapling`
  → `place_plant` (first unlock in 117/120 flat episodes; median step 7 and
  9-10, against 50 and 66 for scripted),
  because these are the two cheapest unlocks. By step 200 the learned managers
  are level with scripted (11.5 vs 11.4). The opening is *further* from the
  adults' (total variation 0.92-0.95 vs 0.83): reward alone does not make it
  more human.
- **Flat never learns `defeat_zombie`.** It made 12-25% of choices in the
  first update and under 0.5% from 100k steps on, in all three seeds. An
  early zombie hunt with no preemption (1,000-step budget, vitals draining, night)
  often ends in death, so the option looks worthless and is never tried again
  late in the episode, when it would be the last unlock. defeat_zombie is
  missing in 102/120 flat episodes; the scripted threat rule gets it in the
  rules arm (62% of episodes).
- **Without a death penalty, life after the last reachable unlock is worth
  nothing.** 66 of flat's 110 deaths come with 15 unlocked, a median 130 steps
  after the last unlock, mostly from vitals (59 deaths with a vital at 0,
  against 7 for scripted). The return is right that nothing is lost by then,
  but it means the agent dies where a human would keep playing.
  A per-episode count says nothing against it; a per-session one would.
- **Arrows are still the killer.** Arrows cause 38 (flat) and 46 (rules)
  deaths, against 24 for scripted. Both nets hunt skeletons early (first
  kill at median step 224-237, scripted 523), which means more time in the
  tunnels where skeletons shoot.
- **More exploration as a side effect.** The learned managers vary their
  option order between and within episodes, so they visit more
  (state, action) pairs. Information gain rises from 0.15 (scripted) to 0.24
  (rules) and 0.34 (flat), close to humans' 0.41, and entropy is above the
  adults'. Empowerment is higher partly because the rules arm lives longer.

## Not done here

- Starting from or regularising towards a human prior: done in #15,
  [below](#human-prior-as-the-initial-policy-15-2026-12-10).
- Learned workers under a learned manager (#12 first).
- The bug that cost a first set of runs: a leftover minibatch of one sample
  gives a NaN advantage std. Advantages are now normalised once per batch.

# Human prior as the initial policy (#15, 2026-12-10)

Does starting the flat manager from human play speed it up? #7 found the
human unlock order useless as a *fixed* goal order and left this open.

## The prior: the manager cloned on adult choices

Every achievement counter rise in a human life is one option choice
(repeats included: wood, stone, drink). The state is the record right after
the previous rise, rebuilt into the same 94 features the live manager
sees. The remembered map is replayed over the views, daylight is computed from
the step index (a human life is one env reset), and asleep is read from the
sprite. Failure counts are 0, since the logs show none
(`learned_manager.log_choices`; `tests/test_learned_manager.py` records a
scripted game and checks the rebuilt features against the live ones).
Adults give 8,800 choices from 23 people. One was dropped because the start
mask forbids it. Masked cross-entropy, with 4 participants held out
([`bc.py`](bc.py)):

| held-out choices (1,722) | log-likelihood / choice | accuracy |
|---|---|---|
| cloned manager | **−1.06** | **67%** |
| human choice frequencies, over the open options | −2.00 | 37% |
| uniform over the open options | −2.31 | |

Its choice mix matches the humans' (wood 38% vs 37%, stone 16% vs 18%,
drink 12% vs 13%, defeat_zombie 6% vs 6%).

## Arms

All flat, scripted workers, 1M steps × seeds 0-2, everything else as #8:

- **bc only:** the cloned net, no RL (the 0-step point).
- **bc:** the cloned net as PPO's starting policy (critic trained alone for
  the first 3 updates, as in #8).
- **bc+kl:** the same plus `0.1 · KL(π ‖ π_cloned)` over the open options, so
  the return can override the prior but pays for it.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/bc.py
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/train.py --arm flat --seed 0 \
    --init runs/manager/bc_adult.pt [--kl 0.1] --out runs/manager_bc[kl]
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --manager runs/manager_bc \
    --arm flat --name oakmgrbc --record runs/rec --no-reference --out learning/learned_manager/results_bc.json
```

(The cloned-only evaluation uses `--manager runs/manager_bconly`; its recordings are in `runs/rec/oakmgrbconly`.)

## Results

Verdict rules, fixed in the issue before the runs: *faster* if every prior
seed reaches a smoothed training score of 10 (13) before every scratch seed;
*better/worse* if the paired evaluation difference to #8's flat has a 95% CI
that excludes 0.

**Speed:** env steps (thousands) until the 10-update moving average of
training scores first reaches 10 and 13, per seed:

| arm | to 10 | to 13 | mean score over the first 250k | verdict |
|---|---|---|---|---|
| flat, scratch (#8) | 183 / 171 / 191 | 689 / 727 / 791 | 8.0 / 8.3 / 7.9 | |
| bc | 110 / 68 / 147 | 489 / 811 / 766 | 9.6 / 9.8 / 9.5 | **faster to 10**, not to 13 |
| bc+kl | 104 / 184 / 116 | never | 9.3 / 9.1 / 9.3 | not faster (one seed at 184 > 171) |

![learning curves, human prior](curves_prior.png)

**Evaluation**, 40 episodes × 3 seeds, paired by world (`analyse.py`):

| manager | achievements / life | mean | Δ vs flat [95% CI] | died | opening TV to adults | defeat_zombie choices | entropy | info gain | empowerment |
|---|---|---|---|---|---|---|---|---|---|
| flat, scratch (#8) | 15 [14, 15] | 13.7 | | 110/120 | 0.95 | 0.0% | 5.34 | 0.34 | 699 |
| bc only | 7 [4, 9] | 6.9 | −6.9 [−7.6, −6.1] | 120/120 | **0.34** | 3.7% | 5.28 | 0.35 | 445 |
| bc | 15 [14, 15] | 13.9 | +0.2 [−0.5, 0.8] | 101/120 | 0.93 | 0.2% | 5.66 | 0.26 | 977 |
| bc+kl | 14 [11, 15] | 12.1 | **−1.6 [−2.4, −0.8]** | 111/120 | 0.63 | 1.1% | 5.71 | 0.31 | 993 |

Adults to themselves: opening TV 0.31; adults per episode 5 [4, 7], DQN
extrinsic final 7 [6, 8].

## What was learned

- **The prior buys the first ~100k steps and nothing after.** From the
  cloned start, every seed reaches 10 achievements per training episode
  40% sooner (68-147k vs 171-191k steps). By 13 the arms overlap, and at
  1M the final score is the same (+0.2, CI across 0). The cloned net
  already knows the cheap repeated choices (wood, stone, drink, a table);
  the late game (iron, skeletons, furnace) is where scratch spends its
  steps, and humans rarely played that far.
- **Unconstrained, the reward erases the human prior.** The bc arm ends
  with an opening as far from adults as scratch's (TV 0.93 vs 0.95) and
  drops `defeat_zombie` the same way (3.7% of choices → 0.2%).
- **Holding on to the prior costs achievements.** With the KL term, the
  opening stays half-human (TV 0.63) and zombie fights stay at 1.1%, but
  the score is 1.6 lower. In #7 the human order was a poor fixed policy;
  here human choices and the achievement return pull apart again, at a
  measurable price.
- **The cloned manager alone is a human-like agent.** With no RL it scores 7
  [4, 9] per life, the same as DQN after 1M steps and above adults per
  episode. Its opening is as close to adults as adults are to each other
  (TV 0.34 vs 0.31), and its information gain (0.35) is the closest of any
  agent to the humans' 0.41. It dies in every episode: 34 deaths to zombies
  it chose to fight, as humans do.

# Adult-like vs child-like managers (#9, Q4 experiment 1, 2026-12-11)

Does a manager cloned on children play like a child? Same pipeline as #15:
`bc.py --group child` clones the manager on children's option choices, the
clone plays the 120 evaluation worlds with no RL, and the clone is also used as
PPO's start. Workers are the scripted ones, so only the manager differs.
The verdict rules were [fixed on the issue](https://github.com/spinworks-tech/crafter-oak/issues/9#issuecomment-7615987022)
before the runs.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/bc.py --group child
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --manager runs/manager_bconly_child \
    --arm flat --name oakmgrbconlychild --record runs/rec --no-reference --out learning/learned_manager/results_bconlychild.json
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/train.py --arm flat --seed 0 \
    --init runs/manager/bc_child.pt --out runs/manager_bcchild
.venv/bin/python learning/learned_manager/groups.py     # tables below, also in groups.md
```

## The child clone

Children give 3,586 choices from 25 people (7 dropped by the start mask).
Their choice mix differs a lot from the adults': wood 54% vs 37%, stone 1.3%
vs 16%. The clone fits them about as well as the adult clone fits adults
(held out: −1.05 nats per choice, 69%; choice frequencies −1.46, 54%).

## A. Child clone vs adult clone, no RL

Means per life. Humans: every non-trial life, with the gap bootstrapped over
participants. Clones: 40 lives × env seeds 0-2 on the same worlds, paired by
world. *Child-like* means the clone gap has the human gap's sign and a CI
that excludes 0.

| measure | adults | children | children − adults [95% CI] | adult clone | child clone | child − adult clone [95% CI] | child-like? |
|---|---|---|---|---|---|---|---|
| achievements | 5.7 | 4.1 | **−1.6 [−2.6, −0.6]** | 6.9 | 6.3 | −0.5 [−1.2, 0.1] | no |
| repeat share | 66% | 62% | −4.3 [−9.1, 0.0] | 71% | 74% | +3.2 [0.3, 6.5] | humans do not differ |
| repeat share, first 200 steps | 65% | 61% | −4.1 [−8.6, 0.1] | 68% | 72% | +4.0 [0.7, 7.3] | humans do not differ |
| achievement rises per 100 steps | 8.6 | 6.2 | **−2.4 [−3.7, −1.2]** | 10.6 | 11.8 | +1.1 [−0.4, 2.7] | no |
| idle (`noop`) | 38% | 44% | +5.3 [−1.4, 11.7] | 0% | 0% | (no option presses `noop`) | |
| asleep | 2.4% | 3.1% | +0.8 [−0.6, 2.1] | 1.8% | 1.5% | −0.2 [−1.2, 0.8] | humans do not differ |
| revisit rate | 20% | 20% | +0.1 [−2.6, 2.8] | 26% | 21% | −5.0 [−11.2, 1.1] | humans do not differ |
| map seen, first 200 steps | 8.4% | 7.3% | **−1.1 [−1.8, −0.5]** | 17.2% | 17.0% | −0.2 [−2.1, 1.6] | no |
| life length | 224 | 200 | **−23 [−41, −7]** | 323 | 323 | +1 [−24, 24] | no |
| reach `make_wood_pickaxe` | 48% | 34% | −14 [−32, 4] | 55% | 56% | +1 [−10, 12] | humans do not differ |
| reach `collect_stone` | 27% | 20% | −7 [−22, 8] | 53% | 53% | 0 [−11, 11] | humans do not differ |
| reach `place_furnace` | 5.6% | 1.1% | **−4.5 [−10.2, −0.3]** | 14.2% | 6.7% | **−7.5 [−14.2, −1.7]** | yes |
| reach `make_stone_pickaxe` | 10.5% | 2.2% | **−8.4 [−16.3, −2.0]** | 19.2% | 25.0% | +5.8 [−3.3, 14.2] | no |

Opening distance (TV between first-3-unlock distributions): adult clone to
adults 0.34, to children 0.45; child clone to adults **0.31**, to children
0.40; adults to children 0.33. The child clone opens like an adult.

Verdict: **not shallower** (−0.5, CI crosses 0; one of four depth markers
moves the children's way, one the other way). It **repeats more**, but
children repeat less than adults, so that is not child-like. **Idling** is
outside the option set. On five of the six measures where children
differ from adults, the child clone does not.

## Why: children choose like adults and execute slower

Each clone was scored on both groups' held-out choices. The adult clone was
also refitted on child-sized subsamples of the adult data, to rule out
data size:

| clone | adults held out | children held out |
|---|---|---|
| adult clone (7,078 training choices) | −1.06 (67%) | **−1.00 (70%)** |
| child clone (2,914) | −1.20 (65%) | −1.05 (69%) |
| adult clone, 2,914 choices (mean of 5 draws) | −1.11 (65%) | **−1.03 (70%)** |

An adult clone predicts children's choices at least as well as a clone of
children does, even with the same amount of data. Given the same state,
children pick the same option adults would. Their different choice mix
comes from the states they reach. They reach fewer of the deep ones
because each step of the tree takes them longer and their lives are
shorter:

| option | adults, median steps | children | children / adults [95% CI] |
|---|---|---|---|
| collect_wood | 7 | 10 | **1.43 [1.12, 1.43]** |
| collect_stone | 5 | 6 | **1.20 [1.17, 1.62]** |
| make_wood_sword | 4 | 6 | 1.50 [1.00, 3.00] |
| place_table | 10 | 11 | 1.10 [0.82, 1.62] |
| defeat_zombie | 13 | 15 | 1.15 [0.92, 1.33] |
| collect_drink, make_wood_pickaxe | 1, 5 | 1, 5 | 1.00 |

(Steps from the previous achievement rise; medians of integers, so the CIs are coarse.)

Over the option layer, an adult-vs-child difference therefore belongs in the
**workers**: how fast and how reliably each option runs. It does not belong
in the manager. The clones share the scripted workers, so they cannot show it.
The next test is per-group *workers* (#6 cloned on one group's segments)
under either manager.

## B. The child clone as PPO's start

Flat arm, 1M steps × seeds 0-2, as in #15 with `--init runs/manager/bc_child.pt`.
Env steps (thousands) until the 10-update moving average of training scores
first reaches 10 and 13 (all rows from `plot.py`):

| start | to 10 | to 13 | mean score over the first 250k |
|---|---|---|---|
| scratch (#8) | 184 / 172 / 191 | 690 / 727 / 791 | 8.5 / 8.8 / 8.5 |
| adult clone (#15) | 110 / 68 / 148 | 489 / 811 / 767 | 9.9 / 10.2 / 10.0 |
| child clone | 131 / 75 / 123 | 502 / 671 / 609 | 9.7 / 10.3 / 9.6 |

![learning curves, adult vs child start](curves_groups.png)

| manager | achievements / life | mean | Δ vs adult start [95% CI] | died | opening TV to adults / children |
|---|---|---|---|---|---|
| from the adult clone (#15) | 15 [14, 15] | 13.9 | | 101/120 | 0.93 / 0.93 |
| from the child clone | 15 [14, 15] | 13.4 | −0.5 [−1.2, 0.2] | 113/120 | 0.77 / 0.79 |

Verdict: the child start **reaches 15**, and is **neither faster nor slower**
than the adult start (the seeds interleave at both thresholds). Like the
adult start, it is faster to 10 than scratch in every seed. Unlike the adult
start, it is also faster to 13 in every seed (671k at most, against 690k at
the earliest for scratch). With 3 seeds this is a weak hint, not a result.
Its opening also stays closer to humans after RL (TV 0.77 vs 0.93). No rule
was fixed for that, so it is an observation only.

## What was learned (#9, experiment 1)

- **A manager cloned on children does not play like a child.** It is no
  shallower than the adult clone (−0.5 achievements per life, CI across 0).
  It opens like an adult (TV 0.31 to adults, 0.40 to children), and it
  matches the human gap on only one of six measures where children differ
  (`place_furnace`).
- **Children choose like adults.** Given the same state, an adult clone
  predicts children's option choices at least as well as a child clone does,
  with the same amount of data (−1.03 vs −1.05 nats). The children's
  different choice mix (more wood, almost no stone) comes from the
  states they get to, not from preferring different goals there.
- **The difference is execution.** Children take 1.43× the steps per wood and
  1.2× per stone, see less of the map in 200 steps, and die 23 steps sooner.
  Under an options agent, those are properties of the workers and of
  survival, not of the manager.
- **The starting prior's group doesn't matter for RL.** Starting from either
  clone, PPO gets to 15 per life on the same schedule.

Per-group workers, the second half of experiment 1, are in
[learning/bc_workers](../bc_workers/README.md#per-group-workers-9-q4-experiment-1-2026-12-11):
they carry the children's idling over (42.6% vs 37.2% of steps; humans
43.8% vs 38.4%), but not their lower depth.

# The manager's objective (#9, Q4 experiment 2, 2026-12-11)

Does rewarding the manager with one of the paper's exploration scores,
instead of achievements, make it play like a person? The rules were posted on
[#9](https://github.com/spinworks-tech/crafter-oak/issues/9) before the runs.

**Setup.** The flat arm of #8 (scripted workers, PPO, 1M steps × seeds 0-2,
same hyperparameters); only the reward changes. The reward for a choice is C ×
the rise in the life's score on the paper's transition table, so a life's
return is its score:

- **entropy**: of the life's state marginal (C = 2.4);
- **information gain**: Σ log(1 + N(s, a)), the count bonus whose average
  per transition is the paper's information gain (C = 0.52). A
  per-transition reward can't divide by the life's length;
- **empowerment**: Σ over states of 1-step capacity (C = 0.86);
- **achievements**: the #8 flat arm, reused.

The state, action set and table are those of `crafteroak.metrics`, built live
by [`crafteroak/intrinsic.py`](../../crafteroak/intrinsic.py). A test checks
that they equal the table built from the recorded log, and that each return
equals its metric. C puts an untrained manager's median life return at 3, its
median achievement count. A run took 31 min (entropy), 35 (information gain)
or 50 (empowerment, which solves the life's table exactly at every choice),
against 23 for #8.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/train.py --arm flat --seed 0 \
    --objective entropy --scale 2.4 --out runs/manager_entropy
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --manager runs/manager_entropy \
    --arm flat --name oakentropy --record runs/rec --no-reference --out learning/learned_manager/results_obj_entropy.json
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/objectives.py > learning/learned_manager/objectives.md
```

(`info_gain` with `--scale 0.52` and `--name oakinfogain`; `empowerment` with
`--scale 0.86` and `--name oakempowerment`.) Full output:
[objectives.md](objectives.md).

## Verdicts

**1. Manipulation check: passed by all three.** Each arm raises its own score
per life well above the achievement arm's: entropy +1.07 nats [0.91, 1.23],
count bonus +50 [39, 62], empowerment +39 bits [28, 50].

**2. Unlock order: no arm is human-like; all are closer than achievements.**
The yardsticks: TV 0.32 between halves of the adults, 0.34 from children to
adults.

| reward | opening TV to adults [95% CI] | to children | minus achievement arm | most common opening |
|---|---|---|---|---|
| achievements (#8) | 0.95 [0.93, 0.98] | 0.94 | | sapling → plant → wood (60%) |
| **entropy** | **0.56** [0.55, 0.61] | 0.65 | −0.38 [−0.42, −0.34] | **wood → table → sword (49%)**, wood → table → pickaxe (34%) |
| information gain | 0.78 [0.73, 0.83] | 0.82 | −0.17 [−0.23, −0.12] | drink → wood → wake up (12%) |
| empowerment | 0.60 [0.54, 0.68] | 0.62 | −0.35 [−0.42, −0.27] | wood → drink → table (17%) |
| adults | 0.32 (split half) | 0.34 | | wood → table → sword (21%), wood → table → pickaxe (13%) |

Rewarded by entropy, with no human data, the manager's two most common
openings are the adults' two most common, in the same order. It plays them
in 83% of lives, where adults play them in 34%, and that concentration is
what keeps its TV at 0.56.

**3. Curve shapes: reproduced by every arm, so they are not diagnostic.**
Share of a 12-life gain reached by life 6:

| | participants | entropy | empowerment | entropy > empowerment |
|---|---|---|---|---|
| adults | 22 | 0.72 | 0.46 | 22/22 |
| children | 10 | 0.73 | 0.47 | 10/10 |
| achievements (#8), control | 9 | 0.68 | 0.47 | 9/9 |
| entropy | 9 | 0.77 | 0.50 | 9/9 |
| information gain | 9 | 0.70 | 0.52 | 8/9 |
| empowerment | 9 | 0.71 | 0.53 | 9/9 |

The control passes too, with a fixed policy that learns nothing between
lives. So "entropy plateaus while empowerment grows steadily" follows from
the two scores: entropy is a log of a distribution that settles, and
empowerment is a sum over states that keeps adding new ones. It says nothing
about how humans explore.

## Descriptive

| reward | achievements / life | median length | entropy | info gain | empowerment | repeat share | stone pickaxe reached |
|---|---|---|---|---|---|---|---|
| achievements (#8) | 15 [14, 15] | 387 | 5.34 | 0.34 | 699 | 64% | 89% |
| entropy | 7 [6, 8] | 352 | **6.68** | **0.49** | 1273 | 90% | 14% |
| information gain | 7 [6, 8] | 794 | 5.89 | 0.20 | 1145 | 87% | 0% |
| empowerment | 9 [7, 11] | 702 | 6.39 | 0.32 | **1741** | 82% | 46% |
| adults | 5 [4, 7] | 224 (mean) | 4.96 | 0.41 | 269 | 66% | 10% |

The exploration scores follow the Q1 table: per seed, 25 lives as one
participant, median over seeds. Lengths and repeat shares are per life; the
adult length is the mean.

![training curves](curves_objectives.png)

- **No objective reaches a smoothed 10 achievements in training.** All three
  settle at 7-9, between adults (5.7) and the #8 arm (14).
- **Each objective finds its own loop.**
  - Entropy: 43 wood and 16 tables per life. Every new wood count is a new
    state, because the state holds the inventory.
  - Information gain: 69 drinks and 11 wake-ups per life, the longest lives
    (median 794 steps). The count bonus keeps paying for repeats, at a
    falling rate.
  - Empowerment: drink, wood and sleep, with the most stone pickaxes (46%).
- **Maximising the count bonus lowers the paper's information gain** (0.20 vs
  0.34 for achievements). The paper's score is the bonus averaged over
  transitions. An agent that lives long, repeating itself, makes the sum
  large and the average small.
- **The entropy arm scores above adults on entropy and information gain**
  (6.68 vs 4.96, 0.49 vs 0.41). It is the first agent here to beat humans on
  information gain. But it repeats more than anyone (90% of achievement
  rises are repeats; humans 62-66%).

![entropy opening](../../docs/media/objective_entropy_opening.gif)

## What was learned (#9, experiment 2)

- **An entropy reward gives the manager the human opening.** Wood, then a
  table, then a sword or a pickaxe, learned from no human data. Its
  opening is closer to adults' than that of any manager trained with RL
  here (TV 0.56), including the one held to the human clone by a KL term
  (0.63). It is not human-like: it plays the human opening far more
  consistently than any person does.
- **None of the three objectives makes an agent child-like or adult-like.**
  Every arm is about as far from children as from adults. The human groups'
  openings are only 0.34 apart, so these agents don't come close enough to
  tell the two apart.
- **The paper's curve shapes are a property of the scores, not of the
  explorer.** A frozen achievement-trained policy reproduces them.
- **Rewarding exploration costs depth.** Every objective cuts achievements
  (15 → 7-9), and loops on whatever inflates its count: inventory states,
  drinks, sleep.

## Both levels learned (#16, 2026-12-13)

The flat arm of #8, same PPO settings and budget, trained over the learned
workers (`rl_near_mstart`; worker seed = manager seed). Rules were posted on
[#16](https://github.com/spinworks-tech/crafter-oak/issues/16) first.

```
for init in bc scratch; do for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/train.py --arm flat --seed $s \
      --workers runs/imitation/rl_near_mstart/$init --out runs/manager_oak$init
done; done
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --manager runs/manager_oakbc \
    --learned runs/imitation/rl_near_mstart/bc --arm flat --name oakboth_bc --record runs/rec \
    --chunks 2 --no-reference --out learning/learned_manager/results_bothbc.json
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/significance.py > learning/significance.md
```

The `_zeroshot` results put the #8 nets (trained on scripted workers) over the
learned ones without retraining. Numbers and verdicts:
[`../significance.md`](../significance.md).

