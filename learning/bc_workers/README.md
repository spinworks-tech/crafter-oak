# Behaviour-cloned vs from-scratch learned workers, Q2 method 1 (#6)

Does initialising each achievement worker from human play help it learn?
One learned worker per achievement, behind the scripted worker's mask and
termination ([#1](../workers/README.md)), trained two ways with the same RL
budget:

- **BC + RL**: behaviour-cloned from the human segments that end in that
  achievement, then PPO;
- **scratch**: PPO from a random init.

Code: [`crafteroak/imitation.py`](../../crafteroak/imitation.py) (observation,
segments, noop treatments), [`crafteroak/learned.py`](../../crafteroak/learned.py)
(net, BC, PPO, `LearnedWorker`), [`run.py`](run.py) (stages and report).
Raw output: `results/`. Full report: [`report.md`](report.md).

```
CUDA_VISIBLE_DEVICES= .venv/bin/python -c "from crafteroak.imitation import build_dataset; build_dataset('data/humans_in_crafter_data', 'runs/imitation/segments.npz')"
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py worlds   # 3 min
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc       # ~25 min on 15 cores
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --mode drop   # ~3 h on 15 cores
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc --memory --modes drop   # #11
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --memory --mode drop    # ~6 h on 15 cores
.venv/bin/python learning/bc_workers/run.py report > learning/bc_workers/report.md
```

## Setup

| piece | choice |
|---|---|
| observation | what a person sees, from fields the logs and the env both have: the 9×7 semantic window around the player (one-hot, 19 ids), the 16 inventory counts / 9, facing (4 ways or asleep). The logs have no facing field: it is read from the arrow on the player sprite. [`tests/test_imitation.py`](../../tests/test_imitation.py) records a live game and checks that the log-side observation equals the live one on every step, through a night and a sleep |
| memory | #6: none, the net is reactive. #11 (`--memory`): also a 15×15 window of the remembered map around the player (one-hot over 14 values: never seen, 12 materials, off-map), written by the same `remember()` the scripted workers use and replayed over the logs the same way. Memory starts empty when the worker starts |
| data | adults + children, no `_trial` episodes: 136,247 (obs, action) pairs in 12,363 segments (19 of the 12,394 unlocks have no steps: two counters rose on one step, or at step 0) |
| net | separate actor and critic MLPs, 1,218 → 256 → 256; masked actions get −∞ logits |
| BC | masked cross-entropy, Adam 1e-3, ≥ 30 epochs and ≥ 1,500 gradient steps, best epoch on 15% held-out episodes |
| RL | PPO, 8 envs × 256 steps, 4 epochs, clip 0.2, entropy 0.01, γ 0.99, λ 0.95; first 5 updates train the critic only (both arms); **300k env steps per worker and seed** |
| reward | 1 when the worker's own counter rises, else 0. The episode ends on any exit (success, dead, budget, precondition). Nothing else |
| start states | the scripted eval fixture (items the worker needs, a table for `make_*`, food/drink/energy held). Training: 256 worlds from seeds 1000-1015, creature RNG reseeded per episode. Evaluation: the scripted table's worlds (`crafter.Env(seed)` reset 40 times, seeds 0-2), identical for every arm |
| seeds | 3 training seeds per arm; seed *s* evaluated on the 40 seed-*s* worlds, sampling from the policy |

Decision rules, written into `run.py` before the runs:

- curve metric: per training episode `0.99^steps` on success, else 0 (what
  PPO maximises, so it counts speed as well as success); AUC = mean over 20
  bins of the budget;
- **ceiling**: final success, 120 vs 120 episodes, Fisher exact p < 0.05;
- **speed**: BC + RL AUC above scratch in all 3 seed pairs, and by ≥ 0.05 on
  average (below in all 3 and by ≤ −0.05: slower).

## noop: which treatment

41% of adult and 47% of child actions are `noop`, and every worker masks it.
Three treatments, BC only, 16 workers × 3 seeds × 40 worlds each:

| treatment | what is trained on | noop share of labels | successes / 1,920 |
|---|---|---|---|
| **drop** | noop samples removed | 0% | **1,261** |
| collapse | one noop kept per run of noops, masked at inference | 25% | 1,242 |
| keep | all kept, masked at inference | 44% | 1,245 |

The treatments are equivalent: masking noop at inference renormalises the
other actions, and the policies' action histograms agree to within a point
(do 27-28%, moves 13-22% each, crafting and sleep about 1%). **`drop` is
used for RL**, because it is the simplest. With any of the three, noop never
reaches the env. Per-worker numbers are in [`report.md`](report.md).

## Q2 table (2026-12-09)

Success over 3 seeds × 40 worlds. Steps to success: median [q1, q3] over
successful episodes. Random: the scratch net before training (masked,
near-uniform).

| worker | human segments | random | BC only | BC + RL | scratch | steps, BC + RL / scratch | AUC, BC + RL / scratch | ceiling (p) | speed | scripted |
|---|---|---|---|---|---|---|---|---|---|---|
| collect_wood | 5,184 | 92 | 119 | 120 | 120 | 6 / 6 | 0.92 / 0.83 | same | **faster** | 120 |
| collect_sapling | 766 | 108 | 118 | 120 | 120 | 9 / 8 | 0.90 / 0.89 | same | same | 120 |
| collect_drink | 2,316 | 51 | 103 | 112 | 113 | 15 / 19 | 0.76 / 0.69 | same | **faster** | 119 |
| collect_stone | 1,087 | 60 | 104 | 117 | 114 | 18 / 20 | 0.67 / 0.60 | same | **faster** | 120 |
| collect_coal | 215 | 18 | 49 | 88 | 80 | 64 / 63 | 0.28 / 0.22 | same (0.32) | **faster** | 118 |
| collect_iron | 18 | 16 | 19 | 31 | 25 | 186 / 116 | 0.06 / 0.06 | same (0.45) | same | 116 |
| place_table | 632 | 120 | 120 | 120 | 120 | 1 / 1 | 0.99 / 0.99 | same | same | 120 |
| place_furnace | 30 | 120 | 120 | 120 | 120 | 1 / 1 | 0.99 / 0.99 | same | same | 120 |
| place_plant | 81 | 120 | 120 | 120 | 120 | 1 / 1 | 0.99 / 0.99 | same | same | 120 |
| make_wood_pickaxe | 378 | 50 | 77 | 120 | 120 | 3 / 3 | 0.94 / 0.92 | same | same | 120 |
| make_wood_sword | 553 | 48 | 40 | 120 | 120 | 3 / 3 | 0.93 / 0.93 | same | same | 120 |
| make_stone_pickaxe | 60 | 54 | 58 | 120 | 120 | 3 / 3 | 0.93 / 0.93 | same | same | 120 |
| eat_cow | 341 | 8 | 87 | 113 | 102 | 26 / 43 | 0.61 / 0.20 | **raises (0.033)** | **faster** | 120 |
| defeat_zombie | 574 | 0 | 30 | 45 | 20 | 320 / 324 | 0.10 / 0.02 | **raises (0.0004)** | **faster** | 103 |
| defeat_skeleton | 54 | 0 | 12 | 13 | 5 | 318 / 193 | 0.02 / 0.00 | same (0.084) | same | 118 |
| wake_up | 74 | 100 | 93 | 97 | 99 | 67 / 67 | 0.40 / 0.40 | same (0.87) | same | 101 |

Per seed, the AUC gain is positive in every seed for each worker marked
faster. For example eat_cow +0.44 / +0.42 / +0.37, collect_wood +0.07 /
+0.11 / +0.09, defeat_zombie +0.10 / +0.03 / +0.09; the last clears the
+0.05 bar only on average. Learning curves (5 bins of 60k steps):

| worker | arm | 60k | 120k | 180k | 240k | 300k |
|---|---|---|---|---|---|---|
| collect_wood | BC + RL | 0.89 | 0.93 | 0.93 | 0.94 | 0.94 |
| collect_wood | scratch | 0.60 | 0.83 | 0.89 | 0.91 | 0.93 |
| collect_coal | BC + RL | 0.17 | 0.26 | 0.31 | 0.34 | 0.35 |
| collect_coal | scratch | 0.12 | 0.20 | 0.24 | 0.27 | 0.30 |
| eat_cow | BC + RL | 0.43 | 0.60 | 0.65 | 0.67 | 0.71 |
| eat_cow | scratch | 0.03 | 0.10 | 0.17 | 0.26 | 0.42 |
| defeat_zombie | BC + RL | 0.11 | 0.08 | 0.11 | 0.08 | 0.10 |
| defeat_zombie | scratch | 0.01 | 0.01 | 0.01 | 0.03 | 0.04 |

All 16 workers: [`report.md`](report.md).

**Action histograms after RL** (evaluation): BC + RL moves 79%, do 19%,
sleep 1%; scratch moves 73%, do 25%, sleep 1%. Crafting and placing are
under 0.5% in both, because they succeed on the first press. No noop
(masked).

## What it says

- **Speeds learning: 6 workers.** collect_wood, collect_drink,
  collect_stone, collect_coal, eat_cow and defeat_zombie, all of them
  workers that need finding and walking up to something. The largest gain
  is eat_cow: chasing a moving cow is what humans demonstrate well and
  random exploration finds slowly (scratch is at 0.03 after 60k steps, BC +
  RL at 0.43).
- **Raises the ceiling at 300k: 2 workers.** eat_cow (113 vs 102) and
  defeat_zombie (45 vs 20). For eat_cow this probably reflects learning
  speed: the scratch curve is still rising at 300k. defeat_zombie is
  different: the scratch curve stays flat (0.01-0.04), so the prior
  supplies behaviour RL does not find in this budget.
- **Lowers the ceiling: none.** Human shallowness (no iron tools, 18 iron
  segments) does not hurt the worker: with the fixture handing over the
  pickaxes, the prior is weak, not wrong. Where humans are shallow is the
  manager's problem ([#7](https://github.com/spinworks-tech/crafter-oak/issues/7)).
- **Does nothing: 10 workers.** place_* and wake_up are solved about as well
  by the untrained policy (the tile ahead is placeable at spawn; pressing
  sleep is one of six allowed actions, and wake_up's failures are zombie
  deaths in the night, which neither arm avoids). collect_sapling is near
  that too (108/120 at random). make_* are learned to the ceiling by scratch
  within 60-120k steps. BC alone is no better than random
  on make_*: the human segments that end in a craft are mostly the walk to
  the table and the wood-gathering before it, and the one craft press per
  segment is a small share of the labels. collect_iron and defeat_skeleton
  stay at 4-26% in both arms: too few demonstrations (18 and 54), and a
  reactive policy without a remembered map dies in the tunnels (skeleton
  arrows, lava) or runs out of budget.
- **Learned workers are below scripted** on coal, iron, zombie, skeleton
  and eat_cow. The scripted workers plan on a remembered map, which these
  nets do not have. Adding memory is the obvious next variable; it went
  into both arms in #11 (next section) and did not close the gap.

Caveats: 300k steps per worker is small next to DQN's 1M for the whole game.
The ceiling verdicts are at that budget, not asymptotic. BC used adults and
children pooled; the per-group split is Q4
([#9](https://github.com/spinworks-tech/crafter-oak/issues/9)).

## With memory (#11, 2026-12-09)

Same data, budget, seeds, worlds and decision rules; both arms get the
15×15 remembered-map window (input 1,218 → 4,368). Tables:
[`report.md`](report.md), sections "with memory" and "Memory effect".

**Q2 with memory.** BC + RL faster on collect_wood (+0.08) and eat_cow
(+0.05); higher ceiling on defeat_zombie (17 vs 3 / 120, p = 0.0017);
**lower ceiling on make_stone_pickaxe** (110 vs 120, p = 0.0016: BC + RL seed 1
collapses in its last ~15k steps, down to 12-40 successes per ~45 training
episodes, and scores 30/40 at evaluation; the other five runs are 40/40). The other 13: no effect.
The prior still helps the creature workers, in a smaller way.

**Memory effect, same arm, reactive → memory** (success / 120):

| worker | BC + RL | scratch |
|---|---|---|
| eat_cow | 113 → 42 (p = 2e-23) | 102 → 28 (p = 1e-22) |
| defeat_zombie | 45 → 17 (p = 6e-5) | 20 → 3 (p = 3e-4) |
| defeat_skeleton | 13 → 2 (p = 0.006) | 5 → 7 |
| make_stone_pickaxe | 120 → 110 (p = 0.002) | 120 → 120 |
| the other 12 | no significant change | no significant change |

Memory raised no worker. It lowered the creature workers in both arms,
which rules out the human data as the cause. What the runs show:

- **BC overfits the larger input.** Held-out accuracy drops with memory
  on eat_cow (0.47 → 0.37), defeat_zombie (0.52 → 0.45) and
  make_stone_pickaxe (0.25 → 0.18), and is flat on wood, coal and
  skeleton. 225 extra one-hot cells, most of them unique to an episode,
  let the MLP memorise training episodes. Human memory also covers the
  whole life so far, while the worker's starts empty, a second shift.
- **PPO collapses on the moving targets.** Memory eat_cow policies die
  10-12 times in 40 episodes against 0-1 reactive, and one scratch seed
  presses move_left 8 times in 8,730 steps. The creature is in the 9×7
  view; the memory window is 3.6× more input that is mostly irrelevant to
  chasing it, through a plain MLP.
- **Where memory should help, it does not yet.** coal and iron (search
  underground, then go back) are unchanged: 79-88 and 25-31 / 120 in
  every arm, against 118 and 116 scripted.

So this says the encoding fails, not that memory is useless: a flat
one-hot map into an MLP is the wrong inductive bias. A convolutional
encoder over the map, or a coarser summary (direction and distance to the
nearest remembered material of each kind), is the next thing to try.

# Per-group workers (#9, Q4 experiment 1, 2026-12-11)

The manager half of #9 found that children choose options like adults and
differ in execution ([learned_manager](../learned_manager/README.md#adult-like-vs-child-like-managers-9-q4-experiment-1-2026-12-11)).
Here the workers are cloned per group. Rules were [fixed on the issue](https://github.com/spinworks-tech/crafter-oak/issues/9)
before the runs.

**What execution difference there is to copy.** Mean human steps per
achievement rise, children ÷ adults: wood 1.25 in total but 1.10 counting
active (non-`noop`) steps only, stone 1.49 / 1.26, table 1.26 / 1.07. Most
of the children's slowness is idling.

**Setup.**
- Behaviour cloning only, with no RL (#15: RL erases the human signature). 3 seeds.
- Cloned: the 9 workers with ≥ 96 child segments (wood, drink, stone, sapling,
  table, zombie, wood sword, wood pickaxe, cow). The other 7 stay scripted in
  every arm.
- Adults are subsampled per worker and seed to the children's segment count.
- Two noop treatments: **keep**, trained on every `noop` and allowed to press
  it (`LearnedWorker(idle=True)`), and **drop**, trained without `noop` and
  masked as in #6.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc --group child --modes keep drop \
    --workers collect_wood collect_sapling collect_drink collect_stone place_table \
              make_wood_pickaxe make_wood_sword eat_cow defeat_zombie     # and --group adult
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/groups.py      # level 1 -> groups.md
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --learned runs/imitation/bc_child/keep \
    --idle --name oakwchildkeep --record runs/rec --no-reference --out learning/bc_workers/results/mgr_child_keep.json
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/learned_manager/groups.py --pair \
    'adult workers=oakwadultkeep:learning/bc_workers/results/mgr_adult_keep.json' \
    'child workers=oakwchildkeep:learning/bc_workers/results/mgr_child_keep.json'   # -> groups_agent.md
```

## Level 1: each worker on its fixtures

120 fixture worlds per worker and group. Median steps per success, child ÷
adult, with a bootstrap CI ([groups.md](groups.md)). Human ratios are
of mean steps, in total / active only:

| worker | keep: child ÷ adult [95% CI] | drop: child ÷ adult [95% CI] | humans: total / active |
|---|---|---|---|
| collect_wood | **1.54 [1.18, 1.96]** | 1.00 [0.82, 1.31] | 1.25 / 1.10 |
| collect_drink | 0.92 [0.66, 1.54] | 1.13 [0.76, 1.70] | 0.99 / 1.01 |
| collect_stone | 1.05 [0.78, 1.50] | 1.09 [0.81, 1.60] | 1.49 / 1.26 |
| collect_sapling | 1.14 [0.85, 1.47] | 1.17 [0.87, 1.67] | 1.27 / 1.21 |
| place_table | 1.11 [0.70, 1.75] | 1.00 [0.75, 1.67] | 1.26 / 1.07 |
| eat_cow | 1.43 [0.87, 2.17] | 0.56 [0.36, 0.98] | 1.21 / 1.12 |
| others (zombie, sword, pickaxe) | 0.90-1.08, CIs across 1 | 0.69-1.86, CIs across 1 | |

The humans differ significantly on wood and stone (`groups.md` in
learned_manager). With the idles kept, the child wood worker is child-like
(1.54×); stone is not (1.05×). Dropping the idles removes the slowdown
everywhere. Success rates do not differ in either treatment, except place_table
under keep (adult 105, child 116 of 120, Fisher p 0.015) and wood pickaxe
under drop (60 vs 77, p 0.037).

## Level 2: the scripted manager over each worker set

40 lives × env seeds 0-2, paired by world (`groups_agent.md`). The exploratory
last block puts the child or adult manager clone (#9 first half) over the keep
workers, so both levels are cloned (`groups_both.md`; not in the rules).

| measure, mean per life | humans: children − adults | keep: child − adult workers | drop | both levels cloned (exploratory) |
|---|---|---|---|---|
| achievements | **−1.6 [−2.6, −0.6]** (5.7 → 4.1) | −0.3 [−0.8, 0.1] (4.4 → 4.1) | −0.1 [−0.7, 0.5] (5.5 → 5.4) | −0.2 [−0.5, 0.2] (3.3 → 3.1) |
| life length | **−23 [−41, −7]** | −8 [−36, 23] | −2 [−38, 32] | +6 [−17, 28] |
| idle share | +5.3 pts [−1.4, 11.7] (38.4 → 43.8%) | **+3.1 [1.1, 5.1]** (34.4 → 37.5%) | 0 | **+5.4 [3.1, 7.6]** (37.2 → 42.6%) |
| repeat share | −4.3 [−9.1, 0.0] | **−5.6 [−12.3, −2.0]** | −2.9 [−6.3, 1.5] | +0.5 [−3.4, 5.9] |
| map seen, first 200 steps | **−1.1 [−1.8, −0.5]** | −0.1 [−0.4, 0.3] | 0.0 [−0.5, 0.5] | −0.4 [−0.9, 0.2] |
| reach make_stone_pickaxe | **−8.4 [−16.3, −2.0]** | 0 (0% both) | 0.0 | 0 (0% both) |

Verdict against the rules: **keep is not child-like** on any measure where
children differ (achievements, life length, map seen, depth). The predicted
gaps in achievements and life length did not appear. Its significant gaps
(more idle, fewer repeats) have the children's sign, but the human gaps on
those two have CIs that touch 0, so the rule cannot count them. **Drop
shows no gap**, as predicted.

![same world, both levels cloned on children vs adults](../../docs/media/both_child_vs_adult_idle.gif)

## What was learned

- **Idling is the child signature that cloning carries over.** With both
  levels cloned and the idles kept, the agents idle 37.2% (adult data) and
  42.6% (child data) of their steps. Humans idle 38.4% and 43.8%. The wood
  worker cloned on children is 1.54× slower, all of it from idling.
- **Idling more does not make the agent shallower.** Under keep, the
  child-worker agent idles 3 points more, but its achievement rises per 100
  steps are no lower (+0.4 [−0.3, 1.2]), and its lives are as long as the adult
  arm's. They end on the same things (arrows, zombies, hunger), not on a clock.
  Children live 23 steps shorter than adults, and no cloned level reproduces
  that.
- **Cloned workers set a low ceiling.** BC-only workers fail recipes and
  rarely reach stone (8% of lives under keep), so depth markers sit at 0% in
  both arms and cannot show the children's gap. This is the #11 finding
  (learned workers fall apart under the manager) again, and #12 is its fix.
- **Q4 experiment 1, overall:** neither the manager nor the workers cloned on
  children reproduce the children's lower depth or shorter lives from
  matched data. What carries over is the time spent idle. Our hypothesis for
  the rest, not tested: cloning averages over participants, and the child
  gap lives in which children play deep at all (participant-level skill and
  survival), not in the average step.

# Start states from the manager (#12, fix 1, 2026-12-12)

Under the scripted manager the #6 workers fall apart: the whole agent gets
7 achievements per life where scripted workers get 16. Fix 1 trains
each worker from the states where the manager actually calls it, instead of
the fixture.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py starts              # start states
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py mstarts             # #6 nets on the manager starts
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --mode drop --starts manager   # ~3 h on 15 cores
.venv/bin/python learning/bc_workers/mstart.py > learning/bc_workers/mstart.md
```

**Start states** ([`crafteroak/starts.py`](../../crafteroak/starts.py)). The
scripted manager played 1,024 lives over the 256 training worlds (fresh
creatures each time), and the game was saved each time an option started:
the env, the remembered map and the step count. Up to 1,024 states per
worker are kept, a uniform sample (728 for defeat_skeleton, 822-1,035 for the
rest). Training resets restore one at random and reseed the creatures. For
evaluation, the same was done from 2 lives on each of the 40 evaluation worlds of
seed s: 40 states per worker per seed, 120 in all.

**Arms.** BC+RL and scratch, as in #6 (drop-mode BC init, 300k PPO steps,
3 seeds, vitals held, reward 1 on the worker's own success), except for
the starts. The comparison is against the #6 nets. Rules were posted on the
issue before the runs.

## What the shift was

The fixture always puts the table exactly 2 cells away: the first free cell
of the ring at distance 2, in all 40 evaluation worlds of seed 0. Under the manager the
table is 1 cell away in 67 of the 120 make_wood_pickaxe starts, 2 away in 22,
and 3-10 away in 31. The #6 net learned "step, then press". From an
adjacent table it may walk out of crafting range and then press the recipe
until the 100-step budget runs out (82-98 presses in the failures inspected).
The issue's guess, that the table was too far, was only part of it: most
starts have it too near.

![same manager start, fixture-trained vs manager-start-trained wood pickaxe worker](../../docs/media/mstart_wood_pickaxe.gif)

## Level 1: each worker on the manager starts

Success out of 120, #6 nets (old) vs trained from manager starts (new).
Fisher exact test, per init. The two right-hand columns are the old fixture
evaluation, run again for both net sets ([`mstart.md`](mstart.md)).

| worker | scripted | BC+RL, old → new | scratch, old → new | fixture BC+RL | fixture scratch |
|---|---|---|---|---|---|
| make_wood_pickaxe | 120 | 67 → 110 **helps** | 48 → 112 **helps** | 120 → 120 | 120 → 120 |
| make_wood_sword | 120 | 54 → 112 **helps** | 53 → 112 **helps** | 120 → 119 | 120 → 120 |
| make_stone_pickaxe | 120 | 27 → 58 **helps** | 31 → 56 **helps** | 120 → 119 | 120 → 102 **costs** |
| place_plant | 120 | 85 → 109 **helps** | 80 → 114 **helps** | 120 → 120 | 120 → 120 |
| collect_sapling | 101 | 94 → 117 **helps** | 102 → 119 **helps** | 120 → 120 | 120 → 120 |
| defeat_skeleton | 116 | 18 → 40 **helps** | 3 → 11 (p 0.05) | 13 → 31 | 5 → 3 |
| place_furnace | 120 | 108 → 116 | 107 → 116 **helps** | 120 → 120 | 120 → 120 |
| defeat_zombie | 90 | 34 → 42 | 25 → 4 **hurts** | 45 → 33 | 20 → 4 **costs** |
| eat_cow | 119 | 93 → 99 | 72 → 60 | 113 → 112 | 102 → 79 **costs** |
| collect_coal | 120 | 88 → 93 | 81 → 90 | 88 → 80 | 80 → 76 |
| collect_iron | 120 | 37 → 34 | 30 → 33 | 31 → 29 | 25 → 28 |
| the other 5 | 111-120 | 100-116 → 101-120 | 101-117 → 105-120 | no significant change | no significant change |
| all 16 | 1,857 | 1,265 → 1,502 | 1,194 → 1,402 | | |

- **Helps:** 6 workers in each arm: the wood pickaxe, wood sword, stone
  pickaxe, place_plant and collect_sapling in both, plus defeat_skeleton
  (BC+RL) or place_furnace (scratch).
- **Hurts:** only defeat_zombie in the scratch arm (25 → 4), which also
  drops on the fixture (20 → 4). The BC-initialised zombie worker does not
  drop. Our guess, not checked: the manager calls defeat_zombie at night,
  surrounded, and PPO from scratch never finds the reward there.
- **Costs on the fixture:** 3 workers, all in the scratch arm. BC+RL has
  none, so the BC prior also keeps the old competence.
- **Not fixed:** collect_iron (34 / 120 against 120 scripted) and collect_coal
  (93) do not move. Their gap is search, not where they start, so it belongs
  to fix 2 (map encoding).

## Level 2: the scripted manager over each worker set

40 lives × env seeds 0-2. The #6 nets were re-evaluated in the same run,
paired by world, 95% bootstrap CI over worlds within seed.

| workers | achievements / life | mean | new − old [95% CI] | make_wood_pickaxe | make_wood_sword | collect_stone | place_furnace | make_stone_pickaxe | collect_coal | collect_iron |
|---|---|---|---|---|---|---|---|---|---|---|
| BC+RL, #6 | 7 [5, 9] | 7.0 | | 54% | 29% | 28% | 7% | 9% | 9% | 2% |
| BC+RL, manager starts | **10 [8, 12]** | 9.6 | **+2.6 [+1.9, +3.3]** | 84% | 81% | 62% | 27% | 32% | 22% | 4% |
| scratch, #6 | 6 [4, 7] | 5.6 | | 32% | 14% | 11% | 1% | 2% | 1% | 0% |
| scratch, manager starts | **8 [5, 10]** | 7.4 | **+1.7 [+1.1, +2.3]** | 73% | 60% | 32% | 7% | 9% | 12% | 0% |
| scripted workers | 16 [15, 16] | 15.0 | | 99% | | | | | | |

**Gain** in both arms by the rule (CI above 0). The re-run #6 rows match
#11 (54% and 7.0 for BC+RL; 32% vs 29% and 5.6 for scratch). The BC prior's
lead over scratch grows from +1.4 to +2.2 achievements per life.

## What was learned

- **The workers were failing on where they started, not on what they
  knew.** The same budget, data and network, trained from manager starts,
  lifts the whole agent from 7 to 10 achievements per life. That puts
  learned OaK above the final DQN checkpoint (7 [6, 8]) for the first time.
- **The fixture was narrower than it looked.** "Table 2-5 cells away" was
  always 2 in practice, so the nets learned one distance. Any evaluation
  fixture should be checked for how much of the state it actually varies.
- **What is left is search and fights.** Between the new BC+RL agent and the
  scripted one, the biggest worker-level gaps are collect_iron (34 vs 120),
  make_stone_pickaxe (58 vs 120),
  defeat_skeleton (40 vs 116) and defeat_zombie (42 vs 90). Those are the
  workers the scripted versions solve with the remembered map, which is fix 2.

# Map memory as a summary (#12, fix 2, 2026-12-13)

Fix 1 left a gap in search and fights. #11's flat 15×15 one-hot window
(3,150 extra inputs) made every worker worse, so fix 2 gives the net a
compact summary of the same remembered map instead
([`imitation.near_summary`](../../crafteroak/imitation.py)). For "never
seen" and each of the 12 materials it gives four numbers, 52 in all:
- whether any cell of that kind is remembered;
- the offset (dx, dy) to the nearest one by walking distance, divided by 16
  and clipped to ±1;
- that distance, divided by 32 and capped at 1.

The summary covers the whole 64×64 remembered map, which is what the
scripted workers plan on. "Never seen" points to the nearest unexplored
ground.

```
# rebuild segments.npz (adds the `near` column; every other column is unchanged), then
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py bc --near --modes drop
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/bc_workers/run.py rl --near --mode drop --starts manager   # ~4.5 h on 15 cores
.venv/bin/python learning/bc_workers/near.py > learning/bc_workers/near.md
```

**Arm.** Fix 1 exactly (manager start states, drop-mode BC init, 300k PPO
steps, 3 seeds), plus the summary input. The baseline is the fix-1 nets.
Rules and predictions were posted on the issue before the runs. Computing the
summary costs 0.65 ms per step, which makes training about 1.5× slower.

## Level 1: each worker on the manager starts

Success out of 120, fix 1 (no memory) → with the summary. Fisher exact test,
per init ([`near.md`](near.md)).

| worker | BC held-out accuracy | BC+RL | scratch | fixture BC+RL | fixture scratch |
|---|---|---|---|---|---|
| make_stone_pickaxe | 0.25 → 0.37 | 58 → 113 **helps** | 56 → 109 **helps** | 119 → 120 | 102 → 120 |
| defeat_zombie | 0.52 → 0.50 | 42 → 49 | 4 → 32 **helps** | 33 → 41 | 4 → 27 |
| make_wood_sword | 0.45 → 0.43 | 112 → 118 | 112 → 119 **helps** | 119 → 120 | 120 → 120 |
| defeat_skeleton | 0.37 → 0.38 | 40 → 19 **hurts** | 11 → 14 | 31 → 17 **costs** | 3 → 5 |
| collect_coal | 0.35 → 0.37 | 93 → 103 | 90 → 97 | 80 → 92 | 76 → 80 |
| collect_iron | 0.35 → 0.27 | 34 → 45 (p 0.17) | 33 → 29 | 29 → 31 | 28 → 27 |
| eat_cow | 0.47 → 0.44 | 99 → 90 | 60 → 67 | 112 → 116 | 79 → 87 |
| the other 9 | within ±0.02, except place_furnace 0.24 → 0.29 | no significant change | no significant change | no drop flagged | no drop flagged |
| all 16 | | 1,502 → 1,574 | 1,402 → 1,509 | | |

- **BC no longer overfits.** Held-out accuracy is within ±0.02 on 12 of 16
  workers, while #11's window lost 0.07-0.10 on eat_cow, zombie and the
  stone pickaxe. It rises on the stone pickaxe (0.25 → 0.37) and the furnace
  (0.24 → 0.29). It falls on iron (0.35 → 0.27), which has only ~18 human
  segments, and a little on eat_cow (0.47 → 0.44).
- **The stone pickaxe nearly doubles, in both arms.** The split by table
  distance (BC+RL, all 120 starts, re-run per start) shows why:

  | table distance (cells) | starts | fix 1 | summary |
  |---|---|---|---|
  | 1 (adjacent) | 35 | 33 | 35 |
  | 2-9 | 40 | 20 | 37 |
  | 10+ (out of view) | 45 | **5** | **41** |

  The manager calls make_stone_pickaxe after mining stone, often far from
  the table it placed. Without memory, the worker cannot know where the
  table is once it is off screen. The summary's table entry points back to it.
- **Predictions vs outcome.** The stone pickaxe was predicted, and it came
  through. Coal (+10) and iron (+11, BC+RL) moved the right way but not
  significantly, so the prediction for the search workers is only half met. The
  crafting workers stayed flat, as predicted.
- **Not predicted:** scratch defeat_zombie recovers (4 → 32, the fix-1
  collapse undone), and BC+RL defeat_skeleton gets worse (40 → 19,
  and 31 → 17 on the fixture). Neither is explained yet.

![same manager start, table out of view: no memory vs the map summary](../../docs/media/near_stone_pickaxe.gif)

## Level 2: the scripted manager over each worker set

40 lives × env seeds 0-2, paired by world with the fix-1 evaluation, 95%
bootstrap CI over worlds within seed.

| workers | achievements / life | mean | summary − fix 1 [95% CI] | median length | wood pickaxe | stone | furnace | stone pickaxe | coal | iron |
|---|---|---|---|---|---|---|---|---|---|---|
| BC+RL, fix 1 | 10 [8, 12] | 9.6 | | 462 | 84% | 62% | 27% | 32% | 22% | 4% |
| BC+RL, summary | **12 [9, 13]** | 10.7 | **+1.1 [+0.4, +1.7]** | 491 | 87% | 72% | 48% | 59% | 42% | 15% |
| scratch, fix 1 | 8 [5, 10] | 7.4 | | 344 | 73% | 32% | 7% | 9% | 12% | 0% |
| scratch, summary | 8 [6, 11] | 8.2 | **+0.8 [+0.1, +1.6]** | 358 | 75% | 40% | 16% | 22% | 20% | 2% |
| scripted workers | 16 [15, 16] | 15.0 | | | 99% | | | | | |

**Gain in both arms** by the rule (CI above 0), so the conv-encoder arm is
not run. Every depth marker rises. In the BC+RL arm, stone-pickaxe reach
nearly doubles (32% → 59%), coal doubles (22% → 42%) and iron nearly
quadruples (4% → 15%). Iron rises at the whole-agent level even though
the worker-level change is not significant: more lives now reach the
point where the manager calls collect_iron at all.

## What was learned

- **Memory helps once it is in a form the network can use.** The same remembered
  map that hurt every worker as 3,150 one-hot cells adds +1.1 achievements per
  life as 52 numbers. #11's conclusion ("the encoding fails, not memory")
  holds.
- **The memory win is remembering where you left things.** The largest single
  effect is walking back to a table that is out of view (5 → 41 of 45). That is
  the same skill the scripted stone-pickaxe worker gets from its map.
- **#12 overall:** start states took learned OaK from 7 to 10 achievements
  per life, and the map summary took it from 10 to 12, against 16 scripted. What
  remains is fights (skeletons 19 / 120 BC+RL, zombies 49 vs 90) and iron (45
  vs 120).
