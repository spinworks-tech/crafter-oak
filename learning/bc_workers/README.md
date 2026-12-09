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
