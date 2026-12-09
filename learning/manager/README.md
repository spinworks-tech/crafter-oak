# Scripted tech-tree manager, OaK v1 (#2)

The manager in [`crafteroak/manager.py`](../../crafteroak/manager.py) runs the
16 workers from [#1](../workers/README.md) for a whole episode. It gets no
reward and no shaping: its only signal is the achievement counters the
workers terminate on. This folder holds the evaluation (`eval_manager.py`)
and its raw output (`results.json`).

## How it chooses

Every time a worker exits, and on every step while one runs:

1. **Interrupts** (`_interrupt`, shared by choosing and preempting so they
   cannot disagree): a zombie within 2 cells → `defeat_zombie`; a refill in
   progress runs until the vital is at 9; a vital at the urgent level
   (drink/food ≤ 2, energy ≤ 1) → its refill (`collect_drink`, `eat_cow`,
   `wake_up`).
2. **Refills** when a vital reaches the low level (drink/food ≤ 4, energy ≤ 3).
3. **A zombie within 4** and health ≥ 4 → fight it (it is coming anyway).
4. **Cheap sleep:** `wake_up` not yet unlocked, energy below 9, full daylight
   → sleep now (~11 steps at energy 8, few zombies by day).
5. **Tech tree:** the first achievement in `ORDER` not yet unlocked, resolved
   through its inputs (no stone → `collect_stone` → no pickaxe →
   `make_wood_pickaxe` → no table within 25 steps → `place_table` → wood).

A failed worker waits `150 × failures` steps before it is offered again. The
episode ends when all 16 are unlocked, since nothing can raise the score after
that.

## Q1: achievements per episode (2026-12-08)

40 episodes × 3 env seeds, one life each, up to 10,000 steps. Reference rows
from the dataset file names. DQN "final checkpoint" is the last 5 evaluation
episodes of each of its 13 training seeds.

| agent | episodes | achievements, median [q1, q3] | mean | max |
|---|---|---|---|---|
| **scripted OaK, 5,000 steps** (seed medians 16 / 16 / 16) | 120 | **16 [15, 16]** | 15.0 | 16 |
| **scripted OaK, 10,000 steps** | 120 | **16 [15, 16]** | 15.0 | 16 |
| adults, per episode | 446 | 5 [4, 7] | 5.7 | 13 |
| children, per episode | 276 | 4 [2, 6] | 4.1 | 11 |
| DQN extrinsic, all checkpoints | 3250 | 6 [4, 7] | 5.6 | 11 |
| DQN extrinsic, final checkpoint | 65 | 7 [6, 8] | 6.7 | 10 |
| DQN NovelD, all checkpoints | 3250 | 3 [1, 4] | 2.9 | 10 |
| DQN NovelD, final checkpoint | 65 | 4 [2, 6] | 3.9 | 8 |
| DQN APT, all checkpoints | 3250 | 1 [1, 2] | 1.6 | 6 |
| DQN APT, final checkpoint | 65 | 0 [0, 1] | 0.6 | 3 |
| random, per episode | 297 | 3 [1, 3] | 2.5 | 6 |
| adults, whole session (union of all lives) | 23 people | 12 [11, 14] | 12.1 | 15 |
| children, whole session (union of all lives) | 25 people | 10 [8, 11] | 9.6 | 14 |

The two budgets are identical: the longest episode ended at step 2,235
(median length 598 [396, 866]), all 16 unlocked in 87/120. The agent's
ceiling is 16 of the 17 this env allows: eat_plant has no worker, and five
are unreachable (four need actions this env removed, diamond needs an iron
pickaxe); the adults' best session reached 15.

**Read this with care.** The comparison is not like for like:

- The workers are hand-written with full knowledge of the rules (recipes,
  that `do` on grass yields saplings, that zombies chase greedily). Humans
  got no instructions; DQN learned from reward. The row measures what the
  options *structure* plus game knowledge buys, not what was learned.
- A human episode is one life: median length 203 steps (adults; children
  191), 41% of it `noop`, because play was real-time. The fairer human number at a ~5,000-step budget is the
  per-participant union (12), which scripted OaK beats within one life at a
  median of ~600 steps.
- Perception is matched (the 9×7 local view, remembered), reaction time is
  not.

### Unlocks

| achievement | episodes | median step of first unlock |
|---|---|---|
| collect_wood | 100% | 5 |
| place_table | 100% | 9 |
| make_wood_pickaxe | 99% | 15 |
| make_wood_sword | 98% | 24 |
| collect_sapling | 95% | 50 |
| wake_up | 96% | 59 |
| place_plant | 95% | 66 |
| collect_drink | 98% | 80 |
| eat_cow | 97% | 106 |
| collect_stone | 98% | 109 |
| make_stone_pickaxe | 93% | 137 |
| place_furnace | 93% | 162 |
| collect_coal | 94% | 171 |
| collect_iron | 92% | 219 |
| defeat_zombie | 81% | 309 |
| defeat_skeleton | 72% | 523 |

### Action histogram (checked, as the issue asks)

sleep 20.3%, move_up 17.8%, move_down 17.6%, move_left 16.3%, move_right
16.0%, do 11.0%, each place/make action 0.1–0.2%, **noop 0%**. No degenerate
action. The movement directions are balanced. Sleep is the largest single
action because a sleeping player sends `sleep` every step for 10–90 steps;
adults spend 0.3% of their actions on it (children 0.4%). This is the first
behavioural difference for Q3.

## Failure modes

- **Deaths 36/120: arrows 24, zombies 5, vitals 7.** Arrows dominate:
  `defeat_skeleton` (the last goal) and iron mining send the agent into
  tunnels, where skeletons shoot from up to 5 cells and retreat. Most of
  these deaths come after 15 achievements, so they cost at most one.
- **Vitals (7).** A world with no cows nearby: `eat_cow` explores out its
  budget, cools down, and food reaches 0. Water is never the problem.
- **Two bugs found and fixed along the way, both worth knowing:**
  1. `World.nearby` slices `[x-1:x+2]`, so on the map's top/left edge the
     slice is empty and crafting never works there, table or not.
     `Make._at` now refuses those cells.
  2. Preemption and choosing must use the same rule. With separate rules, two
     low vitals interrupted each other every step and neither was ever
     refilled (half of the first test episodes starved).
- **The env is not deterministic across processes.** `_balance_object`
  indexes a list built from a `set` of objects (ordered by memory address),
  so creature spawns differ between runs of the same seed. Within one
  process, runs repeat exactly. The world map itself is always the same.

## Learned workers under the manager (#11, 2026-12-09)

The same manager, worlds and rules, with every worker replaced by a
`LearnedWorker` from [learning/bc_workers](../bc_workers/README.md) (PPO
300k steps; the net for env seed *s* is the one trained with seed *s*). The
scripted worker still decides when an option can start and when it ends.
Four agents: {behaviour-cloned + RL, scratch} × {reactive, 15×15 remembered
map}.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --learned runs/imitation/rl/bc --name oakbc --record runs/rec --out learning/manager/results_oakbc.json
```

(`--learned runs/imitation/rl_mem/bc --name oakbcmem` for the memory nets;
`scratch` for the other arm. The recorded folder name, up to the first `_`,
is the group name in `metrics` and `profiles`.)

| agent | episodes | achievements, median [q1, q3] | mean | max | episode length |
|---|---|---|---|---|---|
| scripted OaK | 120 | 16 [15, 16] | 15.0 | 16 | 598 [396, 866] |
| **learned OaK, BC + RL** (seed medians 7 / 6 / 6) | 120 | **6 [5, 9]** | 7.0 | 14 | 426 [312, 842] |
| learned OaK, scratch (5 / 6 / 6) | 120 | 5 [4, 6] | 5.6 | 12 | 336 [309, 515] |
| learned OaK, BC + RL, memory (5 / 5 / 4) | 120 | 5 [4, 6] | 4.7 | 12 | 329 [244, 402] |
| learned OaK, scratch, memory (4 / 4 / 4) | 120 | 4 [3, 6] | 4.5 | 10 | 338 [230, 402] |
| adults, per episode | 446 | 5 [4, 7] | 5.7 | 13 | 203 [178, 242] |
| DQN extrinsic, final checkpoint | 65 | 7 [6, 8] | 6.7 | 10 | 334 [251, 409] |

Unlock rate, BC + RL / scratch (reactive): make_wood_pickaxe 54% / 29%,
eat_cow 78% / 59%, collect_stone 32% / 9%, defeat_zombie 22% / 9%, wake_up
75% / 61%, collect_coal 9% / 2%, place_furnace 7% / 0%, collect_iron 1% / 0%.
Every learned agent dies in all 120 episodes (scripted: 35%), mostly to
arrows, zombies and the vitals drain.

What breaks the chain:

- **Crafting fails under the manager.** The make_* workers are 120/120 in
  their own evaluation, where the fixture puts the table 2-5 cells away.
  The manager calls them whenever a table is within 25 steps. Under the
  manager they exit on budget 17-37 times per 120 episodes and press recipes
  on 6-15% of all steps (scripted: 1%). make_wood_pickaxe reaches 20-54% of
  episodes against 99% scripted, and everything after it inherits that.
  Likely cause: a start-state shift, not a bad worker.
- **Refills are slower and riskier.** eat_cow exits `dead` 49-79 times and
  collect_drink is called 600-1,700 times per 120 episodes: the learned
  refills take long enough that the manager spends the episode on them.
- **The human prior shows here too.** BC + RL beats scratch by one
  achievement per episode in the reactive pair, through eat_cow,
  make_wood_pickaxe and the stone chain behind it.
- **Memory makes the whole agent worse** (5 and 4 against 6 and 5), as it
  made eat_cow and defeat_zombie worse in isolation.

## Next

The behaviour profile (Q3, #5) and the recorder (#3) can now use these
episodes. The one-life death causes say where a learned manager has room:
skeleton tunnels, and when to go looking for cows.
