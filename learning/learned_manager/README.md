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
