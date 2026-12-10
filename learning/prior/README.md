# Manager prior from the human unlock order (#7, Q2 method 2)

Does the order in which humans unlock achievements make a good order for the
manager? This is the first result for #7, before a learned manager exists
(#8): the scripted manager from [#2](../manager/README.md) keeps all its
rules (survival refills, threat, cheap sleep, interrupts, cooldowns), and only
step 4, "the first achievement in `ORDER` not yet unlocked", is replaced by a
goal sampled from a prior. That isolates the prior's effect from everything
else.

## The prior

[`crafteroak/prior.py`](../../crafteroak/prior.py): `UnlockPrior` estimates
`P(next achievement | achievements already unlocked)` from the first unlocks of
every human life in a group. Humans log no intentions, so "attempted next" is
read as "unlocked next". Unlocked sets get sparse, so it backs off:

    p(a | S) ∝ c(S, a) + β · h(a | S) + ε

`c(S, a)` counts lives that had exactly `S` and unlocked `a` next; `h` is a's
hazard (how often it came next whenever it was still open), renormalised over
the open goals; `ε = 0.01` keeps goals humans never reached possible.
β = 5 was chosen by held-out log-likelihood, 5 folds split by participant:

| model | adults, nats per unlock | children |
|---|---|---|
| exact counts only (β = 0) | −1.59 | −1.75 |
| **β = 5** | **−1.37** | **−1.46** |
| hazards only (β → ∞) | −1.78 | −1.83 |
| uniform | −2.55 | −2.61 |

The fixed `ORDER` names the human's next unlock 45% of the time (children 48%).

In the manager (`Manager(prior=...)`) a ranking of the open goals is sampled
from the prior (without replacement) and kept until the set of unlocked
achievements changes. The first goal that resolves is pursued; while it is
blocked (cooling down, or the health rule for fights) the manager works down
the ranking.

## Arms

Four goal orders: **tech-tree** (the fixed `ORDER`), **uniform** (every open
goal equally likely), **adult prior**, **child prior**. Each was played with
two sets of workers: the scripted workers (#1) and the behaviour-cloned + PPO
learned workers (#6, #11, reactive, the best learned agent). That is 8 runs,
each 40 episodes × env seeds 0-2, one life of up to 10,000 steps.

```
CUDA_VISIBLE_DEVICES= .venv/bin/python learning/manager/eval_manager.py --prior adult \
    --no-reference --name oakadult --record runs/rec --out learning/prior/results_oakadult.json
# no --prior for the tech-tree arm; add --learned runs/imitation/rl/bc --name oakbcadult for learned workers
.venv/bin/python learning/prior/compare.py oakorder oakuniform oakadult oakchild \
    --label oakorder=tech-tree oakuniform=uniform oakadult=adult-prior oakchild=child-prior
```

Full output: [report_scripted.md](report_scripted.md),
[report_learned.md](report_learned.md). Intervals are 95% bootstraps over
episodes, resampled within each env seed; differences are paired on the
resample.

## Achievements per episode

Mean [95% CI], and the difference to the tech-tree order on the same worker set.

| workers | goal order | by step 200 | Δ | whole episode | Δ | median [q1, q3] |
|---|---|---|---|---|---|---|
| scripted | tech-tree | 11.27 [10.57, 11.95] | | 14.68 [14.14, 15.15] | | 16 [14, 16] |
| scripted | uniform | 8.31 | −2.96 [−3.91, −1.99] | 13.05 | −1.62 [−2.47, −0.79] | 16 [11, 16] |
| scripted | adult prior | 8.48 | −2.78 [−3.66, −1.88] | 13.42 | −1.26 [−2.12, −0.38] | 16 [11, 16] |
| scripted | child prior | 8.17 | −3.10 [−3.96, −2.17] | 12.92 | −1.76 [−2.62, −0.89] | 16 [11, 16] |
| learned | tech-tree | 5.47 [5.03, 5.94] | | 6.98 [6.47, 7.51] | | 7 [5, 9] |
| learned | uniform | 4.67 | −0.81 [−1.34, −0.27] | 6.22 | −0.77 [−1.35, −0.17] | 6 [5, 8] |
| learned | adult prior | 4.84 | −0.63 [−1.14, −0.16] | 5.84 | −1.14 [−1.69, −0.62] | 6 [4, 7] |
| learned | child prior | 4.77 | −0.71 [−1.18, −0.24] | 5.92 | −1.06 [−1.58, −0.53] | 6 [5, 7] |

The learned tech-tree row reproduces #11 (7.0 mean). The human priors do no
better than uniform on score: their intervals overlap in every row.

## Time to first unlock

Median step over all 120 episodes, an unreached achievement counted as never;
reach rate after the semicolon. Scripted workers (the learned arms reach most
of the tree in under half the episodes, so their medians are mostly "never";
see report_learned.md).

| achievement | tech-tree | uniform | adult prior | child prior |
|---|---|---|---|---|
| collect_wood | 5; 100% | 6; 95% | 6; 98% | 6; 98% |
| place_table | 9; 99% | 30; 93% | 26; 92% | 30; 93% |
| make_wood_pickaxe | 15; 98% | 67; 90% | 95; 89% | 88; 85% |
| make_wood_sword | 24; 96% | 366; 72% | 91; 87% | 93; 87% |
| collect_sapling | 56; 93% | 128; 86% | 109; 88% | 68; 88% |
| place_plant | 69; 92% | 386; 72% | 440; 72% | 428; 72% |
| collect_drink | 86; 96% | 130; 98% | 116; 98% | 109; 95% |
| eat_cow | 116; 94% | 160; 98% | 153; 97% | 168; 94% |
| collect_stone | 116; 97% | 115; 88% | 175; 89% | 174; 84% |
| make_stone_pickaxe | 155; 92% | 374; 75% | 454; 72% | 722; 62% |
| place_furnace | 178; 92% | 550; 68% | 578; 71% | 739; 62% |
| collect_coal | 184; 93% | 294; 79% | 263; 85% | 348; 79% |
| wake_up | 60; 95% | 224; 88% | 68; 93% | 68; 92% |
| collect_iron | 242; 92% | 606; 67% | 797; 64% | 1058; 58% |
| defeat_zombie | 327; 73% | 322; 70% | 313; 78% | 318; 73% |
| defeat_skeleton | 880; 63% | 432; 68% | 706; 67% | 494; 68% |

With learned workers the priors move collect_sapling earlier (median 57 and
44 vs 172, reach 88% / 84% vs 80%) and everything in the crafting chain later
or out of reach: place_table 72% vs 94% of episodes, make_wood_pickaxe 27% /
30% vs 58%, collect_stone 16% vs 31%.

## Is the order more human?

Four measures, because they disagree. Scripted / learned workers.

| goal order | opening TV to adults ↓ | whole-sequence log-lik under the adult prior ↑ | first-5 log-lik ↑ | mean edit distance to adults ↓ |
|---|---|---|---|---|
| tech-tree | 0.82 / 0.68 | −1.60 / −1.88 | **−1.30** / **−1.72** | 0.77 / **0.71** |
| uniform | 0.62 / 0.57 | −1.93 / −2.08 | −2.05 / −2.09 | 0.79 / 0.75 |
| adult prior | **0.42** / 0.55 | **−1.47** / −1.91 | −1.73 / −1.90 | 0.77 / 0.73 |
| child prior | 0.45 / **0.49** | −1.52 / −1.90 | −1.80 / −1.88 | 0.76 / 0.73 |
| adults (reference) | 0.31 (half vs half) | −1.37 (cross-validated) | −1.24 | 0.69 |

- **Opening TV** is the total variation between the distributions of the
  first 3 unlocks (as a sequence). It is the only one of the four that
  compares populations. With scripted workers the adult prior halves the gap
  to adults (0.82 → 0.42, against 0.31 between two halves of the adults).
  Each prior is slightly closer to its own group (child prior to children
  0.48, adult prior 0.51), with overlapping intervals. Bootstrap intervals
  for TV are biased upward (see the reports).
- **Mean edit distance** and **likelihood of the first 5** favour the
  tech-tree order. A fixed sequence that matches the modal human opening
  (wood, table, pickaxe, sword) sits closer to every human than a population
  that varies the way humans do. These two measures reward the mode, not the
  distribution. This is also why Q3's distance of 0.70 for learned OaK
  was already close to the adults' 0.69 among themselves.
- The first-5 likelihood of the prior arms is also pulled down by zombie
  fights. The manager's threat rule, not the prior, starts them: 9% of
  adult-prior episodes unlock defeat_zombie first, against 0.7% of adult
  lives (ln 0.007 ≈ −5 nats each).
- With learned workers the order an episode *shows* depends more on which
  workers succeed than on which goal the manager picked. The adult prior's
  opening is no closer to adults than uniform's (0.55 vs 0.57).

## Why the prior costs achievements

- **Scripted workers: risk ordering.** Deaths are the same in every arm (51,
  62, 50, 56 of 120, over half by arrows). What differs is what is done
  before the arrow. At an arrow death the tech-tree arm has a median of 14
  achievements and is missing 0.4 of the five safe late goals (plant,
  furnace, sword, coal, sapling); the prior arms have 9-11 and are missing
  2.3-2.5. `ORDER` puts the tunnel goals (iron, skeletons) last. No human
  prior can learn that: humans almost never get that far, so past the human
  frontier the prior is its hazard and floor terms, close to uniform.
  defeat_skeleton comes *earlier* under every sampled order (432-706 vs 880).
- **Learned workers: a short life spent elsewhere.** All 120 learned
  episodes end in death (median length 495 tech-tree, 362 adult prior; more
  zombie deaths, 37 vs 28). The prior spends the life on saplings, water and
  cows, which humans do early. It tries the crafting chain about half as
  often (make_wood_pickaxe started 74 times vs 135), and crafting is where
  the learned agent's score comes from. Attempts succeed at a similar rate
  (43% vs 52%), and the table is as close (median 6 steps from table to
  pickaxe in both), so it is the order, not crafting distance.

## Verdict for Q2 method 2 (as a fixed manager prior)

- **Speeds learning:** not measurable yet: the manager does not learn
  (#8). As a fixed policy, the prior is slower to every achievement in the
  crafting chain.
- **Raises the ceiling:** no. With scripted workers the median stays 16, and
  the mean drops by 1.3 (adult prior) to 1.8 (child prior).
- **Lowers it:** yes, as a fixed policy: −1.3 [−2.1, −0.4] (scripted) and
  −1.1 [−1.7, −0.6] (learned) per episode with the adult prior, no better
  than uniform.
- **Humanness:** the opening distribution moves halfway to the human one
  with scripted workers, but much less with learned workers.

The human order is a good model of *which* goals people pick early (held-out
−1.37 vs −2.55 nats per unlock). It is a bad policy for an agent whose
survival and skills differ from a human's, and it says nothing about goals
past the human frontier. For #8 this argues for using it as an initial policy
or a KL regulariser that the manager's own return can override, not as a
fixed order. It also suggests mixing it with the tech-tree's dependency
structure, for example a prior over the next *tier* rather than the next
achievement.
