# Progress

Newest first. One entry per finished piece of work: what was built, the
numbers it produced, and what it leaves for the next step. Full tables and
failure analysis live with the run in `learning/`; this page is the summary.

## Where things stand (2026-12-15)

| question | status | headline |
|---|---|---|
| Q1 benchmark | scripted OaK, learned workers and learned manager rows filled | scripted OaK 16 achievements per life; learned manager over scripted workers 15 (1M steps, reward only); learned workers 12 (BC + RL, trained from manager starts with a map summary; 10 without the map, 7 with #6's fixture-trained workers) / 8 (scratch); both levels learned 10 (BC + RL workers) / 11 (scratch), mean 9.3 / 9.6 (#16); adults 5 per episode, 12 per session; best DQN 7 |
| Q2 human priors | method 1 done (#6, #11); method 2 as a fixed prior (#7) and as the learned manager's start (#15); method 3 open | worker cloning speeds 6 of 16 workers, raises 2 ceilings, lowers none, +1 achievement per life; the human unlock order as a fixed goal order costs 1.1-1.3 per life; a manager cloned on human choices gets a learned manager to 10 achievements 40% sooner, same final score, and keeping it close (KL) costs 1.6 |
| Q3 behaviour | profiles for every group, 8 divergences | all agents skip idling and die differently from humans; learned workers keep the human opening but fail recipes |
| Q4 adult vs child | experiments 1 and 2 done (#9): cloning per group; the manager's objective | children choose like adults and differ in execution, mostly idling; cloning carries the idling over (agents 37% vs 43% idle, humans 38% vs 44%) but not the children's lower depth or shorter lives. An entropy reward gives the human opening with no human data; no objective separates children from adults; the paper's curve shapes come from the scores themselves |

Done: #1-#8, #10-#12, #15-#22. Open: [#9](https://github.com/spinworks-tech/crafter-oak/issues/9) (Q4, experiment 3).

## 2026-12-15 — Balanced worker start states ([#22](https://github.com/spinworks-tech/crafter-oak/issues/22))

**Built.** `discovery.signature` and `Starts(by_sig=...)`: saved states are
labelled by the items the agent holds, up to 64 per label, kept across rounds;
`run.py --balanced` draws half of each worker's starts evenly over labels.

**Numbers.** #20's loop otherwise unchanged, 3 seeds, 40 lives each: 5.0
against 5.2 (−0.2 [−0.9, +0.5]); stone in 6% of lives against 2% (+4 points
[−3, +12]). In worker training "more stone" succeeds in 37% of attempts against
3%, "face furnace" 13% against 0%. The manager chose "more stone" 0 times in
120 lives; 70% of steps go to skills that fail (58% before).

**Learned.** By the rule balanced starts do not help. The deep workers can be
taught without telling any skill what it needs, but a manager retrained from
nothing for 100k steps a round does not find that they now work after a
pickaxe. The limit moved from the workers to the manager.

**Next.** Keep the manager across rounds, or start its imagined lives from the
balanced states; add the #21 veto to free steps.

## 2026-12-14 — The option model as a start condition ([#21](https://github.com/spinworks-tech/crafter-oak/issues/21))

**Built.** `discovery.make_veto`: a skill is closed where the option model
gives it under 20% chance of success; applied at evaluation, and in training
and imagined lives for a retrained manager.

**Numbers.** #20's workers, 3 seeds, 40 lives each: no veto 5.1; veto at
evaluation only 4.9; veto with a retrained manager 5.7 (+0.6 [−0.1, +1.2]).
Steps lost in failed skills 58% → 24% / 35%; choices per life 7 → 13 / 17.

**Learned.** By the rule the veto does not help: it closes 15% of the gap to the
hand-picked agent (8.9). Wasted failures are not the main cost of generated
skills; the workers for skills behind the first tool are.

**Next.** Worker training aimed at states where a deep skill is nearly possible.

## 2026-12-14 — Skills generated from features ([#20](https://github.com/spinworks-tech/crafter-oak/issues/20))

**Built.** [`crafteroak/discovery.py`](../crafteroak/discovery.py): 33 candidate
skills (one per inventory entry, one per kind of faced tile), their worker
training env, a manager episode over any worker list, start-state reservoirs;
[`learning/discovery`](../learning/discovery/README.md): the four-round loop.
`ManagerNet`, `OptionModel` and `train_ppo` now take any option set.

**Numbers.** 4 rounds, 4.9M env steps, 3 seeds, 40 lives each.

| | mean achievements per life |
|---|---|
| generated skills, rounds 1-4 | 4.6 / 4.4 / 5.0 / 5.2 |
| hand-picked skills, same steps (#18) | 8.9 |
| random agent | 2.5 |

**Learned.** By the rules posted before the runs the generated skills fall short
(−3.7 [−4.6, −2.7], 59% retained) and beat random (+2.8 [+2.3, +3.3]). Shallow
skills match the hand-picked ones; the wood pickaxe is made in 15% of lives
(78%), stone collected in 2% (71%). The manager gets 7.7 choices per life.

**Next.** Separate the three confounded costs: skill set, start conditions,
start states.

## 2026-12-14 — Is the model what helps? ([#19](https://github.com/spinworks-tech/crafter-oak/issues/19))

**Built.** `train.py --worker-seed`, `eval_manager.py --worker-sets`, so that
manager seeds beyond the three worker seeds can run over learned workers.

**Numbers.** The two arms of #18 on 10 new seeds (3-12), 100k steps, 40 lives each.

| | hand-written workers | learned workers (scratch) |
|---|---|---|
| PPO + imagined lives | 13.2 | 8.9 |
| PPO + extra real updates | 10.8 | 7.5 |
| difference | +2.4 [+1.4, +3.4] | +1.5 [+0.7, +2.2] |

**Learned.** By the rule posted before the runs (new seeds only), the model is
what helps, in both worker sets and 10 of 10 seeds each. Over learned workers
the ten managers share three worker sets.

**Next.** Imagined lives from states not yet visited; options that are not
hand-picked.

## 2026-12-14 — Imagined lives for the PPO manager ([#18](https://github.com/spinworks-tech/crafter-oak/issues/18))

**Built.** `planning.imagine` (rollouts of the policy through the option
model) and `planning.train_ppo` (the PPO manager with further updates on
imagined lives, on the real batch again, or none); `gae` takes a bootstrap
value for a cut episode.

**Numbers.** 100k env steps, 3 seeds, 40 lives each; mean achievements per life.

| manager | learned workers (scratch) | hand-written workers |
|---|---|---|
| PPO + imagined lives | 8.9 | 12.5 |
| PPO + extra real updates | 7.9 | 11.0 |
| PPO alone | 6.4 | 9.7 |
| PPO alone, 1M steps | 9.6 | 13.7 |

**Learned.** By the rules posted before the runs, imagination learns faster than
PPO alone (+2.5 [+1.3, +3.6], +2.9 [+1.3, +4.3]) and at 100k is not clearly
behind PPO at 1M. Against the extra-updates control it is ahead in every seed
but the intervals reach zero (+1.0 [−0.1, +2.2], +1.6 [−0.0, +3.1]), so the
model's own share is not shown. The PPO manager of #8/#16 was under-trained on
its data.

**Next.** More seeds for the model-vs-control difference; imagined lives from
states not yet visited.

## 2026-12-13 — Option models and planning ([#17](https://github.com/spinworks-tech/crafter-oak/issues/17))

**Built.** [`crafteroak/planning.py`](../crafteroak/planning.py): an option
model (success, reward, duration, end of life, next manager observation) and a
Q-learning manager that uses it for one-step Dyna targets;
[`learning/planning`](../learning/planning/README.md); `eval_manager.py
--greedy`.

**Numbers.** 100k env steps, 3 seeds, 40 lives each; mean achievements per life.

| manager | learned workers (scratch) | hand-written workers |
|---|---|---|
| planning | 6.5 | 6.7 |
| planning off | 5.0 | 6.5 |
| PPO, 100k steps | 6.6 | 10.2 |
| PPO, 1M steps | 9.6 | 13.7 |

**Learned.** By the rules posted before the runs, planning did not learn faster
than PPO (−0.1 [−0.9, +0.8] and −3.6 [−4.8, −2.3]). The model helped the value
learner over learned workers (+1.6 [+0.7, +2.5]) and not over hand-written ones.
The model's predictions are accurate; the value learner picks `collect_drink`
for 80-88% of its choices.

**Next.** Use the same model for lookahead over several choices, or to train
the PPO manager on imagined lives.

## 2026-12-13 — Both levels learned ([#16](https://github.com/spinworks-tech/crafter-oak/issues/16))

**Built.** `learned.swap_workers`; `train.py --workers DIR` trains the flat PPO
manager over learned workers; [`significance.py`](../learning/significance.py)
for differences with hierarchical bootstrap intervals, per life and per
equal-step session.

**Numbers.** 1M manager steps, 3 seeds, 40 lives each; mean achievements.

| | BC + RL workers | scratch workers |
|---|---|---|
| per life (DQN 6.7, adults 5.8) | 9.3 (median 10 [7, 12]) | 9.6 (median 11 [8, 12]) |
| per 4,392-step session (adults 12.1) | 13.8 | 14.0 |

**Learned.** Both sets beat DQN and adults by the rule posted before the runs.
With the manager learned, human-cloned workers no longer lead (−0.3 [−1.7,
+1.1]). Every life ends in death; skeletons are all but never chosen.

**Next.** Discover the options instead of taking them from the achievement
counters.

## 2026-12-13 — Learned workers with a map summary ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12), fix 2)

**Built.**
- `imitation.near_summary`: 52 numbers from the whole remembered map. For
  "never seen" and each of the 12 materials: whether it is known, the offset
  to the nearest cell, and the distance. It replaces #11's 3,150-cell one-hot
  window.
- `run.py --near`; `segments.npz` rebuilt with a `near` column (every other
  column identical); `Policy.from_state` loads any input kind;
  [`near.py`](../learning/bc_workers/near.py) for the verdict tables.

**Numbers.** Fix 1's arm plus the summary, same budget and seeds. Scripted
manager, 40 lives × 3 seeds, paired by world against fix 1.

| workers | achievements / life | summary − fix 1 [95% CI] | reach stone pickaxe | reach coal | reach iron |
|---|---|---|---|---|---|
| BC + RL, fix 1 | 10 [8, 12] | | 32% | 22% | 4% |
| BC + RL, + summary | **12 [9, 13]** | **+1.1 [+0.4, +1.7]** | 59% | 42% | 15% |
| scratch, fix 1 | 8 [5, 10] | | 9% | 12% | 0% |
| scratch, + summary | 8 [6, 11] | +0.8 [+0.1, +1.6] | 22% | 20% | 2% |

Per worker: the stone pickaxe goes 58 → 113 (BC + RL) and 56 → 109 (scratch)
of 120 manager starts. Scratch zombie recovers (4 → 32). BC + RL skeleton
gets worse (40 → 19). Iron and coal rise, but not significantly.

**Learned.** Memory helps once it is in a form a small network can use; #11's window
overfit, while the summary leaves BC accuracy flat. The win is remembering
where things are. With the table out of view, the stone-pickaxe worker
succeeds 41 of 45 times with the summary and 5 of 45 without. #12 is done:
learned OaK went from 7 to 12 across the two fixes. What remains is fights and iron.
Details: [learning/bc_workers](../learning/bc_workers/README.md#map-memory-as-a-summary-12-fix-2-2026-12-13).

## 2026-12-12 — Learned workers from manager start states ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12), fix 1)

**Built.**
- [`crafteroak/starts.py`](../crafteroak/starts.py): play the scripted
  manager and save the game (env, remembered map, step count) whenever an
  option starts. 728-1,035 training states per worker from the 256
  training worlds, and 40 per worker per seed on the evaluation worlds.
- `WorkerEnv(starts=...)` and `evaluate(starts=...)`; `run.py starts`,
  `run.py rl --starts manager`, `run.py mstarts`;
  [`mstart.py`](../learning/bc_workers/mstart.py) for the verdict tables.

**Numbers.** Same budget as #6 (300k PPO steps × 16 workers × 3 seeds), only
the start states change. The whole agent is the scripted manager, 40 lives × 3
seeds, with the old workers re-run in the same process so the comparison is
paired by world.

| workers | achievements / life | new − old [95% CI] | reach make_wood_pickaxe | reach make_stone_pickaxe |
|---|---|---|---|---|
| BC + RL, #6 (fixture) | 7 [5, 9] | | 54% | 9% |
| BC + RL, manager starts | **10 [8, 12]** | **+2.6 [+1.9, +3.3]** | 84% | 32% |
| scratch, #6 (fixture) | 6 [4, 7] | | 32% | 2% |
| scratch, manager starts | 8 [5, 10] | +1.7 [+1.1, +2.3] | 73% | 9% |
| scripted workers | 16 [15, 16] | | 99% | |

Per worker, on the 120 manager starts: wood pickaxe 67 → 110 and sword
54 → 112 (BC + RL); 6 workers improve in each arm, and one gets worse
(scratch defeat_zombie, 25 → 4). collect_iron (34) and collect_coal (93) do not move.

**Learned.** The fixture always put the table exactly 2 cells away. Under
the manager it is adjacent in 56% of calls, and the fixture-trained net
steps out of range before pressing the recipe. With learned workers, OaK is
now above the final DQN checkpoint (7 [6, 8]). What remains is search and
fights (iron, stone, skeletons, zombies), which is fix 2: the map encoding.
Details: [learning/bc_workers](../learning/bc_workers/README.md#start-states-from-the-manager-12-fix-1-2026-12-12).

## 2026-12-11 — The manager's objective, Q4 ([#9](https://github.com/spinworks-tech/crafter-oak/issues/9), experiment 2)

**Built.**
- [`crafteroak/intrinsic.py`](../crafteroak/intrinsic.py): the paper's three
  exploration scores as a reward, on the life's own transition table, built
  live. A test checks it equals `metrics.transition_table` of the recorded
  log, and each return equals its metric.
- `train.py --objective entropy|info_gain|empowerment --scale C`;
  [`objectives.py`](../learning/learned_manager/objectives.py) for the
  verdict tables.

**Numbers.** The flat learned manager over scripted workers, 1M PPO steps × 3
seeds, with the #8 setup apart from the reward; evaluation 40 lives × 3.

| reward | achievements / life | opening TV to adults | most common opening | entropy | info gain | empowerment |
|---|---|---|---|---|---|---|
| achievements (#8) | 15 [14, 15] | 0.95 | sapling → plant → wood (60%) | 5.34 | 0.34 | 699 |
| entropy | 7 [6, 8] | **0.56** | **wood → table → sword (49%)** | 6.68 | 0.49 | 1273 |
| information gain | 7 [6, 8] | 0.78 | drink → wood → wake up (12%) | 5.89 | 0.20 | 1145 |
| empowerment | 9 [7, 11] | 0.60 | wood → drink → table (17%) | 6.39 | 0.32 | 1741 |
| adults | 5 [4, 7] | 0.32 (split half) | wood → table → sword (21%) | 4.96 | 0.41 | 269 |

Verdicts against the rules posted before the runs:
- Each objective raised its own score (manipulation check passed).
- None is human-like on order (≤ 0.34), but all are closer than achievements.
- The curve shapes (entropy share by life 6 of 12 above empowerment's) hold
  for every arm, the achievement control included (9/9).

**Learned.**
- An entropy reward gives the manager the adults' two most common openings,
  in their order, from no human data. It plays them in 83% of lives, where
  adults play them in 34%.
- Each objective cuts achievements from 15 to 7-9 and loops on what inflates it: wood
  counts (entropy), drinks and sleep (information gain), or both (empowerment).
- Maximising the count bonus lowers the paper's information gain (0.20),
  because the paper's score averages the bonus over transitions.
- The paper's "entropy plateaus, empowerment grows steadily" is reproduced by
  a frozen achievement-trained policy, so it describes the scores, not the
  explorer.
- No objective puts an agent nearer children than adults, or the reverse.

Full tables: [learning/learned_manager](../learning/learned_manager/README.md#the-managers-objective-9-q4-experiment-2-2026-12-11).

## 2026-12-11 — Per-group workers, Q4 ([#9](https://github.com/spinworks-tech/crafter-oak/issues/9), experiment 1 continued)

**Built.**
- `run.py bc --group adult|child`: worker cloning on one group, with adults
  subsampled to the children's segment count per worker and seed.
- `LearnedWorker(idle=True)` and `eval_manager.py --idle`: workers cloned with
  the humans' idles may press `noop`.
- [`learning/bc_workers/groups.py`](../learning/bc_workers/groups.py) (fixture
  step ratios with CIs, next to the humans' ratios). `learned_manager/groups.py
  --pair` compares any two recorded agents against the human gap.

**Numbers.** 9 workers (the ones children reach), BC only, 3 seeds. The human
steps per option, children ÷ adults, are mostly idle (wood 1.25 in total,
1.10 active).

| | humans: children − adults | keep: child − adult workers | drop | manager + workers cloned (exploratory) |
|---|---|---|---|---|
| wood worker steps, child ÷ adult | 1.25 (active 1.10) | **1.54 [1.18, 1.96]** | 1.00 [0.82, 1.31] | |
| achievements per life | −1.6 [−2.6, −0.6] | −0.3 [−0.8, 0.1] | −0.1 [−0.7, 0.5] | −0.2 [−0.5, 0.2] |
| idle share (pts) | +5.3 [−1.4, 11.7] | +3.1 [1.1, 5.1] | 0 | **+5.4 [3.1, 7.6]** |
| life length | −23 [−41, −7] | −8 [−36, 23] | −2 [−38, 32] | +6 [−17, 28] |

The agent with both levels cloned idles 37.2% (adult data) and 42.6%
(child data); humans idle 38.4% and 43.8%.

**Learned.**
- Idling is the child signature that cloning carries over, at the human level.
- It does not make the agent shallower. Rises per 100 steps and life length
  are unchanged, and lives end on what kills them. Neither cloned level
  reproduces the children's lower depth or shorter lives from matched data.
- BC-only workers cap the agent at 3-5 achievements, with 0% on the depth
  markers, so depth can't show. #12 (workers that hold up under the
  manager) is the prerequisite for a sharper test.
- Experiment 1 of #9 is done; experiments 2 (manager objective) and 3 (goal
  utterances) are open.

Full tables: [learning/bc_workers](../learning/bc_workers/README.md#per-group-workers-9-q4-experiment-1-2026-12-11).

## 2026-12-11 — Adult-like vs child-like managers, Q4 ([#9](https://github.com/spinworks-tech/crafter-oak/issues/9), experiment 1)

**Built.**
- `bc.py --group child`: the #15 manager clone, fit on 3,586 children's
  choices (held out −1.05 nats, 69%; frequencies −1.46, 54%).
- [`groups.py`](../learning/learned_manager/groups.py): the same per-life
  measures for humans and recordings, with the human gap (children − adults,
  bootstrapped over participants) next to the clone gap (paired by world);
  cross-scoring of the clones on both groups' held-out choices; human steps
  per achievement rise by option. Verdict rules were fixed on the issue
  first.

**Numbers.** Scripted workers, 40 episodes × 3 seeds.

| | children − adults (humans) | child − adult clone, no RL |
|---|---|---|
| achievements per life | −1.6 [−2.6, −0.6] | −0.5 [−1.2, 0.1] |
| reach `make_stone_pickaxe` | −8.4 pts [−16.3, −2.0] | +5.8 [−3.3, 14.2] |
| reach `place_furnace` | −4.5 pts [−10.2, −0.3] | −7.5 [−14.2, −1.7] |
| map seen, first 200 steps | −1.1 pts [−1.8, −0.5] | −0.2 [−2.1, 1.6] |
| opening TV, to adults / to children | 0.33 (between groups) | child clone 0.31 / 0.40 |

| held-out choices scored by | adults | children |
|---|---|---|
| adult clone, child-sized data (5 draws) | −1.11 | **−1.03** |
| child clone | −1.20 | −1.05 |

From the child clone, PPO reaches 15 [14, 15] (−0.5 [−1.2, 0.2] vs the adult
start), 10 achievements at 131 / 75 / 123k steps (adult start
110 / 68 / 148k).

**Learned.**
- The child-cloned manager is not child-like: no shallower, adult opening,
  1 of 6 human gaps reproduced.
- Children choose like adults. An adult clone predicts children's choices at
  least as well as a child clone, with the same amount of data. Their
  different choice mix comes from the states they reach.
- Children execute slower (1.43× steps per wood, 1.2× per stone) and die
  sooner. In an options agent that is the workers, not the manager.
- The group of the starting prior doesn't change RL: same final score, same
  speed.

**Next.** Per-group workers under one manager (the rest of experiment 1),
then experiment 2 (manager objective).
Full tables: [learning/learned_manager](../learning/learned_manager/README.md#adult-like-vs-child-like-managers-9-q4-experiment-1-2026-12-11).

## 2026-12-10 — Human prior as the learned manager's initial policy, Q2 ([#15](https://github.com/spinworks-tech/crafter-oak/issues/15))

**Built.**
- `learned_manager.log_choices`/`human_choices`: every achievement counter
  rise in a human life as one option choice, with the manager's 94 features
  rebuilt from the log (remembered map replayed, daylight from the step
  index, asleep from the sprite). A test records a scripted game and checks
  the rebuilt features against the live ones.
- [`bc.py`](../learning/learned_manager/bc.py): the manager net cloned on
  8,800 adult choices. Held-out participants: −1.06 nats per choice and 67%
  accuracy, against −2.00 / 37% for the human choice frequencies and −2.31
  for uniform.
- `train.py --init NET --kl B`: PPO from the cloned net, optionally with
  `B · KL(π ‖ π_cloned)`.

**Numbers.** Flat arm, 1M steps × 3 seeds; verdict rules fixed in the issue first.

| arm | steps to 10 / to 13 (k, per seed) | achievements / life | Δ vs scratch [95% CI] | opening TV to adults |
|---|---|---|---|---|
| scratch (#8) | 183 171 191 / 689 727 791 | 15 [14, 15] | | 0.95 |
| cloned, no RL | | 7 [4, 9] | −6.9 [−7.6, −6.1] | 0.34 |
| from cloned | **110 68 147** / 489 811 766 | 15 [14, 15] | +0.2 [−0.5, 0.8] | 0.93 |
| from cloned + KL 0.1 | 104 184 116 / never | 14 [11, 15] | −1.6 [−2.4, −0.8] | 0.63 |

**Learned.**
- The prior is faster to 10 in every seed (~40% fewer steps), not to 13,
  and the final score is the same. It knows the cheap repeated choices;
  the late game, where scratch spends its budget, humans rarely reached.
- Unconstrained, the return erases it: the opening ends as un-human as
  scratch's and `defeat_zombie` drops out the same way. Keeping it with KL
  keeps the opening half-human and costs 1.6 achievements, the same
  conflict between human choices and the return that #7 found.
- The cloned manager alone is the most human-like agent so far: DQN-level
  score (7) with no env training, an opening as close to adults as adults
  are to each other (TV 0.34 vs 0.31), information gain 0.35 (humans 0.41).

**Next.** Q2 method 3 (human data as an exploration bonus), or the cloned
manager over learned workers as a fully human-seeded OaK agent for Q3/Q4.
Full tables: [learning/learned_manager](../learning/learned_manager/README.md#human-prior-as-the-initial-policy-15-2026-12-10).

## 2026-12-10 — Learned manager on achievement reward only ([#8](https://github.com/spinworks-tech/crafter-oak/issues/8))

**Built.**
- [`crafteroak/learned_manager.py`](../crafteroak/learned_manager.py):
  `LearnedManager`, a `Manager` whose choice of option comes from a masked
  actor-critic MLP over 94 features, and semi-MDP PPO (discount
  `0.999 ** option length`). Reward is the number of new achievements, with
  no shaping and no death penalty. Two arms: **flat** (the net picks every
  option, no preemption) and **rules** (scripted survival and threat rules
  kept, the net replaces the tech-tree order).
- [`learning/learned_manager/`](../learning/learned_manager/README.md):
  `train.py` (1M env steps per seed, ~25 min on two cores), `analyse.py`,
  `plot.py`; `eval_manager.py --manager DIR --arm` prints the
  option-choice histogram.
- Workers 2× faster (`go_and` plans to a precomputed set of cells and skips
  the search when nothing is known), with identical paths checked at every
  step in `tests/test_workers.py`. Tests: `tests/test_learned_manager.py`.

**Numbers.** Scripted workers, 1M PPO steps, 40 episodes × 3 seeds on the
evaluation worlds:

| manager | achievements / life | mean | Δ vs scripted [95% CI] | died | info gain |
|---|---|---|---|---|---|
| scripted tech tree | 16 [15, 16] | 15.0 | | 36/120 | 0.15 |
| learned, rules | 15 [14, 16] | 14.6 | −0.5 [−1.0, 0.1] | 67/120 | 0.24 |
| learned, flat | 15 [14, 15] | 13.7 | −1.3 [−1.9, −0.7] | 110/120 | 0.34 |
| DQN extrinsic, final (1M steps) | 7 [6, 8] | 6.7 | | | 0.18 |

**Learned.**
- Given the options, achievement reward alone gets a manager to within 0.5-1.3
  achievements of the hand-ordered tech tree in the DQN's budget. Both arms
  open with sapling → plant, the cheapest pair, and match scripted by step
  200 (11.5 vs 11.4). That opening is less human, not more (TV to adults
  0.92-0.95 vs 0.83).
- Flat drops `defeat_zombie` within 100k steps in every seed (early hunts
  with no preemption kill), and never comes back for it as the last unlock:
  missing in 102/120 episodes.
- With no death penalty, flat dies soon after its last reachable unlock
  (66 of 110 deaths with 15 unlocked, 59 from vitals at 0). The return is
  right that nothing is lost; a human-like agent needs a reason to stay
  alive that a per-episode count does not give.
- Varying the option order raises information gain from 0.15 to 0.24-0.34
  (humans 0.41).

**Next.** The human unlock prior (#7) as the initial policy or a KL term
on the flat arm, now that its curve is the baseline (10 by 200k, 13.5 by
1M). Learned workers under a learned manager after
[#12](https://github.com/spinworks-tech/crafter-oak/issues/12).

## 2026-12-10 — Manager prior from the human unlock order, Q2 method 2 ([#7](https://github.com/spinworks-tech/crafter-oak/issues/7))

**Built.**
- [`crafteroak/prior.py`](../crafteroak/prior.py): `UnlockPrior`,
  `P(next achievement | unlocked set)` from each human life's first unlocks,
  backing off from exact-set counts to per-achievement hazards (β = 5 by
  held-out likelihood). 5-fold by participant: −1.37 nats per unlock for adults
  (−1.46 children) against −2.55 uniform. The fixed `ORDER` names the human's
  next unlock 45% of the time.
- `Manager(prior=...)`: step 4 of the scripted manager (the tech tree)
  samples a goal ranking from the prior and keeps it until something
  unlocks. Every other rule is unchanged. `eval_manager.py --prior adult|child|uniform`.
- [`learning/prior/compare.py`](../learning/prior/compare.py): paired
  bootstrap differences, time to first unlock, and four order measures.
  Tests: `tests/test_prior.py`.

**Numbers.** 40 episodes × 3 seeds per arm, mean achievements per life and
the difference to the tech-tree order [95% CI]:

| workers | tech-tree | uniform | adult prior | child prior |
|---|---|---|---|---|
| scripted, by step 200 | 11.3 | −3.0 [−3.9, −2.0] | −2.8 [−3.7, −1.9] | −3.1 [−4.0, −2.2] |
| scripted, whole life | 14.7 | −1.6 [−2.5, −0.8] | −1.3 [−2.1, −0.4] | −1.8 [−2.6, −0.9] |
| learned BC + RL, whole life | 7.0 | −0.8 [−1.4, −0.2] | −1.1 [−1.7, −0.6] | −1.1 [−1.6, −0.5] |

Opening distance to adults (total variation of the first 3 unlocks; adults to
themselves 0.31): scripted 0.82 tech-tree → 0.42 adult prior; learned 0.68
→ 0.55 (uniform 0.57).

**Learned.**
- The human order is a good model of which goals people pick, and a bad
  policy. With scripted workers the deaths are the same in every arm, but
  `ORDER` leaves the tunnel goals (iron, skeletons) for last. The priors
  cannot learn that, because humans never got that far, so the same arrow
  deaths cost 2.3-2.5 more safe goals. With learned workers the prior spends
  a short life on saplings, water and cows, and starts the crafting chain
  half as often (74 vs 135 pickaxe attempts).
- Mean edit distance and short-prefix likelihood favour a fixed modal order
  over a population that varies like humans. Compare orders by their
  distributions (TV), or the fixed agent looks more human than the humans.
- With learned workers the order an episode shows is set more by which
  workers succeed than by which goal was picked.

**Next.** [#8](https://github.com/spinworks-tech/crafter-oak/issues/8): a
learned manager, with this prior as its initial policy or as a KL term that
the return can override, not as a fixed order; possibly a prior over tiers of
the tech tree. Full tables: [learning/prior](../learning/prior/README.md).

## 2026-12-09 — Learned workers with memory, and the learned OaK rows ([#11](https://github.com/spinworks-tech/crafter-oak/issues/11))

**Built.**
- Memory for learned workers: a 15×15 window of the remembered map
  (`imitation.mem_crop`, one-hot over never seen / 12 materials / off-map),
  written by `workers.remember()`. The scripted `Game` uses the same pure
  function, and `episode_samples` replays it over the logs.
  `tests/test_imitation.py` checks that the log-side memory matches the live
  one, except where the log has not seen a cell.
- `run.py --memory` reruns BC and PPO with memory in both arms.
- `eval_manager.py --learned DIR --name NAME` runs the scripted manager over
  `LearnedWorker`s and records the episodes in dataset format, so
  `metrics` and `profiles` read them as new groups.

**Numbers.**

| | achievements / life | entropy | info gain | empowerment |
|---|---|---|---|---|
| learned OaK, BC + RL | **6 [5, 9]** | 4.78 | 0.18 | 490 |
| learned OaK, scratch | 5 [4, 6] | 4.73 | 0.18 | 330 |
| learned OaK, BC + RL, memory | 5 [4, 6] | 3.94 | 0.13 | 223 |
| learned OaK, scratch, memory | 4 [3, 6] | 4.17 | 0.15 | 234 |
| scripted OaK / adults per episode / DQN extrinsic | 16 / 5 / 7 | | | |

Memory effect per worker, success / 120, reactive → memory: eat_cow
113 → 42 (BC + RL) and 102 → 28 (scratch); defeat_zombie 45 → 17 and 20 → 3.
No worker improved. With memory, BC + RL is still faster than scratch on
wood and eat_cow and has a higher ceiling on zombie; make_stone_pickaxe
110 vs 120 comes from one seed collapsing late.

**Learned.**
- The flat one-hot memory hurts. BC overfits the larger input (eat_cow
  held-out accuracy 0.47 → 0.37), and PPO collapses on moving targets.
  Coal and iron, where memory should help, did not move. Next encoding to
  try: a conv encoder over the map, or direction and distance to the
  nearest remembered material of each kind.
- With learned workers the whole agent is at the human-per-episode / DQN
  level, not near scripted OaK. Most of the gap is crafting under the
  manager: make_* workers trained with the table 2-5 cells away press
  recipes on 6-15% of steps when it is further.
- The human prior carries to the whole episode: BC + RL is +1 achievement
  over scratch, with 2-3× the pickaxe, stone and zombie rates. It does not
  make the unlock order more human; the manager sets that.

**Next.** [#12](https://github.com/spinworks-tech/crafter-oak/issues/12):
train workers from the states where the manager calls them, and try a
better map encoding. Then [#7](https://github.com/spinworks-tech/crafter-oak/issues/7)
(manager prior, first with the scripted manager's order replaced by the
human one).

## 2026-12-09 — Behaviour-cloned vs from-scratch workers, Q2 method 1 ([#6](https://github.com/spinworks-tech/crafter-oak/issues/6))

**Built.**
- [`crafteroak/imitation.py`](../crafteroak/imitation.py): the observation a
  learned worker gets, built from fields the logs and the env share: the 9×7
  semantic window, the inventory, and facing read from the sprite's arrow.
  Also segment cutting and the three noop treatments. 136,247 human pairs in
  12,363 segments.
- [`crafteroak/learned.py`](../crafteroak/learned.py): masked actor-critic
  MLP, BC, PPO on one worker's option (reward 1 on its own success, nothing
  else), and `LearnedWorker`, a drop-in for a scripted worker in `run()` and
  the manager.
- Training resets from pickled worlds (1 ms against 2.8 s for world
  generation) with rendering off (750 steps/s).
- Evaluation uses the scripted table's worlds, identical across arms.
- Tests: [`tests/test_imitation.py`](../tests/test_imitation.py) (the log-side
  observation equals the live one on every step of a recorded game),
  [`tests/test_learned.py`](../tests/test_learned.py).

**Numbers.** Write-up:
[`learning/bc_workers/`](../learning/bc_workers/README.md). PPO 300k steps per
worker, 3 seeds × 40 worlds, verdict rules fixed before the runs.

| verdict | workers |
|---|---|
| faster | collect_wood, collect_drink, collect_stone, collect_coal, eat_cow, defeat_zombie |
| higher ceiling | eat_cow 113 vs 102 / 120, defeat_zombie 45 vs 20 |
| lower ceiling | none |
| no effect | sapling, the 3 place, the 3 make, wake_up, iron, skeleton |

noop treatment (BC only, successes / 1,920): drop 1,261, collapse 1,242,
keep 1,245. Action histograms are the same, since masking at inference
renormalises. `drop` was used.

**Learned.**
- The human prior helps where the task is finding and approaching
  something, most of all chasing a cow. Scratch PPO is at 0.03 return after
  60k steps; BC + RL is at 0.43.
- BC alone is no better than random on crafting. The segments that end in a
  craft are mostly the wood-gathering and the walk to the table before it.
- Human shallowness did not lower a worker's ceiling: the fixture supplies
  the tools, so the 18 iron segments are a weak prior, not a wrong one.
- Both learned arms trail the scripted workers on coal, iron, zombies,
  skeletons and cows. The difference is memory: the scripted workers plan on
  a remembered map.
- The fixture was moved into `workers.py` (`fixture`, `hold_vitals`), and
  `Game.attach` starts from a saved world.
- The installed torch build has no kernels for the GTX 1050 Ti (sm_61), so
  everything ran on CPU, one thread per run, 15 runs at a time.

**Next.** Memory for learned workers, in both arms. Then the learned OaK row
of Q1 and its Q3 profile, by running `LearnedWorker`s under the scripted
manager. Then [#7](https://github.com/spinworks-tech/crafter-oak/issues/7), a
manager prior from the human unlock order.

## 2026-12-08 — Behaviour profiles per group, Q3 ([#5](https://github.com/spinworks-tech/crafter-oak/issues/5))

**Built.** [`crafteroak/profiles.py`](../crafteroak/profiles.py): per-episode
profiles on `load_episode` for any folder of dataset-format logs. They cover:
- unlock order: first-unlock sequence, steps to each unlock, edit distance
  between groups;
- time: asleep / idle / move / `do` / craft shares, blocked moves;
- space: cells moved, revisit rate, share of the map seen, whole episode and
  first 200 steps;
- death: cause and step.

DQN agents are profiled at their final checkpoint (65 episodes each). Tests:
[`tests/test_profiles.py`](../tests/test_profiles.py). Write-up and all
tables: wiki Behaviour Profiles.

**Checked.**
- Death cause: in a live env with the zombie, arrow and lava code
  instrumented, 600 of 600 random-play deaths are classified to a source
  that hit on the fatal step. Three fixes came from this check. Arrow deaths at health 1 came out as drain deaths: the arrow is
  gone after the hit, so the rule now looks for one flying at the player in
  the frame before. A zombie that hit and despawned in the same step came
  out as an arrow: a zombie within 2 cells in the frame before now counts.
  An incoming arrow now wins over an adjacent zombie, which may be on its
  cooldown.
- The scripted manager's own death log agrees: zombie 5 vs 4, arrow 25 vs 24,
  and its 6 "unknown" deaths split into arrow and drain.

| | adults | children | DQN extrinsic | NovelD | APT | random | scripted OaK |
|---|---|---|---|---|---|---|---|
| idle | 38% | 45% | 2% | 2% | 0% | 42% | 0% |
| asleep | 0% | 0% | 17% | 14% | 0% | 19% | 20% |
| place / make presses | 2% | 2% | 19% | 20% | 52% | 20% | 1% |
| revisit rate | 0.18 | 0.19 | 0.37 | 0.38 | 0.00 | 0.47 | 0.25 |
| map seen, first 200 steps | 8.0% | 6.9% | 5.7% | 5.8% | 2.4% | 3.3% | 16.0% |
| main death | zombie 67% | zombie 64% | vitals 51% | vitals 35% | vitals 51% | vitals 46% | arrow 60% (35% die) |

**Learned.** The six largest human-vs-agent divergences, with the hypothesis
for each:
- **Opening (reward).** DQN opens with sapling and plant; humans open with
  wood → table → tools. On the first three unlocks DQN is 0.89 from adults,
  against 0.62 between adults.
- **Sleep (reward + budget).** DQN sleeps 17% of steps; the median human
  never sleeps.
- **Death (reward).** Humans die fighting zombies at about step 200. DQN dies
  of thirst at steps 340–410, the timeline of a drink meter it never refills
  (2 drinks per episode), or of arrows.
- **Failed recipes (perception + reward).** DQN spends 19% of steps pressing
  recipes that fail.
- **Back and forth (perception).** DQN revisits cells twice as often as
  humans, and sees less of the map in 200 steps despite humans idling 40%
  of the time.
- **Idling (budget).** Humans idle about 40% of steps (real-time play).

Scripted OaK plays the adults' most common opening every time: on the first
three unlocks it is closer to adults (0.55) than adults are to each other.
Nothing else in its profile looks human.

**Next.** The learned OaK row: [#6](https://github.com/spinworks-tech/crafter-oak/issues/6)
(behaviour-cloned workers), whose profile goes into the same tables.

## 2026-12-08 — Exploration metrics: entropy, information gain, empowerment ([#4](https://github.com/spinworks-tech/crafter-oak/issues/4))

**Built.** [`crafteroak/metrics.py`](../crafteroak/metrics.py): the paper's
three scores on `load_episode`, per participant, with a CLI that takes any
episode folder, `--group` filters and `--curves E` for per-episode medians.
DQN seeds are cut to 25 episodes spread over training, as in the paper.
Tests: [`tests/test_metrics.py`](../tests/test_metrics.py).

**Checked against the reference code.** On a child and a DQN seed, the
transition tables, entropy and information gain are identical to the
`examples/` scripts. Empowerment follows the paper's text instead of the
shipped `empowerment.py`. That script hands Blahut-Arimoto the transposed
channel (maximising over next states rather than actions) and gives untried
actions a near-zero row where the paper says uniform. The reduced per-state
channel used here, (tried actions + 1) × (seen next states + 1), equals the
full dense one on random tables. The arrow-pixel facing matches the live
env's `player.facing` on every awake frame.

| group | entropy | information gain | empowerment |
|---|---|---|---|
| random | 1.77 [1.69, 1.93] | 0.14 [0.13, 0.18] | 39 [30, 42] |
| APT | 3.00 [2.82, 3.22] | 0.14 [0.12, 0.15] | 93 [75, 100] |
| NovelD | 3.64 [3.56, 3.82] | 0.20 [0.19, 0.22] | 151 [144, 170] |
| extrinsic DQN | 3.78 [3.63, 3.88] | 0.18 [0.17, 0.19] | 188 [170, 228] |
| children | 3.88 [3.74, 4.42] | 0.40 [0.37, 0.44] | 80 [60, 130] |
| adults | 4.96 [4.71, 5.25] | 0.41 [0.37, 0.43] | 269 [208, 323] |
| scripted OaK (3 seeds × 25 eps) | 4.95 [4.85, 4.95] | 0.16 [0.15, 0.17] | 570 [545, 578] |

**Reproduced.** The paper gives orderings, not numbers, and every one it
states holds:
- Adults are top on all three scores.
- Children's information gain is on par with adults'.
- Children's entropy is at least the agents'.
- NovelD and extrinsic DQN are comparable to each other and beat children on
  empowerment.
- NovelD has more information gain than extrinsic DQN.
- APT is the worst RL agent on everything.

Curve shapes match too: entropy rises and then flattens, and empowerment
grows about linearly. Humans' information gain per episode falls but stays
about 2× the agents'. Write-up: wiki Dataset page.

**Learned.** Scripted OaK has adult-level entropy and twice adult
empowerment, but information gain at the DQN level. It never tries actions
that it knows do nothing, which is the behaviour this score rewards in
humans. The empowerment lead is partly episode length (about 650 vs about
220 steps), because the score sums over states seen. A step-matched
comparison is still to do.

**Next.** Q1 now needs the learned OaK row.

## 2026-12-08 — Recorder in the dataset's npz format ([#3](https://github.com/spinworks-tech/crafter-oak/issues/3))

**Built.** [`crafteroak/recorder.py`](../crafteroak/recorder.py): `EpisodeRecorder(env, dir)`
wraps `crafter.Env` and writes `<timestamp>-ach<N>-len<T>.npz` files with the
same keys, dtypes, compression and zeroed reset record as the dataset's agent
logs (which stock Crafter's recorder wrote). `eval_manager.py --record ROOT`
saves the scripted agent under `ROOT/oak_scripted/seed<s>/`, which the loader
reads as group `oak`, participant `seed<s>`.

**Action convention.** Files hold stock Crafter's 17-way indices, as the
human and DQN logs do; the recorder maps the env's 13-way index by name on
the way in, and `stock_to_env` stays the only remap back.

**Checked.** [`tests/test_recorder.py`](../tests/test_recorder.py): every
array matches stock Crafter's recorder on the same seed and actions (action
column aside), keys and dtypes match a real DQN log, actions round-trip
through `stock_to_env`, and `load_episode`/`stats` run on the folder as is.
On 8 recorded manager episodes, `python -m crafteroak.stats` gives the same
achievement counts and action shares as the eval's own log.

**Differences from stock, on purpose.** Episodes the agent ends itself (the
manager stops once all 16 are unlocked) are saved on the next `reset()` or on
`close()`, last `done` set with discount 1, like a time-limit end. Names
never collide: the timestamp moves to the next free second, so several
episodes ending in the same second keep the dataset's name format and sort
in recording order. `stats` now prints unlock and action tables for every
group it finds, not only adults and children, so with `--agents` it also
covers the DQN, random and recorded groups.

## 2026-12-08 — Scripted tech-tree manager, first Q1 row ([#2](https://github.com/spinworks-tech/crafter-oak/issues/2))

**Built.** [`crafteroak/manager.py`](../crafteroak/manager.py): runs the 16
workers for a whole episode with no reward or shaping. It walks the tech tree
in dependency order (missing inputs resolve to the worker that makes them),
refills drink/food/energy early and to full, fights zombies that come close,
and sleeps once by day for the cheap `wake_up`. One rule decides both what to
run next and when to interrupt the running worker.

**Evaluated.** 40 episodes × 3 seeds, one life of up to 10,000 steps.
Details: [`learning/manager/`](../learning/manager/README.md).

| agent | achievements per episode, median [q1, q3] |
|---|---|
| **scripted OaK** (≤ 5,000 or 10,000 steps, same) | **16 [15, 16]**, all 16 in 87/120 |
| DQN extrinsic, final checkpoint | 7 [6, 8] |
| adults, per episode / whole ~5,000-step session | 5 [4, 7] / 12 [11, 14] |
| children, per episode / whole session | 4 [2, 6] / 10 [8, 11] |
| random | 3 [1, 3] |

Action histogram checked: no `noop`, moves balanced, sleep 20% (adults
0.3%), do 11%.

**Learned.**

- The ceiling is the option set, not the manager: 16 of the 17 achievements
  this env allows (eat_plant has no worker). Median episode is 598 steps.
- Deaths 36/120, mostly skeleton arrows in tunnels while chasing the last
  goal; 7 starvation-type deaths in worlds with no cows nearby.
- Choosing and preempting must share one rule, or two low vitals interrupt
  each other forever (half of the first test episodes starved this way).
- simple-crafter quirks: crafting never works on the map's top/left edge
  (`World.nearby` slices from −1), and runs of the same seed differ across
  processes (creature despawn picks from a set ordered by memory address).
- The DQN logs have 13 training seeds, not 3.
- Not like for like: the workers encode the rules; humans had no
  instructions and played in real time. This row is an upper reference, not
  a learning result.

**Next.** [#3](https://github.com/spinworks-tech/crafter-oak/issues/3) recorder
in the dataset format, then [#4](https://github.com/spinworks-tech/crafter-oak/issues/4)
exploration metrics to fill the other Q1 columns.

## 2026-12-08 — Scripted achievement workers ([#1](https://github.com/spinworks-tech/crafter-oak/issues/1))

**Built.** [`crafteroak/workers.py`](../crafteroak/workers.py): 16 options, one
per achievement the env can produce. Each terminates when its own achievement
counter rises, or exits on `dead`, `budget`, `precondition`, `stuck` or
`episode_end`. Masks: `place_*`/`make_*` only in their own option, `sleep`
only in `wake_up`, `noop` nowhere. The scripted policy plans on the map
remembered from the 9×7 local view, not the global semantic map, so it sees
what a human sees; it explores the nearest unknown edge when nothing useful
is known and tunnels through stone once it has a pickaxe.

**Evaluated.** Each worker from a fresh world where its preconditions hold,
40 episodes × 3 seeds, food/drink/energy held at max (survival is the
manager's job). Details: [`learning/workers/`](../learning/workers/README.md).

| worker | success / 120 | median steps |
|---|---|---|
| collect_wood, collect_sapling, collect_drink, collect_stone | 120 | 6 / 8 / 19 / 14 |
| place_table, place_furnace, place_plant | 120 | 1 |
| make_wood_pickaxe, make_wood_sword, make_stone_pickaxe | 120 | 3 |
| eat_cow | 120 | 14 |
| collect_coal | 117 | 27 |
| defeat_skeleton | 115 | 56 |
| collect_iron | 113 | 64 |
| wake_up | 102 | 72 |
| defeat_zombie | 100 | 36 |

**Learned.**

- Sleeping is the dangerous option: a sleeping player takes 7 per zombie hit
  and only wakes when hurt. Sleeping where energy ran out killed 3 of 5 in a
  first check; walking to a dead end first raised success to ~85%. Without
  `place_stone` there is no way to wall in, so when and where to sleep has to
  be a manager decision.
- Zombies are scarce by day, so `defeat_zombie` is mostly waiting for night
  (q3 of 317 steps; 12/120 run out of budget).
- Rates are upper bounds for full episodes, since vitals were held.

**Next.** [#2](https://github.com/spinworks-tech/crafter-oak/issues/2): scripted
tech-tree manager over these workers, with survival preemption, and the first
OaK row of the Q1 table.

## 2026-12-04 — Dataset loader and summary

Loader, unlock segmentation, stock→env action remap and the dataset tables
in the [README](../README.md#the-dataset). No agent yet.
