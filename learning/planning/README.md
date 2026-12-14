# Option models and planning (#17, 2026-12-13)

**Question.** OaK's claim is that an agent which learns a model of each
option and plans with those models needs less experience than one that
learns by trial and error alone. Does a planning manager learn faster than
the PPO manager of #8 and #16?

**Answer: no, not in this implementation.** At 100k env steps the planning
manager is level with PPO over the learned workers and behind it over the
hand-written ones. The rules were posted on
[#17](https://github.com/spinworks-tech/crafter-oak/issues/17) before the
runs.

![Planning at 100k steps against PPO at 100k and 1M](../../docs/media/charts/planning.png)

## Method

- **Option model** (`crafteroak/planning.py`, `OptionModel`). One network for
  all 16 options. From the manager's observation and an option it predicts
  whether the worker succeeds and, for each of the two outcomes, the
  achievements gained, the number of steps, whether the life ends, and the
  manager's next observation.
- **Manager.** A value learner over options (double Q-learning, the same
  observation, mask and reward as the PPO manager; epsilon-greedy from 1 to
  0.05 over the first 50k steps; 4 gradient steps per choice).
- **Planning** (Dyna-style). Each real choice teaches the model and the value
  of the option taken. For every *other* option that was open in that state,
  the model supplies the target: the expectation over success and failure of
  reward plus the discounted value of the predicted next observation.
- **Planning off.** The same learner on real choices only.
- **Budget.** 100k env steps, a tenth of the PPO manager's. The model learns
  only from the agent's own play and those steps count.
- **Evaluation.** 40 worlds × 3 seeds, as everywhere. The value learners play
  greedily. PPO at 100k was evaluated sampling and greedily, and planning is
  judged against the better (sampling, in both worker sets).

```sh
runs/plan17/run.sh                                   # 18 trainings, 8 evaluations
.venv/bin/python learning/planning/analyse.py > learning/planning/results.md
```

## Results

Mean achievements per life; differences with 95% bootstrap intervals.
Full tables: [results.md](results.md).

| manager | over learned workers (scratch) | over hand-written workers |
|---|---|---|
| planning, 100k steps | 6.5 | 6.7 |
| planning off, 100k steps | 5.0 | 6.5 |
| PPO, 100k steps | 6.6 | 10.2 |
| PPO, 1M steps | 9.6 | 13.7 |
| planning − PPO at 100k | −0.1 [−0.9, +0.8] | −3.6 [−4.8, −2.3] |
| planning − planning off | +1.6 [+0.7, +2.5] | +0.2 [−1.4, +1.6] |

Verdicts by the rules:

- **Planning learns faster than PPO: no**, in both worker sets.
- **Matches PPO at 1M in a tenth of the steps: no.**
- **The model helps the value learner:** yes over the learned workers, no
  clear difference over the hand-written ones.

## What went wrong

**The model is not the weak part.** On 90 lives it did not train on, its
predicted success rates and durations are close to what happened for every
option used more than about 50 times ([results.md](results.md)). It is poor
only for options the agent rarely tried (coal, iron, the stone pickaxe).

**The value learner is.** In evaluation, 80-88% of its choices are
`collect_drink`, more than 100 per life, where PPO makes 16-30 choices per
life in total. Drinking next to water succeeds in two steps and costs nothing,
so its value is almost the same as the value of the best option. A probable
cause is that the learner cannot tell such near-ties apart and the greedy
choice falls on the free option. This was not tested separately.

**The model only reaches one choice ahead**, and only from states the agent
has visited. It never proposes going somewhere the agent has not been, so it
cannot shorten the search for deep achievements.

## What this does not show

It does not show that planning with option models cannot help here. It shows
that this cheap form, one-step model targets fed to a Q-learner, does not. The
model itself is accurate enough to justify a better use of it: looking several
choices ahead at decision time, or training the PPO manager on imagined lives.

# Imagined lives for the PPO manager (#18, 2026-12-14)

**Question.** #17's model was accurate but the learner using it was weak. Does
the PPO manager learn faster if it also trains on lives imagined through that
model?

**Answer: yes, it learns faster. The rule does not credit the model alone.**
With imagined lives the manager reaches 8.9 achievements per life in 100k
steps over the learned workers, against 6.4 for PPO alone at 100k and 9.6 for
PPO at 1M. About half of the gain also appears when PPO simply takes more
updates on its real data. Rules:
[#18](https://github.com/spinworks-tech/crafter-oak/issues/18).

![PPO with imagined lives at 100k steps against the other arms](../../docs/media/charts/imagined.png)

## Method

- **Real updates.** The PPO manager of #8/#16, unchanged: 4,000 real env
  steps per update, 100k in total (`planning.train_ppo`).
- **Imagined lives** (`planning.imagine`). After each real update, 4 rounds of
  256 rollouts through the option model. Each starts from a real state the
  agent has visited, chooses with the current policy, samples success or
  failure and the end of the life from the model, and continues from the
  predicted next observation for up to 8 choices, closing with the critic's
  value. The policy takes a PPO update on each round. Starts after 12k real
  steps.
- **Extra real updates.** The control: the same 4 further PPO updates, on the
  latest real batch instead of imagined lives.
- **PPO alone.** Neither.

```sh
runs/plan18/run.sh
.venv/bin/python learning/planning/analyse18.py > learning/planning/results18.md
```

## Results

Mean achievements per life at 100k env steps, choices sampled; differences
with 95% bootstrap intervals. Full tables: [results18.md](results18.md).

| manager | over learned workers (scratch) | over hand-written workers |
|---|---|---|
| PPO + imagined lives | 8.9 | 12.5 |
| PPO + extra real updates | 7.9 | 11.0 |
| PPO alone | 6.4 | 9.7 |
| PPO alone, 1M steps | 9.6 | 13.7 |
| imagined − PPO alone | +2.5 [+1.3, +3.6] | +2.9 [+1.3, +4.3] |
| imagined − extra real updates | +1.0 [−0.1, +2.2] | +1.6 [−0.0, +3.1] |
| imagined at 100k − PPO at 1M | −0.7 [−1.8, +0.5] | −1.2 [−2.7, +0.2] |

Verdicts by the rules:

- **Imagination learns faster than PPO alone: yes**, in both worker sets, every
  seed above.
- **The model is what helps: not shown.** Imagined lives are ahead of extra
  real updates in every seed, but both intervals reach zero.
- **Matches PPO at 1M in a tenth of the steps: yes by the rule** (the interval
  includes zero). The means are still 0.7 and 1.2 lower.

## Reading it

- **The PPO manager was under-trained on its data.** Four more updates on each
  real batch are worth +1.4 and +1.3 achievements at 100k steps. That is a
  flaw in the baseline of #8 and #16, found by the control.
- **Imagined lives add about as much again**, +1.0 and +1.6, consistently
  across the six seeds but not clearly by the interval test. Three seeds per
  arm cannot settle a difference of that size.
- **The drinking loop of #17 is gone.** The manager makes 19-28 choices per
  life, of which 11-18% are `collect_drink`.
- **Greedy evaluation** gives the same picture (9.1 and 12.9 for imagined
  lives).
- The trainer reproduces #17's PPO at 100k: 6.4 and 9.7 here against 6.6 and
  10.2 there.

Still true: every life over the learned workers ends in death, and the
imagined lives start only from states the agent has visited.

# Is the model what helps? Ten new seeds (#19, 2026-12-14)

**Answer: yes.** #18 left imagined lives against extra real updates undecided
at three seeds. The two arms were run again, unchanged, on ten new training
seeds (3-12). The verdict uses the new seeds only, by the rule posted on
[#19](https://github.com/spinworks-tech/crafter-oak/issues/19) beforehand.

| 100k steps, seeds 3-12, mean achievements per life | over hand-written workers | over learned workers (scratch) |
|---|---|---|
| PPO + imagined lives | 13.2 | 8.9 |
| PPO + extra real updates | 10.8 | 7.5 |
| difference | **+2.4 [+1.4, +3.4]** | **+1.5 [+0.7, +2.2]** |
| seeds above the control's mean | 10 of 10 | 10 of 10 |
| pooled with seeds 0-2 (not used for the verdict) | +2.2 [+1.3, +3.1] | +1.4 [+0.7, +2.0] |

- Over hand-written workers the manager with imagined lives averages 13.2
  after 100k steps; PPO alone needed 1M steps for 13.7.
- Over learned workers the ten managers share three worker sets (manager seed
  s uses worker seed s mod 3), so those ten runs are less independent than
  the hand-written-worker ones.

Full table: [results19.md](results19.md). Run with `runs/plan19/run.sh`, then
`learning/planning/analyse19.py`.
