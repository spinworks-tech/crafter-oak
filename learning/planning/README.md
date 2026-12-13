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
