# 4. Learned workers: what human data buys a skill

*2026-12-09 · issues [#6](https://github.com/spinworks-tech/crafter-oak/issues/6),
[#11](https://github.com/spinworks-tech/crafter-oak/issues/11) ·
[← scripted OaK](03-scripted-oak.md) · [the manager →](05-manager-and-priors.md)*

Q2 method 1: replace each scripted worker with a small network, trained
either **from scratch** (PPO, reward 1 on its own achievement, nothing else)
or **behaviour-cloned first** on the 136,247 human state–action pairs whose
segments end in that achievement, then the same PPO. Same masks, same
termination, verdict rules fixed on the issue before the runs.

The observation is built only from fields the human logs and the live env
share — the 9×7 semantic window, inventory, and facing read from the sprite —
so a policy cloned from a log drops into the live game unchanged. Training
resets from pickled worlds (1 ms instead of 2.8 s) at ~750 steps/s, on CPU,
because the installed torch has no kernels for a GTX 1050 Ti.

## The verdicts (16 workers × 2 arms × 300k steps × 3 seeds)

| verdict | workers |
|---|---|
| prior speeds learning | collect_wood, collect_drink, collect_stone, collect_coal, eat_cow, defeat_zombie |
| prior raises the ceiling | eat_cow (113 vs 102 / 120), defeat_zombie (45 vs 20) |
| prior lowers the ceiling | **none** |
| no effect | sapling, the places, the makes, wake_up, iron, skeleton |

The pattern: **the human prior helps where the task is finding and
approaching something**, most of all chasing a cow — scratch PPO sits at 0.03
return after 60k steps where BC+RL is at 0.43. It does nothing for crafting,
because the human segments ending in a craft are mostly the walk that
precedes the button press. And the feared failure mode did not fire: human
shallowness (18 iron segments in the whole dataset) is a *weak* prior, not a
wrong one — no ceiling was lowered.

The other feared failure, the 41-47% human `noop` share, also dissolved at
this level: dropping noops, collapsing runs, or masking at inference give
identical policies. (It returns with a vengeance in chapter 6.)

![BC vs scratch chasing a cow](../media/cow_bc_vs_scratch.gif)

## Memory: the obvious fix that made everything worse (#11)

Both arms trail the scripted workers on coal, iron, creatures — and the
scripted workers plan on a remembered map, so we gave the nets one: a 15×15
one-hot window of remembered terrain. Result: **no worker improved, the
creature workers collapsed** (eat_cow 113 → 42, defeat_zombie 45 → 17). BC
overfits the larger input and PPO collapses on moving targets. A flat one-hot
map into an MLP is the wrong encoding; the conclusion is about the encoding,
not about memory.

![Memory collapse on eat_cow](../media/cow_memory_collapse.gif)

## The whole agent: learned OaK's Q1 row

Scripted manager over the learned workers, recorded in dataset format so the
chapter-2 ruler scores it:

| | achievements / life |
|---|---|
| learned OaK, BC + RL | **6 [5, 9]** |
| learned OaK, scratch | 5 [4, 6] |
| (scripted OaK / adults per life / DQN) | 16 / 5 / 7 |

The human prior is worth about +1 achievement per life, with 2-3× the
pickaxe, stone and zombie rates. But the whole agent sits at the human/DQN
level, far from scripted OaK's 16 — and the gap is **crafting under the
manager**: make_* workers were trained with the table 2-5 cells away and
press recipes into thin air when it is further. The Q3 profile gained an
eighth divergence: the learned agent keeps the human opening but presses
failing recipes 6-15% of steps.

![Learned agent pressing failing recipes](../media/learned_failed_recipes.gif)

It also does not make the *order* of play more human (TV to adults 0.70 vs
scratch's 0.69) — because the manager, not the workers, sets the order. So
the manager is where human data goes next: [chapter 5](05-manager-and-priors.md).
