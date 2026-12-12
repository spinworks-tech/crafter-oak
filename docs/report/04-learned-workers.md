# 4. Learned workers: behaviour cloning vs from scratch

*2026-12-09 and 12-12 · issues [#6](https://github.com/spinworks-tech/crafter-oak/issues/6),
[#11](https://github.com/spinworks-tech/crafter-oak/issues/11),
[#12](https://github.com/spinworks-tech/crafter-oak/issues/12) ·
[← scripted OaK](03-scripted-oak.md) · [the manager →](05-manager-and-priors.md)*

Q2 method 1: each scripted worker is replaced by a small network, trained
either **from scratch** (PPO, reward 1 on the worker's own achievement,
nothing else) or **behaviour-cloned first** on the 136,247 human
state–action pairs whose segments end in that achievement, then the same
PPO. Masks and termination are identical in both arms; verdict criteria
were fixed on the issue before the runs.

The observation uses only fields the human logs and the live environment
share (the 9×7 semantic window, the inventory, and facing read from the
sprite), so a policy cloned from a log runs in the live game unchanged.
Training resets from pickled worlds (1 ms instead of 2.8 s) at about 750
steps/s on CPU, as the installed torch build has no kernels for the
available GPU.

## Results (16 workers × 2 arms × 300k steps × 3 seeds)

| verdict | workers |
|---|---|
| prior speeds learning | collect_wood, collect_drink, collect_stone, collect_coal, eat_cow, defeat_zombie |
| prior raises the ceiling | eat_cow (113 vs 102 / 120), defeat_zombie (45 vs 20) |
| prior lowers the ceiling | none |
| no effect | sapling, the places, the makes, wake_up, iron, skeleton |

![Per-worker successes: scratch vs BC + RL, with the scripted worker as reference](../media/charts/bc_vs_scratch_workers.png)

*Figure: every worker, both arms, on the same 120 evaluation episodes.
The grey tick is the scripted worker's score; the gap between the dots
and the tick is widest where the scripted worker plans on a remembered
map (zombies, skeletons, iron).*

The pattern: the human prior helps where the task consists of locating
and approaching a target, most clearly on eat_cow, where scratch PPO is
at 0.03 return after 60k steps against 0.43 for BC + RL. It contributes
nothing to crafting, because the human segments ending in a craft consist
mostly of the gathering and walking that precede the button press. Two
anticipated failure modes did not occur. Human shallowness (18 iron
segments in the whole dataset) acts as a weak prior rather than a wrong
one: no ceiling was lowered. The 41-47% human `noop` share is also
immaterial at this level: dropping noops, collapsing runs of them, or
masking at inference produce equivalent policies (1,261 / 1,242 / 1,245
successes of 1,920). Idling becomes relevant again in chapter 6.

![BC vs scratch chasing a cow](../media/cow_bc_vs_scratch.gif)

*Clip: the same world and the same cow under both arms at the same
budget. Left (BC + RL) approaches the cow directly and corners it; right
(scratch) drifts and exhausts its budget. The final caption gives each
run's outcome and step count.*

## Adding memory (#11)

Both arms trail the scripted workers on coal, iron and the creature
tasks, and the scripted workers plan on a remembered map, so both arms
were rerun with a map input: a 15×15 one-hot window of remembered
terrain. No worker improved, and the creature workers degraded (eat_cow
113 → 42, defeat_zombie 45 → 17). BC overfits the larger input (eat_cow
held-out accuracy 0.47 → 0.37) and PPO collapses on the moving targets.
The conclusion concerns the encoding, not memory as such: a flat one-hot
map into an MLP is the wrong representation.

![Memory collapse on eat_cow](../media/cow_memory_collapse.gif)

*Clip: the same task with and without the map input. Left, the reactive
net finds the cow; right, the same arm with the 15×15 window circles
without closing in until the budget ends.*

## The whole agent: learned OaK's Q1 row

Scripted manager over the learned workers, recorded in dataset format so
the chapter 2 pipeline scores it:

| | achievements / life |
|---|---|
| learned OaK, BC + RL | **6 [5, 9]** |
| learned OaK, scratch | 5 [4, 6] |
| (scripted OaK / adults per life / DQN) | 16 / 5 / 7 |

The human prior is worth about +1 achievement per life, with 2-3× the
pickaxe, stone and zombie rates. The whole agent nevertheless sits at the
human-per-life / DQN level, far from scripted OaK's 16, and the gap is
crafting under the manager: the make_* workers were trained from a
fixture that in practice always placed the table exactly 2 cells away,
and they press recipes out of range from the states the manager calls
them in. The Q3 profile gains an eighth divergence: the learned agent
keeps the human opening but presses failing recipes on 6-15% of steps.

![Learned agent pressing failing recipes](../media/learned_failed_recipes.gif)

*Clip: one learned-OaK episode; the caption line is the action pressed on
each step. In the runs of `make_*` presses with no table in reach,
nothing on screen changes, because the recipe cannot fire. This behaviour
accounts for most of the gap between this row and the scripted 16.*

The prior also does not make the order of play more human (TV to adults
0.70 for BC + RL against 0.69 for scratch), because the manager, not the
workers, sets the order. Human data at the manager level is the subject
of [chapter 5](05-manager-and-priors.md).

## Retraining from manager-visited states (#12, 12-12)

The crafting gap was addressed by changing the training start states. The
scripted manager was run over the training worlds, the game state saved
at every option start (728-1,035 states per worker), and every worker
retrained from those states, with budget, data and network unchanged from
#6.

The distribution shift was not the anticipated one. The table is rarely
too far: under the manager it is adjacent in 67 of 120 calls, 2 cells
away in 22 (the only distance the fixture ever produced), and 3-10 away
in 31. The fixture-trained net had learned a fixed step-then-press
sequence, so from an adjacent table it walks out of range and presses the
recipe until its budget runs out.

| scripted manager over… | achievements / life | new − old [95% CI] | reach wood pickaxe | reach stone pickaxe |
|---|---|---|---|---|
| BC + RL, fixture-trained | 7 [5, 9] | | 54% | 9% |
| BC + RL, manager starts | **10 [8, 12]** | **+2.6 [+1.9, +3.3]** | 84% | 32% |
| scratch, fixture-trained | 6 [4, 7] | | 32% | 2% |
| scratch, manager starts | 8 [5, 10] | +1.7 [+1.1, +2.3] | 73% | 9% |

The fixture-trained workers were rerun on the same worlds, so the
comparison is paired; they score one above the earlier 6 and 5. Per
worker: 6 of 16 improve in each arm (wood pickaxe 67 → 110 and sword
54 → 112 of 120, BC + RL); one degrades (scratch defeat_zombie, 25 → 4);
iron and coal do not move.

![The #12 gain: fixture-trained vs manager-start-trained, achievements and pickaxe reach](../media/charts/mstart_gain.png)

*Figure: the same workers and budget, with only the training start states
changed. Left: whole-agent score, both arms. Right: how far into the tech
tree the agent now reaches.*

Learned OaK now exceeds the final DQN checkpoint (7). The prior's lead
over scratch widens from +1.4 to +2.2 per life. The remaining gap to
scripted OaK is in search and fights, which is the map-encoding problem
in [chapter 8](08-open-threads.md).

![Same manager start: fixture-trained vs manager-start-trained worker](../media/mstart_wood_pickaxe.gif)

*Clip: both panels start from the identical saved manager-start state,
table adjacent. Left, the fixture-trained worker executes its learned
step-then-press sequence, walks out of crafting range, and presses until
the budget ends; right, the retrained worker presses once.*
