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

![Per-worker successes: scratch vs BC + RL, with the scripted worker as reference](../media/charts/bc_vs_scratch_workers.png)

*Every worker, both arms, on the same 120 evaluation episodes. The grey
tick is the scripted worker's score — the gap between the dots and the tick
is what learning still hasn't recovered, and it is widest exactly where the
scripted worker plans on a remembered map (zombies, skeletons, iron).*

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

*How to read this clip: the same world, the same cow, two policies at the
same training budget. Left (BC + RL) walks roughly at the cow and corners
it; right (scratch) drifts and runs out of budget. The end caption gives
each run's outcome and step count.*

## Memory: the obvious fix that made everything worse (#11)

Both arms trail the scripted workers on coal, iron, creatures — and the
scripted workers plan on a remembered map, so we gave the nets one: a 15×15
one-hot window of remembered terrain. Result: **no worker improved, the
creature workers collapsed** (eat_cow 113 → 42, defeat_zombie 45 → 17). BC
overfits the larger input and PPO collapses on moving targets. A flat one-hot
map into an MLP is the wrong encoding; the conclusion is about the encoding,
not about memory.

![Memory collapse on eat_cow](../media/cow_memory_collapse.gif)

*How to read this clip: the same task with and without the map input. Left,
the plain reactive net finds the cow and eats; right, the same arm with the
15×15 memory window circles without closing in until the budget ends — the
bigger input made the policy worse, not better.*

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
manager**: make_* workers were trained from a fixture that, in practice,
always put the table exactly 2 cells away, and press recipes into thin air
from the states the manager calls them in. The Q3 profile gained an
eighth divergence: the learned agent keeps the human opening but presses
failing recipes 6-15% of steps.

![Learned agent pressing failing recipes](../media/learned_failed_recipes.gif)

*How to read this clip: one panel, one learned-OaK episode; the yellow line
is the button pressed on each step. Watch for runs of `make_*` presses with
no table in reach — nothing on screen changes, because the recipe cannot
fire from there. This is the single behaviour that separates the 6-7 row
from the scripted 16.*

It also does not make the *order* of play more human (TV to adults 0.70 vs
scratch's 0.69) — because the manager, not the workers, sets the order. So
the manager is where human data goes next: [chapter 5](05-manager-and-priors.md).

## The fix: train from where the manager calls them (#12, 12-12)

Three days later we came back to the crafting gap. We played the scripted
manager over the training worlds, saved the game every time it started an
option (728-1,035 states per worker), and retrained every worker from those
states. The budget, data and network stayed the same as #6.

The shift was not the one we had guessed. The table was rarely *too far*.
Under the manager it is adjacent in 67 of 120 calls, 2 away in 22 (the only
distance the fixture ever produced) and 3-10 away in 31. The fixture-trained
net had learned "step, then press", so from an adjacent table it can walk
out of range and press the recipe until its budget runs out.

| scripted manager over… | achievements / life | new − old [95% CI] | reach wood pickaxe | reach stone pickaxe |
|---|---|---|---|---|
| BC + RL, fixture-trained | 7 [5, 9] | | 54% | 9% |
| BC + RL, manager starts | **10 [8, 12]** | **+2.6 [+1.9, +3.3]** | 84% | 32% |
| scratch, fixture-trained | 6 [4, 7] | | 32% | 2% |
| scratch, manager starts | 8 [5, 10] | +1.7 [+1.1, +2.3] | 73% | 9% |

The fixture-trained workers were re-run on the same worlds, so the comparison
is paired; they score one above the earlier 6 and 5. Per worker:
- 6 of 16 improve in each arm (wood pickaxe 67 → 110 and sword 54 → 112 of
  120, BC + RL).
- One gets worse: scratch defeat_zombie, 25 → 4.
- Iron and coal do not move.

![The #12 gain: fixture-trained vs manager-start-trained, achievements and pickaxe reach](../media/charts/mstart_gain.png)

*The same workers, the same budget — only the start states of training
changed. Left: whole-agent score, both arms. Right: how much deeper the
agent now gets into the tech tree.*

Learned OaK now beats the final DQN checkpoint (7). The prior's lead over
scratch also widens, from +1.4 to +2.2 per life. What separates it from
scripted OaK now is search and fights, which is the map-encoding thread in
[chapter 8](08-open-threads.md).

![Same manager start: fixture-trained vs manager-start-trained worker](../media/mstart_wood_pickaxe.gif)

*How to read this clip: both panels start from the identical saved
manager-start state, table adjacent. Left, the fixture-trained worker does
its learned "step, then press" and walks itself out of crafting range,
pressing until the budget ends; right, the retrained worker presses once
and is done.*
