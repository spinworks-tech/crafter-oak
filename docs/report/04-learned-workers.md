# 4. Learned workers: behaviour cloning vs from scratch

*2026-12-09, 12-12 and 12-13 · issues [#6](https://github.com/spinworks-tech/crafter-oak/issues/6),
[#11](https://github.com/spinworks-tech/crafter-oak/issues/11),
[#12](https://github.com/spinworks-tech/crafter-oak/issues/12) ·
[← scripted OaK](03-scripted-oak.md) · [the manager →](05-manager-and-priors.md)*

This chapter keeps the hand-written manager and replaces each hand-written
worker with a small neural network. It answers the first part of Q2: does
initialising those networks from human play help? Two versions of every
worker were trained:

- **from scratch**: RL (the PPO algorithm), with a reward of 1 when the
  worker's own achievement occurs and nothing otherwise;
- **BC + RL**: first *behaviour-cloned*, that is, trained to imitate the
  human button presses that led to that achievement (136,247 state-action
  pairs in total), then given the same RL.

Everything else is identical, and the rules for judging the outcome were
written on the issue before the runs.

A worker observes only what both the human logs and the live game provide
(the 9×7 view, the inventory and the direction faced), so a network trained
on a log runs in the game unchanged. During training each worker starts from
a **fixture**: a set-up situation that hands it what it needs, for example
the materials and a nearby table for a crafting worker. This detail turns out
to matter.

## Per-worker results (16 workers, 300k steps, 3 seeds)

"Prior" below means the human initialisation; "the places" and "the makes"
are the `place_*` and `make_*` workers.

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

The pattern: the human data helps where the task consists of locating
and approaching a target. It is clearest on eat_cow, where after 60k steps
the scratch worker scores 0.03 on the training measure (success discounted
by time taken) against 0.43 for BC + RL. It contributes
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

## The whole agent: hand-written manager, learned workers

The learned workers were then put under the scripted manager and the agent
was scored on the benchmark:

| | achievements / life |
|---|---|
| learned workers, BC + RL | **6 [5, 9]** |
| learned workers, scratch | 5 [4, 6] |
| (scripted OaK / adults per life / DQN) | 16 / 5 / 7 |

Human initialisation is worth about one achievement per life, with 2-3 times
the pickaxe, stone and zombie rates. Both agents are nevertheless far below
scripted OaK. The main cause is crafting: in the fixture the table was
always exactly 2 cells away, and when the manager calls a `make_*` worker
with the table somewhere else, the worker presses the recipe out of reach.

![Learned agent pressing failing recipes](../media/learned_failed_recipes.gif)

*Clip: one learned-OaK episode; the caption line is the button pressed on
each step. In the runs of `make_*` presses with no table in reach, nothing on
screen changes, because the recipe cannot succeed.*

In behaviour, this agent keeps the human opening moves but presses failing
recipes on 6-15% of its steps (adults: 2%). Human initialisation does not
make the order of play more human (opening distance to adults 0.70 with it,
0.69 without), because the order is set by the manager, not the workers.
Human data at the manager level is the subject of
[chapter 5](05-manager-and-priors.md).

## The fix: train from where the manager calls them (#12, 12-12)

The remedy was to replace the fixture. The scripted manager was run over the
training worlds, the game was saved every time it started an option (728-1,035
saved states per worker), and every worker was retrained from those states.
Training budget, data and network were unchanged.

The saved states showed that the cause was not quite the expected one. The table
is rarely too far, and usually too near: under the manager it is adjacent in 67 of 120 calls, 2 cells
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

The old, fixture-trained workers were rerun on the same worlds as the new
ones, so the two can be compared world by world. On this new set of worlds
they score 7 and 6, one above the 6 and 5 of the previous section. Per
worker: 6 of 16 improve in each arm (wood pickaxe 67 → 110 and sword
54 → 112 of 120, BC + RL); one degrades (scratch defeat_zombie, 25 → 4);
iron and coal do not move.

![The #12 gain: fixture-trained vs manager-start-trained, achievements and pickaxe reach](../media/charts/mstart_gain.png)

*Figure: the same workers and budget, with only the training start states
changed. Left: whole-agent score, both arms. Right: how far into the tech
tree the agent now reaches.*

With learned workers the agent now exceeds the final DQN agent (7), though it
used 4.8M environment steps (16 workers × 300k) plus human data against
DQN's 1M. The average lead of BC + RL over scratch widens from 1.4 to 2.2
achievements per life.

![Same manager start: fixture-trained vs manager-start-trained worker](../media/mstart_wood_pickaxe.gif)

*Clip: both panels start from the identical saved manager-start state,
table adjacent. Left, the fixture-trained worker executes its learned
step-then-press sequence, walks out of crafting range, and presses until
the budget ends; right, the retrained worker presses once.*

## What is still missing: search (#11)

The gap that remains to scripted OaK is in finding things and fighting:
coal, iron and the creatures. The scripted workers plan on a remembered map,
while the learned ones react only to what is on screen. An earlier run (#11,
with fixture-trained workers) had already tried to close this by giving the
networks a map input: a 15×15 one-hot window of remembered
terrain. No worker improved, and the creature workers degraded (eat_cow
113 → 42, defeat_zombie 45 → 17). BC overfits the larger input (eat_cow
held-out accuracy 0.47 → 0.37) and PPO collapses on the moving targets.
The conclusion concerns how the map was presented, not memory as such:
listing every cell of the map as separate inputs to a simple network is the
wrong representation. The next section tries a better one.

![Memory collapse on eat_cow](../media/cow_memory_collapse.gif)

*Clip: the same task with and without the map input. Left, the reactive
net finds the cow; right, the same arm with the 15×15 window circles
without closing in until the budget ends.*

## The second fix: the map as a summary (#12, 12-13)

The second fix keeps the remembered map and changes how it is presented.
In place of 3,150 one-hot cells, the network gets 52 numbers. For "never
seen" and for each of the 12 materials, they say whether such a cell has
been seen, the direction to the nearest one, and how far away it is. The
summary covers the whole remembered map, which is what the scripted workers
plan on. Everything else was as in the first fix: the manager's start
states, the training budget, the seeds. The prediction, posted before the
runs, was that the search workers (iron, coal, stone pickaxe) would improve
and the rest would stay flat.

With this input, imitation no longer overfits. Held-out accuracy is within
±0.02 on 12 of 16 workers, where the window had cost 0.07-0.10. Under the
scripted manager, paired by world against the first fix:

| scripted manager over… | achievements / life | summary − fix 1 [95% CI] | reach stone pickaxe | reach coal | reach iron |
|---|---|---|---|---|---|
| BC + RL, manager starts | 10 [8, 12] | | 32% | 22% | 4% |
| BC + RL, + map summary | **12 [9, 13]** | **+1.1 [+0.4, +1.7]** | 59% | 42% | 15% |
| scratch, manager starts | 8 [5, 10] | | 9% | 12% | 0% |
| scratch, + map summary | 8 [6, 11] | +0.8 [+0.1, +1.6] | 22% | 20% | 2% |

Most of the gain comes from one worker, and the prediction picked it
for a different reason than the one that turned out to matter. The stone
pickaxe worker succeeds from 113 of 120 manager starts, up from 58, in both
arms. The manager calls it after mining stone, often far from the table.
Split by table distance, the worker without memory succeeds in 33 of 35
starts with the table adjacent, 20 of 40 at 2-9 cells, and 5 of 45 when the
table is 10 or more cells away, out of view. With the summary it is 35, 37
and 41: the summary's table entry points back to a table the worker can no
longer see. Iron and coal moved in the predicted direction but not
significantly at the worker level (BC + RL iron 34 → 45 of 120). At the
whole-agent level iron reach still quadruples, because more lives get far
enough for the manager to call the iron worker at all.

One worker got worse: BC + RL defeat_skeleton, 40 → 19 of 120 (31 → 17
on the fixture). One recovered from the first fix: scratch defeat_zombie,
4 → 32. Neither is explained yet.

![Left: the agent's score across the two fixes. Right: stone pickaxe worker success by distance to the table](../media/charts/near_gain.png)

*Figure: left, achievements per life for each worker set: trained on the
fixture, trained from the manager's start states, then with the map
summary added. Right, the stone pickaxe worker from the 120 manager starts
of the evaluation worlds, grouped by how far the nearest table is; grey
without memory, green with the summary.*

![Same manager start, table out of view: no memory vs the map summary](../media/near_stone_pickaxe.gif)

*Clip: both panels start from the identical saved manager-start state, with
the table out of view. Left, the worker without memory wanders north to
the map edge until its budget runs out. Right, the worker with the summary
walks back to the table it saw earlier and crafts the pickaxe after 26
steps.*

The memory result from #11 now reads differently. Memory helps once it is
in a form a small network can use, and what it buys first is remembering
where things were left.
