# Behaviour profiles (Q3)

Does an agent play like a person, score aside? This page profiles each group from the shared log format: the order of unlocks, how steps are spent, how far each group moves, and how it dies. It then lists the largest human-vs-agent divergences, each with a hypothesis about its cause. [Research Questions](Research-Questions#q3-learned-behaviour-vs-human-behaviour) states the question and the bar for answering it.

Produced by `python -m crafteroak.profiles data/humans_in_crafter_data runs/rec` ([`crafteroak/profiles.py`](https://github.com/spinworks-tech/crafter-oak/blob/main/crafteroak/profiles.py), [#5](https://github.com/spinworks-tech/crafter-oak/issues/5)). One row is one episode (one life). Figures are the median [q1, q3] over episodes.

**Episodes used.**
- Humans: every non-trial episode (adults 446, children 276).
- DQN agents: the final checkpoint, which is the last 5 evaluation episodes of each of the 13 seeds (65 per agent).
- Random agent: all 297 episodes.
- Scripted OaK: 40 episodes × 3 seeds, recorded with `eval_manager.py --record`.
- Learned OaK (four variants, [#11](https://github.com/spinworks-tech/crafter-oak/issues/11)): the same manager and worlds with learned workers, 40 episodes × 3 seeds each, recorded with `eval_manager.py --learned … --record`. Profiled in [Learned OaK](#learned-oak) below.

## Profile per group

Medians. Each column is one group's profile; the sections below give the quartiles.

| | adults | children | DQN extrinsic | DQN NovelD | DQN APT | random | scripted OaK |
|---|---|---|---|---|---|---|---|
| episodes | 446 | 276 | 65 | 65 | 65 | 297 | 120 |
| episode length (steps) | 203 | 191 | 334 | 327 | 322 | 326 | 568 |
| achievements | 5 | 4 | 7 | 4 | 0 | 3 | 16 |
| most common first unlock | wood | wood | sapling | wood | sapling | wake_up | wood |
| steps to first unlock | 17 | 23 | 8 | 23 | 32 | 54 | 6 |
| idle (`noop`) | 38% | 45% | 2% | 2% | 0% | 42% | 0% |
| asleep | 0% | 0% | 17% | 14% | 0% | 19% | 20% |
| moving | 40% | 37% | 37% | 43% | 19% | 13% | 67% |
| `do` | 16% | 11% | 14% | 8% | 0% | 3% | 11% |
| place / make presses | 2% | 2% | 19% | 20% | 52% | 20% | 1% |
| moves blocked | 22% | 25% | 28% | 33% | 68% | 7% | 4% |
| cells moved per 100 steps | 30 | 27 | 25 | 27 | 2 | 12 | 64 |
| revisit rate | 0.18 | 0.19 | 0.37 | 0.38 | 0.00 | 0.47 | 0.25 |
| map seen, first 200 steps | 8.0% | 6.9% | 5.7% | 5.8% | 2.4% | 3.3% | 16.0% |
| map seen, whole episode | 8.5% | 7.3% | 7.3% | 6.3% | 2.5% | 3.9% | 34.8% |
| died | 100% | 100% | 100% | 100% | 100% | 100% | 35% |
| step of death | 203 | 191 | 334 | 327 | 322 | 326 | 540 |
| main cause of death | zombie 67% | zombie 64% | vitals 51% | vitals 35%, arrow 31% | vitals 51% | vitals 46% | arrow 60% |

**Definitions.**
- **Asleep**: the sprite shows the player asleep. These steps are not counted as idle or under any other action, because the env ignores input during sleep.
- **Moves blocked**: the share of move presses that left the position unchanged.
- **Revisit rate**: the share of position changes that land on a cell already stood on in this episode.
- **Map seen**: the share of the 64×64 map that was ever inside the 9×7 view.
- **Vitals**: death by the slow health drain once food, drink or energy reaches 0.

## Time allocation

Share of steps (%), median [q1, q3].

| group | asleep | idle | move | do | place / make | sleep pressed | moves blocked |
|---|---|---|---|---|---|---|---|
| random | 19 [16, 21] | 42 [40, 45] | 13 [12, 15] | 3 [3, 4] | 20 [18, 22] | 2 [1, 2] | 7 [3, 12] |
| APT | 0 [0, 0] | 0 [0, 0] | 19 [1, 93] | 0 [0, 6] | 52 [1, 93] | 0 [0, 0] | 68 [16, 97] |
| NovelD | 14 [6, 19] | 2 [0, 4] | 43 [36, 57] | 8 [5, 12] | 20 [13, 29] | 1 [0, 9] | 33 [16, 52] |
| extrinsic DQN | 17 [12, 19] | 2 [1, 6] | 37 [29, 48] | 14 [10, 20] | 19 [14, 30] | 2 [0, 6] | 28 [13, 48] |
| children | 0 [0, 4] | 45 [32, 55] | 37 [28, 45] | 11 [7, 18] | 2 [1, 4] | 0 [0, 0] | 25 [19, 33] |
| adults | 0 [0, 0] | 38 [27, 50] | 40 [31, 46] | 16 [10, 23] | 2 [1, 4] | 0 [0, 0] | 22 [17, 27] |
| scripted OaK | 20 [10, 23] | 0 [0, 0] | 67 [64, 71] | 11 [10, 14] | 1 [1, 2] | 0 [0, 0] | 4 [3, 6] |

Steps to the first unlock of each achievement, among the episodes that reach it.

| group | first unlock | between first unlocks | collect_wood | place_table | make_wood_pickaxe | collect_stone | collect_drink | eat_cow |
|---|---|---|---|---|---|---|---|---|
| random | 54 [43, 72] | 41 [16, 95] | 182 [91, 244] | 244 [192, 283] | 324 | – | 228 [164, 296] | 262 |
| APT | 32 [21, 44] | 39 [7, 162] | 31 [17, 67] | 15 | – | – | 43 [38, 44] | – |
| NovelD | 23 [12, 35] | 24 [8, 53] | 26 [11, 51] | 116 [60, 180] | 128 [84, 310] | – | 68 [30, 105] | 131 [60, 218] |
| extrinsic DQN | 8 [4, 16] | 15 [5, 35] | 29 [18, 43] | 74 [41, 130] | 140 [100, 244] | 241 [202, 304] | 75 [52, 124] | 80 [46, 146] |
| children | 23 [17, 38] | 26 [10, 52] | 24 [17, 42] | 88 [58, 128] | 101 [76, 134] | 133 [109, 163] | 97 [41, 141] | 88 [53, 138] |
| adults | 17 [13, 27] | 22 [9, 46] | 18 [12, 33] | 82 [56, 118] | 95 [67, 132] | 119 [85, 147] | 85 [42, 138] | 106 [64, 152] |
| scripted OaK | 6 [5, 7] | 10 [4, 22] | 5 [4, 6] | 9 [8, 11] | 15 [13, 20] | 108 [80, 160] | 80 [56, 151] | 112 [79, 172] |

## Space

| group | cells moved | per 100 steps | revisit rate | distinct cells | map seen | map seen, first 200 steps |
|---|---|---|---|---|---|---|
| random | 39 [30, 45] | 12 [11, 14] | 0.47 [0.39, 0.55] | 20 [16, 24] | 3.9 [3.4, 4.4]% | 3.3 [3.0, 3.7]% |
| APT | 6 [2, 14] | 2 [1, 8] | 0.00 [0.00, 0.19] | 6 [3, 12] | 2.5 [1.9, 3.7]% | 2.4 [1.9, 3.6]% |
| NovelD | 70 [38, 99] | 27 [19, 36] | 0.38 [0.25, 0.48] | 36 [23, 60] | 6.3 [4.9, 10.2]% | 5.8 [4.3, 8.3]% |
| extrinsic DQN | 73 [53, 113] | 25 [19, 33] | 0.37 [0.25, 0.48] | 46 [36, 58] | 7.3 [6.1, 9.0]% | 5.7 [4.5, 7.0]% |
| children | 52 [38, 68] | 27 [20, 34] | 0.19 [0.11, 0.27] | 42 [30, 54] | 7.3 [5.5, 9.2]% | 6.9 [5.3, 8.8]% |
| adults | 63 [47, 82] | 30 [23, 36] | 0.18 [0.11, 0.28] | 51 [36, 66] | 8.5 [6.4, 10.9]% | 8.0 [6.2, 10.1]% |
| scripted OaK | 388 [240, 569] | 64 [62, 68] | 0.25 [0.16, 0.36] | 246 [154, 396] | 34.8 [21.0, 51.6]% | 16.0 [11.0, 18.9]% |

The paper's entropy, information gain and empowerment scores are on the [Dataset](Dataset#exploration-scores) page and in the Q1 table.

## Death

Every logged human and DQN episode ends in death; the cause is read from the last two records. Health changes only in these ways:
- Lava: health drops to 0 on the step the player walks onto it.
- Zombie hit: 2, or 7 if the player is asleep. The zombie is adjacent in the last frame, or within 2 cells in the frame before, since a zombie can hit and despawn in the same step.
- Arrow: 2. The arrow is gone after the hit. In the previous frame it was next to the player, flying at it: one cell further back it had been an arrow, or a skeleton that had just fired.
- Drain: −1 while food, drink or energy is at 0.

`zombie or vitals` marks a drop of 1 with a zombie adjacent and a vital at 0, which the logs cannot tell apart. Checked against a live env with the damage code instrumented, over 600 random-play deaths: every one is classified to a source that hit on the fatal step.

| group | died | step of death | asleep at death | zombie | zombie or vitals | arrow | lava | vitals | vital at 0 in vitals deaths |
|---|---|---|---|---|---|---|---|---|---|
| random | 100% | 326 [250, 374] | 24% | 19% | 8% | 27% | 0% | 46% | food 94%, drink 97%, energy 0% |
| APT | 100% | 322 [266, 338] | 3% | 23% | 5% | 20% | 2% | 51% | food 100%, drink 97%, energy 97% |
| NovelD | 100% | 327 [189, 359] | 8% | 26% | 6% | 31% | 2% | 35% | food 87%, drink 65%, energy 13% |
| extrinsic DQN | 100% | 334 [251, 409] | 8% | 17% | 5% | 28% | 0% | 51% | food 85%, drink 94%, energy 3% |
| children | 100% | 191 [166, 226] | 12% | 64% | 14% | 9% | 3% | 9% | food 64%, drink 76%, energy 36% |
| adults | 100% | 203 [178, 242] | 5% | 67% | 14% | 6% | 2% | 10% | food 63%, drink 67%, energy 35% |
| scripted OaK | 35% | 540 [358, 980] | 10% | 12% | 0% | 60% | 0% | 29% | food 58%, drink 58%, energy 67% |

Cause shares are of the episodes that died; they sum to 100% (an "other" class, a drop of 1 with nothing to explain it, comes to 0%).

## Achievement order

Share of episodes reaching each achievement, and its median position in the first-unlock sequence (#1 = first).

| achievement | random | APT | NovelD | extrinsic DQN | children | adults | scripted OaK |
|---|---|---|---|---|---|---|---|
| collect_wood | 28% #2 | 8% #1 | 72% #1 | 94% #3 | 90% #1 | 99% #1 | 100% #1 |
| collect_sapling | 56% #2 | 20% #1 | 52% #2 | 97% #1 | 44% #2 | 58% #3 | 94% #6 |
| wake_up | 89% #1 | 6% #1 | 77% #3 | 89% #4 | 10% #4 | 8% #6 | 96% #6 |
| place_table | 7% #4 | 2% #2 | 46% #4 | 86% #5 | 56% #2 | 76% #2 | 100% #2 |
| collect_drink | 13% #2 | 8% #1 | 49% #3 | 72% #5 | 28% #3 | 43% #3 | 98% #8 |
| place_plant | 52% #3 | 11% #2 | 35% #4 | 97% #2 | 6% #4 | 9% #6 | 94% #7 |
| make_wood_pickaxe | 0% | – | 12% #5 | 52% #7 | 34% #4 | 48% #4 | 99% #3 |
| make_wood_sword | 0% | – | 12% #6 | 22% #7 | 38% #4 | 58% #4 | 98% #4 |
| eat_cow | 0% | – | 28% #4 | 37% #5 | 25% #3 | 38% #4 | 97% #9 |
| defeat_zombie | 0% | 2% #1 | – | 5% #3 | 36% #5 | 59% #5 | 76% #8 |
| collect_stone | – | – | – | 17% #8 | 20% #5 | 27% #6 | 98% #10 |
| collect_coal | – | – | – | 2% #8 | 8% #6 | 18% #7 | 94% #13 |
| make_stone_pickaxe | – | – | – | – | 2% #8 | 11% #7 | 93% #11 |
| place_furnace | – | – | – | – | 1% #8 | 6% #8 | 93% #12 |
| collect_iron | – | – | – | – | – | 2% #10 | 91% #14 |
| defeat_skeleton | – | – | 2% #7 | 2% #9 | 8% #3 | 6% #5 | 68% #16 |

**Order distance**: the mean edit distance between two episodes' unlock sequences, divided by the longer sequence's length (0 = same order, 1 = nothing in common). It averages over pairs of episodes, at most 150 episodes per group. The diagonal compares episodes within one group. Whole sequences are confounded with depth: OaK's 16 unlocks are far from anyone's 5. The first-3 version compares openings only.

| first 3 unlocks | random | APT | NovelD | extrinsic DQN | children | adults | scripted OaK |
|---|---|---|---|---|---|---|---|
| random | 0.64 | 0.88 | 0.81 | 0.77 | 0.92 | 0.92 | 0.97 |
| APT | 0.88 | 0.56 | 0.90 | 0.91 | 0.91 | 0.94 | 0.97 |
| NovelD | 0.81 | 0.90 | 0.78 | 0.84 | 0.79 | 0.78 | 0.80 |
| extrinsic DQN | 0.77 | 0.91 | 0.84 | 0.52 | 0.89 | 0.89 | 0.94 |
| children | 0.92 | 0.91 | 0.79 | 0.89 | 0.68 | 0.65 | 0.60 |
| adults | 0.92 | 0.94 | 0.78 | 0.89 | 0.65 | 0.62 | 0.55 |
| scripted OaK | 0.97 | 0.97 | 0.80 | 0.94 | 0.60 | 0.55 | 0.19 |

| whole sequence | random | APT | NovelD | extrinsic DQN | children | adults | scripted OaK |
|---|---|---|---|---|---|---|---|
| random | 0.64 | 0.88 | 0.79 | 0.78 | 0.91 | 0.92 | 0.89 |
| APT | 0.88 | 0.56 | 0.90 | 0.93 | 0.92 | 0.95 | 0.97 |
| NovelD | 0.79 | 0.90 | 0.78 | 0.77 | 0.82 | 0.82 | 0.85 |
| extrinsic DQN | 0.78 | 0.93 | 0.77 | 0.61 | 0.82 | 0.82 | 0.83 |
| children | 0.91 | 0.92 | 0.82 | 0.82 | 0.73 | 0.71 | 0.82 |
| adults | 0.92 | 0.95 | 0.82 | 0.82 | 0.71 | 0.68 | 0.77 |
| scripted OaK | 0.89 | 0.97 | 0.85 | 0.83 | 0.82 | 0.77 | 0.39 |

## Largest human-vs-agent divergences

Each divergence gets a hypothesis tagged with one of four causes: **reward**, **budget**, **perception** (what the agent sees and remembers) or **option set** (which behaviours it has). These are hypotheses to test, not findings.

1. **Agents open with sapling and plant; humans open with wood and tools.** Extrinsic DQN reaches collect_sapling (97%, #1) and place_plant (97%, #2) in nearly every episode. Humans reach them in 44–58% and 6–9% of episodes. Humans go wood → table → wood pickaxe or sword (#1, #2, #4). On the first three unlocks, DQN is 0.89 from adults, against 0.62 between adults. *Reward:* every unlock pays the same +1, and sapling and plant are the cheapest (`do` on grass, then place on grass), so a reward maximiser takes them first. Humans appear to follow the tool chain they can see in the inventory.
2. **Agents sleep; humans almost never do.** DQN spends 14–17% of steps asleep and unlocks wake_up in 77–89% of episodes. The median human never sleeps, and 8–10% of human episodes unlock wake_up. *Reward + budget:* wake_up is a +1 that any policy can collect once energy is below 9, from anywhere. Human lives end at about 200 steps, before energy runs out: it falls by 1 about every 30 steps from 9, so it reaches 0 near step 270. Nothing pushes humans to find the action.
3. **Humans die fighting zombies; agents die of neglect and arrows.** 64–67% of human deaths are zombie hits, plus 14% that are zombie or drain. They come at a median of about 200 steps, and 36–59% of human episodes defeat a zombie. DQN agents defeat zombies in 0–5% of episodes. They die of the drain (35–51%) or of arrows (20–31%). Drain deaths come at steps 340–410, which is the timeline of an untouched drink meter: empty around step 180, then 9 health at −1 per 16 steps. Extrinsic DQN drinks a median of 2 times per episode; NovelD and APT, 0. *Reward:* DQN's only survival signal is ±0.1 per health point, small next to +1 unlocks, and drinking pays only the first time. Humans treat zombies as targets and pay with their lives.
4. **Agents press recipes that cannot work.** DQN and NovelD spend 19–20% of steps on place and make actions, and APT 52%. Humans spend 2% and still place tables and make wood pickaxes about as often (adults 76% and 48% of episodes, extrinsic DQN 86% and 52%). *Perception + reward:* humans see what they hold and press a recipe when it can work. A failed press costs the agent nothing but a step, so nothing teaches it the precondition.
5. **Agents walk back and forth.** 37–38% of DQN position changes land on a cell already visited, against 18–19% for humans, with a similar share of blocked moves. In the first 200 steps DQN sees 5.7% of the map, against 8.0% for adults and 6.9% for children, although humans are idle 40% of the time. *Perception:* the DQN policy acts on the current 9×9 frame with no memory of where it has been. Humans remember. Scripted OaK keeps a map and sits in between at 0.25; it has to walk back to known water and tables.
6. **Humans idle 38–45% of steps; no agent idles.** *Budget:* humans play in real time, and `noop` is time spent thinking and reacting, not a choice. The dataset's random agent is built with 47.5% noop to match. Any per-step comparison gives humans only about 60% of the active steps the agents get.
7. **Scripted OaK has the human opening, but nothing else in its profile looks human.** On the first three unlocks it is closer to adults (0.55) than adults are to each other (0.62): it plays the adults' most common opening, wood → table → pickaxe, every time. That says it plays the modal opening, not that its openings look like a human population: a mean edit distance favours any fixed order. Compared as distributions (total variation of the first three unlocks), it is 0.82 from adults, against 0.31 between two halves of the adults; sampling its goals from the human unlock order brings that to 0.42 ([#7](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/prior/README.md)). Otherwise it is idle 0%, moving 67%, reaches wood in 5 steps (adults 18) and sees twice the adults' map per step. *Option set:* the workers are hand-written with the rules built in. This sets a reference point for the learned OaK (#6–#8); it is not a target.

8. **Learned OaK keeps the human opening, then fails the recipes and dies.** On the first three unlocks it is as close to adults as scripted OaK is (0.56-0.57 against 0.55). The same caveat applies: it is close to the most common opening (total variation to the adults' opening distribution: 0.68). After that it presses recipes on 6-15% of steps, against 1-2% for scripted OaK and humans. Its revisit rate is 0.45-0.57, above DQN, and it dies in every episode, mostly of the drain, arrows and zombies. *Option set + perception:* each worker was trained from a fixture start with the table 2-5 cells away, and the manager calls it with the table up to 25 steps away. The workers act on the current view, so a worker that cannot see the table presses the recipe anyway.

**Children vs adults** differ in degree, not kind. Children are more idle (45% vs 38%), see less of the map (6.9% vs 8.0% in 200 steps), are slower to each unlock, and have the same death profile.

## Learned OaK

The scripted manager over learned workers (#11): BC + RL or scratch, each with or without a 15×15 remembered-map window. The full tables, with every group as a row, come from the same command. Medians, with scripted OaK and adults for reference.

| | adults | scripted OaK | BC + RL | scratch | BC + RL, memory | scratch, memory |
|---|---|---|---|---|---|---|
| episodes | 446 | 120 | 120 | 120 | 120 | 120 |
| episode length (steps) | 203 | 568 | 426 | 336 | 329 | 338 |
| achievements | 5 | 16 | 6 | 5 | 5 | 4 |
| steps to first unlock | 17 | 6 | 6 | 6 | 6 | 6 |
| idle (`noop`) | 38% | 0% | 0% | 0% | 0% | 0% |
| asleep | 0% | 20% | 14% | 10% | 0% | 0% |
| moving | 40% | 67% | 54% | 61% | 49% | 52% |
| `do` | 16% | 11% | 14% | 18% | 28% | 26% |
| place / make presses | 2% | 1% | 15% | 6% | 12% | 1% |
| moves blocked | 22% | 4% | 18% | 19% | 21% | 18% |
| cells moved per 100 steps | 30 | 64 | 39 | 44 | 34 | 36 |
| revisit rate | 0.18 | 0.25 | 0.45 | 0.48 | 0.50 | 0.57 |
| map seen, first 200 steps | 8.0% | 16.0% | 7.0% | 6.9% | 5.8% | 5.6% |
| map seen, whole episode | 8.5% | 34.8% | 12.2% | 9.6% | 6.8% | 6.1% |
| died | 100% | 35% | 100% | 100% | 100% | 100% |
| main cause of death | zombie 67% | arrow 60% | arrow 38% | vitals 34% | vitals 42% | vitals 52% |
| reach make_wood_pickaxe | 48% | 99% | 54% | 29% | 26% | 20% |
| reach collect_stone | 27% | 98% | 32% | 9% | 7% | 3% |
| reach defeat_zombie | 59% | 76% | 22% | 9% | 3% | 2% |
| order distance to adults, first 3 / whole | 0.62 / 0.68 | 0.55 / 0.77 | 0.56 / 0.70 | 0.57 / 0.69 | 0.56 / 0.68 | 0.57 / 0.69 |

- **The human prior changes how far the agent gets, not how human its order is.** BC + RL reaches the pickaxe, stone and zombie twice to three times as often as scratch. Its unlock order is the same distance from adults (0.70 vs 0.69, whole sequence), because the manager sets the order.
- **Learned workers move like a policy, not a planner.** Revisit rates of 0.45-0.57 sit above DQN (0.37) and far above humans (0.18). Map seen in the first 200 steps (6-7%) is at the human level, half of scripted OaK.
- **Memory makes the agent see less.** With the map window the agent sees 6-7% of the map over its life, against 10-12% without, and uses `do` more (26-28% vs 14-18%). That fits the collapsed creature-chasing workers ([learning/bc_workers](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/bc_workers/README.md#with-memory-11-2026-12-09)).

## Caveats

- Edit distance grows with sequence length, so compare whole sequences only between groups that reach similar depths, and use the first-3 table otherwise.
- DQN rows are the final checkpoint only. Earlier checkpoints are more random-like (`--final 0` gives all of them).
- "Map seen" counts the view while asleep, when the screen is dark.
- The scripted OaK recording is a fresh run of the 120-episode evaluation (achievements 16 [14, 16]; the [manager README](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/manager/README.md) has 16 [15, 16]). Episodes differ across processes because of the set-ordering nondeterminism in creature balancing.
