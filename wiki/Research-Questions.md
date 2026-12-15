# Research questions

Four open questions, in rough order of dependence. Each one says what we would measure and what would count as an answer, so that results can be judged against a bar set in advance rather than after the fact. Status lines get updated as runs land.

The paper's own result is the starting point: adults out-explored children, and both out-explored three DQN agents (extrinsic reward, NovelD, APT) trained for 1M steps, in 20 minutes of play with no instructions. Agents and humans are compared on **achievement count** (how many of the 22 achievements an episode unlocks) and on the paper's **exploration scores** (state entropy, information gain, empowerment), whose code ships with the dataset.

## Q1. Benchmarking: can an OaK agent do better?

**Question.** Does an options agent (achievement-terminated workers, a manager over the tech tree) reach more achievements than the paper's DQN agents, and than the adults, at comparable budgets?

**Why it is not already answered.** Crafter is heavily benchmarked on the stock game (DreamerV3 ≈ 14.5% score, Achievement Distillation ≈ 21%, LLM-prompted agents higher), but on a different action set, with reward, and at 1M+ steps per run. Nobody has measured an options agent on *this* 13-action variant against *these* human logs, and the human comparison is the point.

**Measure.** Achievements per episode (median and quartiles over ≥ 40 episodes, 2-3 seeds) and the three exploration scores, at three budgets: the human budget (≈ 5,000 steps per participant), the DQN budget (1M), and whatever the agent needs to match adults.

**Answered when** there is one table with rows {random, DQN×3 (from the logs), scripted OaK, learned OaK, children, adults} and columns {achievements, entropy, information gain, empowerment}, and the sample-efficiency ratio agent/adult is stated.

**Table so far.** Achievements per episode, median [q1, q3], ≥ 40 episodes. Exploration scores come from `python -m crafteroak.metrics` ([#4](https://github.com/spinworks-tech/crafter-oak/issues/4), method on the [Dataset](Dataset#exploration-scores) page). They are per participant, median [q1, q3]: a person, a random-agent folder, or one seed cut to 25 episodes (spread over training for DQN). Entropy is in nats; empowerment is in bits summed over states.

| row | achievements | entropy | information gain | empowerment |
|---|---|---|---|---|
| random | 3 [1, 3] | 1.77 [1.69, 1.93] | 0.14 [0.13, 0.18] | 39 [30, 42] |
| DQN extrinsic (achievements: final checkpoint) | 7 [6, 8] | 3.78 [3.63, 3.88] | 0.18 [0.17, 0.19] | 188 [170, 228] |
| DQN NovelD (achievements: final checkpoint) | 4 [2, 6] | 3.64 [3.56, 3.82] | 0.20 [0.19, 0.22] | 151 [144, 170] |
| DQN APT (achievements: final checkpoint) | 0 [0, 1] | 3.00 [2.82, 3.22] | 0.14 [0.12, 0.15] | 93 [75, 100] |
| **scripted OaK** (one life, ≤ 5,000 steps; 3 seeds) | **16 [15, 16]** | 4.95 [4.85, 4.95] | 0.16 [0.15, 0.17] | 570 [545, 578] |
| **learned manager, flat** (scripted workers; manager 1M PPO steps, achievement reward only) | **15 [14, 15]** | 5.34 [5.29, 5.47] | 0.34 [0.34, 0.35] | 699 [692, 790] |
| learned manager, rules (scripted survival rules kept; same budget) | 15 [14, 16] | 5.59 [5.56, 5.74] | 0.24 [0.24, 0.24] | 1051 [1038, 1240] |
| **learned OaK, BC + RL** (one life; 3 seeds; workers 16 × 300k PPO steps) | **6 [5, 9]** | 4.78 [4.73, 4.98] | 0.18 [0.16, 0.19] | 490 [481, 547] |
| learned OaK, scratch (same budget) | 5 [4, 6] | 4.73 [4.64, 4.73] | 0.18 [0.18, 0.19] | 330 [323, 347] |
| learned OaK, BC + RL, with memory | 5 [4, 6] | 3.94 [3.90, 4.01] | 0.13 [0.13, 0.14] | 223 [216, 236] |
| learned OaK, scratch, with memory | 4 [3, 6] | 4.17 [4.12, 4.34] | 0.15 [0.15, 0.16] | 234 [230, 246] |
| **both levels learned** (#16): PPO manager over learned BC + RL workers (one life; 3 seeds) | **10 [7, 12]** | 4.66 [4.65, 4.98] | 0.27 [0.25, 0.30] | 483 [474, 548] |
| **both levels learned** (#16): PPO manager over scratch workers (no human data) | **11 [8, 12]** | 4.98 [4.93, 5.07] | 0.27 [0.27, 0.30] | 572 [563, 600] |
| children, per episode / whole session | 4 [2, 6] / 10 [8, 11] | 3.88 [3.74, 4.42] | 0.40 [0.37, 0.44] | 80 [60, 130] |
| adults, per episode / whole session | 5 [4, 7] / 12 [11, 14] | 4.96 [4.71, 5.25] | 0.41 [0.37, 0.43] | 269 [208, 323] |

Scripted OaK matches adults on entropy and has about twice their empowerment. Its information gain is at the DQN level, under half the humans': it repeats the same (state, action) pairs instead of trying new actions. Part of the empowerment gap is episode length: about 650 steps per OaK episode against about 220 per human episode, and empowerment sums over the states seen.

Scripted OaK unlocks all 16 achievements its workers cover in 87 of 120 episodes, median episode 598 steps. It is hand-written with full knowledge of the rules, so it measures what the options structure plus game knowledge buys, not what an agent can learn. Details, unlock order, action histogram and death causes: [learning/manager](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/manager/README.md).

**Learned OaK** is the scripted manager over learned workers (behaviour-cloned + PPO, or PPO from scratch, [#6](https://github.com/spinworks-tech/crafter-oak/issues/6), [#11](https://github.com/spinworks-tech/crafter-oak/issues/11)). The best variant, BC + RL without memory, gets 6 [5, 9] achievements per life: above adults per episode (5 [4, 7]) and below extrinsic DQN's final checkpoint (7 [6, 8]). Its exploration scores are at the scripted level for entropy and empowerment and at the DQN level for information gain. Its training cost is 16 workers × 300k = 4.8M env steps plus the human data, against 1M for DQN, so on sample efficiency it does not beat DQN. Against adults, who reach 12 [11, 14] over a ~5,000-step session, it is roughly 1,000× less sample-efficient. The gap to scripted OaK (16) was mostly crafting under the manager: the fixture always put the table exactly 2 cells away, and under the manager it is usually adjacent or further. **Trained from the states where the manager calls them** ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12), fix 1, 2026-12-12), with the same budget, the workers lift the agent to **10 [8, 12]** (BC + RL) and 8 [5, 10] (scratch). The fixture-trained workers, re-run on the same worlds, get 7 [5, 9] and 6 [4, 7], so the gain is +2.6 [+1.9, +3.3] and +1.7 [+1.1, +2.3]. Learned OaK is now above DQN. **Fix 2** (2026-12-13) adds a compact summary of the remembered map (for each material: known or not, direction and distance to the nearest cell; 52 inputs in place of #11's 3,150-cell window). It lifts the agent to **12 [9, 13]** (BC + RL, +1.1 [+0.4, +1.7]) and 8 [6, 11] (scratch, +0.8 [+0.1, +1.6]). Most of the gain is the stone pickaxe worker walking back to a table that is out of view: 41 of 45 such starts with the summary, against 5 of 45 without. Details: [start states](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/bc_workers/README.md#start-states-from-the-manager-12-fix-1-2026-12-12), [map summary](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/bc_workers/README.md#map-memory-as-a-summary-12-fix-2-2026-12-13). Memory, as a 15×15 one-hot map window, makes every variant worse. Details: [learning/manager](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/manager/README.md#learned-workers-under-the-manager-11-2026-12-09). The learned rows' exploration scores come from a recording made alongside them; the scripted OaK recorded in the same session scores 4.84 [4.78, 4.89], 0.15 [0.15, 0.17], 541 [505, 554].

**Learned manager** ([#8](https://github.com/spinworks-tech/crafter-oak/issues/8)) is a PPO policy over the 16 scripted workers, trained for 1M env steps (the DQN budget) on the number of new achievements, with no shaping and no death penalty. With every choice learned (flat) it gets 15 [14, 15], mean 1.3 below the hand-ordered tech tree [95% CI −1.9, −0.7]; keeping the scripted survival rules (rules arm) gets 15 [14, 16], 0.5 below [−1.0, 0.1]. So in the DQN's own budget, the options plus a learned manager double DQN's score, but the workers carry the game knowledge, so this is not like for like. The flat manager never learns `defeat_zombie` (an early hunt without preemption kills, and it is never retried), and with no death penalty it dies soon after its last reachable unlock. Varying the option order raises information gain to 0.24-0.34, near the humans' 0.41. Details: [learning/learned_manager](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/learned_manager/README.md).

**Status.** Scripted OaK (2026-12-08), learned OaK (2026-12-09, #11) and learned manager (2026-12-10, #8) rows filled. Q1's answer so far: the options structure with hand-written workers beats every other row; with learned workers it is at the human-per-episode / DQN level, and the manager can be learned from reward at the scripted level (#8), so workers that transfer to the manager ([#12](https://github.com/spinworks-tech/crafter-oak/issues/12)) are where the next gain is. Fix 1 (start states) took learned OaK from 7 to 10, and fix 2 (a map summary) took it to 12, against 16 scripted. What is left is fights (skeletons, zombies) and iron. **Both levels learned** (2026-12-13, [#16](https://github.com/spinworks-tech/crafter-oak/issues/16)): a PPO manager over the learned workers averages 9.3 (BC + RL) and 9.6 (scratch) per life, against DQN's 6.7 and adults' 5.8, and 13.8 / 14.0 per 4,392-step session against adults' 12.1; all four differences have 95% intervals above 0. It uses 5.8M env steps, hand-picked options and symbolic input, so it is not a like-for-like win. **Option models and planning** (2026-12-13, [#17](https://github.com/spinworks-tech/crafter-oak/issues/17)): a manager that plans one choice ahead with a learned model of the options did not learn faster than PPO at 100k steps (6.5 vs 6.6 over learned workers, 6.7 vs 10.2 over hand-written ones), although the model itself is accurate. **Imagined lives** (2026-12-14, [#18](https://github.com/spinworks-tech/crafter-oak/issues/18)): the PPO manager trained also on rollouts through that model reaches 8.9 (learned workers) and 12.5 (hand-written workers) in 100k steps, against 6.4 and 9.7 for PPO alone and 9.6 and 13.7 for PPO at 1M; extra updates on real data give about half of the gain, and the difference between the two (+1.0 [−0.1, +2.2], +1.6 [−0.0, +3.1]) is not clear with 3 seeds. On 10 new seeds ([#19](https://github.com/spinworks-tech/crafter-oak/issues/19)) it is: +2.4 [+1.4, +3.4] over hand-written workers and +1.5 [+0.7, +2.2] over learned workers, so the model accounts for about half of the gain. **Generated skills** (2026-12-14, [#20](https://github.com/spinworks-tech/crafter-oak/issues/20)): replacing the 16 hand-picked skills by 33 generated from observed features, with no start conditions, button restrictions or hand-made start states, gives 5.2 achievements per life against 8.9 at the same 4.9M steps (−3.7 [−4.6, −2.7]); the agent stops at the wood pickaxe. Using the option model as a learned start condition ([#21](https://github.com/spinworks-tech/crafter-oak/issues/21)) cuts the steps lost in failed skills from 58% to 35% but moves the score only to 5.7 (+0.6 [−0.1, +1.2]). Balancing worker start states over what the agent holds (2026-12-15, #22) teaches the deep workers (mining stone succeeds in 37% of training attempts, was 3%) but the score stays at 5.0: the manager never calls them.

## Q2. Human priors vs blank slate

**Question.** What does seeding the agent with human play buy, and what does it cost?

**Three ways to inject the prior**, to be tested separately so the effect can be attributed:

1. **Worker initialisation.** Behaviour-clone each achievement worker from the human segments that end in that achievement (8,801 adult segments, 3,593 child), then fine-tune with RL behind the same termination test.
2. **Manager prior.** The empirical order in which humans unlock achievements, as the manager's initial policy over options.
3. **Option discovery.** Take the option set from the data rather than from the tech tree: cluster human segments and let the clusters define the workers.

**Measure.** Same table as Q1, blank-slate vs seeded, plus learning curves. Watch for the two known failure modes: the 41-47% `noop` share in the logs being learned as a behaviour, and human shallowness (no iron tools, ever) capping the seeded agent where the blank-slate one keeps going.

**Answered when** we can say for each injection method whether it speeds learning, raises the ceiling, lowers it, or does nothing, with intervals.

**Status.** Method 1 done (2026-12-09, [#6](https://github.com/spinworks-tech/crafter-oak/issues/6); rerun with memory in [#11](https://github.com/spinworks-tech/crafter-oak/issues/11)); method 2 done as a fixed manager prior (2026-12-10, [#7](https://github.com/spinworks-tech/crafter-oak/issues/7)) and as the learned manager's initial policy ([#15](https://github.com/spinworks-tech/crafter-oak/issues/15)), see below; method 3 not started. Each of the 16 workers was trained twice with PPO for 300k steps per seed (3 seeds × 40 evaluation worlds): once initialised by behaviour cloning on the human segments ending in its achievement, once from scratch. Same mask, termination and sparse success reward in both arms. The rules for each verdict were fixed before the runs.

| verdict | workers |
|---|---|
| speeds learning | collect_wood, collect_drink, collect_stone, collect_coal, eat_cow (AUC 0.61 vs 0.20), defeat_zombie |
| raises the ceiling at 300k | eat_cow (113 vs 102 / 120, p = 0.03), defeat_zombie (45 vs 20, p = 0.0004) |
| lowers it | none |
| does nothing | collect_sapling, place_table, place_furnace, place_plant, make_wood_pickaxe, make_wood_sword, make_stone_pickaxe, wake_up, collect_iron, defeat_skeleton |

The `noop` share does not matter for workers: dropping noops, collapsing runs of them, or keeping them and masking at inference all give the same behaviour-cloned policies (1,261 / 1,242 / 1,245 successes of 1,920). Human shallowness does not lower any worker's ceiling: with the fixture supplying the pickaxes, the 18 iron segments are a weak prior, not a wrong one. Both learned arms trail the scripted workers on coal, iron, zombies, skeletons and cows; the scripted workers plan on a remembered map and the nets have no memory. Tables and curves: [learning/bc_workers](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/bc_workers/README.md).

**With memory** (#11: both arms also get a 15×15 window of the remembered map), the prior's verdicts mostly hold: faster on collect_wood and eat_cow, a higher ceiling on defeat_zombie (17 vs 3 / 120). One new lowered ceiling, make_stone_pickaxe (110 vs 120), comes from one seed collapsing late in training. Memory itself helps nothing and hurts the creature workers in both arms: eat_cow 113 → 42 (BC + RL) and 102 → 28 (scratch), defeat_zombie 45 → 17 and 20 → 3. BC with memory overfits (held-out accuracy on eat_cow 0.47 → 0.37), and PPO collapses on the moving targets. This says a flat one-hot map into an MLP is the wrong encoding, not that memory is useless.

**Method 2, the manager prior** (#7). `P(next achievement | unlocked set)` from the human lives (held-out −1.37 nats per unlock for adults vs −2.55 uniform) replaced the scripted manager's fixed tech-tree order; every other manager rule is unchanged. 40 episodes × 3 seeds per arm, difference to the tech-tree order in achievements per life [95% CI]:

| workers | uniform | adult prior | child prior |
|---|---|---|---|
| scripted (tech-tree 14.7) | −1.6 [−2.5, −0.8] | −1.3 [−2.1, −0.4] | −1.8 [−2.6, −0.9] |
| learned BC + RL (tech-tree 7.0) | −0.8 [−1.4, −0.2] | −1.1 [−1.7, −0.6] | −1.1 [−1.6, −0.5] |

As a fixed policy it **lowers the ceiling** and is no better than uniform. It is slower to every achievement in the crafting chain, and humans never reached the late goals, so the prior cannot say to leave the dangerous tunnel goals for last. It does make the opening more human: total variation of the first 3 unlocks to adults falls from 0.82 to 0.42 with scripted workers (adults to themselves: 0.31), but only from 0.68 to 0.55 with learned workers. Tables: [learning/prior](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/prior/README.md).

**Method 2 as the learned manager's initial policy** ([#15](https://github.com/spinworks-tech/crafter-oak/issues/15)). The learned manager from #8 (flat: PPO over the 16 scripted workers, achievement reward only) started from a manager net cloned on adults' option choices: every achievement counter rise is one choice, repeats included, with the manager's observation rebuilt from the log. The clone predicts held-out participants' choices at −1.06 nats (67% accuracy), against −2.00 for the human choice frequencies. Verdict rules were fixed before the runs. Results, 1M steps × 3 seeds:

| arm | env steps to 10 achievements per training episode (per seed) | achievements / life | Δ vs scratch [95% CI] | opening TV to adults |
|---|---|---|---|---|
| scratch | 183k, 171k, 191k | 15 [14, 15] | | 0.95 |
| cloned, no RL | | 7 [4, 9] | −6.9 [−7.6, −6.1] | 0.34 |
| from cloned | 110k, 68k, 147k | 15 [14, 15] | +0.2 [−0.5, 0.8] | 0.93 |
| from cloned + KL to it (0.1) | 104k, 184k, 116k | 14 [11, 15] | −1.6 [−2.4, −0.8] | 0.63 |

The prior **speeds the early phase** (~40% fewer steps to 10, every seed), not the late one (no faster to 13), and the final score is unchanged. Unconstrained, the return erases it: the opening ends as far from adults as scratch's. Kept close with a KL term, it keeps a half-human opening and costs 1.6 achievements. Alone, the cloned manager is the most human-like agent so far: DQN's score with no env training, an opening as close to adults as adults are to each other (0.34 vs 0.31). Tables: [learning/learned_manager](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/learned_manager/README.md#human-prior-as-the-initial-policy-15-2026-12-10).

**Whole agent.** Under the scripted manager, BC-initialised workers give 6 [5, 9] achievements per life against 5 [4, 6] from scratch (Q1 table). Trained from manager start states (#12), the gap widens to 10 [8, 12] against 8 [5, 10] (means 9.6 vs 7.4), and only the scratch arm loses ground anywhere: defeat_zombie, plus 3 workers' fixture success. With the map summary (fix 2), the BC + RL arm reaches 12 [9, 13] and scratch 8 [6, 11]. The prior's worker-level gains on eat_cow and the tools carry through to the episode.

## Q3. Learned behaviour vs human behaviour

**Question.** Setting score aside, does the agent *play like* a person? Where does it diverge?

**Measures**, all computable from the shared log format (both the dataset and our recorder log actions, position, inventory and achievements per step):

- Achievement order: edit distance between the agent's unlock sequence and the human sequences; which achievements humans go for first that agents skip, and vice versa.
- Time allocation: steps spent per option / per achievement attempt; fraction of steps moving vs acting vs idle.
- Spatial behaviour: distance travelled, revisit rate, fraction of the 64×64 map seen. The paper's entropy and empowerment scores belong here too.
- Failure modes: how each dies (zombie, starvation, lava), and when.

**Answered when** there is a behaviour profile per group (adult, child, DQN, OaK scripted, OaK learned) and a short list of the largest divergences, each with a hypothesis about its cause (reward, budget, perception, or option set).

**Status.** Profiles for adults, children, the three DQN agents, random and scripted OaK, with seven divergences and hypotheses, are on [Behaviour Profiles](Behaviour-Profiles) (2026-12-08, [#5](https://github.com/spinworks-tech/crafter-oak/issues/5)). The largest divergences:
- Agents open with sapling and plant; humans open with wood and tools (reward).
- Agents sleep; humans almost never do (reward + budget).
- Humans die fighting zombies; agents die of thirst and arrows (reward).
- Agents press recipes that cannot work (perception + reward).
- Agents walk back and forth (perception).
- Humans idle 40% of the time (budget).

Learned OaK profiles (2026-12-09, [#11](https://github.com/spinworks-tech/crafter-oak/issues/11)) are on the same page, with an eighth divergence: the learned agent keeps the human opening but presses recipes that fail (6-15% of steps), walks back and forth more than DQN (revisit rate 0.45-0.57) and dies in every episode. Behaviour-cloned workers do not make the whole episode more human: the unlock order's distance to adults is 0.70 (BC + RL) against 0.69 (scratch), because the manager, not the workers, sets the order.

## Q4. Making the agent play like an adult, or like a child

**Question.** Can the agent be steered to reproduce the paper's human findings, and does doing so tell us anything about the humans?

The paper's findings to target: adults out-explore children on most scores; entropy and empowerment track human exploration while information gain does not; entropy rises then plateaus while empowerment rises steadily; children's goal-directed self-talk correlates with achievements.

**Approaches.**

- Train one agent per group on that group's segments (Q2 method 1) and compare profiles (Q3): does an agent cloned from children stay shallower, idle more, repeat more?
- Swap the intrinsic objective of the manager between entropy, information gain and empowerment, and check which one reproduces the human unlock order and the human curve shapes.
- Use the children's transcribed goal utterances (timestamped per episode in the dataset) as labels for the manager's option choice: does a manager trained to predict the stated goal explore more, as it did for the children?

**Answered when** we can say which objective and which prior produce adult-like vs child-like profiles under the Q3 measures, and which of the paper's findings an agent reproduces without being fitted to them.

**Status.** Experiment 1 done (2026-12-11, [#9](https://github.com/spinworks-tech/crafter-oak/issues/9)). *Manager:* a manager cloned on children's option choices plays like the one cloned on adults' choices: −0.5 achievements per life (CI [−1.2, 0.1]; children vs adults −1.6) and an adult opening. Given the same state, an adult clone predicts children's choices at least as well as a child clone does (−1.03 vs −1.05 nats per choice, same amount of data). *Workers:* children's slower execution is mostly idling (wood: 1.25× the steps in total, 1.10× active). Workers cloned per group with the idles kept carry it over: the child wood worker is 1.54× slower. With manager and workers both cloned, agents idle 37.2% (adult data) vs 42.6% (child data) of their steps, against 38.4% vs 43.8% for humans. No cloned level reproduces the children's lower depth or shorter lives from matched data. Idling doesn't cost the agents depth, and BC-only workers cap depth at 0% stone pickaxes in both arms.

Experiment 2 done (2026-12-11). *Objective:* the learned manager rewarded by one of the paper's exploration scores (on the life's own transition table) instead of achievements. With an entropy reward and no human data it opens like adults: its two most common openings are the adults' two most common (wood → table → sword, then pickaxe). It plays them in 83% of lives, against 34% for adults, so its opening distance stays at 0.56, against 0.34 between children and adults and 0.95 for the achievement reward. Information gain (0.78) and empowerment (0.60) move less. Every objective cuts achievements from 15 to 7-9 and loops on what inflates its score. No objective puts an agent nearer children than adults. The paper's curve shapes (entropy plateaus while empowerment grows steadily) are reproduced by every arm, including a frozen achievement-trained policy, so they describe the scores, not the explorer. Details: [learning/learned_manager](https://github.com/spinworks-tech/crafter-oak/blob/main/learning/learned_manager/README.md#the-managers-objective-9-q4-experiment-2-2026-12-11). Experiment 3 (goal utterances) is open.

## Evaluation rules that apply to all four

- Medians and quartiles, at least 40 episodes, 2-3 seeds per arm. Achievement counts are long-tailed.
- Any per-episode shaping term is compared against its geometric ceiling before being trusted.
- No shaping on the manager. Dense signals only inside workers, behind a termination test.
- Check the action histogram of every trained agent before believing its score.
