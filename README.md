# crafter-oak

Options agents (the "O" of Sutton's Options and Knowledge, OaK) in a
simplified [Crafter](https://github.com/alyd/simple-crafter), built on top of
the human gameplay dataset from

> Lidayan, Du, Kosoy, Rufova, Abbeel, Gopnik. *Intrinsically motivated humans
> and agents in open-world exploration.* PNAS 123(45), 2026.
> [paper](https://www.pnas.org/doi/10.1073/pnas.2612366123) ·
> [arXiv](https://arxiv.org/abs/2503.23631) ·
> [data](https://github.com/alyd/humans_in_crafter_data) (MIT)

Sibling project of [gta1-gym](https://github.com/spinworks-tech/gta1-gym),
where the same options architecture (sub-policies with their own goals and
termination tests, a manager that picks among them) delivered the first GTA 1
mission. Crafter hands us for free what we had to reverse-engineer out of
PlayStation RAM there: achievements are explicit events, inventory and the
semantic map are the state, and the tech tree is known. This repo asks what
the options approach does with a game that simple, and with 49 humans' play
to learn from and compare against.

The research questions live in the
[wiki](https://github.com/spinworks-tech/crafter-oak/wiki): can an OaK agent
beat the paper's DQN agents and the humans; what human priors buy over a blank
slate; how learned behaviour compares with human behaviour; and whether an
agent can be made to explore like an adult or like a child.

## The dataset

Up to 20 minutes of free play per person, no instructions. Every step logs
the 64×64 RGB frame, the full semantic map, player position, inventory,
cumulative achievement counts and the action. Numbers below are from
`python -m crafteroak.stats` and exclude the two-minute trial episodes.

| group | participants | episodes | steps | achievements per episode (mean / max) |
|---|---|---|---|---|
| adults | 23 | 446 | 99,720 | 5.7 / 13 |
| children (8+) | 26 | 276 | 55,312 | 4.1 / 11 |
| DQN, extrinsic reward | 3 seeds | 3,250 | 1.0M | 5.6 / 11 |
| DQN, NovelD | 3 seeds | 3,250 | 0.9M | 2.9 / 10 |
| DQN, APT | 3 seeds | 3,250 | 0.9M | 1.6 / 6 |

Things to know before treating it as demonstrations:

- **Shallow.** Adults collect wood in 99% of episodes and place a table in
  76%, but reach iron in 2% and never craft an iron tool. The environment
  itself drops `place_stone`, `make_iron_pickaxe`, `make_stone_sword` and
  `make_iron_sword`, leaving 13 actions.
- **Idle-heavy.** Play was real-time, so 41% of adult and 47% of child
  actions are `noop`. Behaviour cloning on raw steps learns to wait.
- **Stock action indices.** The logs index actions against stock Crafter's
  17 actions, not the environment's 13. `crafteroak.data.stock_to_env`
  remaps by name.
- **Rich in option boundaries.** Counting every achievement unlock, adults
  provide 8,801 segments of "get the next achievement" and children 3,593.

## Install

```sh
git clone https://github.com/spinworks-tech/crafter-oak
cd crafter-oak
python3 -m venv .venv && .venv/bin/pip install -e .   # or: uv venv .venv && uv pip install -p .venv/bin/python -e .
                                                      # pulls simple-crafter from GitHub
scripts/download_data.sh                              # 2.4 GB into data/
.venv/bin/python tests/test_data.py
.venv/bin/python -m crafteroak.stats data/humans_in_crafter_data
# record the scripted agent in the same format, then summarise it with the same tool
.venv/bin/python learning/manager/eval_manager.py --record runs/rec
.venv/bin/python -m crafteroak.stats runs/rec --agents
# the paper's exploration scores (entropy, information gain, empowerment), any folder
.venv/bin/python -m crafteroak.metrics data/humans_in_crafter_data --curves 12
.venv/bin/python -m crafteroak.metrics runs/rec
```

## Layout

```
crafteroak/data.py    episode loader, achievement-unlock segmentation, action remap
crafteroak/stats.py   dataset summary (the tables above)
crafteroak/workers.py scripted achievement options: termination, masks, policy
crafteroak/manager.py scripted tech-tree manager over the workers
crafteroak/recorder.py env wrapper that saves our episodes in the dataset's npz format
crafteroak/metrics.py the paper's entropy, information gain and empowerment, per participant
crafteroak/profiles.py behaviour profiles per group: unlock order, time, space, death cause
learning/             one folder per evaluated run, with its table and failure modes
docs/progress.md      dated log of results so far
scripts/              download_data.sh
tests/                plain-python tests, no pytest
wiki/                 source of the GitHub wiki pages
```

## Status

Achievements per life, median [q1, q3], 40 episodes × 3 seeds:

| agent | achievements |
|---|---|
| scripted OaK (hand-written workers, tech-tree manager, no reward) | 16 [15, 16] |
| learned manager over scripted workers, 1M PPO steps on achievement reward | 15 [14, 15] (flat) / 15 [14, 16] (with survival rules) |
| learned OaK, behaviour-cloned + PPO workers, manager start states + map summary | 12 [9, 13] |
| learned OaK, behaviour-cloned + PPO workers, manager start states | 10 [8, 12] |
| learned OaK, PPO-from-scratch workers, manager start states + map summary | 8 [6, 11] |
| DQN extrinsic, 1M steps (from the dataset) | 7 [6, 8] |
| learned OaK, behaviour-cloned + PPO workers trained from the fixture (#6) | 7 [5, 9] |
| adults, per episode / whole session | 5 [4, 7] / 12 [11, 14] |
| learned OaK, PPO-from-scratch workers trained from the fixture (#6) | 6 [4, 7] |

- **Q1 benchmark:** done for scripted OaK, learned workers and a learned
  manager. The options structure with scripted workers beats everything. A
  manager learned from achievement reward in the DQN's 1M steps gets within
  0.5-1.3 achievements of the hand-ordered one
  ([learning/learned_manager](learning/learned_manager/README.md)). With
  learned workers trained from the states where the manager calls them, the
  agent gets 10 achievements per life, above DQN, and 12 once the workers
  also get a compact summary of the remembered map. Trained from a fixed
  fixture, the same workers get 7
  ([start states](learning/bc_workers/README.md#start-states-from-the-manager-12-fix-1-2026-12-12),
  [map summary](learning/bc_workers/README.md#map-memory-as-a-summary-12-fix-2-2026-12-13)).
- **Q2 human priors:** method 1 done. Cloning workers from human play speeds
  6 of 16 workers, raises 2 ceilings (eat_cow, defeat_zombie), lowers none,
  and adds one achievement per life
  ([learning/bc_workers](learning/bc_workers/README.md)). A remembered map
  given as a flat input made workers worse. Method 2, the human unlock
  order as the manager's goal order, costs 1.1-1.3 achievements per life
  and does no better than uniform. It makes the opening more human, but it
  is no use as a fixed policy ([learning/prior](learning/prior/README.md)).
  As the learned manager's starting policy (a manager cloned on human
  choices), it reaches 10 achievements 40% sooner with the same final
  score; held close with a KL term, it keeps a half-human opening and
  costs 1.6 achievements. Alone, the cloned manager scores like DQN with
  the most human opening of any agent
  ([learning/learned_manager](learning/learned_manager/README.md#human-prior-as-the-initial-policy-15-2026-12-10)).
  Method 3 is open.
- **Q3 behaviour:** profiles and eight human-vs-agent divergences for every
  group ([wiki](https://github.com/spinworks-tech/crafter-oak/wiki/Behaviour-Profiles)).
- **Q4 adult vs child:** given the same state, children choose the options
  adults would. They differ in execution, mostly by idling more. Cloning the
  manager and the workers per group carries the idling over (agents idle 37%
  vs 43% of steps; humans 38% vs 44%), but not the children's lower depth or
  shorter lives ([manager](learning/learned_manager/README.md#adult-like-vs-child-like-managers-9-q4-experiment-1-2026-12-11),
  [workers](learning/bc_workers/README.md#per-group-workers-9-q4-experiment-1-2026-12-11)).
  Rewarded by state entropy instead of achievements, with no human data,
  the manager opens like adults (wood, table, sword or pickaxe), but far
  more consistently than any person. No exploration objective separates
  children from adults. The paper's curve shapes (entropy plateaus,
  empowerment grows) come from the scores themselves: an
  achievement-trained agent shows them too
  ([objectives](learning/learned_manager/README.md#the-managers-objective-9-q4-experiment-2-2026-12-11)).
- **Next:** the
  children's goal utterances as manager labels (#9, experiment 3), and Q2
  method 3.

Dated results are in [docs/progress.md](docs/progress.md); the plan is in the wiki.
