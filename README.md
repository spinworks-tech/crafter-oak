# crafter-oak: options agents against human players in Crafter

An agent built from *options* (the "O" of Options and Knowledge, OaK, in
Sutton's Alberta Plan), evaluated in a
[simplified Crafter](https://github.com/alyd/simple-crafter) against the human
and DQN data of

> Lidayan, Du, Kosoy, Rufova, Abbeel, Gopnik. *Intrinsically motivated humans
> and agents in open-world exploration.* PNAS 123(45), 2026.
> [paper](https://www.pnas.org/doi/10.1073/pnas.2612366123) ·
> [arXiv](https://arxiv.org/abs/2503.23631) ·
> [data](https://github.com/alyd/humans_in_crafter_data) (MIT)

The agent has two levels. A **manager** chooses a goal, such as "make a
pickaxe". A **worker**, one per goal, presses the buttons until it succeeds or
fails.

![The manager picks an option; the option's worker presses buttons until it succeeds or fails](docs/media/charts/oak_architecture.png)

**Full write-up: [docs/report](docs/report/README.md)** (methods, numbers,
limitations).

## Main result

**With both levels learned, the agent unlocks more achievements than DQN and
than adults. The comparison is not on equal terms.**

A *lead* is our agent's mean number of achievements minus the other player's.
Each dot below is a lead and its bar is a 95% interval, the range the true lead
plausibly lies in. A bar entirely to the right of zero means our agent is ahead.

![Every lead over DQN and over adults, with intervals; all lie right of zero](docs/media/charts/leads.png)

| mean achievements | per life | per adult-length session (4,392 steps) |
|---|---|---|
| both levels learned, no human data | **9.6** | **14.0** |
| both levels learned, workers initialised from human data | 9.3 | 13.8 |
| DQN, extrinsic reward | 6.7 | 10.8 |
| adults | 5.8 | 12.1 |

A *life* is one game until death. A *session* counts each achievement once over
as many steps as a typical adult played, across restarts.

Why this is not a like-for-like win:

- The 16 skills, their success tests, start conditions and allowed buttons
  were chosen by hand. The workers trained from start states produced by the
  hand-written manager.
- The agent reads a symbolic screen; DQN learns from pixels.
- It used 5.8M training steps (DQN: 1M). People learn from far less.
- It dies in every evaluation life and almost never fights a skeleton.
- There are 3 training seeds, and only 2 sessions per seed. The session lead
  over adults is the weakest result.

## Other findings

![Achievements per life: every agent and human group, median and quartiles](docs/media/charts/q1_achievements.png)

- **Hand-written levels set the ceiling.** With both levels written by hand the
  agent gets 16 achievements per life (median). Learning only the manager gives
  15, in DQN's step budget. Learning only the workers gives 12.
- **Start states matter for workers.** Workers trained from a fixed test
  position give 7; trained from where the manager calls them, 10; with a
  summary of the remembered map as well, 12.
- **Human data helps early, not at the end.** It speeds skills that consist of
  finding something and gets a learned manager to 10 achievements about 40%
  sooner. Once both levels are learned it no longer raises the score, and
  forcing the agent to keep following it costs score.
- **Scoring like a human is not behaving like one.** DQN and the options agents
  sleep, die and explore differently from people.
- **Children and adults choose goals alike.** They differ in how they carry
  them out; the part that cloning reproduces is time spent idle.
- **A learned model of the options speeds up the manager.** Trained also on
  lives imagined through the model, the manager scores 8.9 after 100k steps,
  against 6.4 without and 9.6 after 1M. About half of that gain comes from the
  model and half from updating more often (confirmed on ten further seeds)
  ([learning/planning](learning/planning/README.md)).

- **Take away the hand-picked skills and the lead is gone.** With 33 skills
  generated from what the agent observes, and no hand-written start conditions,
  it scores 5.2: 59% of the hand-picked agent, below DQN and adults. It learns
  the easy half of the game and nothing behind the first tool. Its workers
  can be taught the deeper skills (mining stone: 3% to 37% of attempts) by
  balancing where they start, but the manager does not learn to call them and
  the score stays at 5.0
  ([learning/discovery](learning/discovery/README.md)).

Not done: generated skills that reach deep achievements, and planning beyond
short imagined lives from places the agent has already been.
See [open problems](docs/report/08-open-threads.md). Dated results are in
[docs/progress.md](docs/progress.md) and the research questions in the
[wiki](https://github.com/spinworks-tech/crafter-oak/wiki/Research-Questions).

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
crafteroak/learned.py worker networks: observations, cloning, PPO
crafteroak/learned_manager.py manager network and semi-MDP PPO
crafteroak/planning.py option model and the planning manager
crafteroak/discovery.py skills generated from features
learning/             one folder per evaluated run, with its table and failure modes
learning/significance.py  leads over DQN and humans, with bootstrap intervals
docs/report/          the technical report
docs/progress.md      dated log of results so far
scripts/              data download, charts and GIFs for the report
tests/                plain-python tests, no pytest
wiki/                 source of the GitHub wiki pages
```
