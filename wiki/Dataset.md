# Dataset

`alyd/humans_in_crafter_data`, MIT licence, about 2.4 GB in ~12k numpy files. Fetched by `scripts/download_data.sh` into `data/`, which is gitignored.

## What one step contains

Every `.npz` is one episode, named `<timestamp>-ach<N>-len<T>.npz`, with `T + 1` records (record 0 is the reset observation; the loader drops it). Per record:

| field | shape | notes |
|---|---|---|
| `image` | 64×64×3 uint8 | what the player saw: 9×9 local view plus inventory strip |
| `semantic` | 64×64 uint8 | material/object id for the whole map |
| `player_pos` | 2 | world coordinates |
| `action` | int | **stock Crafter's 17-action index**, see below |
| `reward` | float | +1 per first unlock, as in stock Crafter |
| `achievement_*` | 22 ints | cumulative counts within the episode |
| `ainventory_*` | 16 ints | health, food, drink, energy, materials, tools |

## Size

From `python -m crafteroak.stats data/humans_in_crafter_data --agents`, excluding the two-minute `_trial` episodes:

| group | participants | episodes | steps | achievements per episode (mean / median / max) |
|---|---|---|---|---|
| adults (18-25) | 23 | 446 | 99,720 | 5.7 / 5 / 13 |
| children (8+) | 26 | 276 | 55,312 | 4.1 / 4 / 11 |
| DQN, extrinsic reward | 13 seeds | 3,250 | 1,033,505 | 5.6 / 6 / 11 |
| DQN, NovelD | 13 seeds | 3,250 | 859,798 | 2.9 / 3 / 10 |
| DQN, APT | 13 seeds | 3,250 | 916,972 | 1.6 / 1 / 6 |
| random | 17 pseudo-participants | 297 | 87,501 | 2.5 / 3 / 6 |

Agent logs are 5 evaluation episodes every 20k training steps over 1M steps, so early rows are untrained agents. The random agent's play was chopped into "participants" matched to the human play-time distribution.

## What humans reach

Share of episodes in which the achievement is unlocked at least once:

| achievement | adults | children |
|---|---|---|
| collect_wood | 98.9% | 90.2% |
| place_table | 76.0% | 56.2% |
| defeat_zombie | 58.5% | 36.2% |
| collect_sapling | 58.3% | 44.2% |
| make_wood_sword | 58.3% | 38.4% |
| make_wood_pickaxe | 47.8% | 33.7% |
| collect_drink | 42.6% | 27.5% |
| eat_cow | 38.3% | 25.4% |
| collect_stone | 27.1% | 19.9% |
| collect_coal | 18.2% | 8.0% |
| make_stone_pickaxe | 10.5% | 2.2% |
| place_plant | 9.4% | 5.8% |
| wake_up | 7.8% | 10.1% |
| defeat_skeleton | 5.8% | 8.3% |
| place_furnace | 5.6% | 1.1% |
| collect_iron | 2.0% | 0% |

Nobody made an iron tool. `collect_diamond`, `eat_plant`, `make_iron_*`, `make_stone_sword` and `place_stone` are absent (the last four are not in this environment's action set).

Counting every unlock, not just the first per episode, adults give **8,801** achievement-terminated segments and children **3,593**. These are the demonstrations for option workers.

## Exploration scores

`python -m crafteroak.metrics data/humans_in_crafter_data` computes the paper's three information-theoretic scores ([Lidayan et al.](https://arxiv.org/abs/2503.23631), Sec 2.3) for any folder of episodes in this format, ours included. Each score is computed per participant (a person, a DQN seed, or a random-agent folder), and the table gives the median [q1, q3] over participants. As in the paper, each DQN seed is cut to 25 episodes spread evenly over training. Humans exclude `_trial`.

| group | participants | episodes | entropy (nats) | information gain | empowerment (bits, Σ states) |
|---|---|---|---|---|---|
| random | 17 | 297 | 1.77 [1.69, 1.93] | 0.14 [0.13, 0.18] | 39 [30, 42] |
| APT | 13 | 325 | 3.00 [2.82, 3.22] | 0.14 [0.12, 0.15] | 93 [75, 100] |
| NovelD | 13 | 325 | 3.64 [3.56, 3.82] | 0.20 [0.19, 0.22] | 151 [144, 170] |
| extrinsic DQN | 13 | 325 | 3.78 [3.63, 3.88] | 0.18 [0.17, 0.19] | 188 [170, 228] |
| children | 26 | 276 | 3.88 [3.74, 4.42] | 0.40 [0.37, 0.44] | 80 [60, 130] |
| adults | 23 | 446 | 4.96 [4.71, 5.25] | 0.41 [0.37, 0.43] | 269 [208, 323] |

**Reproduction.** The paper reports these scores only as orderings and plots, with no numbers. Every ordering it states holds here:

- Adults are highest on all three scores, except that children's information gain is on par with adults' (0.40 vs 0.41).
- Children have entropy higher than or comparable to the agents' (3.88 vs at most 3.78).
- NovelD and extrinsic DQN have comparable entropy and empowerment, both have higher empowerment than children, and NovelD has the higher information gain (0.20 vs 0.18).
- APT is the lowest of the RL agents on all three scores, even entropy.
- Humans' information gain per episode falls as play goes on (adults 0.57 → 0.39 over 12 episodes) but stays at about twice the agents' level throughout.
- Curve shapes (`--curves 12`): entropy rises fast and then flattens (adults 2.45 → 3.93 over the first 5 episodes, then +0.7 over the next 7), while empowerment grows about linearly (adults about +12 bits per episode).

The issue's shorthand "adults > children > DQN" is not what the paper says: on empowerment, NovelD and extrinsic DQN beat children, as they do here.

**How it is computed.** The state is (facing cell, 12 item counts, status gains). Moves and `noop` are dropped. Entropy is computed on the participant's cumulative state counts. Information gain is the mean over episodes of the per-transition rise in log(1 + N(s, a)). Empowerment is the 1-step Blahut-Arimoto capacity from action to next state, summed over states. The transition tables, entropy and information gain match the shipped `examples/` code exactly (checked on a child and a DQN seed). Empowerment follows the paper's text, not the shipped `empowerment.py`, which passes the channel to Blahut-Arimoto transposed (so it maximises over next states, not actions) and gives untried actions a near-zero row instead of the uniform one the paper describes. The facing cell is read from the arrow pixels of the player sprite. On a live env this matches `player.facing` on every awake frame, and it falls back to a "sleeping" token while the player is asleep.

**Caveat.** Empowerment is a sum over states, so it grows with the number of states seen, and longer episodes see more. Agent and human rows are matched on episode count (25 per seed vs 5-28 per person), not on steps.

## Traps

- **Action indices are stock Crafter's.** The logs use the 17-action numbering (indices 7, 13, 15 and 16 never occur). The environment has 13 actions. `crafteroak.data.stock_to_env` remaps by name and raises on an action the env lacks.
- **Idle-heavy.** `noop` is 41% of adult and 47% of child actions, because play was real-time and the recorder sampled on a clock. Any imitation objective has to handle this explicitly.
- **Two participant namespaces.** Children are `m#` and `part#` (disjoint sets); adult `part#` are different people from child `part#`. The loader keeps `group` and `participant` separate for this reason.
- **Trial episodes.** `_trial` folders are the first two minutes; the authors exclude them and so does the loader by default.
- **Transcripts** cover only participants who consented to audio: 17 children, 23 adults. Children's transcripts carry per-episode timestamps; adults' do not.
