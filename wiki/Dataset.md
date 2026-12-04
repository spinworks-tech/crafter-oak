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
| DQN, extrinsic reward | 3 seeds | 3,250 | 1,033,505 | 5.6 / 6 / 11 |
| DQN, NovelD | 3 seeds | 3,250 | 859,798 | 2.9 / 3 / 10 |
| DQN, APT | 3 seeds | 3,250 | 916,972 | 1.6 / 1 / 6 |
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

## Traps

- **Action indices are stock Crafter's.** The logs use the 17-action numbering (indices 7, 13, 15 and 16 never occur). The environment has 13 actions. `crafteroak.data.stock_to_env` remaps by name and raises on an action the env lacks.
- **Idle-heavy.** `noop` is 41% of adult and 47% of child actions, because play was real-time and the recorder sampled on a clock. Any imitation objective has to handle this explicitly.
- **Two participant namespaces.** Children are `m#` and `part#` (disjoint sets); adult `part#` are different people from child `part#`. The loader keeps `group` and `participant` separate for this reason.
- **Trial episodes.** `_trial` folders are the first two minutes; the authors exclude them and so does the loader by default.
- **Transcripts** cover only participants who consented to audio: 17 children, 23 adults. Children's transcripts carry per-episode timestamps; adults' do not.
