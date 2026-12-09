# CLAUDE.md

Working notes for crafter-oak. Public-facing text goes in README.md and the
wiki; this file holds what a collaborator needs to not repeat mistakes.

## What this is

Options (OaK) agents in alyd/simple-crafter, seeded with and evaluated
against the Lidayan et al. (PNAS 2026) human dataset. Sibling of
spinworks-tech/gta1-gym; the options design and its lessons are written up
in that repo's `docs/oak-design.md` and `CLAUDE.md`. Read those before
designing rewards here.

## The environment

- `simple-crafter` (pip name `crafter`, installed from GitHub): 13 actions
  (no `place_stone`, `make_iron_pickaxe`, `make_stone_sword`, `make_iron_sword`),
  22 achievements, 64×64 world, 9×9 view, 64×64 RGB obs, episode length 10,000.
- `env.step` returns `info['achievements']` (cumulative counts), `inventory`,
  `semantic` map and `player_pos`: the same fields the dataset logs, so the
  loader's `Episode` and a live env can share code.
- Achievement counts only go up within an episode. An unlock is a diff > 0.

## The dataset (data/humans_in_crafter_data, gitignored, 2.4 GB)

- Record 0 of each npz is the reset observation; drop it (the loader does).
- **Actions use stock Crafter's 17 indices.** Indices 7, 13, 15, 16 never
  occur. Remap by name with `stock_to_env` before replaying in the env.
- `_trial` folders are the first ~2 minutes of each human's play; the
  authors exclude them from analysis and so does `episode_paths` by default.
- Children are `m#` and `part#` (two disjoint sets); adult `part#` is a
  different set of people from child `part#`.
- 41-47% of human actions are `noop` (real-time play). Any imitation
  objective has to handle idling explicitly, or it will be learned.
- Humans never make iron tools; the deepest common achievements are
  `make_stone_pickaxe` (10% of adult episodes) and `place_furnace` (6%).
- Agent logs are 5 evaluation episodes every 20k training steps for 1M
  steps, 13 training seeds each (`seed0`..`seed12`), for extrinsic-reward
  DQN, NovelD and APT; plus a random agent chopped into human-sized
  "participants". File names start with a timestamp, so the last 5 per seed
  are the final checkpoint.
- A human episode is one life (median ~200 steps); compare per episode and
  per participant session (union of lives).

## Env quirks found the hard way

- `World.nearby` slices `[x-1:x+2]`: at x=0 or y=0 it is empty, so crafting
  never works from the map's top/left edge.
- Not deterministic across processes: `_balance_object` indexes a list built
  from a `set` of objects. Same process, same seed: identical. Map generation
  is always identical.
- `env.reset()` returns only the image; `crafteroak.workers.Game` reads the
  reset state from `env._sem_view()` / `env._player`.
- Sleeping players take 7 per zombie hit and wake only when hurt; arrows fly
  over water and lava.
- `semantic` (env and logs) is the whole 64×64 map, not the 9×7 view: "was X
  on screen" needs a window around `player_pos` (x±4, y±3).
- `env.reset()` costs 2.8 s (world generation, pure-Python opensimplex) and
  rendering 4.5 ms per step. For RL, reset from pickled worlds (1 ms) and
  use `learned.FastEnv` (no render, ~750 steps/s); reseed `env._world.random`.
- The installed torch has no kernels for the GTX 1050 Ti (sm_61): train on
  CPU, one thread per process (`CUDA_VISIBLE_DEVICES=`).
- Objects update from a snapshot list, and an arrow removes itself when it
  hits, so the arrow that killed the player is visible only in the frame
  before (`profiles.death_cause`).

## Conventions carried over from gta1-gym

- Tests run with `.venv/bin/python tests/test_*.py`, no pytest.
- Compare arms on medians and quartiles over at least 40 episodes and 2-3
  seeds. Crafter is stochastic per seed, unlike the emulator, but the
  heavy-tail lesson still applies to achievement counts.
- No shaping term the manager can farm; dense signals live inside a worker
  with a checkable geometric ceiling.
- If an action is only ever right in one phase, give it its own option and
  mask it elsewhere.
- Links in docs and wiki point at `main`, never a feature branch.
