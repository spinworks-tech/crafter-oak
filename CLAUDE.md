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
  steps, three seeds each, for extrinsic-reward DQN, NovelD and APT; plus a
  random agent chopped into human-sized "participants".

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
