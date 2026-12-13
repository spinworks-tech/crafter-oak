# Approach

The agent is an options agent: workers with their own goal, termination test and action mask, and a manager that picks a worker and is judged on game outcome only. Crafter provides directly most of what such an agent needs:

| piece | source in Crafter |
|---|---|
| termination test | achievement counter went up; inventory changed |
| worker state | 9×9 semantic view, inventory, facing tile |
| goal source | the tech tree, or the human unlock order |
| action masks | craft/place actions exist only inside their options |
| map ("knowledge") | the semantic map is given; nothing to build |
| evaluation variance | world seed |
| speed | thousands of steps/s, plain Python |

## Options

One worker per achievement reachable in this environment, each terminating when its counter rises, with a step budget and a failure exit (death, or a required resource gone). Names follow the achievement:

```
collect_wood  collect_sapling  collect_drink  collect_stone  collect_coal  collect_iron
place_table   place_furnace    place_plant
make_wood_pickaxe  make_wood_sword  make_stone_pickaxe
eat_cow  defeat_zombie  defeat_skeleton  wake_up
```

Masks: a `make_*` or `place_*` action exists only inside its own option; `sleep` only inside `wake_up`; `noop` nowhere (it is in the human logs because of real-time play, not because it is useful).

## Manager

v1 scripted: walk the tech tree in the order the preconditions allow, preferring the next cheapest unlocked achievement; keep food, drink and energy above thresholds by preempting with `eat_cow`, `collect_drink`, `wake_up`. This is the baseline and the demonstration source for a learned manager.

v2 learned: options as the action space, reward = new achievements this episode (what the paper and Crafter both score), no shaping. Human prior variants are Q2 in [Research Questions](Research-Questions).

## Workers

Scripted first (greedy path on the semantic map to the nearest tile of the needed kind, then `do`), then learned behind the same mask and termination, initialised from the human segments that end in that achievement.

## Order of work

1. Scripted workers and manager; evaluate under the paper's metrics. Fills the first OaK row of the Q1 table.
2. Recorder that writes our episodes in the dataset's npz format, so every comparison tool runs on both.
3. Behaviour profiles (Q3) for the groups already in the data: adults, children, DQN×3, random, scripted OaK.
4. Learned workers from human segments vs from scratch (Q2).
5. Learned manager; objective swaps and per-group cloning (Q4).

## Tracking issues

In suggested order: [#1](https://github.com/spinworks-tech/crafter-oak/issues/1) scripted workers, [#2](https://github.com/spinworks-tech/crafter-oak/issues/2) scripted manager and first Q1 row, [#3](https://github.com/spinworks-tech/crafter-oak/issues/3) recorder in the dataset format, [#4](https://github.com/spinworks-tech/crafter-oak/issues/4) exploration metrics CLI, [#5](https://github.com/spinworks-tech/crafter-oak/issues/5) behaviour profiles (Q3), [#6](https://github.com/spinworks-tech/crafter-oak/issues/6) cloned vs scratch workers (Q2), [#7](https://github.com/spinworks-tech/crafter-oak/issues/7) manager prior from human order (Q2), [#8](https://github.com/spinworks-tech/crafter-oak/issues/8) learned manager, [#9](https://github.com/spinworks-tech/crafter-oak/issues/9) adult-like vs child-like agents (Q4).
