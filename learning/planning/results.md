## Over learned workers (scratch, #16)

| manager | mean | per seed | median [q1, q3] |
|---|---|---|---|
| planning, 100k steps | 6.5 | 6.2 / 6.5 / 7.0 | 7 [5, 8] |
| planning off, 100k steps | 5.0 | 5.2 / 4.4 / 5.3 | 5 [3, 7] |
| PPO, 100k steps, sampled | 6.6 | 6.7 / 6.9 / 6.4 | 7 [5, 8] |
| PPO, 100k steps, greedy | 4.4 | 3.7 / 3.5 / 5.8 | 4 [3, 5] |
| PPO, 1M steps | 9.6 | 9.9 / 9.3 / 9.4 | 11 [8, 12] |

- planning minus PPO at 100k (sampled, the better PPO evaluation): -0.1 [-0.9, +0.8]; every seed above: no. **Planning learns faster: no.**
- planning at 100k minus PPO at 1M: -3.0 [-4.0, -2.1]. **Matches PPO in a tenth of the steps: no.**
- planning minus planning off: +1.6 [+0.7, +2.5]; every seed above: yes. **The model helps this learner: yes.**

## Over hand-written workers (#8)

| manager | mean | per seed | median [q1, q3] |
|---|---|---|---|
| planning, 100k steps | 6.7 | 6.9 / 7.0 / 6.1 | 7 [4, 9] |
| planning off, 100k steps | 6.5 | 5.5 / 7.6 / 6.4 | 6 [4, 9] |
| PPO, 100k steps, sampled | 10.2 | 10.1 / 10.8 / 9.9 | 11 [9, 12] |
| PPO, 100k steps, greedy | 2.9 | 5.7 / 1.0 / 2.0 | 2 [1, 5] |
| PPO, 1M steps | 13.7 | 14.2 / 13.8 / 13.2 | 15 [14, 15] |

- planning minus PPO at 100k (sampled, the better PPO evaluation): -3.6 [-4.8, -2.3]; every seed above: no. **Planning learns faster: no.**
- planning at 100k minus PPO at 1M: -7.1 [-8.2, -5.8]. **Matches PPO in a tenth of the steps: no.**
- planning minus planning off: +0.2 [-1.4, +1.6]; every seed above: no. **The model helps this learner: no clear difference.**

## Model accuracy on lives it did not train on (30 per seed, 3 seeds pooled)

Over learned workers (scratch, #16):

| option | uses | success: seen / predicted | steps: seen / predicted | ends the life: seen / predicted |
|---|---|---|---|---|
| collect_wood | 441 | 98% / 94% | 11 / 12 | 2.5% / 2.5% |
| place_table | 108 | 81% / 78% | 12 / 10 | 0.0% / 0.1% |
| make_wood_pickaxe | 77 | 95% / 99% | 8 / 7 | 3.9% / 2.5% |
| make_wood_sword | 100 | 94% / 98% | 8 / 27 | 4.0% / 2.0% |
| collect_sapling | 188 | 96% / 98% | 14 / 10 | 3.7% / 3.7% |
| place_plant | 127 | 88% / 96% | 11 / 7 | 3.9% / 2.3% |
| collect_drink | 847 | 99% / 99% | 4 / 3 | 1.1% / 1.4% |
| eat_cow | 52 | 62% / 75% | 111 / 104 | 28.8% / 33.7% |
| collect_stone | 112 | 95% / 78% | 10 / 11 | 5.4% / 6.8% |
| collect_coal | 4 | 75% / 19% | 59 / 59 | 25.0% / 25.8% |
| wake_up | 94 | 94% / 98% | 24 / 30 | 6.4% / 6.3% |
| defeat_zombie | 9 | 0% / 0% | 216 / 201 | 100.0% / 100.0% |
| defeat_skeleton | 14 | 0% / 0% | 205 / 387 | 100.0% / 100.0% |
| make_stone_pickaxe | 1 | 100% / 0% | 81 / 11 | 0.0% / 0.0% |

Over hand-written workers (#8):

| option | uses | success: seen / predicted | steps: seen / predicted | ends the life: seen / predicted |
|---|---|---|---|---|
| collect_wood | 627 | 99% / 99% | 4 / 4 | 1.1% / 1.6% |
| place_table | 116 | 100% / 100% | 1 / 2 | 0.0% / 0.0% |
| make_wood_pickaxe | 54 | 100% / 100% | 7 / 6 | 0.0% / 0.0% |
| make_wood_sword | 65 | 98% / 97% | 8 / 4 | 1.5% / 1.5% |
| collect_sapling | 157 | 86% / 91% | 43 / 35 | 8.3% / 9.5% |
| place_plant | 102 | 97% / 100% | 4 / 2 | 2.0% / 0.0% |
| collect_drink | 2023 | 100% / 99% | 2 / 2 | 0.2% / 0.4% |
| eat_cow | 124 | 97% / 94% | 20 / 16 | 3.2% / 3.2% |
| collect_stone | 367 | 99% / 99% | 4 / 4 | 1.4% / 1.4% |
| make_stone_pickaxe | 36 | 100% / 97% | 8 / 12 | 5.6% / 0.0% |
| place_furnace | 22 | 100% / 100% | 1 / 2 | 0.0% / 0.0% |
| collect_coal | 16 | 88% / 100% | 14 / 10 | 12.5% / 12.5% |
| wake_up | 91 | 87% / 91% | 43 / 49 | 13.2% / 13.2% |
| defeat_zombie | 52 | 40% / 72% | 160 / 177 | 59.6% / 59.6% |
| defeat_skeleton | 43 | 88% / 89% | 62 / 42 | 11.6% / 14.2% |
| collect_iron | 2 | 50% / 50% | 101 / 296 | 50.0% / 50.0% |

