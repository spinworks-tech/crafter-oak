## Level 1: success per worker, 120 episodes

Manager starts as in fix 1. Old = fix-1 nets (no memory); new = the same arm with the nearest-material summary.

| worker | BC held-out accuracy, old → new | BC+RL, old → new | scratch, old → new | fixture BC+RL, old → new | fixture scratch, old → new |
|---|---|---|---|---|---|
| collect_coal | 0.35 → 0.37 | 93 → 103 (p 0.13) | 90 → 97 (p 0.35) | 80 → 92 | 76 → 80 |
| collect_drink | 0.63 → 0.63 | 120 → 118 (p 0.5) | 116 → 118 (p 0.68) | 109 → 109 | 103 → 112 |
| collect_iron | 0.35 → 0.27 | 34 → 45 (p 0.17) | 33 → 29 (p 0.66) | 29 → 31 | 28 → 27 |
| collect_sapling | 0.47 → 0.47 | 117 → 120 (p 0.25) | 119 → 120 (p 1) | 120 → 120 | 120 → 120 |
| collect_stone | 0.44 → 0.43 | 114 → 118 (p 0.28) | 116 → 117 (p 1) | 111 → 115 | 118 → 115 |
| collect_wood | 0.54 → 0.54 | 119 → 118 (p 1) | 120 → 119 (p 1) | 120 → 120 | 119 → 120 |
| defeat_skeleton | 0.37 → 0.38 | 40 → 19 (p 0.0025) **hurts** | 11 → 14 (p 0.67) | 31 → 17 **costs** | 3 → 5 |
| defeat_zombie | 0.52 → 0.50 | 42 → 49 (p 0.42) | 4 → 32 (p 3e-07) **helps** | 33 → 41 | 4 → 27 |
| eat_cow | 0.47 → 0.44 | 99 → 90 (p 0.21) | 60 → 67 (p 0.44) | 112 → 116 | 79 → 87 |
| make_stone_pickaxe | 0.25 → 0.37 | 58 → 113 (p 5.9e-16) **helps** | 56 → 109 (p 6.2e-14) **helps** | 119 → 120 | 102 → 120 |
| make_wood_pickaxe | 0.44 → 0.43 | 110 → 114 (p 0.44) | 112 → 116 (p 0.38) | 120 → 120 | 120 → 120 |
| make_wood_sword | 0.45 → 0.43 | 112 → 118 (p 0.1) | 112 → 119 (p 0.036) **helps** | 119 → 120 | 120 → 120 |
| place_furnace | 0.24 → 0.29 | 116 → 117 (p 1) | 116 → 116 (p 1) | 120 → 120 | 120 → 120 |
| place_plant | 0.20 → 0.19 | 109 → 112 (p 0.63) | 114 → 113 (p 1) | 120 → 120 | 120 → 120 |
| place_table | 0.40 → 0.38 | 118 → 117 (p 1) | 118 → 119 (p 1) | 120 → 120 | 120 → 120 |
| wake_up | 0.33 → 0.35 | 101 → 103 (p 0.86) | 105 → 104 (p 1) | 103 → 98 | 100 → 101 |
| all | | 1502 → 1574 | 1402 → 1509 | | |

## Level 2: the scripted manager over each worker set, 40 lives × 3 seeds

| workers | achievements / life, median [q1, q3] | mean | near − fix 1 [95% CI] | median length | make_wood_pickaxe | make_wood_sword | collect_stone | place_furnace | make_stone_pickaxe | collect_coal | collect_iron |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BC+RL, fix 1 | 10 [8, 12] | 9.6 |  | 462 | 84% | 81% | 62% | 27% | 32% | 22% | 4% |
| BC+RL, near | 12 [9, 13] | 10.7 | +1.1 [+0.4, +1.7] | 491 | 87% | 84% | 72% | 48% | 59% | 42% | 15% |
| scratch, fix 1 | 8 [5, 10] | 7.4 |  | 344 | 73% | 60% | 32% | 7% | 9% | 12% | 0% |
| scratch, near | 8 [6, 11] | 8.2 | +0.8 [+0.1, +1.6] | 358 | 75% | 68% | 40% | 16% | 22% | 20% | 2% |
