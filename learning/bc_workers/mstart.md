## Level 1: success per worker, 120 episodes

Manager starts: the states where the scripted manager calls the worker on the evaluation worlds. Old = #6 nets (fixture-trained); new = trained from manager starts.

| worker | scripted | BC only | BC+RL, old → new | scratch, old → new | fixture BC+RL, old → new | fixture scratch, old → new |
|---|---|---|---|---|---|---|
| collect_coal | 120 | 58 | 88 → 93 (p 0.55) | 81 → 90 (p 0.25) | 88 → 80 | 80 → 76 |
| collect_drink | 120 | 115 | 115 → 120 (p 0.06) | 116 → 116 (p 1) | 112 → 109 | 113 → 103 |
| collect_iron | 120 | 16 | 37 → 34 (p 0.78) | 30 → 33 (p 0.77) | 31 → 29 | 25 → 28 |
| collect_sapling | 101 | 119 | 94 → 117 (p 4.5e-06) **helps** | 102 → 119 (p 4.1e-05) **helps** | 120 → 120 | 120 → 120 |
| collect_stone | 120 | 112 | 114 → 114 (p 1) | 113 → 116 (p 0.54) | 117 → 111 | 114 → 118 |
| collect_wood | 120 | 116 | 115 → 119 (p 0.21) | 115 → 120 (p 0.06) | 120 → 120 | 120 → 119 |
| defeat_skeleton | 116 | 14 | 18 → 40 (p 0.0014) **helps** | 3 → 11 (p 0.05) | 13 → 31 | 5 → 3 |
| defeat_zombie | 90 | 29 | 34 → 42 (p 0.33) | 25 → 4 (p 3.8e-05) **hurts** | 45 → 33 | 20 → 4 **costs** |
| eat_cow | 119 | 73 | 93 → 99 (p 0.42) | 72 → 60 (p 0.15) | 113 → 112 | 102 → 79 **costs** |
| make_stone_pickaxe | 120 | 37 | 27 → 58 (p 4.5e-05) **helps** | 31 → 56 (p 0.0012) **helps** | 120 → 119 | 120 → 102 **costs** |
| make_wood_pickaxe | 120 | 80 | 67 → 110 (p 1.9e-10) **helps** | 48 → 112 (p 1.3e-19) **helps** | 120 → 120 | 120 → 120 |
| make_wood_sword | 120 | 79 | 54 → 112 (p 6.9e-17) **helps** | 53 → 112 (p 2.5e-17) **helps** | 120 → 119 | 120 → 120 |
| place_furnace | 120 | 116 | 108 → 116 (p 0.067) | 107 → 116 (p 0.041) **helps** | 120 → 120 | 120 → 120 |
| place_plant | 120 | 120 | 85 → 109 (p 0.00012) **helps** | 80 → 114 (p 1.7e-08) **helps** | 120 → 120 | 120 → 120 |
| place_table | 120 | 119 | 116 → 118 (p 0.68) | 117 → 118 (p 1) | 120 → 120 | 120 → 120 |
| wake_up | 111 | 100 | 100 → 101 (p 1) | 101 → 105 (p 0.58) | 97 → 103 | 99 → 100 |
| all | 1857 | 1303 | 1265 → 1502 | 1194 → 1402 | | |

## Level 2: the scripted manager over each worker set, 40 lives × 3 seeds

| workers | achievements / life, median [q1, q3] | mean | new − old [95% CI] | median length | make_wood_pickaxe | make_wood_sword | collect_stone | place_furnace | make_stone_pickaxe | collect_coal | collect_iron |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BC+RL, old | 7 [5, 9] | 7.0 |  | 485 | 54% | 29% | 28% | 7% | 9% | 9% | 2% |
| BC+RL, new | 10 [8, 12] | 9.6 | +2.6 [+1.9, +3.3] | 462 | 84% | 81% | 62% | 27% | 32% | 22% | 4% |
| scratch, old | 6 [4, 7] | 5.6 |  | 348 | 32% | 14% | 11% | 1% | 2% | 1% | 0% |
| scratch, new | 8 [5, 10] | 7.4 | +1.7 [+1.1, +2.3] | 344 | 73% | 60% | 32% | 7% | 9% | 12% | 0% |
