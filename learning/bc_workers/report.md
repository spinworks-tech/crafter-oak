### Noop treatment: BC only, success / 120 (and median steps)

| worker | samples (drop / collapse / keep) | val acc (drop) | drop | collapse | keep | scripted |
|---|---|---|---|---|---|---|
| collect_wood | 34713 / 47899 / 61475 | 0.54 | 120/120 (13 [8, 19]) | 115/120 (11 [8, 20]) | 118/120 (11 [7, 18]) | 120/120 |
| collect_sapling | 5047 / 6096 / 7274 | 0.47 | 117/120 (22 [11, 40]) | 115/120 (20 [8, 40]) | 117/120 (26 [11, 41]) | 120/120 |
| collect_drink | 7128 / 8762 / 10687 | 0.63 | 102/120 (30 [14, 70]) | 108/120 (33 [15, 67]) | 102/120 (30 [13, 62]) | 119/120 |
| collect_stone | 5469 / 7327 / 9120 | 0.44 | 100/120 (41 [21, 67]) | 104/120 (36 [21, 72]) | 107/120 (44 [24, 94]) | 120/120 |
| collect_coal | 1156 / 1615 / 2034 | 0.35 | 50/120 (134 [74, 216]) | 45/120 (96 [64, 222]) | 55/120 (104 [56, 212]) | 118/120 |
| collect_iron | 75 / 107 / 121 | 0.35 | 18/120 (96 [76, 175]) | 19/120 (108 [48, 153]) | 16/120 (118 [42, 200]) | 116/120 |
| place_table | 4548 / 6490 / 9869 | 0.40 | 120/120 (4 [2, 5]) | 119/120 (3 [2, 6]) | 120/120 (3 [2, 5]) | 120/120 |
| place_furnace | 178 / 272 / 425 | 0.24 | 120/120 (4 [2, 7]) | 120/120 (4 [2, 8]) | 119/120 (5 [3, 10]) | 120/120 |
| place_plant | 471 / 685 / 1075 | 0.20 | 120/120 (3 [2, 6]) | 120/120 (3 [2, 6]) | 120/120 (3 [2, 6]) | 120/120 |
| make_wood_pickaxe | 811 / 1379 / 3161 | 0.44 | 75/120 (13 [8, 22]) | 76/120 (18 [8, 38]) | 86/120 (20 [9, 47]) | 120/120 |
| make_wood_sword | 1325 / 2146 / 4396 | 0.45 | 42/120 (22 [11, 35]) | 30/120 (16 [10, 27]) | 48/120 (16 [9, 29]) | 120/120 |
| make_stone_pickaxe | 331 / 463 / 856 | 0.25 | 61/120 (22 [10, 46]) | 46/120 (18 [11, 36]) | 33/120 (13 [8, 29]) | 120/120 |
| eat_cow | 4667 / 5649 / 6349 | 0.47 | 89/120 (63 [36, 134]) | 88/120 (68 [36, 118]) | 68/120 (77 [33, 147]) | 120/120 |
| defeat_zombie | 7270 / 8878 / 11062 | 0.52 | 23/120 (325 [40, 358]) | 24/120 (326 [44, 622]) | 31/120 (325 [42, 475]) | 103/120 |
| defeat_skeleton | 1311 / 1537 / 1802 | 0.37 | 9/120 (106 [71, 291]) | 9/120 (322 [136, 448]) | 8/120 (312 [144, 530]) | 118/120 |
| wake_up | 965 / 1437 / 4358 | 0.33 | 95/120 (70 [69, 75]) | 104/120 (70 [67, 75]) | 97/120 (70 [69, 74]) | 101/120 |
| **all** | | | 1261 | 1242 | 1245 | 1875 |

### Action histograms, BC only (share of actions in evaluation)

- drop: training labels do 30%, move_right 18%, move_left 18%, move_up 17%, move_down 14%, place_table 1%, make_wood_sword 1%, make_wood_pickaxe 1%, sleep 0%, place_plant 0%, make_stone_pickaxe 0%, place_furnace 0%; policy do 27%, move_right 16%, move_left 18%, move_up 22%, move_down 13%, place_table 0%, make_wood_sword 1%, make_wood_pickaxe 1%, sleep 1%, place_plant 0%, make_stone_pickaxe 1%, place_furnace 0%
- collapse: training labels noop 25%, do 22%, move_right 13%, move_left 13%, move_up 13%, move_down 11%, place_table 1%, make_wood_sword 1%, make_wood_pickaxe 0%, sleep 0%, place_plant 0%, make_stone_pickaxe 0%, place_furnace 0%; policy do 28%, move_right 15%, move_left 19%, move_up 20%, move_down 14%, place_table 0%, make_wood_sword 1%, make_wood_pickaxe 1%, sleep 1%, place_plant 0%, make_stone_pickaxe 0%, place_furnace 0%
- keep: training labels noop 44%, do 17%, move_right 10%, move_left 10%, move_up 10%, move_down 8%, place_table 1%, make_wood_sword 0%, make_wood_pickaxe 0%, sleep 0%, place_plant 0%, make_stone_pickaxe 0%, place_furnace 0%; policy do 28%, move_right 16%, move_left 18%, move_up 20%, move_down 13%, place_table 0%, make_wood_sword 1%, make_wood_pickaxe 1%, sleep 1%, place_plant 0%, make_stone_pickaxe 0%, place_furnace 0%

### Q2 method 1, reactive (no memory): BC-initialised vs scratch, PPO 300k steps per worker, 3 seeds x 40

| worker | segments | BC only | BC + RL | scratch | steps to success, BC + RL / scratch | curve AUC, BC + RL / scratch | ceiling (Fisher p) | speed | scripted |
|---|---|---|---|---|---|---|---|---|---|
| collect_wood | 5184 | 119/120 | 120/120 | 120/120 | 6 [5, 7] / 6 [5, 9] | 0.92 / 0.83 | same (1) | faster (+0.09) | 120/120 |
| collect_sapling | 766 | 118/120 | 120/120 | 120/120 | 9 [4, 16] / 8 [4, 15] | 0.90 / 0.89 | same (1) | same (+0.01) | 120/120 |
| collect_drink | 2316 | 103/120 | 112/120 | 113/120 | 15 [9, 34] / 19 [11, 32] | 0.76 / 0.69 | same (1) | faster (+0.07) | 119/120 |
| collect_stone | 1087 | 104/120 | 117/120 | 114/120 | 18 [12, 34] / 20 [12, 35] | 0.67 / 0.60 | same (0.5) | faster (+0.07) | 120/120 |
| collect_coal | 215 | 49/120 | 88/120 | 80/120 | 64 [36, 118] / 63 [34, 144] | 0.28 / 0.22 | same (0.32) | faster (+0.06) | 118/120 |
| collect_iron | 18 | 19/120 | 31/120 | 25/120 | 186 [104, 293] / 116 [52, 239] | 0.06 / 0.06 | same (0.45) | same (+0.00) | 116/120 |
| place_table | 632 | 120/120 | 120/120 | 120/120 | 1 [1, 1] / 1 [1, 1] | 0.99 / 0.99 | same (1) | same (-0.00) | 120/120 |
| place_furnace | 30 | 120/120 | 120/120 | 120/120 | 1 [1, 1] / 1 [1, 1] | 0.99 / 0.99 | same (1) | same (+0.00) | 120/120 |
| place_plant | 81 | 120/120 | 120/120 | 120/120 | 1 [1, 1] / 1 [1, 1] | 0.99 / 0.99 | same (1) | same (+0.00) | 120/120 |
| make_wood_pickaxe | 378 | 77/120 | 120/120 | 120/120 | 3 [3, 3] / 3 [3, 3] | 0.94 / 0.92 | same (1) | same (+0.01) | 120/120 |
| make_wood_sword | 553 | 40/120 | 120/120 | 120/120 | 3 [3, 3] / 3 [3, 3] | 0.93 / 0.93 | same (1) | same (+0.00) | 120/120 |
| make_stone_pickaxe | 60 | 58/120 | 120/120 | 120/120 | 3 [3, 3] / 3 [3, 3] | 0.93 / 0.93 | same (1) | same (+0.00) | 120/120 |
| eat_cow | 341 | 87/120 | 113/120 | 102/120 | 26 [16, 44] / 43 [23, 74] | 0.61 / 0.20 | raises (0.033) | faster (+0.41) | 120/120 |
| defeat_zombie | 574 | 30/120 | 45/120 | 20/120 | 320 [30, 357] / 324 [68, 627] | 0.10 / 0.02 | raises (0.00044) | faster (+0.07) | 103/120 |
| defeat_skeleton | 54 | 12/120 | 13/120 | 5/120 | 318 [155, 541] / 193 [132, 547] | 0.02 / 0.00 | same (0.084) | same (+0.01) | 118/120 |
| wake_up | 74 | 93/120 | 97/120 | 99/120 | 67 [67, 67] / 67 [67, 67] | 0.40 / 0.40 | same (0.87) | same (+0.00) | 101/120 |

### Learning curves, reactive (no memory): mean 0.99^steps x success per budget bin (5 bins shown), mean of 3 seeds

| worker | arm | 60k | 120k | 180k | 240k | 300k |
|---|---|---|---|---|---|---|
| collect_wood | bc | 0.89 | 0.93 | 0.93 | 0.94 | 0.94 |
| collect_wood | scratch | 0.60 | 0.83 | 0.89 | 0.91 | 0.93 |
| collect_sapling | bc | 0.87 | 0.90 | 0.91 | 0.92 | 0.92 |
| collect_sapling | scratch | 0.80 | 0.90 | 0.91 | 0.91 | 0.92 |
| collect_drink | bc | 0.67 | 0.75 | 0.77 | 0.79 | 0.81 |
| collect_drink | scratch | 0.50 | 0.70 | 0.73 | 0.75 | 0.78 |
| collect_stone | bc | 0.56 | 0.65 | 0.70 | 0.72 | 0.74 |
| collect_stone | scratch | 0.39 | 0.59 | 0.65 | 0.69 | 0.70 |
| collect_coal | bc | 0.17 | 0.26 | 0.31 | 0.34 | 0.35 |
| collect_coal | scratch | 0.12 | 0.20 | 0.24 | 0.27 | 0.30 |
| collect_iron | bc | 0.04 | 0.05 | 0.07 | 0.08 | 0.07 |
| collect_iron | scratch | 0.02 | 0.05 | 0.07 | 0.08 | 0.08 |
| place_table | bc | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_table | scratch | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_furnace | bc | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_furnace | scratch | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_plant | bc | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_plant | scratch | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| make_wood_pickaxe | bc | 0.82 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_wood_pickaxe | scratch | 0.74 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_wood_sword | bc | 0.77 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_wood_sword | scratch | 0.75 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_stone_pickaxe | bc | 0.76 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_stone_pickaxe | scratch | 0.76 | 0.97 | 0.97 | 0.97 | 0.97 |
| eat_cow | bc | 0.43 | 0.60 | 0.65 | 0.67 | 0.71 |
| eat_cow | scratch | 0.03 | 0.10 | 0.17 | 0.26 | 0.42 |
| defeat_zombie | bc | 0.11 | 0.08 | 0.11 | 0.08 | 0.11 |
| defeat_zombie | scratch | 0.01 | 0.01 | 0.01 | 0.03 | 0.04 |
| defeat_skeleton | bc | 0.02 | 0.02 | 0.01 | 0.02 | 0.03 |
| defeat_skeleton | scratch | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| wake_up | bc | 0.39 | 0.40 | 0.41 | 0.41 | 0.41 |
| wake_up | scratch | 0.40 | 0.40 | 0.41 | 0.41 | 0.41 |

- bc + RL, evaluation actions: move_left 24%, move_right 24%, do 19%, move_up 16%, move_down 15%, sleep 1%, place_table 0%, place_furnace 0%, place_plant 0%, make_wood_pickaxe 0%, make_wood_sword 0%, make_stone_pickaxe 0%
- scratch + RL, evaluation actions: do 25%, move_left 22%, move_right 21%, move_up 17%, move_down 13%, sleep 1%, place_table 0%, place_furnace 0%, place_plant 0%, make_wood_pickaxe 0%, make_wood_sword 0%, make_stone_pickaxe 0%

### Q2 method 1, with memory: BC-initialised vs scratch, PPO 300k steps per worker, 3 seeds x 40

| worker | segments | BC only | BC + RL | scratch | steps to success, BC + RL / scratch | curve AUC, BC + RL / scratch | ceiling (Fisher p) | speed | scripted |
|---|---|---|---|---|---|---|---|---|---|
| collect_wood | 5184 | 118/120 | 118/120 | 118/120 | 6 [5, 7] / 6 [5, 8] | 0.92 / 0.84 | same (1) | faster (+0.08) | 120/120 |
| collect_sapling | 766 | 116/120 | 120/120 | 120/120 | 8 [4, 18] / 8 [4, 15] | 0.90 / 0.89 | same (1) | same (+0.01) | 120/120 |
| collect_drink | 2316 | 106/120 | 116/120 | 116/120 | 18 [9, 30] / 17 [11, 30] | 0.76 / 0.72 | same (1) | same (+0.04) | 119/120 |
| collect_stone | 1087 | 111/120 | 114/120 | 115/120 | 19 [13, 32] / 17 [12, 31] | 0.69 / 0.65 | same (1) | same (+0.04) | 120/120 |
| collect_coal | 215 | 48/120 | 79/120 | 83/120 | 58 [36, 100] / 69 [32, 124] | 0.26 / 0.23 | same (0.68) | same (+0.03) | 118/120 |
| collect_iron | 18 | 8/120 | 27/120 | 26/120 | 100 [59, 360] / 143 [70, 300] | 0.04 / 0.05 | same (1) | same (-0.01) | 116/120 |
| place_table | 632 | 120/120 | 120/120 | 120/120 | 1 [1, 1] / 1 [1, 1] | 0.99 / 0.99 | same (1) | same (-0.00) | 120/120 |
| place_furnace | 30 | 120/120 | 120/120 | 120/120 | 1 [1, 1] / 1 [1, 1] | 0.99 / 0.99 | same (1) | same (+0.00) | 120/120 |
| place_plant | 81 | 120/120 | 120/120 | 120/120 | 1 [1, 1] / 1 [1, 1] | 0.99 / 0.99 | same (1) | same (+0.00) | 120/120 |
| make_wood_pickaxe | 378 | 55/120 | 120/120 | 120/120 | 3 [3, 3] / 3 [3, 3] | 0.94 / 0.93 | same (1) | same (+0.00) | 120/120 |
| make_wood_sword | 553 | 37/120 | 120/120 | 120/120 | 3 [3, 3] / 3 [3, 3] | 0.93 / 0.94 | same (1) | same (-0.00) | 120/120 |
| make_stone_pickaxe | 60 | 44/120 | 110/120 | 120/120 | 3 [3, 7] / 3 [3, 3] | 0.93 / 0.94 | lowers (0.0016) | same (-0.01) | 120/120 |
| eat_cow | 341 | 32/120 | 42/120 | 28/120 | 74 [38, 143] / 118 [73, 149] | 0.12 / 0.06 | same (0.064) | faster (+0.05) | 120/120 |
| defeat_zombie | 574 | 15/120 | 17/120 | 3/120 | 328 [50, 625] / 613 [474, 620] | 0.04 / 0.02 | raises (0.0017) | same (+0.02) | 103/120 |
| defeat_skeleton | 54 | 7/120 | 2/120 | 7/120 | 209 [139, 279] / 145 [126, 314] | 0.01 / 0.00 | same (0.17) | same (+0.01) | 118/120 |
| wake_up | 74 | 94/120 | 100/120 | 99/120 | 69 [67, 70] / 67 [67, 69] | 0.40 / 0.40 | same (1) | same (+0.00) | 101/120 |

### Learning curves, with memory: mean 0.99^steps x success per budget bin (5 bins shown), mean of 3 seeds

| worker | arm | 60k | 120k | 180k | 240k | 300k |
|---|---|---|---|---|---|---|
| collect_wood | bc | 0.88 | 0.92 | 0.93 | 0.94 | 0.94 |
| collect_wood | scratch | 0.61 | 0.85 | 0.90 | 0.92 | 0.93 |
| collect_sapling | bc | 0.87 | 0.90 | 0.91 | 0.91 | 0.91 |
| collect_sapling | scratch | 0.80 | 0.90 | 0.91 | 0.91 | 0.91 |
| collect_drink | bc | 0.67 | 0.75 | 0.77 | 0.79 | 0.80 |
| collect_drink | scratch | 0.52 | 0.73 | 0.76 | 0.77 | 0.79 |
| collect_stone | bc | 0.59 | 0.67 | 0.71 | 0.72 | 0.74 |
| collect_stone | scratch | 0.42 | 0.66 | 0.71 | 0.73 | 0.74 |
| collect_coal | bc | 0.15 | 0.23 | 0.26 | 0.31 | 0.34 |
| collect_coal | scratch | 0.10 | 0.19 | 0.26 | 0.29 | 0.32 |
| collect_iron | bc | 0.04 | 0.04 | 0.04 | 0.05 | 0.05 |
| collect_iron | scratch | 0.02 | 0.05 | 0.06 | 0.05 | 0.09 |
| place_table | bc | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_table | scratch | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_furnace | bc | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_furnace | scratch | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_plant | bc | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| place_plant | scratch | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| make_wood_pickaxe | bc | 0.82 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_wood_pickaxe | scratch | 0.79 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_wood_sword | bc | 0.79 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_wood_sword | scratch | 0.79 | 0.97 | 0.97 | 0.97 | 0.97 |
| make_stone_pickaxe | bc | 0.80 | 0.97 | 0.97 | 0.97 | 0.91 |
| make_stone_pickaxe | scratch | 0.80 | 0.97 | 0.97 | 0.97 | 0.97 |
| eat_cow | bc | 0.08 | 0.14 | 0.11 | 0.13 | 0.14 |
| eat_cow | scratch | 0.03 | 0.04 | 0.08 | 0.07 | 0.11 |
| defeat_zombie | bc | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 |
| defeat_zombie | scratch | 0.01 | 0.02 | 0.03 | 0.03 | 0.00 |
| defeat_skeleton | bc | 0.01 | 0.02 | 0.01 | 0.01 | 0.00 |
| defeat_skeleton | scratch | 0.00 | 0.00 | 0.01 | 0.01 | 0.01 |
| wake_up | bc | 0.39 | 0.40 | 0.41 | 0.41 | 0.41 |
| wake_up | scratch | 0.39 | 0.40 | 0.40 | 0.40 | 0.41 |

- bc + RL, evaluation actions: do 26%, move_up 19%, move_right 19%, move_left 18%, move_down 16%, sleep 1%, make_stone_pickaxe 0%, place_table 0%, place_furnace 0%, place_plant 0%, make_wood_pickaxe 0%, make_wood_sword 0%
- scratch + RL, evaluation actions: do 28%, move_up 19%, move_right 19%, move_left 17%, move_down 15%, sleep 1%, place_table 0%, place_furnace 0%, place_plant 0%, make_wood_pickaxe 0%, make_wood_sword 0%, make_stone_pickaxe 0%

### Memory effect: reactive vs with memory, same arm, same budget

| worker | BC + RL: success, reactive / memory (Fisher p) | AUC | scratch: success, reactive / memory (Fisher p) | AUC |
|---|---|---|---|---|
| collect_wood | 120/120 / 118/120 (0.5) | 0.92 / 0.92 | 120/120 / 118/120 (0.5) | 0.83 / 0.84 |
| collect_sapling | 120/120 / 120/120 (1) | 0.90 / 0.90 | 120/120 / 120/120 (1) | 0.89 / 0.89 |
| collect_drink | 112/120 / 116/120 (0.38) | 0.76 / 0.76 | 113/120 / 116/120 (0.54) | 0.69 / 0.72 |
| collect_stone | 117/120 / 114/120 (0.5) | 0.67 / 0.69 | 114/120 / 115/120 (1) | 0.60 / 0.65 |
| collect_coal | 88/120 / 79/120 (0.26) | 0.28 / 0.26 | 80/120 / 83/120 (0.78) | 0.22 / 0.23 |
| collect_iron | 31/120 / 27/120 (0.65) | 0.06 / 0.04 | 25/120 / 26/120 (1) | 0.06 / 0.05 |
| place_table | 120/120 / 120/120 (1) | 0.99 / 0.99 | 120/120 / 120/120 (1) | 0.99 / 0.99 |
| place_furnace | 120/120 / 120/120 (1) | 0.99 / 0.99 | 120/120 / 120/120 (1) | 0.99 / 0.99 |
| place_plant | 120/120 / 120/120 (1) | 0.99 / 0.99 | 120/120 / 120/120 (1) | 0.99 / 0.99 |
| make_wood_pickaxe | 120/120 / 120/120 (1) | 0.94 / 0.94 | 120/120 / 120/120 (1) | 0.92 / 0.93 |
| make_wood_sword | 120/120 / 120/120 (1) | 0.93 / 0.93 | 120/120 / 120/120 (1) | 0.93 / 0.94 |
| make_stone_pickaxe | 120/120 / 110/120 (0.0016) | 0.93 / 0.93 | 120/120 / 120/120 (1) | 0.93 / 0.94 |
| eat_cow | 113/120 / 42/120 (1.7e-23) | 0.61 / 0.12 | 102/120 / 28/120 (1e-22) | 0.20 / 0.06 |
| defeat_zombie | 45/120 / 17/120 (5.6e-05) | 0.10 / 0.04 | 20/120 / 3/120 (0.00026) | 0.02 / 0.02 |
| defeat_skeleton | 13/120 / 2/120 (0.0058) | 0.02 / 0.01 | 5/120 / 7/120 (0.77) | 0.00 / 0.00 |
| wake_up | 97/120 / 100/120 (0.74) | 0.40 / 0.40 | 99/120 / 99/120 (1) | 0.40 / 0.40 |

