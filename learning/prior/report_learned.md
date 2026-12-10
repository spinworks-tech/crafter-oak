### Achievements per episode

| arm | budget | median [q1, q3] | mean [95% CI] | Δ mean vs base [95% CI] | seed medians |
|---|---|---|---|---|---|
| tech-tree | 200 | 5 [4, 6] | 5.47 [5.03, 5.94] |  | 5 / 5 / 5 |
| uniform | 200 | 4 [3, 6] | 4.67 [4.30, 5.07] | -0.81 [-1.34, -0.27] | 5 / 5 / 4 |
| adult-prior | 200 | 5 [3, 6] | 4.84 [4.47, 5.20] | -0.63 [-1.14, -0.16] | 5 / 5 / 5 |
| child-prior | 200 | 5 [3, 6] | 4.77 [4.42, 5.09] | -0.71 [-1.18, -0.24] | 4 / 5 / 4 |
| tech-tree | 1,000 | 7 [5, 9] | 6.97 [6.45, 7.49] |  | 7 / 6 / 7 |
| uniform | 1,000 | 6 [5, 8] | 6.19 [5.78, 6.62] | -0.78 [-1.37, -0.17] | 7 / 6 / 6 |
| adult-prior | 1,000 | 6 [4, 7] | 5.78 [5.38, 6.18] | -1.18 [-1.75, -0.67] | 6 / 6 / 6 |
| child-prior | 1,000 | 6 [5, 7] | 5.89 [5.51, 6.28] | -1.08 [-1.60, -0.53] | 5 / 6 / 6 |
| tech-tree | 10,000 | 7 [5, 9] | 6.98 [6.47, 7.51] |  | 7 / 6 / 7 |
| uniform | 10,000 | 6 [5, 8] | 6.22 [5.80, 6.65] | -0.77 [-1.35, -0.17] | 7 / 6 / 6 |
| adult-prior | 10,000 | 6 [4, 7] | 5.84 [5.43, 6.24] | -1.14 [-1.69, -0.62] | 6 / 6 / 6 |
| child-prior | 10,000 | 6 [5, 7] | 5.92 [5.53, 6.31] | -1.06 [-1.58, -0.53] | 6 / 6 / 6 |

### Time to first unlock (median step over all episodes, unreached = never) [95% CI]; reach rate

| achievement | tech-tree | uniform | adult-prior | child-prior |
|---|---|---|---|---|
| collect_wood | 5 [5, 5]; 100% | 8 [6, 12]; 97% | 5 [5, 6]; 98% | 6 [5, 6]; 99% |
| place_table | 9 [9, 10]; 94% | 76 [53, 158]; 72% | 55 [30, 71]; 72% | 54 [26, 84]; 72% |
| make_wood_pickaxe | 84 [21, never]; 58% | never [never, never]; 41% | never [never, never]; 27% | never [never, never]; 30% |
| make_wood_sword | never [never, never]; 29% | never [never, never]; 5% | never [never, never]; 22% | never [never, never]; 23% |
| collect_sapling | 172 [81, 204]; 80% | 48 [34, 90]; 90% | 57 [36, 72]; 88% | 44 [32, 91]; 84% |
| place_plant | never [never, never]; 28% | never [never, never]; 15% | never [never, never]; 7% | never [never, never]; 6% |
| collect_drink | 154 [144, 159]; 87% | 155 [153, 157]; 86% | 152 [142, 156]; 82% | 154 [150, 157]; 83% |
| eat_cow | 203 [190, 221]; 77% | 202 [188, 225]; 82% | 199 [182, 222]; 72% | 206 [192, 225]; 76% |
| collect_stone | never [never, never]; 31% | never [never, never]; 28% | never [never, never]; 16% | never [never, never]; 16% |
| make_stone_pickaxe | never [never, never]; 7% | never [never, never]; 2% | never [never, never]; 1% | never [never, never]; 0% |
| place_furnace | never [never, never]; 4% | never [never, never]; 4% | never [never, never]; 0% | never [never, never]; 0% |
| collect_coal | never [never, never]; 7% | never [never, never]; 8% | never [never, never]; 2% | never [never, never]; 5% |
| wake_up | 211 [171, 246]; 76% | 288 [232, 337]; 72% | 181 [68, 238]; 73% | 229 [112, 322]; 68% |
| collect_iron | never [never, never]; 0% | never [never, never]; 0% | never [never, never]; 0% | never [never, never]; 0% |
| defeat_zombie | never [never, never]; 19% | never [never, never]; 18% | never [never, never]; 24% | never [never, never]; 25% |
| defeat_skeleton | never [never, never]; 1% | never [never, never]; 2% | never [never, never]; 0% | never [never, never]; 4% |

### Order distance to human lives (mean normalised edit distance [95% CI])

| arm | to adults | to adults, first 5 | to childs | to childs, first 5 |
|---|---|---|---|---|
| tech-tree | 0.71 [0.70, 0.72] | 0.67 [0.66, 0.68] | 0.74 [0.73, 0.74] | 0.70 [0.69, 0.71] |
| uniform | 0.75 [0.74, 0.76] | 0.76 [0.74, 0.77] | 0.77 [0.76, 0.78] | 0.77 [0.75, 0.78] |
| adult-prior | 0.73 [0.72, 0.74] | 0.72 [0.70, 0.73] | 0.75 [0.74, 0.76] | 0.74 [0.73, 0.75] |
| child-prior | 0.73 [0.72, 0.74] | 0.72 [0.70, 0.73] | 0.75 [0.74, 0.76] | 0.74 [0.73, 0.75] |
| adults (reference) | 0.69 | 0.67 | 0.72 | 0.70 |
| childs (reference) | 0.72 | 0.70 | 0.73 | 0.72 |

### Order likelihood under the human prior (mean log-prob per unlock [95% CI]; higher = more human)

| arm | adult prior | adult prior, first 5 | child prior | child prior, first 5 |
|---|---|---|---|---|
| tech-tree | -1.88 [-1.94, -1.81] | -1.72 [-1.82, -1.62] | -1.76 [-1.82, -1.71] | -1.62 [-1.71, -1.52] |
| uniform | -2.08 [-2.15, -2.00] | -2.09 [-2.20, -1.98] | -1.93 [-2.00, -1.87] | -1.95 [-2.04, -1.85] |
| adult-prior | -1.91 [-1.99, -1.83] | -1.90 [-1.99, -1.80] | -1.81 [-1.87, -1.74] | -1.81 [-1.89, -1.73] |
| child-prior | -1.90 [-1.98, -1.82] | -1.88 [-1.99, -1.77] | -1.76 [-1.82, -1.69] | -1.76 [-1.86, -1.67] |
| adults (reference, own group cross-validated) | -1.37 | -1.24 | -1.45 | -1.28 |
| childs (reference, own group cross-validated) | -1.36 | -1.31 | -1.46 | -1.39 |

### Opening distance: total variation between first-3-unlock distributions [95% CI]; lower = more human

| arm | to adults | to children |
|---|---|---|
| tech-tree | 0.68 [0.66, 0.75] | 0.70 [0.68, 0.76] |
| uniform | 0.57 [0.57, 0.69] | 0.59 [0.59, 0.69] |
| adult-prior | 0.55 [0.49, 0.65] | 0.57 [0.53, 0.67] |
| child-prior | 0.49 [0.47, 0.60] | 0.51 [0.48, 0.62] |
| adults, half of the participants (reference) | 0.31 | 0.38 |
| childs, half of the participants (reference) | 0.39 | 0.40 |
