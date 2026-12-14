| arm | mean achievements per life | per seed | choices per life | steps in failed skills | life length |
|---|---|---|---|---|---|
| no veto (the #20 agent) | 5.1 | 5.3 / 4.9 / 5.1 | 7.3 | 58% | 286 |
| veto at evaluation only, threshold 0.2 | 4.9 | 4.8 / 5.0 / 5.1 | 13.0 | 24% | 295 |
| veto 0.2 and a retrained manager | 5.7 | 5.6 / 5.4 / 6.1 | 16.9 | 35% | 308 |
| veto at evaluation only, 0.05 | 4.9 | 4.5 / 4.9 / 5.1 | 12.3 | 26% | 287 |
| veto at evaluation only, 0.5 | 5.1 | 5.0 / 5.1 / 5.2 | 12.3 | 27% | 286 |

- veto 0.2 and a retrained manager minus no veto: +0.6 [-0.1, +1.2]. **The veto helps: no.** Share of the gap to the hand-picked agent (8.9) closed: 15%.
- veto at evaluation only, threshold 0.2 minus no veto: -0.2 [-0.8, +0.4]. **The veto helps: no.** Share of the gap to the hand-picked agent (8.9) closed: -5%.

## Achievements reached (share of lives)

| achievement | no veto | veto, evaluation only | veto, retrained manager |
|---|---|---|---|
| collect_sapling | 98% | 99% | 99% |
| place_plant | 98% | 98% | 96% |
| collect_wood | 89% | 88% | 92% |
| place_table | 77% | 72% | 78% |
| wake_up | 69% | 53% | 69% |
| collect_drink | 28% | 32% | 68% |
| make_wood_sword | 22% | 22% | 23% |
| make_wood_pickaxe | 18% | 14% | 28% |
| eat_cow | 7% | 11% | 7% |
| collect_stone | 2% | 0% | 5% |
| defeat_skeleton | 2% | 1% | 0% |
| defeat_zombie | 2% | 2% | 1% |
| collect_coal | 0% | 0% | 2% |

## What the retrained manager chooses

| skill | share of choices: no veto → retrained | success when chosen: no veto → retrained |
|---|---|---|
| face_grass | 0.0% → 20.7% | - → 99% |
| more_wood | 20.3% → 15.7% | 91% → 94% |
| more_sapling | 18.0% → 13.4% | 90% → 96% |
| face_tree | 3.1% → 13.0% | 93% → 98% |
| face_plant | 20.0% → 11.9% | 95% → 98% |
| more_energy | 11.1% → 7.9% | 93% → 91% |
| face_table | 9.9% → 4.4% | 74% → 90% |
| more_drink | 0.3% → 4.3% | 33% → 86% |
| face_sand | 0.1% → 4.2% | 100% → 86% |
| more_wood_pickaxe | 0.0% → 1.4% | - → 52% |
| face_cow | 0.1% → 0.8% | 0% → 41% |
| face_water | 4.2% → 0.6% | 89% → 85% |
| face_arrow | 0.0% → 0.6% | - → 17% |
| more_food | 2.8% → 0.4% | 8% → 0% |
