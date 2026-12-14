## Score after each round

| round | env steps so far | mean achievements per life | per seed | lives ending in death |
|---|---|---|---|---|
| 1 | 1.2M | 4.6 | 4.4 / 4.5 / 4.9 | 100% |
| 2 | 2.4M | 4.4 | 4.3 / 4.5 / 4.4 | 100% |
| 3 | 3.7M | 5.0 | 5.8 / 4.9 / 4.2 | 100% |
| 4 | 4.9M | 5.2 | 5.5 / 5.2 / 5.0 | 100% |
| hand-picked 16 (#18) | 4.9M | 8.9 | 8.5 / 9.5 / 8.7 | |
| random agent (dataset) | | 2.5 | | |

- generated minus hand-picked: -3.7 [-4.6, -2.7]. **Generated skills fall short** (59% of the hand-picked score retained).
- generated minus random agent: +2.8 [+2.3, +3.3]. **They learn something: yes.**

## Achievements reached (share of lives, final round against hand-picked)

| achievement | generated skills | hand-picked skills |
|---|---|---|
| collect_sapling | 99% | 93% |
| place_plant | 97% | 86% |
| collect_wood | 91% | 97% |
| place_table | 77% | 87% |
| wake_up | 72% | 83% |
| collect_drink | 30% | 86% |
| make_wood_sword | 26% | 82% |
| make_wood_pickaxe | 15% | 78% |
| eat_cow | 10% | 10% |
| defeat_skeleton | 2% | 2% |
| collect_stone | 2% | 71% |
| defeat_zombie | 2% | 0% |
| collect_coal | 1% | 33% |
| collect_iron | 0% | 2% |
| make_stone_pickaxe | 0% | 38% |
| place_furnace | 0% | 42% |

## The generated skills in the final round

Choices per life: 7.7; life length 297 steps.

| skill | share of the manager's choices | success when chosen | success in worker training (3 seeds) |
|---|---|---|---|
| face_plant | 20.2% | 96% | 95% / 99% / 97% |
| more_wood | 19.9% | 93% | 92% / 92% / 91% |
| more_sapling | 18.3% | 92% | 92% / 95% / 94% |
| more_energy | 10.9% | 92% | 88% / 94% / 89% |
| face_table | 9.2% | 75% | 52% / 86% / 60% |
| face_water | 5.1% | 89% | 86% / 88% / 85% |
| more_diamond | 4.2% | 0% | 0% / 0% / 0% |
| face_tree | 2.9% | 96% | 94% / 98% / 96% |
| more_food | 2.8% | 12% | 4% / 1% / 4% |
| more_wood_sword | 2.3% | 52% | 8% / 26% / 8% |
| more_iron | 2.1% | 0% | 0% / 0% / 0% |
| face_lava | 0.9% | 0% | 0% / 2% / 2% |
| more_iron_sword | 0.8% | 0% | 0% / 0% / 0% |
| more_drink | 0.4% | 50% | 88% / 84% / 74% |
| more_stone | 0.2% | 0% | 4% / 5% / 0% |
| face_skeleton | 0.0% |  | 2% / 4% / 4% |
| face_zombie | 0.0% |  | 12% / 10% / 10% |
| face_cow | 0.0% |  | 50% / 40% / 50% |
| face_furnace | 0.0% |  | 0% / 0% / 0% |
| face_diamond | 0.0% |  | 0% / 0% / 0% |
| face_iron | 0.0% |  | 3% / 2% / 10% |
| face_coal | 0.0% |  | 16% / 16% / 26% |
| face_path | 0.0% |  | 55% / 44% / 49% |
| face_stone | 0.0% |  | 80% / 82% / 86% |
| face_grass | 0.0% |  | 98% / 100% / 100% |
| face_arrow | 0.0% |  | 22% / 19% / 21% |
| more_stone_sword | 0.0% |  | 0% / 0% / 0% |
| more_iron_pickaxe | 0.0% |  | 0% / 0% / 0% |
| more_stone_pickaxe | 0.0% |  | 0% / 0% / 0% |
| more_wood_pickaxe | 0.0% |  | 12% / 42% / 15% |
| more_coal | 0.0% |  | 0% / 1% / 0% |
| face_sand | 0.0% |  | 84% / 84% / 88% |
| more_health | 0.0% |  | 18% / 16% / 26% |
