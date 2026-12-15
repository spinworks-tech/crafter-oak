## Score after each round

| round | balanced starts | per seed | uniform starts (#20) | per seed |
|---|---|---|---|---|
| 1 | 4.3 | 4.2 / 4.8 / 3.9 | 4.6 | 4.4 / 4.5 / 4.9 |
| 2 | 4.6 | 5.1 / 3.9 / 4.8 | 4.4 | 4.3 / 4.5 / 4.4 |
| 3 | 4.7 | 5.2 / 5.0 / 4.0 | 5.0 | 5.8 / 4.9 / 4.2 |
| 4 | 5.0 | 5.4 / 5.0 / 4.7 | 5.2 | 5.5 / 5.2 / 5.0 |

- balanced minus uniform: -0.21 [-0.89, +0.48]. **Balanced starts help: no.** Share of the gap to the hand-picked agent (8.9) closed: -6%.
- lives that collect stone: 6% against 2%, difference +4.17 [-2.50, +11.67] points. **They reach past the first tool: no.**
- By the rule: uniform start states are not what holds the deep skills back either, at this budget.

## Achievements reached (share of lives, final round)

| achievement | balanced starts | uniform starts (#20) |
|---|---|---|
| collect_wood | 92% | 91% |
| collect_sapling | 89% | 99% |
| place_plant | 83% | 97% |
| place_table | 70% | 77% |
| wake_up | 60% | 72% |
| collect_drink | 48% | 30% |
| make_wood_pickaxe | 20% | 15% |
| make_wood_sword | 15% | 26% |
| eat_cow | 10% | 10% |
| collect_stone | 6% | 2% |
| defeat_zombie | 3% | 2% |
| collect_coal | 2% | 1% |
| place_furnace | 2% | 0% |
| eat_plant | 1% | 0% |
| make_stone_pickaxe | 1% | 0% |
| defeat_skeleton | 0% | 2% |

## Start-state labels found (what the agent held), final round

| seed | labels | labels holding a tool | of those, with fewer than 8 saved states | saved states holding a tool |
|---|---|---|---|---|
| 0 | 35 | 31 | 16 | 590 of 846 |
| 1 | 33 | 29 | 15 | 658 of 914 |
| 2 | 26 | 22 | 9 | 497 of 753 |

Saved states holding stone, per seed: 70 / 70 / 42.

## Worker training success, final round (3 seeds each)

| skill | balanced starts | uniform starts (#20) | manager's choices, balanced | success when chosen |
|---|---|---|---|---|
| more_wood | 88% / 88% / 92% | 92% / 92% / 91% | 21.7% | 89% |
| face_table | 70% / 78% / 82% | 52% / 86% / 60% | 17.6% | 79% |
| more_sapling | 92% / 86% / 93% | 92% / 95% / 94% | 15.2% | 90% |
| face_plant | 86% / 88% / 94% | 95% / 99% / 97% | 10.5% | 93% |
| more_energy | 82% / 89% / 92% | 88% / 94% / 89% | 6.6% | 95% |
| more_coal | 8% / 6% / 6% | 0% / 1% / 0% | 6.1% | 3% |
| face_coal | 20% / 18% / 20% | 16% / 16% / 26% | 5.0% | 22% |
| face_grass | 100% / 96% / 100% | 98% / 100% / 100% | 3.9% | 96% |
| more_iron | 0% / 0% / 0% | 0% / 0% / 0% | 3.6% | 0% |
| face_furnace | 4% / 16% / 19% | 0% / 0% / 0% | 2.2% | 7% |
| more_food | 2% / 2% / 0% | 4% / 1% / 4% | 1.9% | 0% |
| more_drink | 60% / 77% / 77% | 88% / 84% / 74% | 1.9% | 75% |
| more_iron_pickaxe | 0% / 0% / 0% | 0% / 0% / 0% | 1.7% | 0% |
| more_wood_pickaxe | 24% / 22% / 17% | 12% / 42% / 15% | 1.3% | 25% |
| more_iron_sword | 0% / 0% / 0% | 0% / 0% / 0% | 0.5% | 0% |
| face_sand | 64% / 86% / 84% | 84% / 84% / 88% | 0.3% | 100% |
| face_diamond | 4% / 2% / 5% | 0% / 0% / 0% | 0.0% |  |
| face_zombie | 10% / 4% / 8% | 12% / 10% / 10% | 0.0% |  |
| face_iron | 15% / 2% / 10% | 3% / 2% / 10% | 0.0% |  |
| face_skeleton | 1% / 1% / 6% | 2% / 4% / 4% | 0.0% |  |
| face_cow | 33% / 18% / 42% | 50% / 40% / 50% | 0.0% |  |
| face_lava | 0% / 0% / 2% | 0% / 2% / 2% | 0.0% |  |
| more_health | 6% / 10% / 7% | 18% / 16% / 26% | 0.0% |  |
| face_path | 64% / 62% / 53% | 55% / 44% / 49% | 0.0% |  |
| face_stone | 84% / 72% / 77% | 80% / 82% / 86% | 0.0% |  |
| face_arrow | 12% / 14% / 16% | 22% / 19% / 21% | 0.0% |  |
| more_stone_sword | 0% / 0% / 0% | 0% / 0% / 0% | 0.0% |  |
| more_wood_sword | 16% / 24% / 22% | 8% / 26% / 8% | 0.0% |  |
| more_stone_pickaxe | 1% / 3% / 4% | 0% / 0% / 0% | 0.0% |  |
| more_diamond | 0% / 0% / 0% | 0% / 0% / 0% | 0.0% |  |
| more_stone | 46% / 28% / 38% | 4% / 5% / 0% | 0.0% |  |
| face_tree | 95% / 94% / 98% | 94% / 98% / 96% | 0.0% |  |
| face_water | 63% / 84% / 88% | 86% / 88% / 85% | 0.0% |  |

Choices per life: 5.3 (uniform: 7.7); steps in failed skills: 70% (58% for the #20 agent, measured in #21). The manager chose more_stone 0 times in 120 lives.
