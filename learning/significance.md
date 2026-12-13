## Per life

| agent | mean [per training seed] | lead over DQN (6.7) | lead over adults (5.8) | lead over children (4.2) |
|---|---|---|---|---|
| learned workers (BC + RL, map summary), hand-written manager | 10.7 [11.2 / 10.5 / 10.4] | +4.0 [+2.8, +5.2] higher | +4.9 [+3.7, +6.1] higher | +6.5 [+5.3, +7.7] higher |
| learned workers (scratch, map summary), hand-written manager | 8.2 [8.0 / 9.1 / 7.5] | +1.5 [+0.2, +2.8] higher | +2.4 [+1.0, +3.7] higher | +4.0 [+2.6, +5.3] higher |
| learned manager (RL only), hand-written workers | 13.7 [14.2 / 13.8 / 13.2] | +7.0 [+5.9, +8.1] higher | +7.9 [+6.8, +9.0] higher | +9.5 [+8.4, +10.7] higher |
| both hand-written (reference) | 15.0 [15.2 / 15.1 / 14.8] | +8.3 [+7.4, +9.2] higher | +9.2 [+8.2, +10.2] higher | +10.8 [+9.8, +11.8] higher |

## Per session, 4,392 steps (median of adults)

| agent | mean | lead over DQN (10.8) | lead over adults (12.1) |
|---|---|---|---|
| learned workers (BC + RL, map summary), hand-written manager | 14.7 | +4.0 [+3.2, +4.8] higher | +2.6 [+1.6, +3.7] higher |
| learned workers (scratch, map summary), hand-written manager | 14.0 | +3.2 [+1.8, +4.4] higher | +1.9 [+0.3, +3.3] higher |
| learned manager (RL only), hand-written workers | 15.9 | +5.1 [+4.6, +5.7] higher | +3.8 [+2.9, +4.7] higher |
| both hand-written (reference) | 16.0 | +5.2 [+4.8, +5.8] higher | +3.9 [+3.1, +4.8] higher |

## Per session, 1,906 steps (median of children)

| agent | mean | lead over DQN (10.2) | lead over children (9.2) |
|---|---|---|---|
| learned workers (BC + RL, map summary), hand-written manager | 14.1 | +3.9 [+3.0, +4.7] higher | +4.9 [+3.5, +6.3] higher |
| learned workers (scratch, map summary), hand-written manager | 12.7 | +2.5 [+1.5, +3.5] higher | +3.5 [+2.0, +5.1] higher |
| learned manager (RL only), hand-written workers | 15.5 | +5.3 [+4.7, +5.9] higher | +6.3 [+5.1, +7.6] higher |
| both hand-written (reference) | 15.9 | +5.7 [+5.3, +6.2] higher | +6.7 [+5.5, +8.0] higher |
