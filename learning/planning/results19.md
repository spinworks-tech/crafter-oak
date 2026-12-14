## Over hand-written workers (#8)

| manager, 100k steps, seeds 3-12 | mean | per seed | median [q1, q3] |
|---|---|---|---|
| PPO + imagined lives | 13.2 | 13.1 / 13.8 / 13.4 / 11.7 / 13.6 / 12.8 / 13.8 / 12.9 / 13.3 / 13.3 | 14 [13, 15] |
| PPO + extra updates on real data | 10.8 | 12.2 / 12.2 / 10.2 / 9.1 / 10.7 / 10.4 / 11.4 / 11.1 / 11.1 / 9.4 | 12 [9, 14] |

- imagined lives minus extra real updates, new seeds: +2.4 [+1.4, +3.4]; 10 of 10 seeds above the control's mean. **The model is what helps: yes.**
- pooled with seeds 0-2 of #18 (13 seeds, not used for the verdict): +2.2 [+1.3, +3.1].

## Over learned workers (scratch, #16)

| manager, 100k steps, seeds 3-12 | mean | per seed | median [q1, q3] |
|---|---|---|---|
| PPO + imagined lives | 8.9 | 9.0 / 8.6 / 8.8 / 9.4 / 9.1 / 8.4 / 9.6 / 8.5 / 7.6 / 10.4 | 10 [8, 11] |
| PPO + extra updates on real data | 7.5 | 7.6 / 8.1 / 6.8 / 7.5 / 7.2 / 7.5 / 7.8 / 7.0 / 7.1 / 7.9 | 8 [6, 10] |

- imagined lives minus extra real updates, new seeds: +1.5 [+0.7, +2.2]; 10 of 10 seeds above the control's mean. **The model is what helps: yes.**
- pooled with seeds 0-2 of #18 (13 seeds, not used for the verdict): +1.4 [+0.7, +2.0].

