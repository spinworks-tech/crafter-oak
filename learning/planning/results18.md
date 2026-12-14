## Over learned workers (scratch, #16)

| manager, 100k steps unless stated | mean | per seed | median [q1, q3] |
|---|---|---|---|
| PPO + imagined lives | 8.9 | 8.5 / 9.5 / 8.7 | 10 [8, 11] |
| PPO + extra updates on real data | 7.9 | 8.1 / 7.6 / 8.0 | 9 [5, 10] |
| PPO alone (this trainer) | 6.4 | 6.0 / 7.0 / 6.3 | 7 [4, 9] |
| PPO alone (#17 run) | 6.6 | 6.7 / 6.9 / 6.4 | 7 [5, 8] |
| PPO, 1M steps | 9.6 | 9.9 / 9.3 / 9.4 | 11 [8, 12] |
| greedy evaluation (not used for the verdict): imagine | 9.1 | 8.4 / 10.5 / 8.4 | 10 [8, 11] |
| greedy evaluation (not used for the verdict): extra | 8.5 | 8.7 / 9.0 / 7.9 | 9 [7, 10] |
| greedy evaluation (not used for the verdict): off | 3.8 | 2.6 / 4.4 / 4.5 | 4 [3, 5] |

- imagined lives minus PPO alone: +2.5 [+1.3, +3.6]; every seed above: yes. **Imagination learns faster: yes.**
- imagined lives minus extra real updates: +1.0 [-0.1, +2.2]; every seed above: yes. **The model is what helps: no.**
- imagined lives at 100k minus PPO at 1M: -0.7 [-1.8, +0.5]; every seed above: no. **Matches PPO at 1M in a tenth of the steps: yes.**
- extra real updates minus PPO alone (not in the rules): +1.4 [+0.4, +2.5]; every seed above: yes.

## Over hand-written workers (#8)

| manager, 100k steps unless stated | mean | per seed | median [q1, q3] |
|---|---|---|---|
| PPO + imagined lives | 12.5 | 13.2 / 11.6 / 12.9 | 14 [13, 15] |
| PPO + extra updates on real data | 11.0 | 10.8 / 11.3 / 10.8 | 12 [9, 14] |
| PPO alone (this trainer) | 9.7 | 9.3 / 10.1 / 9.7 | 11 [8, 12] |
| PPO alone (#17 run) | 10.2 | 10.1 / 10.8 / 9.9 | 11 [9, 12] |
| PPO, 1M steps | 13.7 | 14.2 / 13.8 / 13.2 | 15 [14, 15] |
| greedy evaluation (not used for the verdict): imagine | 12.9 | 13.8 / 12.1 / 12.7 | 14 [13, 15] |
| greedy evaluation (not used for the verdict): extra | 9.5 | 8.9 / 10.1 / 9.7 | 10 [8, 11] |
| greedy evaluation (not used for the verdict): off | 2.8 | 1.0 / 1.8 / 5.6 | 1 [1, 5] |

- imagined lives minus PPO alone: +2.9 [+1.3, +4.3]; every seed above: yes. **Imagination learns faster: yes.**
- imagined lives minus extra real updates: +1.6 [-0.0, +3.1]; every seed above: yes. **The model is what helps: no.**
- imagined lives at 100k minus PPO at 1M: -1.2 [-2.7, +0.2]; every seed above: no. **Matches PPO at 1M in a tenth of the steps: yes.**
- extra real updates minus PPO alone (not in the rules): +1.3 [+0.0, +2.6]; every seed above: yes.

## Training curves (mean training score of the 3 seeds)

| workers | arm | 20k | 40k | 60k | 80k | 100k |
|---|---|---|---|---|---|---|
| scratch | imagine | 3.4 | 6.9 | 7.9 | 8.5 | 8.9 |
| scratch | extra | 3.1 | 4.4 | 5.8 | 6.5 | 7.4 |
| scratch | off | 2.8 | 2.9 | 3.6 | 5.3 | 6.1 |
| scripted | imagine | 4.5 | 9.1 | 11.5 | 12.3 | 12.8 |
| scripted | extra | 4.0 | 6.7 | 8.4 | 9.6 | 10.8 |
| scripted | off | 3.6 | 4.6 | 7.0 | 8.7 | 9.8 |
