# RL round 2026-11-30: failure-pool PPO vs GRPO control (MuJoCo) — dev result

Plan: docs/vla/ACT_GRASP_RL_PPO_PLAN_2026-11-30.md. Start r1 (F:/scratch/grpo/r1/iter-0060). Training
`run_train.sh` (F:/scratch/grpo/rl-ppo: 60 iterations, 4384 episodes; rl-grpo: 52 iterations, 3880 episodes).
Dev evaluation `run_dev_eval.sh` on the reserved block 9740001-9740400, M3 runner (MuJoCo, public executor, vote +
drift alarm, one scripted retry), `scripts/vla/rl_dev_compare.py` -> dev/compare.json; per-arm M3 stats in dev/<arm>/.

## First stable hand-off /400 (overall with one scripted retry), median hand-off frames

| condition | r1 | PPO | GRPO | script (open 0.80x) |
|---|---|---|---|---|
| static | 378 (395), 144 | 378 (394), 144 | 381 (396), 143 | 397 (398), 126 |
| bias | 381 (393), 145 | 379 (394), 144 | 381 (395), 143 | 313 (342), 132 |
| shift | 377 (395), 145 | 377 (393), 144 | 377 (393), 143 | 323 (348), 126 |

Paired vs r1, first stable hand-off: PPO 0.0 / -0.5 / 0.0 pts (95 % CIs within about ±2 pts), GRPO +0.75 / 0.0 / 0.0;
time ratio PPO 1.00, GRPO 0.986. Script vs r1: static +4.75 pts [2.6, 7.4], bias -17.0, shift -13.5; 0.87x time.

## Reading

- Null result: neither RL arm changes success or time on fresh layouts; PPO = GRPO = r1 within noise.
- The policy barely moved: mean |P(mu - mu_ref)| 0.004-0.006 rad (~0.3 deg) at the end, KL to r1 ~1.3 (similar to
  r1's own run); 4-10 of 400 layouts change outcome per condition, in both directions.
- The deterministic check (96 det-eval seeds) 0.927 -> 0.948 / 0.938 was noise.
- r1's misses on this block are mostly BRICK_LOST after the clamp (11-15 per condition), then no_clamp (4-7) and 3
  prefix BRICK_NOT_FOUND; few tipped (2-3). Static gap to the script here is larger than in M3 (-4.75 vs -2.0 pts).
- The value head did not generalise across batches (explained variance below 0 on new batches after the warm-up),
  so PPO's advantages were close to Monte Carlo returns minus a noisy baseline.
