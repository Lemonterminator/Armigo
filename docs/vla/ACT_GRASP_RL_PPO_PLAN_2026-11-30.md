# ACT grasp RL round: failure-pool PPO (2026-11-30)

Agreed with the user 2026-11-30 after the M3 sealed result (results/act_grasp_speedacc_2026-11-29/final/README.md).
Start: r1 (F:/scratch/grpo/r1/iter-0060). Engine: MuJoCo only (nominal contact; contact DR is a later, separate arm).

## Goal

Fix what M3 showed: r1 loses 2-4 pts to the script on static first grasps, is ~13 % slower, and its failures under
perturbation should stay recoverable (brick flat) rather than tipped.

## Layouts

- Never the sealed 8100001-8100400 (used) and no reserved range (vla/eval_seeds.py).
- Failure pool: run r1 on fresh training layouts 9724001-9729999 (after the M2b demo seeds; 9730001+ is reserved) under
  static / bias / shift; seeds where r1 failed or was mixed seed the pool; the driver oversamples the pool and keeps
  drawing fresh seeds.
- Condition mix per episode: static 40 %, bias 30 %, shift 30 % (agent/grasp_perturb.plan_for, same rules as M3).

## Reward (episode level, one value per grasp attempt)

- Success = handoff-v1 stable hand-off (the evaluation criterion, not the legacy `lifted`):
  R = exp(−k·T) − c_center, T = frames from the grasp start to the hand-off,
  k = ln(4/3) / 144 ≈ 0.0020 / frame (R = 0.75 at r1's current median 144 frames; script median 126 → 0.78;
  budget 300 → 0.55).
  c_center = 0.2 · clip((eff_offset_mm − 2) / (8 − 2), 0, 1) at the first close (agent/grasp_probe).
  Minimum success reward 0.35.
- Failures, graded by recoverability (recovery pairing: flat bricks are rescued ~90 %, tipped ~10 %):
  - clean failure (brick flat, tilt ≤ 10°, moved ≤ 20 mm from its pre-grasp position): 0
  - tipped or pushed (tilt > 10° or moved > 20 mm): −0.3
  - false hold (the controller reports held, truth: not held): −0.5 (no retry is triggered)
- BRICK_NOT_FOUND / infrastructure: dropped (invalid).

## Algorithm

- Main: PPO with a value head and GAE over chunk decisions (replan 50 → 3-4 decisions per grasp), PPO-clip + KL to r1,
  as the existing learner. The terminal reward goes to the last decision; γ = 1, λ = 0.95.
- Control: GRPO (existing driver, group-relative advantages) with the same reward, same start, same episode budget.
- Later (not this round): contact-DR arm; success-only reward control.

## Evaluation

- Development: a new reserved block (9740001-9740400), r1 vs PPO vs GRPO vs script, static / bias / shift, M3 runner
  (scripts/vla/final_m3.py) and stats; first stable hand-off, time ratio, overall with one scripted retry.
- Then freeze and one sealed run on 8100401-8100800 (MuJoCo + Isaac soft + rigid), same analysis as M3.
