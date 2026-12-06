# M3 sealed result (8100001-8100400, 2026-11-29/30)

Freeze: FREEZE.md (fc6e6c4). Runner scripts/vla/final_m3.py, analysis scripts/vla/final_stats.py (preregistered),
scripts/vla/final_sensitivity.py (post hoc, user request). Raw: F:/scratch/speedacc/final/{mujoco,isaac-soft,isaac-rigid}.
Infrastructure: the first Isaac soft attempt hung in the bridge handshake (3 of 6 workers) and was aborted with no rows
written (isaac-soft_aborted_bridgehang); rerun after a start watchdog (eb3641b, d009286). No trial crashed.

Candidate = r1 ACT first grasp everywhere + one scripted retry. Baseline = open 0.80× script + one scripted retry.

## First stable hand-off /400 (primary), candidate − script, Newcombe 95 %

| engine | static | bias | shift |
|---|---|---|---|
| MuJoCo | 386/394, −2.0 [−4.1, −0.2] | 385/319, +16.5 [+12.3, +20.9] | 384/316, +17.0 [+12.6, +21.5] |
| Isaac soft | 378/393, −3.8 [−6.1, −1.9] | 376/361, +3.8 [+0.4, +7.3] | 375/378, −0.8 [−3.9, +2.4] |
| Isaac rigid (stress) | 377/387, −2.5 [−5.1, −0.1] | 371/305, +16.5 [+12.1, +21.0] | 373/319, +13.5 [+8.9, +18.2] |

## First grasp + one scripted retry /400 (secondary)

| engine | static | bias | shift |
|---|---|---|---|
| MuJoCo | 396/396 | 395/352 | 394/337 |
| Isaac soft | 392/394 | 391/376 | 392/387 |
| Isaac rigid | 392/390 | 392/378 | 392/383 |

Time: candidate / script median first hand-off ratio 1.09-1.14 everywhere (upper bounds 1.12-1.14): no speed claim.

## Answers

1. Static grasp: the script. r1 fails the −2 pt non-inferiority on the first grasp in every engine and is ~13 % slower;
   with the retry both reach 390-396.
2. Perturbations: bias → ACT (lower bound > 0 in both main engines and the rigid stress test: cross-engine).
   Shift → ACT in MuJoCo and rigid Isaac, not in soft Isaac (tie): not cross-engine. Recovery after a failed grasp:
   scripted (recovery pairing, ACT − script −2.4 [−6.4, +1.5]).
3. Deployment: the perturbation is not observable at run time, so the choice is the whole policy. r1 + scripted retry
   reaches 391-396/400 in every engine and condition; script + retry 337-396. Price: 2-4 pts more first-grasp
   failures on static layouts (each costs a ~52 s retry) and ~13 % slower first grasps. Real-robot rates are not
   inferred from these simulations.

Post hoc (sensitivity_posthoc.json): dropping the 4-5 layouts that failed perception before any grasp and counting
bricks held below 48 mm changes 0-3 trials per cell in MuJoCo and soft Isaac (soft-Isaac bias first grasp moves to [−0.1, +6.8]); in rigid Isaac the script's overall bias rises 378 → 388 (candidate − script +1.0 [−0.6, +2.9], no longer > 0). The first-grasp conclusions do not change.
Soft-Isaac artefact: 19 scripted failed closes eject the brick 0.4-0.5 m (one off the table), so no retry can find it.
