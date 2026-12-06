# M2b: corrective shift demonstrations + light BC from r1 (MuJoCo, RTX 5090)

Code at b6bc7e6. Demos `scripts/vla/m2b_shift_demos.py` on training layouts 9720001+ (`run_demos.sh`):
- **shift** (treatment): 200 layouts × {+, −} shift direction; the brick moves 6–8 mm when the gripper is 40 mm above
  it, the expert re-plans from the moved brick 3 frames later with a min-jerk joint blend (no velocity jump,
  median 29 blend frames). 386/400 kept (5 no candidate, 6 no clear candidate, 3 pushed brick).
- **static** (matched control): layouts 9720001–9720400, same start sampler, no shift. 390/400 kept.

Each set was exported and merged with the original 985-episode reverse-demo training set, and r1
(`F:/scratch/grpo/r1/iter-0060`) was fine-tuned on each with the same recipe and budget (`run_m2b.sh`: lr 1e-5,
3000 steps, batch 16, clean grasp prior, seed 42; last checkpoint used, as pre-set). Validation MAE on the original
val set 0.0130 rad (shift arm). Evaluation: M2a layouts 9700001–9700060, live wrist, public executor, three
conditions; r1 re-run on the same RTX 5090 renderer as the baseline (its iGPU M2a numbers were 57/59/55).

## Stable hand-offs / 60

| arm | static | bias | shift |
|---|---:|---:|---:|
| r1 (baseline) | 57 | 59 | 56 |
| BC + shift demos | 55 | 57 | 51 |
| BC + matched static demos | 54 | 55 | 46 |

Paired: shift-demo arm vs control 2∶1 / 2∶0 / 6∶1 (pooled 10∶2, exact McNemar p = 0.04). Both BC arms vs r1:
static 0∶2 and 0∶3, bias 1∶3 and 1∶5, shift 0∶5 and 0∶10.

Shift moments (median): TCP motion along the shift between the shift and the close command r1 1.1 mm, shift-demo arm
1.3 mm, control 1.3 mm (of ~7 mm); new image acted on 3–5 frames after the shift in all arms.

## Reading

- The corrective data is better than the same amount of plain data (10∶2), but **both BC fine-tunes are worse than
  r1**: light BC on demonstrations erodes what GRPO added (the same direction as B → r1 in the earlier round).
- The approach correction itself was **not learned**: TCP motion along the shift is unchanged (1.3 vs 1.1 mm).
- So M2b as BC does not produce a candidate. Per the plan the next training step would be ~20 GRPO rounds with the
  perturbations in the rollouts and a same-start, same-budget control; frozen r1 already beats every scripted arm
  under bias and shift (dev confirmation), so that training is optional.
