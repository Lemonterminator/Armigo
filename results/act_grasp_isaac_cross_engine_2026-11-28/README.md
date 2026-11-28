# Isaac cross-engine check: G0 drift protocol, first 60 G0 seeds (5100001–5100060)

The frozen G0 protocol (`scripts/vla/eval_g0_protocol.py`, drift cameras, vote localisation + drift alarm,
replan 50, perceived prior, fp32) was run on the Isaac bridge (Isaac Sim 6.2 / Lab 3.0, RTX rendering,
`--isaac-physics cpu`). It is compared per seed with the MuJoCo G0-200 runs on the same seeds. No perturbation
matrix was run.

    PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/vla/eval_g0_protocol.py --out F:/scratch/isaac-robust/drift-cpu \
      --seeds g0 --limit 60 --engine isaac --isaac-physics cpu --cameras drift scripted \
      B=C:/scratch/reverse-act/ablate/clean-lr1e-4/best r1=F:/scratch/grpo/r1/iter-0060 r2=F:/scratch/grpo/r2/iter-0040
    python cross_engine.py <out-dir> F:/scratch/isaac-robust/drift-cpu isaaccpu

## Lifted out of 60

| arm | MuJoCo | Isaac | Isaac failures | MuJoCo-only lifted | Isaac-only lifted | McNemar p |
|---|---|---|---|---|---|---|
| script | 59 | 59 | BRICK_NOT_FOUND 1 (5100020, same seed in both engines) | – | – | 1.0 |
| B (clean-lr1e-4) | 55 | 48 | no_clamp 8, BRICK_LOST 3, BRICK_NOT_FOUND 1 | 7 | 0 | 0.016 |
| r1 iter-60 | 56 | 53 | BRICK_LOST 4, no_clamp 2, BRICK_NOT_FOUND 1 | 4 | 1 | 0.375 |
| r2 iter-40 | 57 | 53 | BRICK_LOST 3, no_clamp 3, BRICK_NOT_FOUND 1 | 4 | 0 | 0.125 |

## Paired comparisons within Isaac (wins/losses against the reference, exact McNemar)

- Script vs ACT: script beats B 11–0 (p=0.001), r1 6–0 (p=0.031) and r2 6–0 (p=0.031). No ACT arm wins any seed against the script.
- r1 vs B: 6–1 (p=0.125). r2 vs B: 5–0 (p=0.063). r2 vs r1: 1–1.
- In MuJoCo on the same 60 seeds, none of these gaps is significant (script vs B 4–0, p=0.125).

## Prior and localisation error (xy, mm; 59 seeds where the brick was found)

- Grasp prior error: Isaac median 0.79 / p90 2.14 / max 5.46; MuJoCo median 0.62 / p90 2.49 / max 5.88.
- The prior is perceived by the scripted localiser, so all ACT arms share it.
- Isaac perception is about as accurate as MuJoCo's. The extra Isaac failures are grasp physics or policy transfer
  (no_clamp, BRICK_LOST), not localisation.

## CPU-PhysX validity

- The GPU-PhysX scripted arm (`F:/scratch/isaac-robust/drift`, 59/60) and the CPU-PhysX scripted arm have identical
  outcome codes on all 60 seeds, and the same number of grasp retries.
- 31/60 seeds also have identical grasp frame counts. The two physics backends are therefore close, not bit-identical.
- The ACT arms were run only on CPU PhysX.

`per_seed.csv` / `per_seed.json`: outcome per seed, arm and engine. `report.json`: every paired table.
