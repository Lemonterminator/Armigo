# Dev confirmation of the M2a frozen-r1 advantages (9710001–9710200, MuJoCo, RTX 5090 rendering)

Pre-registration: `PREREG.md` (commit 1b1d5d5, before any run on these layouts). Code at b6bc7e6 (the only change
after the pre-registration commit is the opt-in calibration cache, bit-identical results). Runner `run_confirm.sh`;
the scripted arms were restarted with `ARMIGO_CALIB_CACHE=F:/scratch/calib_cache` (command in
`F:/scratch/speedacc/confirm200/logs/commands.txt`). An earlier partial run rendered on the AMD iGPU was discarded
before completion (`F:/scratch/speedacc/confirm200_aborted_igpu`).

```
python scripts/vla/analyze_m2a.py F:/scratch/speedacc/confirm200 --out results/act_grasp_speedacc_2026-11-29/confirm
python scripts/vla/confirm_stats.py results/act_grasp_speedacc_2026-11-29/confirm/per_layout.csv
```

## Stable hand-offs / 200 (median frame of successes)

| arm | static | bias | shift |
|---|---|---|---|
| open 0.80× script | 195 / 132 | 165 / 132 | 162 / 131 |
| w2a wrist servo | 190 / 198 | 183 / 200 | 169 / 199 |
| r1 live | 195 / 145 | **194** / 145 | **193** / 145 |
| r1 frozen_approach | — | — | 193 / 146 |

## Paired tests (`stats.json`; Newcombe 95 % interval of the success difference, exact McNemar, time ratio on common successes with layout bootstrap)

| comparison | wins∶losses | difference (points) | p | time ratio |
|---|---|---|---|---|
| **bias, r1 vs open (primary)** | 33∶4 | **+14.5 [+8.8, +20.5]** | 1.1e-6 | 1.12 [1.09, 1.14] |
| shift, r1 vs open | 36∶5 | +15.5 [+9.5, +21.7] | 7.8e-7 | 1.14 |
| bias, r1 vs w2a | 16∶5 | +5.5 [+0.9, +10.5] | 0.027 | **0.73** [0.73, 0.74] |
| shift, r1 vs w2a | 30∶6 | +12.0 [+6.4, +17.9] | 7e-5 | **0.73** |
| static, r1 vs open | 4∶4 | 0.0 [−3.4, +3.4] | 1 | 1.14 |
| static, r1 vs w2a | 9∶4 | +2.5 [−1.4, +6.7] | 0.27 | 0.74 |
| shift, frozen_approach vs live | 2∶2 | 0.0 [−2.8, +2.8] | 1 | 1.01 |

## Reading

- **Primary hypothesis confirmed**: under a shared 6–8 mm / 4° perception bias, frozen r1 succeeds 14.5 points more
  often than the fastest open-loop script, at 12 % more time.
- r1 also beats the asynchronous wrist-servo script (the main closed-loop competitor) in success under bias and
  shift and is 27 % faster on common successes; the M2a ranking (w2a ≈ r1 under bias) does not hold at n = 200.
- Static: r1 ties the open script in success and is 14 % slower → static grasps stay scripted.
- Shift: `frozen_approach` (no wrist update between the shift and the close command) equals live r1 again: r1's
  shift advantage comes from the close phase, not from correcting the approach (M2a mechanism replicated).
