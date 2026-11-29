# Recovery pairing (2026-11-29): scripted vs ACT retry after a failed scripted first grasp

Command (5090 renderer, calib cache, 14 workers, ~40 min):

    PYTHONPATH=src ARMIGO_CALIB_CACHE=F:/scratch/calib_cache python scripts/vla/recovery_pairs.py \
        --seed0 9730001 --n 400 --conditions static,bias,shift --workers 14 --out F:/scratch/speedacc/recovery
    python scripts/vla/recovery_stats.py F:/scratch/speedacc/recovery results/act_grasp_speedacc_2026-11-29/recovery

Preregistration: PREREG.md (79a0bf1). Files: stats.json, per_failure.csv (one row per failure and bias mode).
Smoke: restoring the post-failure snapshot reproduces the scripted retry exactly (`--check`).

## Results (layouts 9730001-9730400; 3 prefix BRICK_NOT_FOUND per condition)

| condition | first OK /400 | failures (undetected) | brick tipped ~90° after the failure | script retry OK | ACT retry OK | overall script / ACT |
|---|---:|---:|---:|---:|---:|---:|
| static | 390 | 7 (4) | 1 | 2 | 2 | 392 / 392 |
| bias fresh | 315 | 82 (2) | 57 | 29 | 26 | 344 / 341 |
| bias persist | 315 | 82 (2) | 57 | 23 | 28 | 338 / 343 |
| shift | 320 | 77 (6) | 54 | 22 | 21 | 342 / 341 |

Primary (pooled static + bias fresh + shift, n=166 failures): ACT − script −2.4 pts, 95 % Newcombe [−6.4, +1.5],
McNemar p=0.34 (ACT-only 3, script-only 7). By the preregistered rule the interval contains 0, so the retry stays
scripted. Bias persist (secondary): ACT +6.1 pts [−2.1, +14.2], p=0.23 (8:3), driven by the flat-brick cases (22 vs 18 /23).

Split by the brick state after the first failure:

| | flat: script / ACT | tipped: script / ACT |
|---|---:|---:|
| bias fresh | 22 / 22 of 23 | 7 / 4 of 57 |
| bias persist | 18 / 22 of 23 | 5 / 6 of 57 |
| shift | 17 / 15 of 18 | 5 / 6 of 53 |

Recovery time (failure to stable hand-off, both OK): median ~1570 frames (52 s) script, ~1586 (53 s) ACT; dominated by
the move to rest and the 8-view ring re-localisation, not by the grasp. No ACT policy-fault fallbacks.

## Conclusion

- About 74 % of the scripted first-grasp failures under bias / shift (111 of 151 detected) knock the brick onto its
  side; neither retry recovers a tipped brick (10-12 %). On a flat brick both retries rescue ~90 %.
- The retry gives back only 22-29 of the ~80 failures per condition: recovery cannot close the gap to a better first
  grasp (dev confirm: r1 194/200 bias, 193/200 shift vs open 165 / 162). The value of ACT is in not failing first.
- Retry: keep it scripted (no measurable ACT gain, no GPU, slightly faster). The tipped-brick case is a separate
  skill (right the brick) if recovery matters.
