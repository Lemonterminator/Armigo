# Isaac with compliant contact on the 400 G0 seeds: scripted and r1 (2026-11-29)

Follow-up to `REPORT.md`. Same 400 seeds and protocol as `results/act_grasp_isaac_cross_engine_400_2026-11-28`
(5100001-200 `g0` + 7100001-200 `det200`, drift cameras, `--localise vote --drift-alarm --replan-interval 50`,
perceived prior, fp32, `--engine isaac --isaac-physics cpu`, r1 = `F:/scratch/grpo/r1/iter-0060`); the only change is
`ARMIGO_ISAAC_ALIGN='{"contact":{"stiffness":30000,"damping":300}}'` (the value fixed before the 60-seed batch, not tuned).
6 workers; run 2026-11-29 08:55-11:26 (`scripts/run400_contact.sh`). Rigid-contact and MuJoCo outcomes are the
2026-11-28 `per_seed.csv`, not re-run. B and r2 were not run. Tables: `tables400.md` (from `analyze400.py`); rows:
`runs400/`.

## Lifted out of 400

| arm | MuJoCo | Isaac rigid (11-28) | Isaac compliant |
|---|---|---|---|
| scripted | 395 | 383 | **395** |
| r1 it60 | 383 | 374 | **380** |

Paired per seed (A only = A lifts and B fails; exact two-sided McNemar):

| pair | A | B | A only | B only | p |
|---|---|---|---|---|---|
| script compliant vs script rigid | 395 | 383 | 12 | 0 | 0.0005 |
| r1 compliant vs r1 rigid | 380 | 374 | 8 | 2 | 0.11 |
| script compliant vs script MuJoCo | 395 | 395 | 1 | 1 | 1.0 |
| r1 compliant vs r1 MuJoCo | 380 | 383 | 5 | 8 | 0.58 |
| r1 vs script, Isaac compliant | 380 | 395 | 0 | 15 | 6e-5 |
| r1 vs script, Isaac rigid (11-28) | 374 | 383 | 9 | 18 | 0.12 |
| r1 vs script, MuJoCo (11-28) | 383 | 395 | 0 | 12 | 0.0005 |

Per seed set: g0 script 195 -> 198 (MuJoCo 197), r1 187 -> 189 (MuJoCo 192); det200 script 188 -> 197 (MuJoCo 198),
r1 187 -> 191 (MuJoCo 191).

## Reading

- **Scripted arm: the whole Isaac gap is gone.** 383 -> 395 with 12 seeds gained and none lost; compliant Isaac equals
  MuJoCo (395 = 395, 1 seed each way). The 11-28 gap of -12 was the contact model.
- **r1: most of the gap is gone, not all.** 374 -> 380 (8 gained, 2 lost, p = 0.11, not significant on its own);
  the remaining -3 against MuJoCo (5 vs 8 discordant, p = 0.58) is within seed noise. The 60-seed batch (34 -> 40 of 60,
  7 below MuJoCo) pointed the same way; its failure-enriched seed set overstated the residual gap.
- **r1 vs script does not depend on the engine.** r1 trails the script by 12 (MuJoCo), 15 (Isaac compliant) and 9 (Isaac
  rigid) seeds, with 0 seeds where r1 wins in the first two. The rigid-contact comparison (9 vs 18, p = 0.12) is the
  noisy one, because rigid impacts knock out seeds of both arms at random. Compliant contact makes Isaac agree with
  MuJoCo about the ranking.
- Remaining failures with compliant contact: script 5 (4 `BRICK_NOT_FOUND`, 1 `FAILED`); r1 20 (`BRICK_LOST` 10,
  `BRICK_NOT_FOUND` 4, `no_clamp` 6). Jaw peak force (396 of 400 trials have telemetry per arm): script median 13.5 /
  p90 18.3 / max 28.6 N, r1 15.2 / 19.2 / 24.6 N, i.e. the MuJoCo range (and below the real servo's 25-38 N bracket); the
  rigid default gave 53 / 76 / 90 N in the 60-seed batch.

## Consequence for earlier reports

The 11-28 engine gaps (script -12, r1 -9 of 400) are mostly a property of PhysX's default rigid contact. For a
cross-engine comparison use the compliant column; keep the rigid column as the pessimistic stress bound. Not covered:
B and r2 (not run), real-pad compliance (value derived from MuJoCo's `solref`, not measured), and r3: its compliant-contact
result does not exist yet (only its rigid Isaac run, in `F:/scratch/r3/isaac-rigid`), so there is no r3/r1/script
paired table here. `analyze400.py --r3 DIR...` adds r3 pairs against the compliant r1/script once those runs exist.
