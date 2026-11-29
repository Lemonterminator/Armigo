# M2a: frozen r1 under perception bias and descent shift (60 fresh layouts 9700001–9700060, MuJoCo)

2026-11-29, branch `claude/project-thread-8sx69j` (code at 8a4c526). Success = stable hand-off `handoff-v1` (see
../m0/README.md), public executor, budget 300 frames. Model r1 = `F:/scratch/grpo/r1/iter-0060` unchanged.

Conditions (`agent/grasp_perturb.py`, plan seeded per layout with `[seed, 20261129]`, same for every arm):
- **static**: none.
- **bias**: after the grasp's own perception, `brick_est` gets a shared 6–8 mm offset plus a signed 4° yaw (every arm
  starts from the same wrong estimate).
- **shift**: the brick is teleported 6–8 mm when the TCP is 40 mm above the brick top during the grasp segment.

Arms: `open` = M0's fastest qualified open-loop script (approach 0.80×); `w2s` = wrist look-then-move script
(silhouette segmenter, hover fix then descend); `w2a` = wrist servo during descent (3-frame latency);
`live` = r1 with live wrist images; `frozen` = r1 with the wrist image frozen from grasp start; `frozen_approach` =
wrist frozen at grasp start (static/bias) or at the shift (shift), live again after the first close command; `-nr10` =
the ACT arms with replan every 10 frames within 5 cm of the brick top (otherwise 50).

## Commands

```
bash F:/scratch/speedacc/run_m2a.sh      # ACT arms (8 + 12 student workers) + first scripted attempt
# scripted arms re-run after the lab segmenter gave BAD_FOOTPRINT on 3/4 smoke seeds:
PYTHONPATH=src OMP_NUM_THREADS=1 .venv/Scripts/python scripts/vla/m2a_perturb.py --seed0 9700001 --n 60 \
  --out F:/scratch/speedacc/m2a60 --open-scale 0.80 --executor public --workers 4 --arms open,w2s,w2a \
  --wrist-segmenter silhouette
python scripts/vla/analyze_m2a.py F:/scratch/speedacc/m2a60 --out results/act_grasp_speedacc_2026-11-29/m2a
python scripts/vla/plot_m2a_tracks.py F:/scratch/speedacc/m2a60 results/.../m2a/shift_tracks.png 9700004 9700010 9700002
```

Raw rollouts `F:/scratch/speedacc/m2a60/<condition>/<arm>/case-<seed>/`; aborted lab-segmenter run kept at
`F:/scratch/speedacc/m2a60_aborted_static_open_lab`. Per-layout table: `per_layout.csv`; per-trial shift moments:
`moments.csv`; everything else: `summary.json`.

## Results (stable hand-offs / 60, median hand-off frame of successes)

| arm | static | bias | shift |
|---|---|---|---|
| open 0.80× | 59 / 132 | 44 / 130.5 | 47 / 132 |
| w2s | 57 / 186 | 54 / 186 | 46 / 186 |
| w2a | 59 / 202 | 58 / 202 | 52 / 202 |
| **r1 live** | 57 / 144 | **59** / 144 | **55** / 145 |
| r1 live-nr10 | 57 / 142 | 58 / 142 | 55 / 143 |
| r1 frozen | 0 | 0 | 0 |
| r1 frozen_approach | 6 | 6 | 56 / 145 |
| r1 frozen_approach-nr10 | 0 | 0 | 0 |

Paired (exact McNemar, wins∶losses):

| | static | bias | shift |
|---|---|---|---|
| r1 live vs open | 1∶3 (p 0.63) | **15∶0 (p 6e-5)** | **13∶5 (p 0.10)** |
| r1 live vs w2a | 1∶3, −56 frames | 2∶1, −52 frames | 7∶4 (p 0.55), −57 frames |
| r1 live vs w2s | 3∶3, −41 frames | 5∶0 (p 0.06), −36 | 13∶4 (p 0.049), −41 |

Failure types: open bias/shift failures are almost all `no_clamp` (14/16, 11/13): the jaws close beside the brick.
r1 live: static 9700002 / 06 / 07, bias 9700006, shift 9700002 / 06 / 07 / 36 / 52.

## The four moments in the shift trials (`moments.csv`, medians over 60)

| arm | new image seen (frames after shift) | action from it before contact | TCP moved along shift, shift → close (mm) | brick pushed before close (mm) |
|---|---|---|---|---|
| open | never | 0/60 | 0.04 | 0 |
| w2s | 18 | 57/60 | −0.03 | 0 |
| w2a | 19 | 58/60 | −0.16 | 0 |
| r1 live | **4.5** | **59/60** | **1.2** | 0 |
| r1 live-nr10 | 7 | 59/60 | 2.6 | 0 |
| r1 frozen_approach | never (until close) | 0/60 | 0.28 | 0 |

(The shift itself is 6–8 mm. The wrist scripts' fix lands while they hover/servo, and their TCP ends roughly where the
shifted brick is via a re-descend that the shift-to-close window does not capture cleanly; their timing column is the
meaningful one.)

Reading:
1. **Timing is not the bottleneck.** r1 sees the moved brick 4.5 frames after the shift and acts on it before contact
   in 59/60 trials; replanning every 10 frames near the table changes nothing (55 → 55 in shift, 59 → 58 in bias).
2. **The image is timely but the motion barely follows.** In the ~20 frames before the close, r1 moves only 1.2 mm of
   the ~7 mm along the shift (nr10: 2.6 mm). `frozen_approach`, which never sees the shift before closing, succeeds as
   often (56 vs 55, 1∶0). So r1's shift advantage over the open script comes from tolerance in the close (live images
   after the close command; frozen r1 from grasp start never clamps), not from correcting the approach.
   Representative trajectories (`shift_tracks.png`, jaw minus brick along the shift): 9700004 and 9700010 (open fails
   with no clamp; live and frozen_approach both stay ~6–10 mm off until the close and still clamp), 9700002 (r1
   BRICK_LOST in all ACT arms, open and w2s succeed).
3. **No grazing evidence.** The brick is not pushed before the close in any arm (median 0 mm), so the M1 geometry
   branch (direction right, jaws graze) does not apply.
4. **Bias is a clear frozen-r1 strength**: +15∶0 against the open script, as reliable as the wrist servo (58) and
   ~55 frames faster than any wrist script. This needs no training; per the plan it must first be replicated on the
   independent dev confirmation set.
5. r1 depends on live wrist images throughout: frozen from grasp start, 0/60 in every condition; frozen until close,
   6/60 static. In static it is still 2 behind the open script (1∶3, 12 frames slower), consistent with M0.

## Decision

- Rule "image or action too late for contact → fix execution timing": **not met** (new image before contact 59/60; nr10
  no gain). Stop timing work.
- Rule "image timely but action keeps the old direction → corrective demos": **met** for shift (1.2 of ~7 mm). Next:
  **M2b** corrective demos from shift states (training seeds 9720001+), compared against frozen r1 on fresh layouts.
- Rule "direction right but jaws graze → M1 geometry": **not met** (no push, no graze signature).
- Bias: confirm live r1 vs open 0.80× vs w2a on dev confirmation seeds 9710001–9710200 with this analysis frozen,
  before any training claim.
- Final seeds 8100001–8100400 stay closed.
