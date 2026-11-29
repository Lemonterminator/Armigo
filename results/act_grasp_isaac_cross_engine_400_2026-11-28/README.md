# Isaac cross-engine check on the 400 G0 seeds (2026-11-28)

The frozen G0 protocol (drift cameras, `--localise vote --drift-alarm`, replan 50, perceived prior, fp32) was run on
the Isaac bridge (Isaac Sim 6.2 / Lab 3.0, RTX rendering, CPU PhysX). It used the same 400 seeds as the MuJoCo
table in `results/act_grasp_g0_per_seed_2026-11-28`: G0 5100001–5100200 and det200 7100001–7100200.

Raw runs:
- `F:/scratch/isaac-robust/drift-cpu`: seeds 5100001–060 (the earlier 60-seed run, reused).
- `F:/scratch/isaac-robust/drift-cpu-rest`: seeds 5100061–200.
- `F:/scratch/isaac-robust/drift-cpu-det200`: seeds 7100001–200.
- Runner: `F:/scratch/isaac-robust/run400.sh`.

No perturbation matrix was run, and there was no training in Isaac.

    python cross_engine.py <out> F:/scratch/isaac-robust/drift-cpu F:/scratch/isaac-robust/drift-cpu-rest F:/scratch/isaac-robust/drift-cpu-det200

## Lifted out of 400

| arm | MuJoCo | Isaac | G0 / det200 in Isaac | Isaac failures | MuJoCo-only / Isaac-only lifted | McNemar p |
|---|---|---|---|---|---|---|
| script | 395 | 383 | 195 / 188 | no_clamp 6, BRICK_LOST 4, NOT_FOUND 4, unlabelled 3 | 13 / 1 | 0.002 |
| B | 365 | 337 | 170 / 167 | no_clamp 37, BRICK_LOST 20, NOT_FOUND 4, budget 1, other 1 | 38 / 10 | <0.001 |
| r1 it60 | 383 | 374 | 187 / 187 | BRICK_LOST 12, no_clamp 8, NOT_FOUND 4, budget 1, other 1 | 13 / 4 | 0.049 |
| r2 it40 | 379 | 360 | 177 / 183 | BRICK_LOST 19, no_clamp 16, NOT_FOUND 4, budget 1 | 21 / 2 | <0.001 |

"Unlabelled" means not lifted with no abort code; these are large localisation errors.

## Paired within Isaac (wins–losses of the row arm against the reference, exact McNemar)

| comparison | Isaac | MuJoCo (same seeds) |
|---|---|---|
| B vs script | 7–53, p<1e-9 | 0–30, p<1e-8 |
| r1 vs script | 9–18, p=0.12 | 0–12, p=0.0005 |
| r2 vs script | 8–31, p=0.0003 | 0–16, p<1e-4 |
| r1 vs B | 41–4, p<1e-7 | 22–4, p=0.0005 |
| r2 vs B | 30–7, p=0.0002 | 16–2, p=0.001 |
| r2 vs r1 | 6–20, p=0.009 | 5–9, p=0.42 |

- r1 holds up best across the engine change: it drops 383→374, while r2 drops 379→360 and B drops 365→337.
- In Isaac, r1 is significantly better than r2. In MuJoCo the two are tied.
- The script also loses 12 seeds in Isaac. That narrows the script–r1 gap to 9–18, which is not significant.

## Perception

The scripted localiser is shared by all arms.
- Brick localisation error (xy, mm): Isaac median 0.79 / p90 2.55; MuJoCo median 0.43 / p90 1.71.
- Grasp-prior error: Isaac median 0.92 / p90 2.75; MuJoCo median 0.57 / p90 2.23.
- Seeds with a localisation error above 5 mm: 17 in Isaac and 18 in MuJoCo, almost the same seeds (drift cases).
  Isaac turns more of them into failures: 5 script failures, against 2 in MuJoCo.

## Why ACT fails in Isaac where the script lifts: contact physics, not close timing

The failure analysis uses `fail_traces.py`, `blocked.py` and the telemetry reruns.

Close timing is not the difference:
- The ACT policy closes at the same frame in both engines (median close frame within 1–2 frames).
- Its joint command at close differs from the MuJoCo run by a median of 0.016 rad.
- The arm tracks the command as well as in MuJoCo, except in the blocked cases below.

The telemetry reruns use `rerun_tel.py` to save brick pose, TCP and jaw forces per frame
(`F:/scratch/isaac-robust/tel`). All 14 reruns reproduced their original outcomes.

| case | what happens in Isaac | same case in MuJoCo |
|---|---|---|
| B 5100017 (no_clamp) | During the descent with the gripper open, one jaw touches the brick edge at TCP z ≈ 17 mm with the TCP 4 mm off-centre. The contact force is 31 N on one jaw and the brick is shoved 40 mm sideways. The jaws then close on nothing. | The same touch gives 0.6 N and moves the brick 4.5 mm. It is grasped (7.2 N per jaw) and lifted. |
| B 5100014 (no_clamp, "blocked") | A jaw lands on the brick 18 mm above grasp height (TCP 6 mm off-centre). It is held there by 35–45 N (shoulder_lift stays 0.10 rad short of its command) and pushes the brick 12 mm, then closes high and misses. | Lifted. |
| r1 5100050 (BRICK_LOST) | The TCP is 9.5 mm off-centre at close. Closing drags the brick 9 mm (a 209 N pinch spike), giving an off-centre grip; one jaw loses contact during the lift. | Lifted. |
| script 7100044 (no_clamp) | The TCP is centred within 2 mm. During closing, an 84 N one-sided pinch squeezes the brick out by 24 mm; two retries fail the same way. | Lifted, with symmetric 7.2 N jaw forces. |

- ACT's approach is 3–10 mm off-centre in xy, against ≤2 mm for the script. MuJoCo's soft contacts forgive that:
  small forces and the brick slides back between the jaws. PhysX contacts are stiff: a grazing jaw contact produces
  tens of newtons and ejects the brick.
- Blocked descent (shoulder_lift ≥0.05 rad short of its command at close) happened in 31/1188 Isaac ACT trials
  (3 lifted). On the same trials in MuJoCo it happened 3/1188 times, all on det200.
- The script's 6 Isaac no_clamp failures with good localisation are the squeeze-out case.

## GPU vs CPU PhysX

Run: `F:/scratch/isaac-robust/gpu-check-r1`, 3 workers, about 45 min for 20 trials.

- r1 iter-60 on seeds 5100001–5100020, GPU PhysX vs CPU PhysX: identical outcome codes on 20/20 seeds (18 lifted on
  each) and identical grasp frame counts on 13/20.
- The scripted arm gave the same kind of result earlier: identical outcomes on 60/60 seeds and identical frame
  counts on 31/60.
- CPU PhysX is therefore close to GPU PhysX, but not bit-identical, for both the script and ACT.
