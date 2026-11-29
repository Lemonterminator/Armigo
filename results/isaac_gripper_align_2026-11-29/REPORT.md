# Isaac gripper drive vs the real SO-101 servo, and why Isaac is "stricter" (2026-11-29)

Question from the 400-seed cross-engine check (`results/act_grasp_isaac_cross_engine_400_2026-11-28`): every arm loses
seeds in Isaac, and a scripted grasp centred within 2 mm still shows an 84 N one-sided pinch. The suspicion was that the
Isaac gripper drive has a larger force limit or stiffness than the real STS3215 servo.

## Answer in four lines

1. **The Isaac gripper drive is not misconfigured.** Isaac and MuJoCo read the same `physics_params.json`: stiffness
   30 N·m/rad, damping 2.5, torque limit 0.55 N·m, armature 0.015. The limit is enforced: the holding force per jaw
   follows it linearly (0.48 → 7.4 N, 0.55 → 8.4 N, 0.96 → 14.4 N; `tables.md`).
2. **0.55 N·m is at the low end of the real servo's range** (rated 0.49, usual protected setting 0.96, stall 1.91 N·m at
   7.4 V, 2.94 N·m at 12 V), i.e. a 7 N clamp against 12 N (protected), 25 N (7.4 V stall) or 38 N (12 V stall). The
   servo cannot produce 56–209 N. Those numbers are impacts (`derivation.md`).
3. **What differs between the engines is the contact model.** PhysX contact is rigid, MuJoCo's is soft (`solref`).
   The jaws close at about 1.8 rad/s in both (same command), with 0.015 kg·m² of reflected inertia behind them. MuJoCo
   spreads the impact over several substeps and settles at 7.1 N; PhysX returns a 56 N spike on the first contact frame
   and ejects the brick (seed 7100044, `tel` traces). Over the 60 seeds below, the median per-trial jaw peak is 53 N
   in Isaac and 15.6 N in MuJoCo, while the holding force is 8.4 N against 7.2 N.
4. **With PhysX compliant contact switched on, most of the Isaac-only failures disappear** (scripted arm 43 → 55 of 60,
   MuJoCo 56; r1 34 → 40, MuJoCo 47) and the jaw peaks match MuJoCo's (13.5 / 15.0 N median). So "Isaac is stricter" is
   mostly "Isaac's default contact is stiffer than the real gripper pads and than MuJoCo's", not a stricter gripper.

## What was changed (default behaviour is unchanged)

| file | change |
|---|---|
| `scripts/isaac/bridge_server.py` | env var `ARMIGO_ISAAC_ALIGN` (JSON): `gripper` replaces fields of the gripper actuator spec; `contact` sets PhysX compliant contact (stiffness N/m, damping N·s/m) on every physics material. Unset: the scene is identical to before. |
| `src/digital_twin_armigo/agent/act_grasp.py` | the trial result gets an additive `grip_force` entry (jaw peak, pinch peak, holding median, gripper torque peak). No outcome depends on it. |
| `scripts/vla/eval_act_grasp.py` | `--seeds a,b,c` (explicit seed list; default unchanged). |
| `docs/ISAAC_BRIDGE.md` | documents the switch. |

Default check: with the variable unset, the re-run of the 60 seeds reproduces the 2026-11-28 outcome on every seed
(script 43/60 with the same 17 failures, r1 34/60 with the same 26). Nothing in earlier results needs to be redone.
The 48 existing tests that touch `act_grasp` still pass.

## Drive parameters, MuJoCo vs Isaac

See `derivation.md`, section 1 (all drive and pad parameters are equal; the contact model is the only difference), and
section 2/3 for the STS3215 torque and the fingertip force (`F = τ / 0.077 m`).

Sources for the real servo: the user's Drive folder holds only the real-arm driver code (`armkit/feetech.py` etc.), with
the torque limit register in permille and a gripper restore at 500 permille, no force numbers. The torques come from
vendor listings and the LeRobot SO-101 docs (see the end). The Mintlify mirror of the LeRobot docs lists Max Torque
Limit 500, Protection Current 250 and Overload Torque 25 for the SO-101 setup; it does not say they are gripper-only.

## Re-run: 60 seeds, scripted and r1 arms, `--engine isaac --isaac-physics cpu`, 6 workers

Seeds (`seedset.json`): the 35 seeds where the script or r1 failed in Isaac on 2026-11-28 (script 17, r1 26, 8 shared)
plus 25 seeds where both lifted (random, fixed rng). Protocol as in the 400-seed run (drift cameras, `--localise vote
--drift-alarm`, replan 50, perceived prior, fp32, r1 = `F:/scratch/grpo/r1/iter-0060`). About one minute per scripted
trial and 19 minutes per 60-seed r1 batch. Raw rows: `runs/*/results.jsonl`; scripts: `scripts/`.

Because 35 of the 60 seeds were picked for having failed, the lifted counts are **not** success rates of the 400-seed
protocol; read the "of old failures / of old successes" columns. "mujoco" is a fresh MuJoCo run of the same seeds (its
"of old failures" column counts the Isaac-old failures it lifts).

| condition | n | lifted | of old failures | of old successes | jaw peak med / p90 / max (N) | hold median (N) |
|---|---|---|---|---|---|---|
| **script** old run | 60 | 43 | 0/17 | 43/43 | – | – |
| MuJoCo | 60 | 56 | 13/17 | 43/43 | 15.6 / 17.2 / 25.1 | 7.2 |
| Isaac default (re-run) | 60 | 43 | 0/17 | 43/43 | 52.8 / 75.6 / 89.8 | 8.4 |
| Isaac compliant k=3e4, c=300 | 60 | **55** | 12/17 | 43/43 | 13.5 / 20.5 / 27.1 | 8.1 |
| Isaac compliant k=1e5, c=600 | 60 | 54 | 11/17 | 43/43 | 14.6 / 25.9 / 57.5 | 8.2 |
| Isaac compliant k=1e4, c=100 | 60 | 55 | 12/17 | 43/43 | 14.1 / 15.7 / 20.2 | 8.1 |
| Isaac gripper torque 0.48 N·m | 60 | 47 | 5/17 | 42/43 | 13.3 / 46.2 / 91.0 | 7.4 |
| Isaac gripper torque 0.96 N·m | 60 | 48 | 5/17 | 43/43 | 57.5 / 76.3 / 98.2 | 14.4 |
| **r1** old run | 60 | 34 | 0/26 | 34/34 | – | – |
| MuJoCo (2026-11-28 run, no force telemetry) | 60 | 47 | – | – | – | – |
| Isaac default (re-run) | 60 | 34 | 0/26 | 34/34 | 9.4 / 52.3 / 88.4 | 8.4 |
| Isaac compliant k=3e4, c=300 | 60 | **40** | 6/26 | 34/34 | 15.0 / 18.3 / 27.0 | 8.2 |

How to read it:
- **Torque limit is not the lever.** 0.48 and 0.96 N·m (the two ends of the real range) each rescue 5 of 17 old
  script failures and 0.48 loses one old success. Changing any parameter re-rolls these brittle seeds by about that
  much; the holding force moves as the torque limit says, the 50–90 N peaks do not move (0.96: median 57.5 N).
- **Contact compliance is.** 12 of 17 rescued with no regression, peaks 13–15 N, and the result barely depends on the
  stiffness over a decade (1e4–1e5 N/m: 54–55 of 60). The value was fixed before the batch (the 3e4 N/m, 300 N·s/m
  figure follows from MuJoCo's brick `solref` 0.009 and the jaw's reflected mass, ≈2.5 kg at the pad; it was not tuned
  on outcomes); the other two were run afterwards as a sensitivity check.
- What remains after switching contact on: script 5 failures (4 `BRICK_NOT_FOUND`, a perception failure; MuJoCo has 3 of those
  on the same seeds, plus 1 unlabelled); r1 20 failures (BRICK_LOST 9, BRICK_NOT_FOUND 4, no_clamp 7), 8 of which MuJoCo lifts.
  So the ACT policy keeps a smaller Isaac gap (40 vs 47 of 60 on these seeds) that is not explained by the gripper.

## Is Isaac a "stricter" standard?

- **Gripper force: no.** Isaac does not give the gripper more force than the real servo or than MuJoCo; the limit and
  stiffness are identical and below what the real servo can do. Nothing to align on the drive, so the default is
  unchanged.
- **Default Isaac contact: stricter than reality, for the wrong reason.** Rigid PhysX contact turns a 3–10 mm
  off-centre approach, which MuJoCo's soft contact forgives (and, plausibly, so do real pads and gear play; not measured
  here), into a 50–90 N impact that ejects the brick. That is why ACT (3–10 mm off-centre) loses more than the script (<2 mm) and why
  the script still loses on 2 mm squeeze-outs. A real SO-101 cannot clamp harder than 25–38 N, so these spikes are not
  evidence about the real robot.
- **Recommendation.** Keep the default rigid-contact Isaac result as the pessimistic stress bound, and report the
  compliant-contact result (`ARMIGO_ISAAC_ALIGN='{"contact":{"stiffness":30000,"damping":300}}'`) as the cross-engine
  comparison. Do not read the 2026-11-28 engine gaps (script −12, r1 −9, r2 −19, B −28 of 400) as a measure of
  gripper realism: on the 60 seeds above, 12 of the 13 seeds by which Isaac trails MuJoCo for the script (43 vs 56)
  and 6 of 13 for r1 (34 vs 47) come back with compliant contact.
- **Limits.** (1) The compliance value is derived from MuJoCo's contact settings, not measured on the real pads; no
  real impact-force data exists in the repo or the Drive folder. (2) Only the scripted and r1 arms and 60 hand-picked
  seeds were re-run; B and r2 and the full 400 seeds were not, so no 400-seed rate is claimed. (3) Isaac's holding
  force is about 12 % above MuJoCo's (8.1 vs 7.2 N); not investigated. (4) Compliant contact was applied to every
  material (pads, brick, table, plates), as the MuJoCo cell has soft contacts everywhere; per-material tuning was not
  tried. (5) The supply voltage of the real arm is unknown, so the real force range is a bracket (12–38 N upper bound).

Update 2026-11-29: the scripted and r1 arms were re-run on the full 400 seeds with compliant contact: see `REPORT400.md` (script 383 -> 395 = MuJoCo, r1 374 -> 380; B and r2 not run).

Original follow-up note (the 400-seed, 4-arm run with the switch on (roughly 8–10 h on 6 workers, CPU PhysX, going by the 1 min per scripted trial and 19 min per 60-seed r1 batch) to turn the 60-seed
indication into the same table as the 2026-11-28 report).

## Sources

- Feetech STS3215 datasheet (translated): https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf
- DFRobot ST3215 listing: https://www.dfrobot.com/product-2961.html ; Waveshare: https://www.waveshare.com/st3215-servo.htm ;
  RobotShop 12 V 30 kg·cm: https://eu.robotshop.com/products/feetech-12v-30kgcm-magnetic-encoding-servo-sts3215 ;
  Seeed C001 7.4 V 1:345: https://openelab.io/sv/products/seeed-studio-feetech-st3215-c001-servo-7-4v-1-345-gear-ratio
- LeRobot SO-101 docs (mirror listing the torque / current protection values): https://www.mintlify.com/huggingface/lerobot/robots/so-101
