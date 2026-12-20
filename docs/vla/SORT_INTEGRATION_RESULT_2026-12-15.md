# SmolVLA placement in the full agent: results

Design: `docs/superpowers/specs/2026-12-15-sort-integration-design.md`. Branch `claude/e2e-sort-integration`.

## 1. Where SmolVLA's ability ends

> SmolVLA is limited to the bowl colours it was trained on. With green and pink bowls and camera drift it places 43 of 48 bricks. With new colours it
> falls back to "go to the left bowl". The scripted system puts 188 of 192 bricks in the right bowl in scenes with random bowl colours, without retraining.

| Bowl colour word in the instruction | Target bowl on the left | Target bowl on the right |
| --- | ---: | ---: |
| trained (green, pink) | 9 / 9 | 8 / 13 |
| new (blue, black, white, yellow, orange, purple) | 31 / 37 | **1 / 36** |

How to read these numbers:

- **The two systems are not measured the same way.** 188 / 192 is the whole task (find, grasp, inspect, sort) on the round-3 fresh seeds with drift,
  scored from the replay. 43 / 48 covers only the carry and release after the hand-over.
- **The scripted system is told each bowl's true RGB** every episode. SmolVLA sees only the images and the instruction.
- **"Without retraining" means no weights were trained.** The bowl segmentation code was changed once for white and black bowls (round 1, 75.7 % → 96.5 %).
- The SmolVLA numbers are small probes (2026-12-15), not the acceptance run.
- **No cost claim.** Whether work on the tools is cheaper than retraining was not measured: the engineering time was not logged.

Withdrawn: an earlier probe gave 41 / 48 for new colours. Its 48 layouts all had the target bowl on the left (every 8th layout of a set with 8 strata).

## 2. Scripted agent: strict success

Round-3 fresh seeds, drift, 192 episodes, same seeds before and after the wrist-ring fix:

| | Before | After |
| --- | ---: | ---: |
| Brick in the right bowl | 188 | 188 |
| Strict success (also no stall, slip or collision) | 168 | 177 |

## 3. Acceptance run

**The gate is passed.** With SmolVLA carrying the brick and the script as fallback (arm B), the agent does exactly as well as the scripted agent (arm A).

Default scene (green and pink bowls), MuJoCo, 400 unused layouts × normal / defective = 800 episodes per arm. Code frozen at `7540704`, 2026-12-15,
all 3200 episodes rendered on the RTX 5090, none lost to infrastructure errors. 95 % intervals are bootstrapped over layouts.

| Arm | Camera | Strict success | Brick in the right bowl | Strict, without any takeover | Takeovers |
| --- | --- | ---: | ---: | ---: | ---: |
| A: script only | drift | 784 / 800 (98.0 %, 96.6–99.1) | 791 (98.9 %) | – | – |
| **B: script grasp + SmolVLA** | drift | **784 / 800 (98.0 %, 96.6–99.1)** | 791 (98.9 %) | 723 (90.4 %) | 63 of 791 |
| C: ACT grasp + SmolVLA | drift | 762 / 800 (95.2 %, 93.1–97.1) | 788 (98.5 %) | 714 (89.2 %) | 56 of 789 |
| B0: as B | fixed | 791 / 800 (98.9 %, 98.0–99.6) | 794 (99.2 %) | 743 (92.9 %) | 49 of 794 |

| Paired difference | Strict success | Brick in the right bowl | Strict lost / won |
| --- | ---: | ---: | ---: |
| **B − A (gate: lower bound ≥ −2 pp)** | **0.00 pp** | 0.00 pp | 0 / 0 |
| C − A, and the same for C − B | −2.75 pp (−4.50 to −1.25) | −0.38 pp (−0.88 to 0.00) | 22 / 0 |
| B − B0 (cost of the drift) | −0.88 pp (−2.38 to +0.38) | −0.38 pp (−1.62 to +0.62) | 13 / 6 |

How to read these numbers:

- **B − A has no interval from the bootstrap**, because not one of the 800 pairs differs (it prints 0 to 0). With 0 of 400 layouts differing, the exact
  95 % bound on the share of layouts that could differ is 0.92 %, so the gate also holds under that bound.
- **The equal score is not a copy.** In 40 sampled pairs the arms were identical up to the hand-over and different after it.
- **Every brick that arm B brought to the placement step went into the right bowl**: 728 by SmolVLA alone, 63 by the script after a takeover.
  All 16 strict failures of arm B come from before the placement.
- **The takeover is needed.** SmolVLA did not finish 63 of 791 carries (8.0 %): 51 timeouts, 8 rejected release poses, 4 times ready over the wrong bowl.
  Without the fallback, strict success would be about 90 %.
- **The ACT grasp costs 2.75 pp.** 22 of its 792 grasps failed (14 dropped bricks, 8 without a clamp). The script recovered most of them: in 19 of the 22 lost
  episodes the brick ends in the right bowl, but strict success counts a drop or a stall as a failure. The 22 episodes come from 12 layouts.
- **Scope:** green and pink bowls only (section 1), simulation only.

**Recommendation:** SmolVLA with the scripted fallback can be used for placement with green and pink bowls. Keep the scripted grasp. Both options stay off by default.

## 4. The 16 failures shared by arms A and B

| Cause | Episodes | Layouts |
| --- | ---: | ---: |
| Brick not found in the top view after the camera drift | 8 | 4 |
| Torque stall: **the wrist camera mount hits the robot's own shoulder or upper arm** | 7 | 5 |
| Target face not in view, label unknown | 1 | 1 |

The torque stalls are the collision of section 2 in two movements that its fix did not cover. All 7 have self-contact in the joint record, and the brick still
ends in the right bowl. Both were missing checks in the planner:

- **Grasp** (4 episodes, 2 layouts): the grasp planner did not check the gripper and camera against the arm. The planned pose only grazes the arm (1.6 mm and
  -0.1 mm); the servo then winds up against the contact, so the commanded pose ends 12 to 21 mm inside it.
- **Extra side view, "review"** (3 episodes, 3 layouts): the hover views come from a planner without this check. The planned pose itself overlaps the arm.

### Fixed on 2026-12-16 (`2aa17a9`)

Grasps closer than 2 mm to the own arm are ruled out, and hover views closer than 10 mm. Drift camera, same 800 episodes per arm:

| | Acceptance `7540704` | First fix `987d54c`, all 800 | Final `2aa17a9`, see below |
| --- | ---: | ---: | ---: |
| A: strict success | 784 | 790 | **791 (98.9 %)** |
| B: strict success | 784 | 790 | **791 (98.9 %)** |
| A and B: brick in the right bowl | 791 | 791 | 791 |
| Self-contact / torque stalls, per arm | 8 / 7 | 0 / 0 | 0 / 0 |
| Smallest distance to the own arm | contact | 6.4 mm | 6.4 mm |

- **The last column is combined, not one full run.** `2aa17a9` was run on 86 episodes per arm: all 39 that the first fix had changed in arm A, and 47 controls. The other
  714 come from the first fix. In arm A 80 of the 86 are frame-identical to the first fix; the other 6 are the layouts whose grasp the last change gives back.
- **The first fix cost one episode.** It also ranked grasps by their distance to the arm, which turned the gripper round in layouts that were already clear. In
  L4300185-D4 the brick was believed 5.4 mm off along the pinch axis, and the tight fixed jaw came down on it. The arm is now a minimum distance only.
- **These are the episodes the fault was found on**, so 791 is a check of the fix and not a new unbiased estimate. The gate result of section 3 stays as it was.
- The 9 failures left are the brick not found after the drift (8) and the unknown label (1). Arms C and B0 were not rerun on all 800.

## 5. Reproduce

`scripts/experiments/e2e/run_arms.py --suite e2e_sort_800 --batch e2e-sort --arms A,B,C,B0 --workers 12` (3 h 43 min), then
`scripts/experiments/e2e/report.py --batch e2e-sort`. Episodes: `E:/Armigo_data_v2_e2e/runs/e2e-sort/`; scores: `E:/Armigo_data_v2_e2e/reports/e2e-sort/`.
The fix: batches `e2e-sort-fix` (arms A and B, all 800) and `selfclear-3` (86 episodes) in the same place.
