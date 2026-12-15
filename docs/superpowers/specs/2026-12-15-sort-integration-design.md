# SmolVLA placement in the full agent: design and acceptance run

Date: 2026-12-15. Branch: `claude/e2e-sort-integration` (from `origin/main` bc47c88).
Status: **approved 2026-12-15** (default scene for the acceptance run, 10 mm higher scripted release). The wrist-roll fix (section 1) is done.

## 1. Already done: wrist-roll stall

- Cause: for bricks closer than about 0.19 m to the base, the localisation ring drove the wrist camera mount into the shoulder housing.
  It is not damping or cable load: with that contact removed the stall is gone; with the contact kept and zero damping and friction it stays.
- Fix: `ring_poses` keeps the longest run of views with 10 mm self-clearance, and `fuse_ring` fits the wrist mount error when the ring is cut short.
- Rerun of the 192 round-3 drift episodes: strict success 168 → 177, brick in the right bowl 188 → 188 (replay score), 148 episodes frame-identical.

## 2. Goal

Run the whole task (find, grasp, inspect, sort) with SmolVLA + DSRL doing the carry and release, and with the script taking over when the policy
does not finish. Then measure it against the all-scripted agent on fresh layouts.

Out of scope: retraining any policy, the real robot, Isaac, multi-defect bricks.

## 3. What the probes showed

Throwaway probe: the full agent runs as usual and hands over to SmolVLA + DSRL at `place()`. MuJoCo, RTX 5090 renderer.
"Success" = READY accepted, no collision, brick settled in the target bowl. Episodes that failed before the hand-over are left out.

| # | Scene | Camera | Layouts | Success |
| --- | --- | --- | --- | ---: |
| 1 | default (green, pink bowls) | drift | round 3, unfiltered, both labels | **43 / 48** |
| 2 | v3 random scene, bowls recoloured green and pink | fixed | dev400c, balanced | 32 / 40 |
| 3 | v3, random bowl colours, instruction always says "green" / "pink" | drift | round 3, unfiltered | 18 / 48 |
| 4 | v3, random bowl colours, instruction names the real colour | drift | round 3, unfiltered | 26 / 48 |
| 5 | v3, random bowl colours, instruction names the real colour | fixed | dev400c, balanced | 23 / 47 |

**SmolVLA does not understand bowl colours it was not fine-tuned on.** It goes to the left bowl whatever the new colour word says
(rows 4 and 5 together):

| Colour word | Target on the left | Target on the right |
| --- | ---: | ---: |
| trained (green, pink) | 9 / 9 | 8 / 13 |
| new (blue, black, white, yellow, orange, purple) | 31 / 37 | **1 / 36** |

Other findings:

- **Trained colours work on both sides.** Row 1: left 22 / 23, right 21 / 25. Layouts partly outside the camera view do as well (25 / 28) as the others (18 / 20).
- **Most failures leave the brick in the jaws** (timeout, READY rejected, or READY over the wrong bowl), so the script can finish them.
- **The release passes strict health:** 45 of 45 in a default-scene drift run with the health and placement checks on.

Sampling error to avoid: a first run picked every 8th `dev400c` layout. The set cycles through 8 strata, so all 48 were one stratum (normal brick,
target on the left and nearest). It gave 48 / 48 (default scene) and 41 / 48 (new colours). Those two numbers must not be quoted.
The 45 / 45 health result comes from the same stratum; the acceptance run covers the rest.

## 4. Approaches considered

1. **A placer object called by `TwinMujoco.place()` (recommended).** One hook, the rest of the graph unchanged, and the same carry loop that the DSRL evaluation used.
2. Route the carry through `StudentTwin` segments. It needs the sort policy to speak the segment contract; its READY monitor, stop commit and DSRL noise do not fit there.
3. Evaluate SmolVLA offline from saved held-brick states. Cheapest, but it never tests the whole task.

## 5. Design

### 5.1 Placer (`src/digital_twin_armigo/vla/sort_placer.py`)

`SmolVLAPlacer(url, protocol, actor_path)` only carries: `skip_reason(twin)` says why the policy cannot take an episode, `carry(twin, slot)` runs it.

- Scope guard: it is used only when the two target bowls are green and pink. Any other colour goes straight to the script, with a `placer_skipped` event.
- It calls `run_policy_carry_and_hold(..., do_release=False)` with the deployed settings: P1, EMA 0.35, stop commit 15, DSRL `det`, replan every 10 frames, at most 420 frames.
- `TwinMujoco` opens the jaws only when READY is accepted **and** the monitor sees the target bowl. The evaluation code also releases over the wrong bowl; the agent must not.
- The result holds the outcome, frames, replans and latency, and becomes the `policy_carry` event.

### 5.2 `TwinMujoco.place()`

- New option `placer=None`. `None` keeps today's path bit for bit.
- Shared before: grasp if nothing is held, path check, return to the lift pose. Shared after: go home, bowl-fill check, strict health at the end.
- The policy frames are recorded as `carry_to_bowl` / `release_in_bowl` segments with `actor: "smolvla"`.

### 5.3 Takeover

| Policy outcome | Brick | Action |
| --- | --- | --- |
| READY accepted over the target bowl | released | go home, check |
| timeout, READY rejected, READY over the wrong bowl | held | **script takes over**: rise to transfer height, scripted place |
| policy server error | held | script takes over; the episode is marked `infra` and rerun for the statistics |
| brick lost, motion fault | lost / unknown | existing recovery node (re-perceive, retry once) |

Each takeover writes a `takeover` event with its reason. One run therefore gives both numbers: **with takeover** (the final result) and
**policy only** (a takeover counts as a failure).

### 5.4 Scripted release height

Eight of the remaining strict failures in section 1 have another cause: the brick slips 10–12 mm in the jaws during the carry (about 4 mm is normal), the
script does not know, and it presses the brick onto the bowl floor for about 2 s.

Proposal: release 14 mm above the bowl floor instead of 4 mm (`release_clearance_m`, realistic sensing only). Probe: 8 of 8 fixed, 4 of 4 controls unchanged.
It applies to the scripted arm and to the takeover. Without it, part of SmolVLA's strict-success lead would only reflect a known script bug.

### 5.5 ACT grasp (arm C)

`TwinService` builds `ActGraspTwin`, a small subclass of the existing `HybridTwin`. ACT does the first attempt of each grasp; after a grasp failure the
script does the retries for the rest of the episode.

### 5.6 Runner

`--placer smolvla --grasp act-r1`. The file hashes of the policies (`config/agent_bench/v2/policies.json`) go into `agent_options`, the group name and the
provenance, so resume and pairing keep working. The server addresses change between runs and stay out of the plan. An episode hit by a policy server
error is marked `infra_failed` and runs again. `scripts/experiments/e2e/run_arms.py` starts the servers and runs the arms; `report.py` scores them.

## 6. Tests

- Placer with a fake predictor: other bowl colours go to the script; no release over the wrong bowl; each row of the takeover table.
- `placer=None`: an existing episode stays bit-identical.
- Takeover from a low pose and from over the wrong bowl: the path stays clear of both bowls.
- Smoke run of 16 episodes per arm before the batch.

## 7. Acceptance run

| Arm | Grasp | Carry and release | Camera | Episodes |
| --- | --- | --- | --- | ---: |
| A | script | script | drift | 800 |
| B | script | SmolVLA + DSRL, takeover | drift | 800 |
| C | ACT r1, scripted retry | SmolVLA + DSRL, takeover | drift | 800 |
| B0 | script | SmolVLA + DSRL, takeover | fixed | 800 |

- **Layouts:** seeds 4300001–4300400, each once normal and once defective. No overlap with used or reserved seeds. No visibility filter.
- **Scene:** default scene (green = normal, pink = defective), the task the policy was trained for. The v3 random colours are left out: row 4 shows the
  policy cannot do them, so the run would mostly measure the takeover. v3 needs new demonstrations and a new fine-tune, as its own project.
- **Main metric:** strict success, with brick-in-the-right-bowl next to it. B against A and C against A, paired, bootstrap over layouts.
- **Gate:** the lower bound of the 95 % CI of B − A is at least −2 pp, as in the 2026-12-11 standard. C and B0 are reported, not gated.
- **Also reported:** policy-only success, takeover rate and reasons, target bowl left or right, layouts inside and outside the training filter,
  task time, and an offline self-collision check from joint telemetry.
- **Cost:** about 11–13 episodes per minute with 12 workers, so 4–5 hours on this machine. No Modal. About 90 GB, written to `E:/Armigo_data_v2_e2e`
  (E: has 485 GB free, F: only 135 GB).
- **Frozen before the start:** code commit, checkpoints, seeds and this section. The batch runs once; a bug found during the run means new seeds.

## 8. Risks

- The result holds for green and pink bowls only. It is not comparable with the round-3 figure of 188 / 192, which is on v3 scenes; arm A gives the new reference.
- GPU load changes closed-loop outcomes on the 5090, so nothing else may use the GPU during the batch.
- Simulated wrist roll goes to −157..+163°, while the real calibration covers ±84°, and cable resistance is not modelled. This does not affect the run but must be settled before any real-robot claim.
