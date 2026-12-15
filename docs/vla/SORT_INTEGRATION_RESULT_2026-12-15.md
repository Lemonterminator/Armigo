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

Not run yet. Section 7 of the design fixes the arms, seeds and gate.
