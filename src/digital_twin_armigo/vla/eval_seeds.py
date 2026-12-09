"""Reserved case-seed ranges of the grasp-ACT evaluations. Training (GRPO, DAgger, demo collection) must never draw a
seed from any range here; :func:`reserved_range` is the one check.

- ``G0_SEEDS`` (5100001-5100200): the G0 development set. Used for checkpoint comparisons all through the 2026-11 round.
- ``DET_EVAL_RANGE`` (7100001-7200000): the GRPO deterministic held-out check. Its first 200 seeds were also used to
  pick r1/r2 checkpoints, so they are a second development set now, not a clean test.
- ``FINAL_TEST_RANGE`` (8100001-8200000): the final test block, frozen 2026-11-28 before any run touched it.
  ``FINAL_TEST_SEEDS`` (its first 400) is the final test set: evaluate a model there once its choice is made, never to
  choose between models.
"""

from __future__ import annotations

G0_SEEDS = range(5100001, 5100201)
# ACT grasp speed / accuracy experiment (2026-11-29, results/act_grasp_speedacc_2026-11-29/manifest.json): fresh
# diagnostic layouts (M2a) and the development confirmation set (Gate 2). Training layouts of that experiment come from
# 9720001-9729999, which is not reserved.
SPEEDACC_DIAG_RANGE = range(9700001, 9710000)
SPEEDACC_CONFIRM_RANGE = range(9710001, 9720000)
# Recovery pairing (scripted first grasp fails -> scripted vs ACT retry from the same post-failure state).
SPEEDACC_RECOVERY_RANGE = range(9730001, 9740000)
# RL round development evaluation (docs/vla/ACT_GRASP_RL_PPO_PLAN_2026-11-30.md).
RL_PPO_DEV_RANGE = range(9740001, 9750000)
# SmolVLA sort curriculum second development set dev128b (2026-12-02, docs/vla/SMOLVLA_SORT_DEV128B_REPORT_2026-12-02.md):
# 128 held-brick starts drawn from this block (seeds 6700001-6700305). Development only, never training.
SORT_DEV128B_RANGE = range(6700001, 6710000)
# SmolVLA sort confirmation set confirm400 (2026-12-03): 400 held-brick starts from this block (seeds 6900002-6900819),
# 50 per stratum. Baseline / confirmation evaluation only, never training.
SORT_CONFIRM400_RANGE = range(6900001, 6910000)
# SmolVLA sort third development set dev400c (2026-12-04): 400 held-brick starts from this block, 50 per stratum.
# Development only (independent check of inference variants), never training.
SORT_DEV400C_RANGE = range(6950001, 6960000)
DET_EVAL_RANGE = range(7100001, 7200001)
FINAL_TEST_RANGE = range(8100001, 8200001)
FINAL_TEST_SEEDS = range(FINAL_TEST_RANGE.start, FINAL_TEST_RANGE.start + 400)
PPO_FOLLOWUP_SEALED_SEEDS = range(FINAL_TEST_SEEDS.stop, FINAL_TEST_SEEDS.stop + 400)

RESERVED_RANGES: tuple[range, ...] = (
	G0_SEEDS,
	DET_EVAL_RANGE,
	FINAL_TEST_RANGE,
	SPEEDACC_DIAG_RANGE,
	SPEEDACC_CONFIRM_RANGE,
	SPEEDACC_RECOVERY_RANGE,
	RL_PPO_DEV_RANGE,
	SORT_DEV128B_RANGE,
	SORT_CONFIRM400_RANGE,
	SORT_DEV400C_RANGE,
)

# Named seed sets of the frozen G0 protocol (scripts/vla/eval_g0_protocol.py).
SEED_SETS: dict[str, range] = {
	"g0": G0_SEEDS,
	"det200": range(DET_EVAL_RANGE.start, DET_EVAL_RANGE.start + 200),
	"final": FINAL_TEST_SEEDS,
	"m2a60": range(SPEEDACC_DIAG_RANGE.start, SPEEDACC_DIAG_RANGE.start + 60),
}


def reserved_range(seed: int) -> range | None:
	"""The reserved range that contains ``seed``, or None when training may use it."""
	return next((r for r in RESERVED_RANGES if seed in r), None)


def is_reserved(seed: int) -> bool:
	return reserved_range(seed) is not None
