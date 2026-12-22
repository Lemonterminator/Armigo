"""Isolated Round-1 SmolVLA instruction-sorting carry-and-hold harness (docs/vla/SMOLVLA_SORT_CURRICULUM_2026-12-01.md).

Pure numpy/stdlib at module import time so both the MuJoCo ``.venv`` and ``lerobot-cuda`` can import constants,
task builders, seed validation, and statistical helpers cleanly. MuJoCo simulation helpers import ``mujoco`` lazily.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core.constants import BOWL_H, BOWL_R, FPS
from ..core.local_paths import local_path
from ..core.paths import project_root, require_checkout
from .contract import (
	POLICY_FIELDS,
	STATE_DIM,
	STUDENT_CAMERA_NAMES,
	STUDENT_INPUT_CONTRACT_V3,
	encode_student_state,
)

# ---------------------------------------------------------------------------
# Frozen Round-1 constants (Section 3 & Section 5)
# ---------------------------------------------------------------------------

SORT_REPLAN_INTERVAL = 10
SORT_HORIZON = 50
SORT_HOLD_FRAMES = 5
SORT_EDGE_MARGIN_M = 0.012
SORT_MAX_HORIZ_SPEED_MPS = 0.020
SORT_HEIGHT_TOL_M = 0.003
SORT_CALIB_HEIGHTS_M: tuple[float, ...] = (0.005, 0.010, 0.020)
SORT_MAX_CARRY_FRAMES = 420

ROBOT_COLLISION_LIMIT_N = 3.0
JAW_ENV_COLLISION_LIMIT_N = 2.0
GRIP_FORCE_MIN_N = 1.5

SORT_INSTRUCTION_TEMPLATE = "Move the held brick above the {plate} plate and hold it there."
SORT_OOD_INSTRUCTION_TEMPLATE = "Carry the gripped brick over the {plate} plate and keep it steady there."
SORT_PLATES: tuple[str, str] = ("green", "pink")

STRATA: tuple[tuple[bool, bool, str], ...] = tuple(
	(defective, green_on_left, near_plate)
	for defective in (False, True)
	for green_on_left in (True, False)
	for near_plate in ("green", "pink")
)

SPLIT_SEED_STARTS: dict[str, int] = {
	"calib64": 6_100_001,
	"dev128": 6_200_001,
	"train128": 6_300_001,
	"train512": 6_400_001,
	# 2026-12-03 targeted narrow-spacing BC set (plate centres <= 0.31 m apart); block 6600001-6699999.
	"train_narrow": 6_600_001,
}

REPO_ROOT = project_root()
DEFAULT_DETECTOR = REPO_ROOT / "results/agent-bench/sup-v7bot-local.json"
DEFAULT_SCRATCH_ROOT = local_path("scratch", "smolvla-sort-2026-12-02")


def make_sort_task(plate: str, *, ood: bool = False) -> dict[str, Any]:
	"""Return a sanitized ``POLICY_FIELDS`` dict for carry-above-plate (never leaks bowl one-hot or diagnostics)."""
	if plate not in SORT_PLATES:
		raise ValueError(f"plate must be one of {SORT_PLATES}, got {plate!r}")
	tmpl = SORT_OOD_INSTRUCTION_TEMPLATE if ood else SORT_INSTRUCTION_TEMPLATE
	task = {
		"kind": "carry_to_bowl",
		"instruction": tmpl.format(plate=plate),
		"bowl": None,
		"view": None,
		"views": None,
		"roll_deg": None,
	}
	assert tuple(task.keys()) == POLICY_FIELDS or set(task.keys()) == set(POLICY_FIELDS)
	return task


def encode_sort_state(
	*,
	q_t: Sequence[float] | np.ndarray,
	q_prev: Sequence[float] | np.ndarray,
	prev_action: Sequence[float] | np.ndarray,
	gripper_cmd: float,
	plate: str,
	segment_frame: int,
	ood: bool = False,
) -> np.ndarray:
	"""Encode the canonical v3 38-dim state vector with ``state[31:34] == 0``."""
	task = make_sort_task(plate, ood=ood)
	vec = encode_student_state(
		q_t=q_t,
		q_prev=q_prev,
		prev_action=prev_action,
		gripper_cmd=gripper_cmd,
		task=task,
		segment_frame=int(segment_frame),
		input_contract=STUDENT_INPUT_CONTRACT_V3,
	)
	if vec.shape != (STATE_DIM,):
		raise RuntimeError(f"unexpected state shape {vec.shape}")
	if not np.all(vec[31:34] == 0.0):
		raise AssertionError(f"v3 state[31:34] must be all zero, got {vec[31:34]}")
	return vec


def sha256_file(path: str | Path) -> str:
	h = hashlib.sha256()
	with Path(path).open("rb") as f:
		for chunk in iter(lambda: f.read(1 << 20), b""):
			h.update(chunk)
	return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
	return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
	"""Wilson score 95% confidence interval for a binomial proportion."""
	if total <= 0:
		return 0.0, 0.0
	p = successes / total
	denom = 1.0 + z * z / total
	center = (p + z * z / (2.0 * total)) / denom
	half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
	return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci(
	arm_a: Sequence[float],
	arm_b: Sequence[float],
	*,
	n_boot: int = 10_000,
	alpha: float = 0.05,
	seed: int = 0,
) -> dict[str, Any]:
	"""Paired per-layout bootstrap CI for ``mean(arm_a - arm_b)``."""
	a = np.asarray(arm_a, dtype=np.float64)
	b = np.asarray(arm_b, dtype=np.float64)
	if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
		raise ValueError(f"arm_a and arm_b must be non-empty 1D arrays of equal length, got {a.shape} vs {b.shape}")
	diffs = a - b
	n = len(diffs)
	mean_diff = float(diffs.mean())
	rng = np.random.default_rng(seed)
	boots = []
	rem = int(n_boot)
	while rem > 0:
		cur = min(2000, rem)
		idx = rng.integers(0, n, size=(cur, n))
		boots.append(diffs[idx].mean(axis=1))
		rem -= cur
	boot_means = np.concatenate(boots)
	lo, hi = np.percentile(boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
	return {
		"n": int(n),
		"rate_a": float(a.mean()),
		"rate_b": float(b.mean()),
		"mean_diff": mean_diff,
		"ci_95": [float(lo), float(hi)],
		"a_wins": int(((a > 0.5) & (b < 0.5)).sum()),
		"b_wins": int(((a < 0.5) & (b > 0.5)).sum()),
		"both_pass": int(((a > 0.5) & (b > 0.5)).sum()),
		"both_fail": int(((a < 0.5) & (b < 0.5)).sum()),
		"n_boot": int(n_boot),
	}


# ---------------------------------------------------------------------------
# Disjoint seed verification & stratified layout selection (lazy MuJoCo)
# ---------------------------------------------------------------------------


def collect_existing_seeds(root: Path = REPO_ROOT) -> set[int]:
	"""Return all seeds present in ``config/vla/*.json`` and ``config/agent_bench/*.json``."""
	seeds: set[int] = set()
	for folder in (root / "config/vla", root / "config/agent_bench"):
		if not folder.is_dir():
			continue
		for path in sorted(folder.glob("*.json")):
			try:
				raw = json.loads(path.read_text(encoding="utf-8-sig"))
			except (OSError, ValueError):
				continue
			rows = raw.get("cases", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
			for row in rows:
				if isinstance(row, list) and row and isinstance(row[0], int):
					seeds.add(int(row[0]))
	return seeds


def assert_seeds_disjoint(seeds: Sequence[int], *, also_forbid: Sequence[int] = (), root: Path = REPO_ROOT) -> None:
	"""Verify ``seeds`` have zero duplicates and zero overlap with reserved/v3/historical/sealed suites."""
	from .eval_seeds import PPO_FOLLOWUP_SEALED_SEEDS, is_reserved

	seed_list = [int(s) for s in seeds]
	if len(set(seed_list)) != len(seed_list):
		raise ValueError("duplicate seeds in candidate list")
	existing = collect_existing_seeds(root)
	forbidden_extra = {int(s) for s in also_forbid}
	for s in seed_list:
		if 0 <= s <= 999_999:
			raise ValueError(f"seed {s} overlaps legacy reserved range 0..999_999")
		if 3_000_000 <= s <= 3_999_999:
			raise ValueError(f"seed {s} overlaps v3 split seed ranges")
		if is_reserved(s) or s in PPO_FOLLOWUP_SEALED_SEEDS:
			raise ValueError(f"seed {s} overlaps eval_seeds reserved/sealed range")
		if s in existing:
			raise ValueError(f"seed {s} overlaps committed config/vla or config/agent_bench suite")
		if s in forbidden_extra:
			raise ValueError(f"seed {s} overlaps another split in this curriculum")


def _layout_reachability_and_visibility(layout) -> tuple[bool, str | None]:
	from ..mujoco_cell.layout import release_point
	from ..mujoco_cell.visibility import workspace_visible

	pts = [layout.green, layout.pink, layout.brick_xy]
	if math.hypot(*layout.green) <= 0.14 or math.hypot(*layout.pink) <= 0.14:
		return False, "bowl too close to base"
	if not (0.14 < math.hypot(*layout.brick_xy) < 0.40):
		return False, "brick outside reach bounds"
	if math.hypot(*release_point(layout.green)) >= 0.40 or math.hypot(*release_point(layout.pink)) >= 0.40:
		return False, "bowl release point outside 0.40 m reach"
	if math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) <= 2 * BOWL_R - 0.01:
		return False, "green and pink bowls overlap"
	for b in (layout.green, layout.pink):
		if math.hypot(b[0] - layout.brick_xy[0], b[1] - layout.brick_xy[1]) <= BOWL_R + 0.03:
			return False, "brick too close to bowl"
	ok_vis, reason = workspace_visible(layout)
	if not ok_vis:
		return False, f"out of top camera view: {reason}"
	return True, None


def iter_stratified_candidates(
	start_seed: int,
	*,
	also_forbid: Sequence[int] = (),
	min_near_margin_m: float = 0.010,
	max_plate_spacing_m: float | None = None,
):
	"""Yield balanced candidate ``(stratum_idx, stratum, case)`` cycling cleanly across the 8 (2x2x2) strata.

	``max_plate_spacing_m`` (optional) keeps only layouts whose green/pink plate centres are at most that far apart.
	"""
	from ..agent.twin_mujoco import sample_case

	# First verify start_seed block doesn't start inside any forbidden range
	assert_seeds_disjoint([start_seed], also_forbid=also_forbid)
	existing = collect_existing_seeds()
	forbid = set(int(s) for s in also_forbid) | existing

	seed = int(start_seed)
	defective_face_counters = [0] * 8

	# Yield per-stratum queues lazily by scanning seeds in order and bucketing them
	buckets: list[list[tuple[int, tuple[bool, bool, str], list[Any]]]] = [[] for _ in range(8)]
	target_idx = 0
	while True:
		while not buckets[target_idx]:
			if seed in forbid:
				seed += 1
				continue
			assert_seeds_disjoint([seed], also_forbid=also_forbid)
			# Probe defective=False and defective=True? Use seed parity/assignment deterministically:
			# sample_layout uses seed only for geometry, defective is a flag!
			# Use the next needed stratum's defective flag? Better: assign each seed deterministically to
			# defective = bool(seed % 2) so one seed never appears with two labels, and face = (seed // 2) % 6.
			defective = bool(seed % 2)
			face = (seed // 2) % 6 if defective else 5
			layout = sample_case(seed, defective, face, None)
			ok, _ = _layout_reachability_and_visibility(layout)
			if ok and max_plate_spacing_m is not None:
				ok = (
					math.hypot(layout.green[0] - layout.pink[0], layout.green[1] - layout.pink[1])
					<= max_plate_spacing_m
				)
			if ok:
				d_green = math.hypot(layout.brick_xy[0] - layout.green[0], layout.brick_xy[1] - layout.green[1])
				d_pink = math.hypot(layout.brick_xy[0] - layout.pink[0], layout.brick_xy[1] - layout.pink[1])
				if abs(d_green - d_pink) >= min_near_margin_m:
					green_on_left = bool(layout.green[1] > layout.pink[1])
					near_plate = "green" if d_green < d_pink else "pink"
					stratum = (defective, green_on_left, near_plate)
					s_idx = STRATA.index(stratum)
					defective_face_counters[s_idx] += 1
					buckets[s_idx].append((s_idx, stratum, [int(seed), defective, int(face)]))
			seed += 1
		yield buckets[target_idx].pop(0)
		target_idx = (target_idx + 1) % 8


def generate_candidate_pool(
	start_seed: int,
	per_stratum: int,
	*,
	also_forbid: Sequence[int] = (),
	min_near_margin_m: float = 0.010,
) -> list[dict[str, Any]]:
	"""Generate ``8 * per_stratum`` disjoint stratified candidate cases."""
	counts = [0] * 8
	out: list[dict[str, Any]] = []
	gen = iter_stratified_candidates(start_seed, also_forbid=also_forbid, min_near_margin_m=min_near_margin_m)
	while any(c < per_stratum for c in counts):
		s_idx, stratum, case = next(gen)
		if counts[s_idx] >= per_stratum:
			continue
		counts[s_idx] += 1
		out.append(
			{
				"stratum_idx": s_idx,
				"defective": stratum[0],
				"green_on_left": stratum[1],
				"near_plate": stratum[2],
				"case": case,
			}
		)
	assert_seeds_disjoint([r["case"][0] for r in out], also_forbid=also_forbid)
	return out


# ---------------------------------------------------------------------------
# Held-brick start collection & restoration
# ---------------------------------------------------------------------------


class _HeldStartCaptured(Exception):
	"""Internal control-flow signal raised once the held-brick checkpoint is saved."""


def _make_held_tracer_cls():
	from ..agent.student_rollout import ExpertTracer

	class _HeldStartTracer(ExpertTracer):
		def __init__(self, *args, **kwargs):
			self.captured_meta: dict[str, Any] | None = None
			super().__init__(*args, **kwargs)

		def place(self, label):
			if label == "unknown":
				return "ABSTAINED_UNKNOWN"
			if self.held is None:
				err = self._grasp()
				if err:
					return err
				if self.held is None:
					return "NO_HELD_BRICK"
			ex = self.expert
			q_lift, _ = self.held
			if "green" not in self.bowls or "pink" not in self.bowls:
				return "BOWLS_NOT_PERCEIVED"
			ex.bowl_xy = np.array(self.bowls[self.target_bowl(label)])
			if not self._straight_clear(ex.last, q_lift, held=True):
				return "PLACE_RETURN_PATH_BLOCKED"

			if np.max(np.abs(ex.last - q_lift)) > 0.01:

				def release():
					yield from ex._carry(ex._move(q_lift, ex._carry_secs(q_lift, ex.p.show_move_s), "show_move"))

				err = self._execute(release())
				if err or ex.lost:
					return err or "BRICK_LOST_IN_RETURN_TO_LIFT"

			if ex.lost:
				return "BRICK_LOST_BEFORE_CARRY"
			if "green" not in self.bowls or "pink" not in self.bowls:
				return "BOWLS_NOT_PERCEIVED"
			if self._grip_from_brick is None:
				return "NO_GRIP_BELIEF"
			if not self.record.rows:
				return "NO_PRIOR_ROWS"

			q_prev = np.asarray(self.record.rows[-1][0], dtype=np.float64).copy()
			prev_action = np.asarray(self.record.rows[-1][1], dtype=np.float64).copy()
			gripper_cmd = float(self.ep.last("q_cmd")[5])
			held_grip_cmd = float(prev_action[5])

			views = self.checkpoints[-1].views if self.checkpoints else []
			self._save(list(views))
			ck_id = self.checkpoints[-1].id

			# Inspect observable grip and offline truth AFTER _save so _contact.prev is not mutated in checkpoint.
			obs = self._observe()
			jaw_est_min = float(np.min(obs["jaw_normal"]))
			bpos = self.cell.brick_pos()
			pinch = np.asarray(self.ep.last("pinch_normal"), dtype=np.float64)
			lifted_truth = bool(bpos[2] > self.layout.brick_size[2] / 2.0 + 0.03)
			pinch_truth = float(np.min(pinch))
			if jaw_est_min < GRIP_FORCE_MIN_N:
				return "OBSERVABLE_GRIP_TOO_LOW"
			if not lifted_truth or pinch_truth <= 0.02:
				return "TRUTH_BRICK_NOT_HELD"

			true_green = np.asarray(self._true_bowl_xy("green"), dtype=np.float64)
			true_pink = np.asarray(self._true_bowl_xy("pink"), dtype=np.float64)
			d_g = float(np.linalg.norm(bpos[:2] - true_green))
			d_p = float(np.linalg.norm(bpos[:2] - true_pink))
			self.captured_meta = {
				"checkpoint_id": ck_id,
				"upstream_frames": int(self.ep.n_frames),
				"q_curr": np.asarray(obs["q"], dtype=np.float64).tolist(),
				"q_prev": q_prev.tolist(),
				"prev_action": prev_action.tolist(),
				"gripper_cmd": gripper_cmd,
				"held_grip_cmd": held_grip_cmd,
				"jaw_est_min_n": jaw_est_min,
				"truth_pinch_min_n": pinch_truth,
				"held_brick_pos": bpos.tolist(),
				"perceived_bowls": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in self.bowls.items()},
				"true_bowls": {"green": true_green.tolist(), "pink": true_pink.tolist()},
				"actual_near_plate": "green" if d_g <= d_p else "pink",
				"dist_to_green_m": d_g,
				"dist_to_pink_m": d_p,
				"green_on_left": bool(true_green[1] > true_pink[1]),
				"believed_brick_size": [float(x) for x in self._believed_brick_size()],
				"true_brick_size": [float(x) for x in self.layout.brick_size],
			}
			raise _HeldStartCaptured()

	return _HeldStartTracer


def close_twin(twin: Any) -> None:
	"""Close both MuJoCo cell and ``EpisodeTrace.event_log`` (prevents Windows file locks)."""
	rec = getattr(twin, "record", None)
	elog = getattr(rec, "event_log", None) if rec is not None else None
	if elog is not None:
		try:
			elog.close()
		except Exception:
			pass
	twin.close()


def capture_held_start(
	case: Sequence[Any], scorer: Any, out_dir: Path, *, stratum: Mapping[str, Any] | None = None
) -> dict[str, Any]:
	"""Run realistic teacher prefix on ``case`` and save a reusable held-brick checkpoint to ``out_dir``."""
	from ..agent.twin_graph import Policy, build_graph
	from ..agent.twin_mujoco import sample_case
	from ..agent.twin_record import EpisodeTrace

	out_dir = Path(out_dir)
	if out_dir.exists():
		shutil.rmtree(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	tracer_cls = _make_held_tracer_cls()
	layout = sample_case(*case)
	trace = EpisodeTrace(out_dir, video=False)
	twin = tracer_cls(layout, scorer, trace, sensing="realistic")
	t0 = time.perf_counter()
	status = "failed"
	reason = None
	meta = None
	try:
		try:
			res = build_graph(twin, Policy()).invoke({}, config={"recursion_limit": 64})["result"]
			reason = f"graph_ended:{res.get('verdict')}:{[f.get('code') for f in res.get('failures', [])]}"
		except _HeldStartCaptured:
			status = "ok"
			meta = twin.captured_meta
		except Exception as exc:  # noqa: BLE001
			if twin.captured_meta is not None:
				status = "ok"
				meta = twin.captured_meta
			else:
				reason = f"{type(exc).__name__}:{exc}"
	finally:
		close_twin(twin)

	wall_s = round(time.perf_counter() - t0, 2)
	if status != "ok" or meta is None:
		shutil.rmtree(out_dir, ignore_errors=True)
		return {"ok": False, "case": list(case), "reason": reason or "unknown", "wall_s": wall_s}

	full_meta = {
		"case": list(case),
		"stratum": dict(stratum) if stratum is not None else {},
		"wall_s": wall_s,
		**meta,
	}
	(out_dir / "start_meta.json").write_text(json.dumps(full_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
	return {"ok": True, "dir": str(out_dir), "wall_s": wall_s, **full_meta}


def restore_held_start(start_dir: Path, scorer: Any, trace_dir: Path, *, video: bool = False):
	"""Restore a fresh MuJoCo ``ExpertTracer`` at the exact held-brick checkpoint stored in ``start_dir``."""
	from ..agent.student_rollout import ExpertTracer
	from ..agent.twin_mujoco import sample_case
	from ..agent.twin_record import EpisodeTrace
	from ..agent.twin_resume import load_history, load_plan, restore

	start_dir = Path(start_dir)
	start_meta = json.loads((start_dir / "start_meta.json").read_text(encoding="utf-8"))
	case = start_meta["case"]
	plan = load_plan(start_dir)
	if plan is None or not plan.checkpoints:
		raise RuntimeError(f"no checkpoints found in {start_dir}")
	ck = plan.latest
	if ck.held is None:
		raise RuntimeError(f"latest checkpoint {ck.id} in {start_dir} is not a held checkpoint")
	plan.history, plan.empty_bowl_depth = load_history(start_dir, ck)

	trace = EpisodeTrace(trace_dir, video=video)
	twin = ExpertTracer(sample_case(*case), scorer, trace, sensing="realistic")
	restore(twin, plan)
	return twin, start_meta


# ---------------------------------------------------------------------------
# Observable-only Above-Plate Handoff Monitor & Open-Jaw-Only Release
# ---------------------------------------------------------------------------


def _box_corners(tf: np.ndarray, size: Sequence[float]) -> np.ndarray:
	lx, ly, lz = (float(v) for v in size)
	hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
	local = np.array(
		[
			[-hx, -hy, -hz],
			[-hx, -hy, hz],
			[-hx, hy, -hz],
			[-hx, hy, hz],
			[hx, -hy, -hz],
			[hx, -hy, hz],
			[hx, hy, -hz],
			[hx, hy, hz],
		],
		dtype=np.float64,
	)
	return local @ tf[:3, :3].T + tf[:3, 3]


def _tf_from_pos_quat_xyzw(pos: Sequence[float], quat_xyzw: Sequence[float]) -> np.ndarray:
	from ..mujoco_cell.grasp_geometry import quat_xyzw_to_mat

	tf = np.eye(4, dtype=np.float64)
	tf[:3, :3] = quat_xyzw_to_mat(np.asarray(quat_xyzw, dtype=np.float64))
	tf[:3, 3] = np.asarray(pos, dtype=np.float64)
	return tf


class AbovePlateHandoffMonitor:
	"""Independent observable-only above-plate stability monitor (NEVER reads instruction, NEVER commands arm)."""

	def __init__(
		self,
		target_height_m: float,
		*,
		tol_m: float = SORT_HEIGHT_TOL_M,
		tol_down_m: float | None = None,
		tol_up_m: float | None = None,
		clearance_bias_m: float = 0.0,
		hold_frames: int = SORT_HOLD_FRAMES,
		edge_margin_m: float = SORT_EDGE_MARGIN_M,
		max_horiz_speed_mps: float = SORT_MAX_HORIZ_SPEED_MPS,
		grip_force_min_n: float = GRIP_FORCE_MIN_N,
	) -> None:
		self.target_height_m = float(target_height_m)
		self.tol_m = float(tol_m)
		self.tol_down_m = float(tol_m if tol_down_m is None else tol_down_m)
		self.tol_up_m = float(tol_m if tol_up_m is None else tol_up_m)
		self.clearance_bias_m = float(clearance_bias_m)
		self.hold_frames = int(hold_frames)
		self.edge_margin_m = float(edge_margin_m)
		self.max_horiz_speed_mps = float(max_horiz_speed_mps)
		self.grip_force_min_n = float(grip_force_min_n)

		self._prev_xy_est: np.ndarray | None = None
		self._prev_xy_truth: np.ndarray | None = None
		self._streak: int = 0
		self._streak_plate: str | None = None
		self.frames: list[dict[str, Any]] = []

	def observe(self, twin: Any, obs: Mapping[str, Any]) -> dict[str, Any]:
		"""Record one frame of observable handoff criteria (plus offline truth audit)."""
		grip_lost = bool(twin.expert.lost)
		jaw_min = float(np.min(obs["jaw_normal"]))
		held_est = bool((jaw_min >= self.grip_force_min_n) and (not grip_lost))

		perception_ok = twin._grip_from_brick is not None and "green" in twin.bowls and "pink" in twin.bowls
		if perception_ok:
			tf_est = twin._grip_pose() @ twin._grip_from_brick
			bsize_est = twin._believed_brick_size()
			corners_est = _box_corners(tf_est, bsize_est)
			xy_est = tf_est[:2, 3].copy()
			z_min_est = float(np.min(corners_est[:, 2]))
			clearance_est = z_min_est - BOWL_H
			horiz_speed_est = (
				float("inf") if self._prev_xy_est is None else float(np.linalg.norm(xy_est - self._prev_xy_est) * FPS)
			)
			self._prev_xy_est = xy_est
			margins_est: dict[str, float] = {}
			for plate in SORT_PLATES:
				bxy = np.asarray(twin.bowls[plate], dtype=np.float64)
				r_max = float(np.max(np.hypot(corners_est[:, 0] - bxy[0], corners_est[:, 1] - bxy[1])))
				margins_est[plate] = BOWL_R - r_max
			best_plate = max(margins_est, key=lambda k: margins_est[k])
			plate_est = best_plate if margins_est[best_plate] >= self.edge_margin_m else None
		else:
			clearance_est = float("nan")
			horiz_speed_est = float("inf")
			margins_est = {}
			plate_est = None

		clearance_corr = clearance_est - self.clearance_bias_m if math.isfinite(clearance_est) else float("nan")
		height_ok = math.isfinite(clearance_corr) and (
			(self.target_height_m - self.tol_down_m) <= clearance_corr <= (self.target_height_m + self.tol_up_m)
		)
		speed_ok = math.isfinite(horiz_speed_est) and horiz_speed_est < self.max_horiz_speed_mps
		frame_ok = bool(perception_ok and held_est and (plate_est is not None) and height_ok and speed_ok)

		if frame_ok and plate_est == self._streak_plate:
			self._streak += 1
		elif frame_ok:
			self._streak = 1
			self._streak_plate = plate_est
		else:
			self._streak = 0
			self._streak_plate = None

		# Offline ground-truth audit (NEVER used by monitor decisions!)
		true_pos = twin.cell.brick_pos()
		true_quat = twin.cell.brick_quat_xyzw()
		tf_true = _tf_from_pos_quat_xyzw(true_pos, true_quat)
		corners_true = _box_corners(tf_true, twin.layout.brick_size)
		clearance_true = float(np.min(corners_true[:, 2])) - BOWL_H
		horiz_speed_true = (
			float("inf")
			if self._prev_xy_truth is None
			else float(np.linalg.norm(true_pos[:2] - self._prev_xy_truth) * FPS)
		)
		self._prev_xy_truth = true_pos[:2].copy()
		margins_true = {}
		for plate in SORT_PLATES:
			bxy = np.asarray(twin._true_bowl_xy(plate), dtype=np.float64)
			r_max = float(np.max(np.hypot(corners_true[:, 0] - bxy[0], corners_true[:, 1] - bxy[1])))
			margins_true[plate] = BOWL_R - r_max
		best_true = max(margins_true, key=lambda k: margins_true[k])
		plate_true = best_true if margins_true[best_true] >= self.edge_margin_m else None

		row = {
			"perception_ok": perception_ok,
			"held_est": held_est,
			"jaw_min_n": jaw_min,
			"plate_est": plate_est,
			"margins_est_m": margins_est,
			"clearance_est_m": clearance_est,
			"clearance_corr_m": clearance_corr,
			"horiz_speed_est_mps": horiz_speed_est,
			"height_ok": height_ok,
			"speed_ok": speed_ok,
			"frame_ok": frame_ok,
			"streak": self._streak,
			"streak_plate": self._streak_plate,
			"truth_audit": {
				"plate_true": plate_true,
				"margins_true_m": margins_true,
				"clearance_true_m": clearance_true,
				"horiz_speed_true_mps": horiz_speed_true,
			},
		}
		self.frames.append(row)
		return row

	def window_ready(self) -> tuple[bool, str | None]:
		if self._streak >= self.hold_frames and self._streak_plate is not None:
			return True, self._streak_plate
		return False, None

	def evaluate_ready(self) -> dict[str, Any]:
		"""Evaluate READY at the current observation (called ONLY when policy/script reports READY)."""
		if not self.frames:
			return {"accepted": False, "detected_plate": None, "reason": "perception_missing"}
		last = self.frames[-1]
		ready, plate = self.window_ready()
		if ready:
			return {
				"accepted": True,
				"detected_plate": plate,
				"reason": "accepted",
				"clearance_est_m": last["clearance_est_m"],
				"clearance_corr_m": last["clearance_corr_m"],
				"horiz_speed_est_mps": last["horiz_speed_est_mps"],
				"margin_est_m": last["margins_est_m"].get(plate),
				"truth_audit": last["truth_audit"],
			}
		if not last["perception_ok"]:
			reason = "perception_missing"
		elif not last["held_est"]:
			reason = "grip_lost"
		elif last["plate_est"] is None:
			reason = "outside_plate"
		elif not last["height_ok"]:
			reason = "height_out_of_range"
		elif not last["speed_ok"]:
			reason = "moving"
		else:
			reason = "unsettled_lt_5_frames"
		return {
			"accepted": False,
			"detected_plate": last["plate_est"],
			"reason": reason,
			"clearance_est_m": last["clearance_est_m"],
			"clearance_corr_m": last["clearance_corr_m"],
			"horiz_speed_est_mps": last["horiz_speed_est_mps"],
			"margins_est_m": last["margins_est_m"],
			"streak": last["streak"],
			"truth_audit": last["truth_audit"],
		}


def _update_lost_watch(twin: Any, obs: Mapping[str, Any]) -> bool:
	p = twin.expert.p
	f = np.asarray(obs["jaw_normal"], dtype=np.float64)
	dual = bool(f[0] > p.lost_force_n and f[1] > p.lost_force_n)
	twin.expert._no_dual = 0 if dual else twin.expert._no_dual + 1
	if twin.expert._no_dual >= p.lost_frames:
		twin.expert.lost = True
	return bool(twin.expert.lost)


def _step_and_check(
	twin: Any,
	obs: Mapping[str, Any],
	raw_target: np.ndarray,
	phase: str = "place",
) -> dict[str, Any]:
	ex = twin.expert
	target = np.clip(np.asarray(raw_target, dtype=np.float64), ex._lo, ex._hi)
	ex.clipped_frames += bool(np.any(target != raw_target))
	ex.last = target.copy()
	ex._frame_idx += 1
	err = twin._apply_target(obs, target, phase)
	sub_unint = float(np.max(twin.ep.last("substep_unintended")))
	jaw_env = float(twin.ep.jaw_env_force[-1])
	return {
		"fault": err,
		"robot_contact_n": sub_unint,
		"jaw_env_contact_n": jaw_env,
		"robot_collision": sub_unint > ROBOT_COLLISION_LIMIT_N,
		"jaw_env_collision": jaw_env > JAW_ENV_COLLISION_LIMIT_N,
		"target": target,
	}


def blend_action_chunk_prefix(
	prev_tail: np.ndarray | Sequence[Sequence[float]],
	new_actions: np.ndarray | Sequence[Sequence[float]],
	blend_frames: int,
) -> np.ndarray:
	"""Smoothly cosine-blend the first ``blend_frames`` arm joints (0..4) across a replanning boundary."""
	out = np.asarray(new_actions, dtype=np.float64).copy()
	tail = np.asarray(prev_tail, dtype=np.float64)
	k = min(int(blend_frames), len(tail), len(out))
	if k <= 0:
		return out
	for j in range(k):
		w = 0.5 * (1.0 - math.cos(math.pi * (j + 1) / (k + 1)))
		out[j, :5] = (1.0 - w) * tail[j, :5] + w * out[j, :5]
	return out


def temporal_ensemble_arm_cmd(
	chunk_history: Sequence[tuple[int, np.ndarray]],
	step_idx: int,
	decay: float,
) -> np.ndarray:
	"""Recency-weighted average of all predicted chunks covering ``step_idx`` on arm joints 0..4."""
	weighted_sum = np.zeros(5, dtype=np.float64)
	w_total = 0.0
	for anchor, actions in chunk_history:
		age = int(step_idx) - int(anchor)
		if 0 <= age < len(actions):
			w = math.exp(-float(decay) * float(age))
			weighted_sum += w * np.asarray(actions[age, :5], dtype=np.float64)
			w_total += w
	if w_total <= 0.0:
		raise ValueError(f"no overlapping chunks cover step_idx={step_idx}")
	return weighted_sum / w_total


def causal_ema_arm_cmd(
	raw_arm: np.ndarray | Sequence[float],
	ema_state: np.ndarray | Sequence[float],
	alpha: float,
) -> np.ndarray:
	"""Causal first-order EMA on arm joints 0..4: ``alpha * raw + (1 - alpha) * prev``."""
	a = float(alpha)
	return a * np.asarray(raw_arm, dtype=np.float64)[:5] + (1.0 - a) * np.asarray(ema_state, dtype=np.float64)[:5]


def load_frozen_inference_policy(ckpt_dir: str | Path | None) -> dict[str, Any] | None:
	"""Load ``inference_policy.json`` co-located inside a trained checkpoint directory, if present."""
	if ckpt_dir is None:
		return None
	p = Path(ckpt_dir) / "inference_policy.json"
	if not p.is_file():
		return None
	return json.loads(p.read_text(encoding="utf-8"))


def _post_ready_passive_hold(
	twin: Any,
	obs: Mapping[str, Any],
	monitor: AbovePlateHandoffMonitor,
	*,
	target_plate: str,
	held_grip_cmd: float,
	post_ready_hold_frames: int,
) -> dict[str, Any]:
	"""Freeze commanded arm pose with zero correction for up to ``post_ready_hold_frames`` until monitor passes."""
	ev0 = monitor.evaluate_ready()
	max_robot_n = 0.0
	max_jaw_env_n = 0.0
	robot_collisions = 0
	jaw_env_collisions = 0

	if ev0["accepted"]:
		outcome = (
			"ready_accepted" if ev0["detected_plate"] == target_plate else f"wrong_plate_ready:{ev0['detected_plate']}"
		)
		return {
			"outcome": outcome,
			"ready_eval": ev0,
			"ready_eval_at_signal": ev0,
			"post_ready_hold_used": 0,
			"robot_collisions": 0,
			"jaw_env_collisions": 0,
			"max_robot_n": 0.0,
			"max_jaw_env_n": 0.0,
		}

	if twin.expert.lost:
		return {
			"outcome": "brick_lost",
			"ready_eval": ev0,
			"ready_eval_at_signal": ev0,
			"post_ready_hold_used": 0,
			"robot_collisions": 0,
			"jaw_env_collisions": 0,
			"max_robot_n": 0.0,
			"max_jaw_env_n": 0.0,
		}

	n_hold = int(post_ready_hold_frames)
	if n_hold <= 0:
		return {
			"outcome": f"ready_rejected:{ev0['reason']}",
			"ready_eval": ev0,
			"ready_eval_at_signal": ev0,
			"post_ready_hold_used": 0,
			"robot_collisions": 0,
			"jaw_env_collisions": 0,
			"max_robot_n": 0.0,
			"max_jaw_env_n": 0.0,
		}

	q_hold = np.asarray(twin.expert.last, dtype=np.float64).copy()
	q_hold[5] = float(held_grip_cmd)

	ev = ev0
	used = 0
	cur_obs = obs
	outcome: str | None = None
	for h_i in range(1, n_hold + 1):
		st = _step_and_check(twin, cur_obs, q_hold, "place")
		max_robot_n = max(max_robot_n, st["robot_contact_n"])
		max_jaw_env_n = max(max_jaw_env_n, st["jaw_env_contact_n"])
		robot_collisions += int(st["robot_collision"])
		jaw_env_collisions += int(st["jaw_env_collision"])
		used = h_i
		if st["fault"]:
			outcome = f"fault:{st['fault']}"
			break
		cur_obs = twin._observe()
		if _update_lost_watch(twin, cur_obs):
			outcome = "brick_lost"
			break
		monitor.observe(twin, cur_obs)
		ev = monitor.evaluate_ready()
		if ev["accepted"]:
			break

	if outcome is None:
		if ev["accepted"]:
			outcome = (
				"ready_accepted"
				if ev["detected_plate"] == target_plate
				else f"wrong_plate_ready:{ev['detected_plate']}"
			)
		else:
			outcome = f"ready_rejected:{ev['reason']}"

	return {
		"outcome": outcome,
		"ready_eval": ev,
		"ready_eval_at_signal": ev0,
		"post_ready_hold_used": used,
		"robot_collisions": robot_collisions,
		"jaw_env_collisions": jaw_env_collisions,
		"max_robot_n": max_robot_n,
		"max_jaw_env_n": max_jaw_env_n,
	}


def run_open_jaw_only_release(twin: Any, target_plate: str) -> dict[str, Any]:
	"""Hold current arm joints fixed, open gripper only, let brick settle, retreat vertically, and check drop."""
	from ..mujoco_cell.physics_expert import _min_jerk

	ex = twin.expert
	p = ex.p
	q_hold = ex.last.copy()

	# 1. Open gripper only over p.open_ramp_s (arm joints 0..4 stay exactly q_hold[:5])
	n_open = max(2, round(p.open_ramp_s * FPS) + 1)
	fault = None
	for s in _min_jerk(n_open)[1:]:
		obs = twin._observe()
		cmd = q_hold.copy()
		cmd[5] = q_hold[5] + float(s) * (p.open_g - q_hold[5])
		st = _step_and_check(twin, obs, cmd, "place")
		if st["fault"]:
			fault = st["fault"]
			break

	# 2. Wait for brick to settle
	if fault is None:
		still = 0
		n_settle_max = max(1, round(p.settle_timeout_s * FPS))
		q_open = q_hold.copy()
		q_open[5] = p.open_g
		for _ in range(n_settle_max):
			obs = twin._observe()
			v = float(np.linalg.norm(twin.cell.brick_vel()[0]))
			still = still + 1 if v < p.settle_speed_mps else 0
			if still >= p.settle_frames:
				break
			st = _step_and_check(twin, obs, q_open, "place")
			if st["fault"]:
				fault = st["fault"]
				break

	# 3. Retreat vertically (+retreat_dz_m) with open gripper
	if fault is None:
		obs = twin._observe()
		roll = float(ex.last[4])
		q_up = ex._ik(obs["tcp"] + np.array([0.0, 0.0, p.retreat_dz_m]), ex.last, roll)
		q_up[5] = p.open_g
		for cmd, ph in ex._move(q_up, p.retreat_s, "place"):
			obs = twin._observe()
			st = _step_and_check(twin, obs, cmd, ph)
			if st["fault"]:
				fault = st["fault"]
				break

	brick_pos = twin.cell.brick_pos()
	settled_plate = None
	dists = {}
	for slot in SORT_PLATES:
		txy = np.asarray(twin._true_bowl_xy(slot), dtype=np.float64)
		d = float(np.linalg.norm(brick_pos[:2] - txy))
		dists[slot] = d
		if d < BOWL_R and brick_pos[2] < 0.055:
			settled_plate = slot

	return {
		"fault": fault,
		"settled_plate": settled_plate,
		"settled_in_target": settled_plate == target_plate,
		"settled_brick_pos": brick_pos.tolist(),
		"settled_dist_to_target_m": dists[target_plate],
	}


def _solve_above_plate_hold_q(twin: Any, target_plate: str, target_height_m: float, held_grip_cmd: float):
	from ..mujoco_cell.layout import release_point

	ex = twin.expert
	bxy = np.asarray(twin.bowls[target_plate], dtype=np.float64)
	rxy = np.asarray(release_point((float(bxy[0]), float(bxy[1]))), dtype=np.float64)
	bsize = twin._believed_brick_size()
	roll = float(ex.p.place_roll)
	q = ex.last.copy()
	q[5] = held_grip_cmd

	# Initial guess: put TCP over rxy at BOWL_H + target_height_m + brick_z/2 + small gripper offset
	pos0, _ = ex.kin.site_pose(q)
	tcp_target = np.array([rxy[0], rxy[1], BOWL_H + target_height_m + 0.05], dtype=np.float64)
	for _ in range(6):
		q = ex._ik(tcp_target, q, roll)
		q[5] = held_grip_cmd
		pos, rot = ex.kin.site_pose(q)
		tf_grip = np.eye(4, dtype=np.float64)
		tf_grip[:3, :3] = rot
		tf_grip[:3, 3] = pos
		tf_brick = tf_grip @ twin._grip_from_brick
		corners = _box_corners(tf_brick, bsize)
		d_xy = rxy - tf_brick[:2, 3]
		d_z = (BOWL_H + target_height_m) - float(np.min(corners[:, 2]))
		tcp_target = pos + np.array([d_xy[0], d_xy[1], d_z], dtype=np.float64)
		if float(np.linalg.norm(d_xy)) < 1e-4 and abs(d_z) < 1e-4:
			break
	q = ex._ik(tcp_target, q, roll)
	q[5] = held_grip_cmd
	return q, tcp_target, rxy, roll


class HoverDescendSchedule:
	"""r1c DAgger teacher phases after the planned move: settle above the plate at +hover, vertical descent at a
	constant speed to the hand-off height, then hold. READY is only allowed in ``hold`` after ``stable_n`` consecutive
	frames with |vz| < vz_max, |v_xy| < vh_max and |height error| < height_tol (so no end label can land in the descent).
	"""

	def __init__(
		self,
		hover_m: float = 0.015,
		speed_mps: float = 0.012,
		fps: int = 30,
		settle_max_frames: int = 45,
		stable_n: int = 5,
		vz_max_mps: float = 0.005,
		vh_max_mps: float = 0.010,
		height_tol_m: float = 0.003,
	) -> None:
		self.hover_m = float(hover_m)
		self.speed_mps = float(speed_mps)
		self.fps = int(fps)
		self.settle_max_frames = int(settle_max_frames)
		self.stable_n = int(stable_n)
		self.vz_max = float(vz_max_mps)
		self.vh_max = float(vh_max_mps)
		self.height_tol = float(height_tol_m)
		self.phase = "settle"
		self.h_off_m = self.hover_m
		self.stable = 0
		self.settle_frames = 0
		self.prev_tcp: np.ndarray | None = None
		self.descent_start_frame: int | None = None
		self.descent_end_frame: int | None = None
		self.descent_start_tcp: np.ndarray | None = None

	def update(self, frame: int, tcp: np.ndarray, height_err_m: float) -> None:
		tcp = np.asarray(tcp, dtype=np.float64)
		if self.prev_tcp is None:
			v = np.zeros(3)
		else:
			v = (tcp - self.prev_tcp) * self.fps
		self.prev_tcp = tcp.copy()
		still = abs(float(v[2])) < self.vz_max and float(np.linalg.norm(v[:2])) < self.vh_max
		if self.phase == "settle":
			self.settle_frames += 1
			self.stable = self.stable + 1 if still else 0
			if self.stable >= self.stable_n or self.settle_frames >= self.settle_max_frames:
				self.phase = "descend"
				self.descent_start_frame = int(frame)
				self.descent_start_tcp = tcp.copy()
				self.stable = 0
		elif self.phase == "descend":
			self.h_off_m = max(0.0, self.h_off_m - self.speed_mps / self.fps)
			if self.h_off_m <= 0.0:
				self.phase = "hold"
				self.descent_end_frame = int(frame) + 1
				self.stable = 0
		else:
			self.stable = self.stable + 1 if (still and abs(float(height_err_m)) < self.height_tol) else 0

	def ready_allowed(self) -> bool:
		return self.phase == "hold" and self.stable >= self.stable_n


def descent_end_label_leakage(ready_frame: int | None, descent_start: int | None, descent_end: int | None) -> int:
	"""1 if the episode's end label (READY frame, end target 0) lies inside or before the end of the descent phase."""
	if ready_frame is None:
		return 0
	if descent_start is None or descent_end is None:
		return 1
	return int(int(ready_frame) < int(descent_end))


def noclimb_transit_waypoint(
	tcp_now: Sequence[float],
	tcp_hold: Sequence[float],
	transfer_z_m: float,
	*,
	min_descent_m: float = 0.040,
	skip_m: float = 0.020,
) -> np.ndarray | None:
	"""Transit waypoint of the ``noclimb`` DAgger teacher (None = go straight to the hold pose).

	Same plan shape as the BC demo teacher (transit point above the hold pose, then descend), but the transit height
	is the demo's (max(transfer_z, hold + 45 mm)) capped at the current TCP height, so the teacher never climbs to
	transit height from a mid-carry state. It is floored at hold + ``min_descent_m`` so the last leg is a real
	vertical descent, which is where the demo's READY timing comes from (READY fires as the descent decelerates into
	the monitor window). The waypoint is skipped when it is within ``skip_m`` of the current TCP: a near-zero first
	leg would still last the 0.9 s minimum move time and teach a stationary hover.
	"""
	now = np.asarray(tcp_now, dtype=np.float64)
	hold = np.asarray(tcp_hold, dtype=np.float64)
	z_demo = max(float(transfer_z_m), float(hold[2]) + 0.045)
	z_t = max(min(float(now[2]), z_demo), float(hold[2]) + float(min_descent_m))
	wp = np.array([hold[0], hold[1], z_t], dtype=np.float64)
	if float(np.linalg.norm(wp - now)) < float(skip_m):
		return None
	return wp


def run_teacher_carry_and_hold(
	twin: Any,
	start_meta: Mapping[str, Any],
	target_plate: str,
	target_height_m: float,
	*,
	max_frames: int = SORT_MAX_CARRY_FRAMES,
	record_frames: bool = False,
	do_release: bool = True,
	clearance_bias_m: float = 0.0,
	tol_down_m: float | None = None,
	tol_up_m: float | None = None,
	monitor_target_height_m: float | None = None,
	record_terminal_zero_frame: bool = False,
	post_ready_hold_frames: int = 0,
	record_trace: bool = False,
	takeover: str = "transit",
	takeover_clear_margin_m: float = 0.015,
	hover_schedule: HoverDescendSchedule | None = None,
	noclimb_min_descent_m: float = 0.040,
) -> dict[str, Any]:
	"""Execute realistic observable teacher carry-to-above-plate + hold + monitor + optional open-jaw release.

	``takeover="transit"`` (default, used for every BC demo so far) plans transit height -> descend.
	``takeover="direct"`` (DAgger takeover from a mid-carry student state) plans one smooth joint move straight to
	the hold pose; only if the believed brick bottom is less than ``takeover_clear_margin_m`` above the plate rims
	(BOWL_H) does it first lift vertically, and then only up to that margin.
	``takeover="noclimb"`` (DAgger) keeps the demo plan (transit point, then descend, same timing law and READY rule)
	but caps the transit height at the current TCP height, see :func:`noclimb_transit_waypoint`.
	"""
	from .client_policy import extract_student_images

	ex = twin.expert
	p = ex.p
	held_grip_cmd = float(start_meta["held_grip_cmd"])
	monitor = AbovePlateHandoffMonitor(
		target_height_m if monitor_target_height_m is None else float(monitor_target_height_m),
		tol_down_m=tol_down_m,
		tol_up_m=tol_up_m,
		clearance_bias_m=clearance_bias_m,
	)

	q_hold, tcp_hold, rxy, roll = _solve_above_plate_hold_q(twin, target_plate, target_height_m, held_grip_cmd)
	hov = hover_schedule
	if hov is not None:
		if post_ready_hold_frames > 0:
			raise ValueError("hover_schedule is not supported with post_ready_hold_frames")
		if takeover != "direct":
			raise ValueError("hover_schedule requires takeover='direct'")
		# Planned move goes to the pre-hand-off pose (hold height + hover); the servo then settles/descends/holds.
		q_hold, tcp_hold_pre, _, _ = _solve_above_plate_hold_q(
			twin, target_plate, target_height_m + hov.hover_m, held_grip_cmd
		)
		tcp_hold = tcp_hold_pre - np.array([0.0, 0.0, hov.hover_m])
	takeover_lift_m = 0.0
	if takeover == "direct":
		tf_now = twin._grip_pose() @ twin._grip_from_brick
		bottom_clear = float(np.min(_box_corners(tf_now, twin._believed_brick_size())[:, 2])) - BOWL_H
		tcp_now = np.asarray(twin.cell.tcp_pos(), dtype=np.float64)
		if bottom_clear < takeover_clear_margin_m:
			takeover_lift_m = float(takeover_clear_margin_m - bottom_clear)
			tcp_transit = np.array([tcp_now[0], tcp_now[1], tcp_now[2] + takeover_lift_m], dtype=np.float64)
		else:
			tcp_transit = None
	elif takeover == "transit":
		tcp_transit = np.array([tcp_hold[0], tcp_hold[1], max(p.transfer_z_m, tcp_hold[2] + 0.045)], dtype=np.float64)
	elif takeover == "noclimb":
		tcp_now = np.asarray(twin.cell.tcp_pos(), dtype=np.float64)
		tcp_transit = noclimb_transit_waypoint(tcp_now, tcp_hold, p.transfer_z_m, min_descent_m=noclimb_min_descent_m)
		if tcp_transit is not None:
			takeover_lift_m = max(0.0, float(tcp_transit[2] - tcp_now[2]))
	else:
		raise ValueError(f"unknown takeover mode {takeover!r}")
	q_transit = ex._ik(tcp_transit, ex.last, roll) if tcp_transit is not None else ex.last.copy()
	q_transit[5] = held_grip_cmd

	# Plan smooth min-jerk carry segments (transit + descend; direct takeover skips the first leg)
	planned_cmds: list[np.ndarray] = []
	for cmd, _ in ex._move(q_transit, ex._carry_secs(q_transit, 0.9), "place") if tcp_transit is not None else ():
		c = cmd.copy()
		c[5] = held_grip_cmd
		planned_cmds.append(c)
	# Temporarily advance ex.last just for planning second leg duration, then restore ex.last!
	saved_last = ex.last.copy()
	if planned_cmds:
		ex.last = planned_cmds[-1].copy()
	for cmd, _ in ex._move(q_hold, ex._carry_secs(q_hold, 0.9), "place"):
		c = cmd.copy()
		c[5] = held_grip_cmd
		planned_cmds.append(c)
	ex.last = saved_last

	q_prev = np.asarray(start_meta["q_prev"], dtype=np.float64).copy()
	prev_action = np.asarray(start_meta["prev_action"], dtype=np.float64).copy()

	robot_collisions = 0
	jaw_env_collisions = 0
	max_robot_n = 0.0
	max_jaw_env_n = 0.0
	motion_triggers = 0
	wrong_plate_triggers = 0
	ready_signal_frame: int | None = None
	first_ready_frame: int | None = None
	post_ready_hold_used = 0
	ready_eval: dict[str, Any] | None = None
	ready_eval_at_signal: dict[str, Any] | None = None
	has_terminal_zero = False
	outcome = "timeout"

	recorded_rows: list[dict[str, Any]] = []
	recorded_images: dict[str, list[np.ndarray]] = {k: [] for k in STUDENT_CAMERA_NAMES}
	trace_rows: list[dict[str, Any]] = []

	corr = np.zeros(3, dtype=np.float64)
	bsize = twin._believed_brick_size()
	n_planned = len(planned_cmds)
	tcp_z_first: list[float] = []
	hover_ignored_triggers = 0
	hover_offset_xy: float | None = None
	hover_brick_offset_xy: float | None = None

	def _compute_teacher_cmd(idx: int) -> np.ndarray:
		nonlocal corr
		if idx < n_planned:
			return planned_cmds[idx]
		# Gentle closed-loop hold servo based on believed brick pose (observable only!)
		h_off = hov.h_off_m if hov is not None else 0.0
		tf_est = twin._grip_pose() @ twin._grip_from_brick
		corners_est = _box_corners(tf_est, bsize)
		err_xyz = np.array(
			[
				rxy[0] - float(tf_est[0, 3]),
				rxy[1] - float(tf_est[1, 3]),
				(BOWL_H + target_height_m + h_off) - float(np.min(corners_est[:, 2])),
			],
			dtype=np.float64,
		)
		corr = np.clip(corr + 0.20 * err_xyz, -0.025, 0.025)
		c = ex._ik(tcp_hold + np.array([0.0, 0.0, h_off]) + corr, ex.last, roll)
		c[5] = held_grip_cmd
		return c

	for step_idx in range(max_frames):
		obs = twin._observe()
		if step_idx > 0 and _update_lost_watch(twin, obs):
			outcome = "brick_lost"
			break

		mon_row = monitor.observe(twin, obs)
		win_ready, win_plate = monitor.window_ready()
		is_moving_phase = step_idx < n_planned
		if step_idx <= 30:
			tcp_z_first.append(float(np.asarray(obs["tcp"], dtype=np.float64)[2]))
		if hov is not None and not is_moving_phase:
			tf_b = twin._grip_pose() @ twin._grip_from_brick
			h_err = float(np.min(_box_corners(tf_b, bsize)[:, 2])) - (BOWL_H + target_height_m)
			was_settle = hov.phase == "settle"
			hov.update(step_idx, np.asarray(obs["tcp"], dtype=np.float64), h_err)
			if was_settle and hov.phase == "descend":
				hover_offset_xy = float(np.linalg.norm(np.asarray(obs["tcp"], dtype=np.float64)[:2] - tcp_hold[:2]))
				hover_brick_offset_xy = float(np.linalg.norm(rxy - tf_b[:2, 3]))
		if hov is not None and win_ready and not hov.ready_allowed():
			hover_ignored_triggers += 1
			win_ready = False

		if post_ready_hold_frames > 0 and not is_moving_phase:
			ready_signal_frame = step_idx
			hold_res = _post_ready_passive_hold(
				twin,
				obs,
				monitor,
				target_plate=target_plate,
				held_grip_cmd=held_grip_cmd,
				post_ready_hold_frames=post_ready_hold_frames,
			)
			robot_collisions += hold_res["robot_collisions"]
			jaw_env_collisions += hold_res["jaw_env_collisions"]
			max_robot_n = max(max_robot_n, hold_res["max_robot_n"])
			max_jaw_env_n = max(max_jaw_env_n, hold_res["max_jaw_env_n"])
			post_ready_hold_used = hold_res["post_ready_hold_used"]
			first_ready_frame = step_idx + post_ready_hold_used
			ready_eval = hold_res["ready_eval"]
			ready_eval_at_signal = hold_res["ready_eval_at_signal"]
			outcome = hold_res["outcome"]
			break

		if win_ready:
			if is_moving_phase:
				motion_triggers += 1
			if win_plate == target_plate:
				ready_signal_frame = step_idx
				first_ready_frame = step_idx
				ready_eval = monitor.evaluate_ready()
				ready_eval_at_signal = ready_eval
				outcome = "ready_accepted" if ready_eval["accepted"] else f"ready_rejected:{ready_eval['reason']}"
				if record_frames and record_terminal_zero_frame and ready_eval["accepted"]:
					hold_cmd = np.clip(
						np.asarray(prev_action if recorded_rows else _compute_teacher_cmd(step_idx), dtype=np.float64),
						ex._lo,
						ex._hi,
					)
					hold_cmd[5] = held_grip_cmd
					imgs = extract_student_images(twin.record._render(twin.cell))
					for cam_name in STUDENT_CAMERA_NAMES:
						recorded_images[cam_name].append(imgs[cam_name])
					recorded_rows.append(
						{
							"q_t": np.asarray(obs["q"], dtype=np.float32).copy(),
							"q_prev": q_prev.astype(np.float32).copy(),
							"prev_action": prev_action.astype(np.float32).copy(),
							"gripper_cmd": float(obs["gripper_cmd"]),
							"action": hold_cmd.astype(np.float32),
							"segment_frame": int(step_idx),
						}
					)
					has_terminal_zero = True
				break
			else:
				wrong_plate_triggers += 1

		cmd = _compute_teacher_cmd(step_idx)
		clipped_cmd = np.clip(cmd, ex._lo, ex._hi)

		if record_trace:
			trace_rows.append(
				{
					"step": int(step_idx),
					"q_t": np.asarray(obs["q"], dtype=np.float64)[:5].tolist(),
					"cmd": clipped_cmd[:5].tolist(),
					"tcp_pos": np.asarray(obs["tcp"], dtype=np.float64).tolist(),
					"brick_pos": np.asarray(twin.cell.brick_pos(), dtype=np.float64).tolist(),
					"clearance_true_m": float(mon_row["truth_audit"]["clearance_true_m"]),
					"clearance_est_m": float(mon_row["clearance_est_m"]),
					"clearance_corr_m": float(mon_row["clearance_corr_m"]),
					"jaw_min_n": float(mon_row["jaw_min_n"]),
					"horiz_speed_est_mps": float(mon_row["horiz_speed_est_mps"]),
				}
			)

		if record_frames:
			imgs = extract_student_images(twin.record._render(twin.cell))
			for cam_name in STUDENT_CAMERA_NAMES:
				recorded_images[cam_name].append(imgs[cam_name])
			recorded_rows.append(
				{
					"q_t": np.asarray(obs["q"], dtype=np.float32).copy(),
					"q_prev": q_prev.astype(np.float32).copy(),
					"prev_action": prev_action.astype(np.float32).copy(),
					"gripper_cmd": float(obs["gripper_cmd"]),
					"action": clipped_cmd.astype(np.float32),
					"segment_frame": int(step_idx),
				}
			)

		st = _step_and_check(twin, obs, cmd, "place")
		q_prev = np.asarray(obs["q"], dtype=np.float64).copy()
		prev_action = st["target"].copy()
		max_robot_n = max(max_robot_n, st["robot_contact_n"])
		max_jaw_env_n = max(max_jaw_env_n, st["jaw_env_contact_n"])
		robot_collisions += int(st["robot_collision"])
		jaw_env_collisions += int(st["jaw_env_collision"])
		if st["fault"]:
			outcome = f"fault:{st['fault']}"
			break

	release_res = None
	if outcome == "ready_accepted" and do_release:
		release_res = run_open_jaw_only_release(twin, target_plate)
	elif outcome.startswith("wrong_plate_ready:") and do_release:
		release_res = run_open_jaw_only_release(twin, target_plate)

	# Check offline truth at READY (or end)
	ready_truth = (ready_eval or {}).get("truth_audit") or {}
	out_dict: dict[str, Any] = {
		"target_plate": target_plate,
		"target_height_m": float(target_height_m),
		"outcome": outcome,
		"ready_accepted": outcome == "ready_accepted",
		"ready_signal_frame": ready_signal_frame,
		"ready_frame": first_ready_frame,
		"post_ready_hold_used": int(post_ready_hold_used),
		"has_terminal_zero_frame": has_terminal_zero,
		"carry_frames": int(
			first_ready_frame if first_ready_frame is not None else len(recorded_rows) or len(monitor.frames)
		),
		"planned_frames": int(n_planned),
		"brick_lost": bool(ex.lost),
		"robot_collision_frames": int(robot_collisions),
		"jaw_env_collision_frames": int(jaw_env_collisions),
		"collision_any": bool(robot_collisions > 0 or jaw_env_collisions > 0),
		"max_robot_contact_n": round(max_robot_n, 4),
		"max_jaw_env_contact_n": round(max_jaw_env_n, 4),
		"motion_triggers": int(motion_triggers),
		"wrong_plate_triggers": int(wrong_plate_triggers),
		"takeover": takeover,
		"takeover_lift_m": round(takeover_lift_m, 5),
		"max_up_first30_m": round(max(0.0, max(tcp_z_first) - tcp_z_first[0]), 5) if tcp_z_first else 0.0,
		"hover": None
		if hov is None
		else {
			"hover_m": hov.hover_m,
			"speed_mps": hov.speed_mps,
			"settle_frames": hov.settle_frames,
			"descent_start_frame": hov.descent_start_frame,
			"descent_end_frame": hov.descent_end_frame,
			"descent_frames": None
			if hov.descent_start_frame is None or hov.descent_end_frame is None
			else hov.descent_end_frame - hov.descent_start_frame,
			"tcp_offset_xy_at_descent_m": None if hover_offset_xy is None else round(hover_offset_xy, 5),
			"brick_offset_xy_at_descent_m": None if hover_brick_offset_xy is None else round(hover_brick_offset_xy, 5),
			"ignored_ready_triggers": int(hover_ignored_triggers),
			"end_label_leakage": descent_end_label_leakage(
				first_ready_frame, hov.descent_start_frame, hov.descent_end_frame
			),
		},
		"ready_eval": ready_eval,
		"ready_eval_at_signal": ready_eval_at_signal,
		"ready_truth": ready_truth,
		"release": release_res,
		"recorded_rows": recorded_rows if record_frames else None,
		"recorded_images": recorded_images if record_frames else None,
	}
	if record_trace:
		out_dict["trace"] = trace_rows
	return out_dict


# ---------------------------------------------------------------------------
# Closed-loop policy execution (replan_interval=10, 5-frame monitor, open-jaw release)
# ---------------------------------------------------------------------------


def end_step_from_probs(probs: Sequence[float], horizon: int, threshold: float) -> int:
	"""Threshold end rule: the most likely in-chunk step (0..horizon) if their total probability >= ``threshold``,
	else ``horizon + 1`` (no stop in this chunk). ``probs`` has horizon + 2 classes, the last meaning "later"."""
	p = np.asarray(probs, dtype=np.float64)
	if p.shape != (int(horizon) + 2,):
		raise ValueError(f"expected {int(horizon) + 2} end classes, got {p.shape}")
	in_chunk = p[: int(horizon) + 1]
	return int(np.argmax(in_chunk)) if float(in_chunk.sum()) >= float(threshold) else int(horizon) + 1


def run_policy_carry_and_hold(
	twin: Any,
	start_meta: Mapping[str, Any],
	predictor: Any,
	target_plate: str,
	target_height_m: float,
	*,
	replan_interval: int = SORT_REPLAN_INTERVAL,
	max_frames: int = SORT_MAX_CARRY_FRAMES,
	ood: bool = False,
	noise_seed_base: int | None = None,
	do_release: bool = True,
	clearance_bias_m: float = 0.0,
	tol_down_m: float | None = None,
	tol_up_m: float | None = None,
	post_ready_hold_frames: int = 0,
	chunk_blend_frames: int = 0,
	zero_flow_noise: bool = False,
	temporal_ensemble_decay: float | None = None,
	ema_alpha: float | None = None,
	record_trace: bool = False,
	end_threshold: float | None = None,
	chunk_len: int | None = None,
	sticky_stop: bool = False,
	stop_commit_max_k: int | None = None,
	record_frames: bool = False,
	latent_actor: Any | None = None,
) -> dict[str, Any]:
	"""Run closed-loop student policy carry-and-hold from ``start_meta`` under frozen/v3 protocol.

	``end_threshold`` (None = argmax over all end classes, the original rule): plan a stop at the most likely in-chunk
	step whenever the end head's total in-chunk probability reaches the threshold. ``chunk_len`` keeps only the first
	``chunk_len`` actions of each predicted chunk (None = whole chunk); the end-step decision still uses the full horizon.
	``sticky_stop``: a stop once planned is kept (the earliest planned stop wins); by default every replan replaces it,
	so a stop predicted further out than the replan interval is never reached.
	``stop_commit_max_k``: like ``sticky_stop`` but only stops predicted at most this many frames ahead are kept.

	``record_frames`` (self-imitation): render every frame and keep sort-episode rows/images in the demo layout (one
	row per executed frame, action = executed command, plus a terminal frame at the READY signal whose action is the
	previous target); returned as ``recorded_rows`` / ``recorded_images`` with ``recorded_ready_frame``. Rendering every
	frame perturbs the rollout slightly (mj_forward per frame, depth-noise draws), so these runs are not eval runs.

	``latent_actor`` (DSRL, :class:`digital_twin_armigo.vla.dsrl.NumpyLatentActor`): from the second replan on, the
	first 6 dims of the flow noise come from ``latent_actor.act(prev_pooled_prefix, low_dim_obs)``; the decisions are
	returned as ``latent_trace`` (feat / low / w / step lists). The first replan keeps the seeded noise.
	"""
	from .client_policy import extract_student_images

	ex = twin.expert
	held_grip_cmd = float(start_meta["held_grip_cmd"])
	monitor = AbovePlateHandoffMonitor(
		target_height_m,
		tol_down_m=tol_down_m,
		tol_up_m=tol_up_m,
		clearance_bias_m=clearance_bias_m,
	)
	task = make_sort_task(target_plate, ood=ood)

	q_prev = np.asarray(start_meta["q_prev"], dtype=np.float64).copy()
	prev_action = np.asarray(start_meta["prev_action"], dtype=np.float64).copy()

	chunk_actions: np.ndarray | None = None
	chunk_anchor = 0
	chunk_history: list[tuple[int, np.ndarray]] = []
	ema_arm_state = prev_action[:5].copy()
	planned_stop_step: int | None = None
	committed_stop: int | None = None
	replan_idx = 0
	inference_calls = 0
	latencies_ms: list[float] = []
	end_log: list[list[float]] = []  # per replan: [step, in-chunk end mass, argmax in-chunk step, k_hat used]

	robot_collisions = 0
	jaw_env_collisions = 0
	max_robot_n = 0.0
	max_jaw_env_n = 0.0
	ready_signal_frame: int | None = None
	first_ready_frame: int | None = None
	post_ready_hold_used = 0
	ready_eval: dict[str, Any] | None = None
	ready_eval_at_signal: dict[str, Any] | None = None
	ready_vz_mm_s: float | None = None
	outcome = "timeout"
	trace_rows: list[dict[str, Any]] = []
	kin_cmds: list[np.ndarray] = []
	kin_tcps: list[np.ndarray] = []
	kin_brick_z: list[float] = []
	recorded_rows: list[dict[str, Any]] = []
	recorded_images: dict[str, list[np.ndarray]] = {k: [] for k in STUDENT_CAMERA_NAMES}
	recorded_ready_frame: int | None = None
	latent_trace: dict[str, list[Any]] = {"feat": [], "low": [], "w": [], "step": []}
	prev_pooled: np.ndarray | None = None
	if latent_actor is not None:
		from .dsrl import low_dim_obs

	def _record(obs_: Mapping[str, Any], imgs_: Mapping[str, np.ndarray], action_: np.ndarray, step_: int) -> None:
		for cam_name in STUDENT_CAMERA_NAMES:
			recorded_images[cam_name].append(imgs_[cam_name])
		recorded_rows.append(
			{
				"q_t": np.asarray(obs_["q"], dtype=np.float32).copy(),
				"q_prev": q_prev.astype(np.float32).copy(),
				"prev_action": prev_action.astype(np.float32).copy(),
				"gripper_cmd": float(obs_["gripper_cmd"]),
				"action": np.asarray(action_, dtype=np.float32).copy(),
				"segment_frame": int(step_),
			}
		)

	def _record_terminal(obs_: Mapping[str, Any], imgs_: Mapping[str, np.ndarray] | None, step_: int) -> int:
		hold_cmd = np.clip(np.asarray(prev_action, dtype=np.float64), ex._lo, ex._hi)
		hold_cmd[5] = held_grip_cmd
		if imgs_ is None:
			imgs_ = extract_student_images(twin.record._render(twin.cell))
		_record(obs_, imgs_, hold_cmd, step_)
		return len(recorded_rows) - 1

	for step_idx in range(max_frames):
		obs = twin._observe()
		if step_idx > 0 and _update_lost_watch(twin, obs):
			outcome = "brick_lost"
			break

		mon_row = monitor.observe(twin, obs)
		frame_imgs = None

		# Check if a previously planned stop step has been reached
		if planned_stop_step is not None and step_idx >= planned_stop_step:
			ready_signal_frame = step_idx
			if record_frames:
				recorded_ready_frame = _record_terminal(obs, None, step_idx)
			if kin_brick_z:
				ready_vz_mm_s = round(float((twin.cell.brick_pos()[2] - kin_brick_z[-1]) * FPS * 1000.0), 3)
			hold_res = _post_ready_passive_hold(
				twin,
				obs,
				monitor,
				target_plate=target_plate,
				held_grip_cmd=held_grip_cmd,
				post_ready_hold_frames=post_ready_hold_frames,
			)
			robot_collisions += hold_res["robot_collisions"]
			jaw_env_collisions += hold_res["jaw_env_collisions"]
			max_robot_n = max(max_robot_n, hold_res["max_robot_n"])
			max_jaw_env_n = max(max_jaw_env_n, hold_res["max_jaw_env_n"])
			post_ready_hold_used = hold_res["post_ready_hold_used"]
			first_ready_frame = step_idx + post_ready_hold_used
			ready_eval = hold_res["ready_eval"]
			ready_eval_at_signal = hold_res["ready_eval_at_signal"]
			outcome = hold_res["outcome"]
			break

		need_replan = (
			chunk_actions is None
			or (step_idx - chunk_anchor) >= replan_interval
			or (step_idx - chunk_anchor) >= len(chunk_actions)
		)
		is_replan_boundary = False
		stitch_diff_l2: float | None = None
		stitch_diff_linf: float | None = None
		if record_frames:
			frame_imgs = extract_student_images(twin.record._render(twin.cell))
		if need_replan:
			images = frame_imgs if frame_imgs is not None else extract_student_images(twin.record._render(twin.cell))
			payload: dict[str, Any] = {
				**images,
				"q_t": np.asarray(obs["q"], dtype=np.float32).reshape(6),
				"q_prev": q_prev.astype(np.float32).reshape(6),
				"prev_action": prev_action.astype(np.float32).reshape(6),
				"gripper_cmd": float(obs["gripper_cmd"]),
				"task": task,
				"segment_frame": int(step_idx),
			}
			if zero_flow_noise:
				payload["zero_flow_noise"] = True
			elif noise_seed_base is not None:
				payload["noise_seed"] = int(noise_seed_base + replan_idx)
			if latent_actor is not None:
				payload["return_features"] = True
				if prev_pooled is not None:
					low = low_dim_obs(obs["q"], q_prev, prev_action, float(obs["gripper_cmd"]), step_idx, target_plate)
					w = latent_actor.act(prev_pooled, low)
					payload["noise_latent"] = w
					latent_trace["feat"].append(prev_pooled.astype(np.float16))
					latent_trace["low"].append(low)
					latent_trace["w"].append(w)
					latent_trace["step"].append(int(step_idx))
			res = predictor.predict(payload)
			if latent_actor is not None:
				prev_pooled = np.asarray(res.get("pooled_prefix", ()), dtype=np.float32)
				if prev_pooled.size == 0 or not np.isfinite(prev_pooled).all():
					raise ValueError("policy reply lacks finite pooled_prefix features")
			replan_idx += 1
			inference_calls += 1
			if "latency_ms" in res:
				latencies_ms.append(float(res["latency_ms"]))

			actions = np.asarray(res["actions"], dtype=np.float64)
			full_horizon = int(actions.shape[0])
			if chunk_len is not None:
				actions = actions[: int(chunk_len)]
			if chunk_actions is not None:
				offset = step_idx - chunk_anchor
				prev_tail = chunk_actions[offset:]
				if len(prev_tail) > 0:
					is_replan_boundary = True
					diff0 = actions[0, :5] - prev_tail[0, :5]
					stitch_diff_l2 = float(np.linalg.norm(diff0))
					stitch_diff_linf = float(np.max(np.abs(diff0)))
					if chunk_blend_frames > 0:
						actions = blend_action_chunk_prefix(prev_tail, actions, chunk_blend_frames)

			horizon = full_horizon
			k_hat = int(res["predicted_end_step"])
			if end_threshold is not None:
				k_hat = end_step_from_probs(res["end_step_probs"], horizon, end_threshold)
			if "end_step_probs" in res:
				_ep = np.asarray(res["end_step_probs"], dtype=np.float64)
				end_log.append(
					[
						int(step_idx),
						round(float(_ep[: horizon + 1].sum()), 4),
						int(np.argmax(_ep[: horizon + 1])),
						int(k_hat),
					]
				)
			chunk_actions = actions
			chunk_anchor = step_idx
			chunk_history = [(a, arr) for (a, arr) in chunk_history if a + len(arr) > step_idx]
			chunk_history.append((step_idx, actions))
			new_stop = (step_idx + k_hat) if (0 <= k_hat <= horizon) else None
			if stop_commit_max_k is not None and new_stop is not None and k_hat > int(stop_commit_max_k):
				new_stop_committable = False
			else:
				new_stop_committable = True
			if stop_commit_max_k is not None:
				if committed_stop is not None:
					planned_stop_step = committed_stop if new_stop is None else min(committed_stop, new_stop)
				else:
					planned_stop_step = new_stop
				if new_stop is not None and new_stop_committable:
					committed_stop = new_stop if committed_stop is None else min(committed_stop, new_stop)
			elif sticky_stop and planned_stop_step is not None:
				planned_stop_step = planned_stop_step if new_stop is None else min(planned_stop_step, new_stop)
			else:
				planned_stop_step = new_stop

			if planned_stop_step is not None and step_idx >= planned_stop_step:
				ready_signal_frame = step_idx
				if record_frames:
					recorded_ready_frame = _record_terminal(obs, frame_imgs, step_idx)
				if kin_brick_z:
					ready_vz_mm_s = round(float((twin.cell.brick_pos()[2] - kin_brick_z[-1]) * FPS * 1000.0), 3)
				hold_res = _post_ready_passive_hold(
					twin,
					obs,
					monitor,
					target_plate=target_plate,
					held_grip_cmd=held_grip_cmd,
					post_ready_hold_frames=post_ready_hold_frames,
				)
				robot_collisions += hold_res["robot_collisions"]
				jaw_env_collisions += hold_res["jaw_env_collisions"]
				max_robot_n = max(max_robot_n, hold_res["max_robot_n"])
				max_jaw_env_n = max(max_jaw_env_n, hold_res["max_jaw_env_n"])
				post_ready_hold_used = hold_res["post_ready_hold_used"]
				first_ready_frame = step_idx + post_ready_hold_used
				ready_eval = hold_res["ready_eval"]
				ready_eval_at_signal = hold_res["ready_eval_at_signal"]
				outcome = hold_res["outcome"]
				break

		cmd = chunk_actions[step_idx - chunk_anchor].copy()
		if temporal_ensemble_decay is not None:
			cmd[:5] = temporal_ensemble_arm_cmd(chunk_history, step_idx, temporal_ensemble_decay)
		if ema_alpha is not None:
			cmd[:5] = causal_ema_arm_cmd(cmd[:5], ema_arm_state, ema_alpha)
		# §3.5: output first 5 joints for carry; 6th axis preserves delivered grip command
		cmd[5] = held_grip_cmd
		clipped_cmd = np.clip(cmd, ex._lo, ex._hi)

		if record_frames:
			_record(obs, frame_imgs, clipped_cmd, step_idx)
		kin_cmds.append(clipped_cmd[:5].copy())
		kin_tcps.append(np.asarray(obs["tcp"], dtype=np.float64).copy())
		kin_brick_z.append(float(twin.cell.brick_pos()[2]))

		if record_trace:
			trace_rows.append(
				{
					"step": int(step_idx),
					"step_in_chunk": int(step_idx - chunk_anchor),
					"is_replan_boundary": is_replan_boundary,
					"stitch_diff_arm_l2": stitch_diff_l2,
					"stitch_diff_arm_linf": stitch_diff_linf,
					"q_t": np.asarray(obs["q"], dtype=np.float64)[:5].tolist(),
					"cmd": clipped_cmd[:5].tolist(),
					"tcp_pos": np.asarray(obs["tcp"], dtype=np.float64).tolist(),
					"brick_pos": np.asarray(twin.cell.brick_pos(), dtype=np.float64).tolist(),
					"clearance_true_m": float(mon_row["truth_audit"]["clearance_true_m"]),
					"clearance_est_m": float(mon_row["clearance_est_m"]),
					"clearance_corr_m": float(mon_row["clearance_corr_m"]),
					"jaw_min_n": float(mon_row["jaw_min_n"]),
					"horiz_speed_est_mps": float(mon_row["horiz_speed_est_mps"]),
				}
			)

		st = _step_and_check(twin, obs, cmd, "place")
		q_prev = np.asarray(obs["q"], dtype=np.float64).copy()
		prev_action = st["target"].copy()
		ema_arm_state = prev_action[:5].copy()
		max_robot_n = max(max_robot_n, st["robot_contact_n"])
		max_jaw_env_n = max(max_jaw_env_n, st["jaw_env_contact_n"])
		robot_collisions += int(st["robot_collision"])
		jaw_env_collisions += int(st["jaw_env_collision"])
		if st["fault"]:
			outcome = f"fault:{st['fault']}"
			break

	release_res = None
	if outcome == "ready_accepted" and do_release:
		release_res = run_open_jaw_only_release(twin, target_plate)
	elif outcome.startswith("wrong_plate_ready:") and do_release:
		# Note: wrong plate READY is already a wrong-plate failure; still record release if desired, or keep None.
		release_res = run_open_jaw_only_release(twin, target_plate)

	kinematics: dict[str, Any] = {"n_carry_steps": len(kin_cmds), "ready_vz_mm_s": ready_vz_mm_s}
	if len(kin_cmds) >= 3:
		c_arr = np.asarray(kin_cmds, dtype=np.float64)
		t_arr = np.asarray(kin_tcps, dtype=np.float64)
		d2_c_vec = (c_arr[2:] - 2.0 * c_arr[1:-1] + c_arr[:-2]) * (FPS * FPS)
		d2_c_abs = np.abs(d2_c_vec)
		d2_c_l2 = np.linalg.norm(d2_c_vec, axis=1)
		d2_t_l2 = np.linalg.norm((t_arr[2:] - 2.0 * t_arr[1:-1] + t_arr[:-2]) * (FPS * FPS), axis=1)
		kinematics.update(
			{
				"peak_d2_cmd_l2_rad_s2": round(float(np.max(d2_c_l2)), 3),
				"med_d2_cmd_l2_rad_s2": round(float(np.median(d2_c_l2)), 3),
				"peak_d2_cmd_per_joint_rad_s2": [round(float(x), 3) for x in np.max(d2_c_abs, axis=0)],
				"med_d2_cmd_per_joint_rad_s2": [round(float(x), 3) for x in np.median(d2_c_abs, axis=0)],
				"peak_d2_tcp_l2_m_s2": round(float(np.max(d2_t_l2)), 4),
				"med_d2_tcp_l2_m_s2": round(float(np.median(d2_t_l2)), 4),
			}
		)

	tcp_end = twin.cell.tcp_pos().tolist()
	brick_end = twin.cell.brick_pos().tolist()
	out_dict: dict[str, Any] = {
		"target_plate": target_plate,
		"target_height_m": float(target_height_m),
		"outcome": outcome,
		"success": bool(outcome == "ready_accepted" and not (robot_collisions > 0 or jaw_env_collisions > 0)),
		"wrong_plate_ready": bool(outcome.startswith("wrong_plate_ready:")),
		"ready_rejected": bool(outcome.startswith("ready_rejected:")),
		"ready_reject_reason": outcome.split(":", 1)[1] if outcome.startswith("ready_rejected:") else None,
		"brick_lost": bool(ex.lost),
		"timeout": bool(outcome == "timeout"),
		"ready_signal_frame": ready_signal_frame,
		"end_log": end_log,
		"ready_frame": first_ready_frame,
		"post_ready_hold_used": int(post_ready_hold_used),
		"carry_frames": int(first_ready_frame if first_ready_frame is not None else len(monitor.frames)),
		"robot_collision_frames": int(robot_collisions),
		"jaw_env_collision_frames": int(jaw_env_collisions),
		"collision_any": bool(robot_collisions > 0 or jaw_env_collisions > 0),
		"max_robot_contact_n": round(max_robot_n, 4),
		"max_jaw_env_contact_n": round(max_jaw_env_n, 4),
		"inference_calls": int(inference_calls),
		"mean_latency_ms": (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else None,
		"ready_eval": ready_eval,
		"ready_eval_at_signal": ready_eval_at_signal,
		"kinematics": kinematics,
		"release": release_res,
		"tcp_end": tcp_end,
		"brick_end": brick_end,
	}
	if record_trace:
		out_dict["trace"] = trace_rows
	if latent_actor is not None:
		out_dict["latent_trace"] = latent_trace
	if record_frames:
		out_dict["recorded_rows"] = recorded_rows
		out_dict["recorded_images"] = recorded_images
		out_dict["recorded_ready_frame"] = recorded_ready_frame
	return out_dict


# ---------------------------------------------------------------------------
# Lossless FFV1 episode I/O for positive BC demonstrations
# ---------------------------------------------------------------------------


def write_sort_episode(
	ep_dir: Path,
	*,
	meta: Mapping[str, Any],
	rows: Sequence[Mapping[str, Any]],
	images: Mapping[str, Sequence[np.ndarray]],
) -> None:
	"""Write one positive carry-and-hold episode with lossless FFV1 MKV streams and exact numpy arrays."""
	import av

	ep_dir = Path(ep_dir)
	if ep_dir.exists():
		shutil.rmtree(ep_dir)
	ep_dir.mkdir(parents=True, exist_ok=True)

	n = len(rows)
	if n == 0:
		raise ValueError("cannot write empty episode")

	np.savez_compressed(
		ep_dir / "arrays.npz",
		q_t=np.stack([r["q_t"] for r in rows], axis=0).astype(np.float32),
		q_prev=np.stack([r["q_prev"] for r in rows], axis=0).astype(np.float32),
		prev_action=np.stack([r["prev_action"] for r in rows], axis=0).astype(np.float32),
		gripper_cmd=np.asarray([r["gripper_cmd"] for r in rows], dtype=np.float32),
		action=np.stack([r["action"] for r in rows], axis=0).astype(np.float32),
		segment_frame=np.asarray([r["segment_frame"] for r in rows], dtype=np.int64),
	)

	for cam_name in STUDENT_CAMERA_NAMES:
		frames = images[cam_name]
		if len(frames) != n:
			raise ValueError(f"{cam_name} frame count {len(frames)} != {n}")
		h, w, _ = frames[0].shape
		out_path = ep_dir / f"{cam_name}.mkv"
		with av.open(str(out_path), mode="w") as container:
			stream = container.add_stream("ffv1", rate=FPS)
			stream.width = w
			stream.height = h
			stream.pix_fmt = "bgr0"
			for idx, img in enumerate(frames):
				frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img, dtype=np.uint8), format="rgb24")
				frame.pts = idx
				for pkt in stream.encode(frame):
					container.mux(pkt)
			for pkt in stream.encode(None):
				container.mux(pkt)

	full_meta = {**meta, "n_frames": n}
	(ep_dir / "meta.json").write_text(json.dumps(full_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Client / Server helpers for sort_policy_server.py
# ---------------------------------------------------------------------------


SORT_TRANSPORT_ENV = "ARMIGO_VLA_TRANSPORT"


def make_sort_remote_predictor(
	url: str, *, timeout_s: float = 30.0, image_encoding: str = "raw", transport: str | None = None
):
	"""Return a ``RemoteChunkPredictor`` subclass that forwards optional ``noise_seed``.

	``transport``: ``"json"`` (base64 frames in a JSON body) or ``"binary"`` (raw frames, vla/wire.py: ~12 ms less per
	batch-1 call, same results bit for bit). ``None`` reads ``$ARMIGO_VLA_TRANSPORT`` and defaults to ``"json"``.
	"""
	import os

	from .client_policy import RemoteChunkPredictor
	from .contract import assert_no_planner_diagnostics
	from .server import FORBIDDEN_IMAGE_PAYLOAD_KEYS

	class _SortRemotePredictor(RemoteChunkPredictor):
		def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
			forbidden = set(payload) & set(FORBIDDEN_IMAGE_PAYLOAD_KEYS)
			if forbidden:
				raise ValueError(f"forbidden camera key(s): {sorted(forbidden)}")
			task = payload["task"]
			assert_no_planner_diagnostics(task)
			wire_payload: dict[str, Any] = {
				"q_t": np.asarray(payload["q_t"], dtype=np.float32).reshape(6).tolist(),
				"q_prev": np.asarray(payload["q_prev"], dtype=np.float32).reshape(6).tolist(),
				"prev_action": np.asarray(payload["prev_action"], dtype=np.float32).reshape(6).tolist(),
				"gripper_cmd": float(payload["gripper_cmd"]),
				"task": {k: task.get(k) for k in POLICY_FIELDS},
				"segment_frame": int(payload["segment_frame"]),
			}
			if payload.get("zero_flow_noise"):
				wire_payload["zero_flow_noise"] = True
			elif payload.get("noise_seed") is not None:
				wire_payload["noise_seed"] = int(payload["noise_seed"])
			if payload.get("noise_latent") is not None:
				wire_payload["noise_latent"] = np.asarray(payload["noise_latent"], dtype=np.float32).tolist()
			if payload.get("return_features"):
				wire_payload["return_features"] = True
			return self._post_predict(wire_payload, payload)

	if transport is None:
		transport = os.environ.get(SORT_TRANSPORT_ENV, "").strip().lower() or "json"
	return _SortRemotePredictor(url, timeout_s=timeout_s, image_encoding=image_encoding, transport=transport)


def enter_contexts_parallel(stack: Any, cms: Sequence[Any]) -> list[Any]:
	"""Enter context managers concurrently (threads) and register every successful one on ``stack``.

	Used to start N policy servers at once instead of one after another (~27 s each). If any fails, the ones that
	started are still registered (so ``stack`` shuts them down) and a RuntimeError naming the failures is raised.
	"""
	from concurrent.futures import ThreadPoolExecutor

	if not cms:
		return []
	with ThreadPoolExecutor(max_workers=len(cms)) as ex:
		futs = [ex.submit(cm.__enter__) for cm in cms]
		outs: list[Any] = []
		errors: list[str] = []
		for i, (cm, f) in enumerate(zip(cms, futs, strict=True)):
			try:
				outs.append(f.result())
				stack.push(cm)
			except BaseException as e:  # noqa: BLE001
				errors.append(f"[{i}] {type(e).__name__}: {str(e)[:500]}")
	if errors:
		raise RuntimeError(f"{len(errors)}/{len(cms)} context(s) failed to start: " + " | ".join(errors))
	return outs


def managed_sort_policy_server(
	*,
	ckpt: Path | None = None,
	init_from: str | None = None,
	normalizer: Path | None = None,
	init_seed: int = 20261202,
	lerobot_python: Path = local_path("lerobot_python"),
	device: str = "cuda",
	precision: str = "bf16",
	log_dir: Path | None = None,
	startup_timeout_s: float = 120.0,
	extra_args: Sequence[str] | None = None,
):
	"""Context manager spawning ``scripts/vla/sort_policy_server.py`` in ``lerobot-cuda``."""
	import contextlib
	import os
	import subprocess

	@contextlib.contextmanager
	def _ctx():
		if log_dir is not None:
			Path(log_dir).mkdir(parents=True, exist_ok=True)
		with (
			contextlib.nullcontext(str(log_dir))
			if log_dir is not None
			else tempfile.TemporaryDirectory(prefix="armigo-sort-server-", ignore_cleanup_errors=True)
		) as tmp_dir:
			ready_file = Path(tmp_dir) / "ready.json"
			log_file = Path(tmp_dir) / "server.log"
			ready_file.unlink(missing_ok=True)
			require_checkout("starting the sort policy server (scripts/vla/sort_policy_server.py)")
			env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
			cmd = [
				str(lerobot_python),
				str(REPO_ROOT / "scripts/vla/sort_policy_server.py"),
				"--device",
				device,
				"--precision",
				precision,
				"--init-seed",
				str(init_seed),
				"--ready-file",
				str(ready_file),
				"--quiet",
			]
			if ckpt is not None:
				cmd += ["--ckpt", str(ckpt)]
			else:
				cmd += ["--init-from", str(init_from), "--normalizer", str(normalizer)]
			if extra_args:
				cmd += [str(a) for a in extra_args]

			with open(log_file, "wb") as log_handle:
				proc = subprocess.Popen(cmd, env=env, cwd=REPO_ROOT, stdout=log_handle, stderr=subprocess.STDOUT)
			url: str | None = None
			try:
				deadline = time.monotonic() + float(startup_timeout_s)
				while time.monotonic() < deadline:
					if proc.poll() is not None:
						tail = log_file.read_text(encoding="utf-8", errors="replace")[-3000:]
						raise RuntimeError(f"sort_policy_server exited early (code {proc.returncode}):\n{tail}")
					if ready_file.exists():
						info = json.loads(ready_file.read_text(encoding="utf-8"))
						url = str(info["url"]).rstrip("/")
						break
					time.sleep(0.25)
				if url is None:
					tail = log_file.read_text(encoding="utf-8", errors="replace")[-3000:]
					raise TimeoutError(f"sort_policy_server timeout ({startup_timeout_s}s):\n{tail}")
				with make_sort_remote_predictor(url, timeout_s=15.0) as probe:
					probe.health()
				yield url
			finally:
				if proc.poll() is None and url is not None:
					try:
						with make_sort_remote_predictor(url, timeout_s=2.0) as killer:
							killer._request_json("POST", "/shutdown")
						proc.wait(timeout=5.0)
					except Exception:
						pass
				if proc.poll() is None:
					try:
						subprocess.run(
							["taskkill", "/F", "/T", "/PID", str(proc.pid)],
							stdout=subprocess.DEVNULL,
							stderr=subprocess.DEVNULL,
							timeout=5.0,
							check=False,
						)
					except Exception:
						proc.kill()

	return _ctx()


# ---------------------------------------------------------------------------
# Evaluation summary & stratification
# ---------------------------------------------------------------------------


def _branch_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
	n = len(records)
	succ = sum(1 for r in records if r.get("success", False))
	wrong = sum(1 for r in records if r.get("wrong_plate_ready", False))
	drop = sum(1 for r in records if r.get("brick_lost", False))
	coll = sum(1 for r in records if r.get("collision_any", False))
	rej = sum(1 for r in records if r.get("ready_rejected", False))
	to = sum(1 for r in records if r.get("timeout", False))
	settled_ok = sum(1 for r in records if (r.get("release") or {}).get("settled_in_target", False))
	lo, hi = wilson_ci(succ, n)
	return {
		"n": n,
		"success": succ,
		"success_rate": round(succ / n, 4) if n else 0.0,
		"wilson_95": [round(lo, 4), round(hi, 4)],
		"wrong_plate_ready": wrong,
		"wrong_plate_rate": round(wrong / n, 4) if n else 0.0,
		"brick_lost": drop,
		"drop_rate": round(drop / n, 4) if n else 0.0,
		"collision_episodes": coll,
		"collision_rate": round(coll / n, 4) if n else 0.0,
		"ready_rejected": rej,
		"timeout": to,
		"timeout_rate": round(to / n, 4) if n else 0.0,
		"settled_in_target": settled_ok,
		"settled_in_target_rate": round(settled_ok / n, 4) if n else 0.0,
	}


def summarize_sort_eval(
	layout_rows: Sequence[Mapping[str, Any]],
	*,
	upstream_attempts: int | None = None,
	upstream_held_successes: int | None = None,
) -> dict[str, Any]:
	"""Compute complete Round-1 evaluation summary with stratification by target color and near/far plate."""
	n_layouts = len(layout_rows)
	dual_succ = sum(
		1 for row in layout_rows if row["green"].get("success", False) and row["pink"].get("success", False)
	)
	dual_settled = sum(
		1
		for row in layout_rows
		if (row["green"].get("release") or {}).get("settled_in_target", False)
		and (row["pink"].get("release") or {}).get("settled_in_target", False)
	)
	dual_lo, dual_hi = wilson_ci(dual_succ, n_layouts)

	all_branches = [row[p] for row in layout_rows for p in SORT_PLATES]
	green_branches = [row["green"] for row in layout_rows]
	pink_branches = [row["pink"] for row in layout_rows]
	near_branches = []
	far_branches = []
	near_by_color: dict[str, list[Mapping[str, Any]]] = {"green": [], "pink": []}
	far_by_color: dict[str, list[Mapping[str, Any]]] = {"green": [], "pink": []}

	for row in layout_rows:
		near_p = row["near_plate"]
		for p in SORT_PLATES:
			br = row[p]
			if p == near_p:
				near_branches.append(br)
				near_by_color[p].append(br)
			else:
				far_branches.append(br)
				far_by_color[p].append(br)

	ready_frames = [
		int(b["ready_frame"]) for b in all_branches if b.get("ready_frame") is not None and b.get("success", False)
	]
	reject_reasons: dict[str, int] = {}
	for b in all_branches:
		rr = b.get("ready_reject_reason")
		if rr:
			reject_reasons[rr] = reject_reasons.get(rr, 0) + 1

	total_infer = sum(int(b.get("inference_calls", 0)) for b in all_branches)
	sys_rate = None
	if upstream_attempts and upstream_held_successes and n_layouts:
		sys_rate = round((upstream_held_successes / upstream_attempts) * (dual_succ / n_layouts), 4)

	return {
		"n_layouts": n_layouts,
		"n_branches": len(all_branches),
		"upstream_attempts": upstream_attempts,
		"upstream_held_successes": upstream_held_successes,
		"upstream_held_rate": round(upstream_held_successes / upstream_attempts, 4)
		if upstream_attempts and upstream_held_successes is not None
		else None,
		"dual_success": dual_succ,
		"dual_success_rate": round(dual_succ / n_layouts, 4) if n_layouts else 0.0,
		"dual_wilson_95": [round(dual_lo, 4), round(dual_hi, 4)],
		"dual_settled_in_target": dual_settled,
		"dual_settled_rate": round(dual_settled / n_layouts, 4) if n_layouts else 0.0,
		"system_dual_success_rate": sys_rate,
		"overall_branches": _branch_metrics(all_branches),
		"by_plate": {
			"green": _branch_metrics(green_branches),
			"pink": _branch_metrics(pink_branches),
		},
		"by_distance": {
			"near": _branch_metrics(near_branches),
			"far": _branch_metrics(far_branches),
		},
		"by_distance_x_plate": {
			"near_green": _branch_metrics(near_by_color["green"]),
			"near_pink": _branch_metrics(near_by_color["pink"]),
			"far_green": _branch_metrics(far_by_color["green"]),
			"far_pink": _branch_metrics(far_by_color["pink"]),
		},
		"handoff_reject_reasons": reject_reasons,
		"handoff_frames_p50": round(float(np.percentile(ready_frames, 50)), 1) if ready_frames else None,
		"handoff_frames_p90": round(float(np.percentile(ready_frames, 90)), 1) if ready_frames else None,
		"handoff_time_s_p50": round(float(np.percentile(ready_frames, 50)) / FPS, 2) if ready_frames else None,
		"handoff_time_s_p90": round(float(np.percentile(ready_frames, 90)) / FPS, 2) if ready_frames else None,
		"total_inference_calls": total_infer,
	}
