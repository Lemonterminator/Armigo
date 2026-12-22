"""Reverse-planned, forward-recorded grasp demonstrations for ACT (CPU feasibility study).

Per v3 train case (cameras ``drift``):

1. Probe: plan grasp candidates on ground truth (``ClosedLoopExpert.grasp_candidates``), and for the chosen one
   simulate (ideal actuation, arm teleported to the pre-grasp pose) descend -> close -> lift. Only grasps that
   really clamp and lift are kept.
2. Reverse plan: reset the brick to its original pose; from the grasp's hover pose (jaws open) plan a joint-space
   min-jerk path to a random tucked pose (``INITIAL_Q`` or ``ready_q`` plus noise), checked collision-free against
   bowls / clutter / the brick on the kinematic model.
3. Forward record: start at the tucked pose and execute the reversed path, then the last ~2 cm descent, close and
   lift, all through ``NonIdealityCfg`` (latency + backlash). Rows are (observation before command, command):
   joint state, command, wrist and top images. Episodes enter the dataset only when the brick is clamped and lifted.
4. Roll canonicalisation: the grasp roll is chosen as the candidate nearest the current wrist roll (a function of
   the visible brick yaw and the wrist roll only), instead of the planner's clearance score. Both choices are
   logged so label uniqueness can be compared.

``--start student --start-file F`` (DAgger): one episode per entry ``{"seed", "tag", "q"}`` of ``F``, starting from
the arm state ``q`` a student policy reached in its own grasp attempt on that layout (``scripts/vla/dagger_grasp_starts.py``).
The expert plans from there exactly as from a near start (up to the hover pose, down to the pre-grasp, descend, close,
lift); the episode is ``ep_<seed>-<tag>``. When that path collides (a student that closes right at the brick), it first
backs off: jaws open, straight up ``BACKOFF_DZ_M`` along a Cartesian line, then the same plan from there.

Output (never the official data roots): ``<out>/episodes/ep_<seed>/branch-0/actions.npz`` (twin_record columns:
state, action, gripper_cmd, phase, segment, state_f64, action_f64), ``wrist.mkv`` / ``top_rgb.mkv`` (ffv1, one
frame per row), ``meta.json``; ``<out>/results.jsonl`` one line per case. ``--no-video`` skips rendering.

	CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/vla/reverse_grasp_demos.py --n 200 --out <scratch>/reverse-act
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.agent.act_grasp import canonical_pick

TRAIN_SEED0 = 3_000_001


def wrap(a: float) -> float:
	return (a + math.pi) % (2 * math.pi) - math.pi


def canonical_index(cands: list[dict], wrist_roll: float) -> int:
	"""Candidate whose grasp roll is nearest the current wrist roll (the nearest symmetric solution)."""
	return int(np.argmin([abs(c["roll"] - wrist_roll) for c in cands]))


def visible_yaw(brick_quat_xyzw: np.ndarray, square: bool) -> float:
	"""Brick yaw modulo its visual symmetry (pi for a rectangle, pi/2 for a square), in degrees."""
	x, y, z, w = brick_quat_xyzw
	yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
	sym = math.pi / 2 if square else math.pi
	return math.degrees(yaw % sym)


_OPEN: list = []  # cases built by the current run_case call; their GL contexts are released when it returns


class Case:
	"""One v3 train layout with a cell, a truth-state expert for planning and a resettable initial state."""

	def __init__(self, seed: int, video: bool) -> None:
		from digital_twin_armigo.agent.twin_mujoco import sample_case
		from digital_twin_armigo.core.constants import SO101_MJCF_DIR
		from digital_twin_armigo.mujoco_cell import Cell
		from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams
		from digital_twin_armigo.core.physics import load_physics_spec

		self.seed = seed
		opts = {"scene": "v3", "split": "train", "cameras": "drift"}
		self.layout = sample_case(seed, bool(seed % 2), seed % 6, opts)
		self.p = ExpertParams()
		self.cell = Cell(
			self.layout,
			SO101_MJCF_DIR,
			physics=load_physics_spec(),
			dynamic_clutter=True,
			assisted_grasp=False,
			face_probes=True,
			render_enabled=video,
		)
		self.qpos0 = self.cell.data.qpos.copy()
		_OPEN.append(self)
		self.lo, self.hi = self.cell.jnt_range[:, 0].copy(), self.cell.jnt_range[:, 1].copy()

	def episode(self, q_start: np.ndarray, non_ideal=None, dxy=(0.0, 0.0), dyaw_deg: float = 0.0):
		from digital_twin_armigo.mujoco_cell.episode import PhysicsEpisode

		self.cell.data.qpos[:] = self.qpos0  # clutter / bowls back to their initial state
		self.cell.data.qvel[:] = 0.0
		xy = (self.layout.brick_xy[0] + dxy[0], self.layout.brick_xy[1] + dxy[1])
		return PhysicsEpisode(self.cell, q_start, xy, self.layout.brick_yaw_deg + dyaw_deg, non_ideal)

	def expert(self, ep):
		from digital_twin_armigo.mujoco_cell.episode import observe
		from digital_twin_armigo.mujoco_cell.physics_expert import ClosedLoopExpert

		ex = ClosedLoopExpert(self.cell, ep.cell.joints(), (0.0, 0.0), self.p)
		ex.obs = observe(self.cell, ep)
		return ex

	# -- collision check on the kinematic model ---------------------------------------------------------------------

	def path_clearance(self, ex, qs: list[np.ndarray]) -> float:
		from digital_twin_armigo.mujoco_cell._mj import mujoco

		m, d = ex.kin.model, ex.kin.data
		robot = sorted(self.cell.fixed_jaw_geoms | self.cell.moving_jaw_geoms | {int(g) for g in self.cell.link_geoms})
		env = [*ex._env_geoms().tolist(), *[int(g) for g in self.cell.brick_geoms]]
		best = 0.05
		for q in qs:
			ex.kin.site_pose(q)
			for g1 in robot:
				for g2 in env:
					best = min(best, float(mujoco.mj_geomDistance(m, d, int(g1), int(g2), best, None)))
		return best


def min_jerk_path(q_from: np.ndarray, q_to: np.ndarray, secs: float, fps: int) -> list[np.ndarray]:
	from digital_twin_armigo.mujoco_cell.physics_expert import _min_jerk

	n = max(2, round(secs * fps) + 1)
	return [q_from + s * (q_to - q_from) for s in _min_jerk(n)[1:]]


def move_secs(q_from: np.ndarray, q_to: np.ndarray, min_s: float, peak: float) -> float:
	from digital_twin_armigo.mujoco_cell.physics_expert import MIN_JERK_PEAK_RATIO

	return max(min_s, float(np.max(np.abs(q_to[:5] - q_from[:5]))) * MIN_JERK_PEAK_RATIO / peak)


def grasp_tail(case: Case, ex, cand: dict, q_pre: np.ndarray) -> list[tuple[np.ndarray, int, str]]:
	"""Targets after the pre-grasp pose: final descent, close ramp, clamp wait, lift (open loop; no servo)."""
	from digital_twin_armigo.core.constants import FPS

	p = case.p
	out = []
	q_g = cand["q"].copy()
	q_g[5] = cand["open_g"]
	out += [(q, 1, "grasp") for q in min_jerk_path(q_pre, q_g, p.final_descend_s, FPS)]
	out += [(q_g.copy(), 1, "grasp")] * 3
	q_c = q_g.copy()
	q_c[5] = p.hold_g
	out += [(q, 1, "grasp") for q in min_jerk_path(q_g, q_c, p.close_s, FPS)]
	out += [(q_c.copy(), 1, "grasp")] * 12  # fixed clamp wait (the expert's still-check needs ~4-10 frames)
	lift = cand["target"].copy()
	lift[2] = p.lift_z_m
	q_l = ex._ik(lift, q_c, cand["roll"])
	q_l[5] = p.hold_g
	out += [(q, 2, "lift") for q in min_jerk_path(q_c, q_l, p.lift_s, FPS)]
	out += [(q_l.copy(), 2, "lift")] * 9
	return out


def clamped_and_lifted(ep, z0: float, p) -> tuple[bool, str]:
	tel = ep.telemetry()
	f = tel["pinch_normal"][-1]
	dz = float(tel["brick_pos"][-1][2] - z0)
	if dz > 0.03 and min(f) > p.lost_force_n:
		return True, "ok"
	if max(ep.jaw_env_force, default=0.0) > 5.0:
		return False, "jaw_env_collision"
	if dz > 0.005:
		return False, "slipped_in_lift"
	moved = float(np.linalg.norm(tel["brick_pos"][-1][:2] - tel["brick_pos"][0][:2]))
	return False, "pushed_brick" if moved > 0.004 else "no_clamp"


def probe(case: Case, cand: dict) -> tuple[bool, str]:
	"""Ideal-actuation forward check of one candidate from its pre-grasp pose."""
	p = case.p
	ep0 = case.episode(np.array([*cand["q"][:5], cand["open_g"]]))
	ex = case.expert(ep0)
	q_pre = ex._ik(cand["target"] + np.array([0.0, 0.0, p.pregrasp_dz_m]), cand["q"], cand["roll"])
	q_pre[5] = cand["open_g"]
	ep = case.episode(q_pre)
	z0 = float(case.cell.brick_pos()[2])
	for q, _, _ in grasp_tail(case, ex, cand, q_pre):
		ep.step(q)
	return clamped_and_lifted(ep, z0, p)


def sample_home(rng: np.random.Generator, case: Case) -> np.ndarray:
	"""A tucked pose: ``INITIAL_Q`` or ``ready_q`` plus noise (used by the label-spread test and ``--start tucked``)."""
	from digital_twin_armigo.agent.twin_mujoco import INITIAL_Q

	base = INITIAL_Q[:5] if rng.uniform() < 0.5 else np.array(case.p.ready_q)
	q = base + rng.normal(0.0, [0.12, 0.12, 0.12, 0.12, 0.7])
	margin = 0.05
	q = np.clip(q, case.lo[:5] + margin, case.hi[:5] - margin)
	return np.array([*q, case.p.open_g])


def sample_ready(rng: np.random.Generator, case: Case) -> np.ndarray:
	"""The ready pose (where a grasp segment starts after ``prepare`` / ``return_ready``) plus small noise."""
	q = np.array(case.p.ready_q) + rng.normal(0.0, [0.04, 0.04, 0.04, 0.04, 0.15])
	q = np.clip(q, case.lo[:5] + 0.05, case.hi[:5] - 0.05)
	return np.array([*q, case.p.open_g])


# Near-brick starts: the hover pose an agent reaches from its *believed* brick pose after a top view. Believed
# position errors of the drift rig are 5-12 mm (top camera height, wrist mount); yaw a few degrees.
NEAR_XY_M = 0.015
NEAR_YAW_DEG = 4.0
NEAR_Z_M = (0.035, 0.07)
ROLL_PARAM_NOISE_DEG = 3.0  # the instruction's roll comes from the believed yaw at deployment


def near_start(rng: np.random.Generator, case: Case, ex, cand: dict) -> tuple[np.ndarray, dict]:
	"""Hover over the brick with a belief-sized position / yaw error, jaws open, at about the candidate's roll."""
	r = NEAR_XY_M * math.sqrt(rng.uniform())
	th = rng.uniform(0, 2 * math.pi)
	dyaw = math.radians(rng.uniform(-NEAR_YAW_DEG, NEAR_YAW_DEG))
	z = rng.uniform(*NEAR_Z_M)
	tgt = np.array([cand["target"][0] + r * math.cos(th), cand["target"][1] + r * math.sin(th), z])
	roll = float(np.clip(cand["roll"] + dyaw, case.lo[4], case.hi[4]))
	q = ex._ik(tgt, cand["q"], roll)
	q[5] = cand["open_g"]
	return q, {"offset_mm": 1000 * r, "dyaw_deg": math.degrees(dyaw), "z_m": z}


# Back-off for student starts at the brick: the joint-space move from the hover pose sweeps the jaws through it.
BACKOFF_DZ_M = 0.04
BACKOFF_S = 0.5
BACKOFF_CHECK_FROM_M = 0.01  # the first cm of the lift may graze the brick (the jaws start open around it)
BACKOFF_LIFT_CLEAR_M = 0.0005  # after that the fingers slide up parallel to the brick faces: no penetration is enough
BACKOFF_IK_TOL_M = 0.003


def backoff_lift(case: Case, ex, q_home: np.ndarray) -> list[np.ndarray] | None:
	"""Waypoints (excluding ``q_home``) of a straight-up gripper move of ``BACKOFF_DZ_M`` at the start's wrist roll;
	``None`` when the IK cannot follow the line."""
	from digital_twin_armigo.core.constants import FPS
	from digital_twin_armigo.mujoco_cell.physics_expert import _min_jerk

	p0 = ex.kin.site_pose(q_home)[0]
	q = q_home.copy()
	out = []
	for s in _min_jerk(max(2, round(BACKOFF_S * FPS) + 1))[1:]:
		tgt = p0 + np.array([0.0, 0.0, s * BACKOFF_DZ_M])
		q = ex._ik(tgt, q, float(q_home[4]))
		if np.linalg.norm(ex.kin.site_pose(q)[0] - tgt) > BACKOFF_IK_TOL_M:
			return None
		out.append(q.copy())
	return out


def run_case(*args, **kwargs) -> dict:
	"""One case (see :func:`_run_case`); releases its renderer afterwards (pool workers run many cases)."""
	try:
		return _run_case(*args, **kwargs)
	finally:
		while _OPEN:
			_OPEN.pop().cell.close()


def _run_case(
	seed: int,
	out: Path,
	video: bool,
	latency: int,
	backlash_deg: float,
	roll_mode: str,
	start: str = "mix",
	q_start: list[float] | None = None,
	tag: str | None = None,
	all_cameras: bool = False,
) -> dict:
	from digital_twin_armigo.core.constants import FPS
	from digital_twin_armigo.core.physics import NonIdealityCfg, load_physics_spec

	t0 = time.perf_counter()
	rec: dict = {"seed": seed, **({"tag": tag} if tag is not None else {})}
	try:
		case = Case(seed, video)
	except Exception as e:  # noqa: BLE001 - a case that cannot be built is a reported failure
		return {**rec, "ok": False, "reason": f"case_build:{type(e).__name__}"}
	p = case.p
	rng = np.random.default_rng([seed, 0xAC7] + ([int.from_bytes(tag.encode()[:8], "little")] if tag else []))
	mode = start if start != "mix" else ("ready" if rng.uniform() < 0.5 else "near")
	if mode == "student":
		if q_start is None:
			raise ValueError("--start student needs a start pose per case")
		q_home = np.array([*np.clip(np.asarray(q_start[:5], dtype=np.float64), case.lo[:5], case.hi[:5]), p.open_g])
	else:
		q_home = sample_home(rng, case) if mode == "tucked" else sample_ready(rng, case)
	ep = case.episode(q_home)
	ex = case.expert(ep)
	all_cands = ex.grasp_candidates()
	cands = [c for c in all_cands if c["clearance_m"] >= p.min_grasp_clearance_m and c["gap_ok"]]
	square = abs(case.layout.brick_size[0] - case.layout.brick_size[1]) < 1e-6
	bq = case.cell.brick_quat_xyzw()
	rec.update(
		start=mode,
		brick_size=[float(v) for v in case.layout.brick_size],
		square=square,
		visible_yaw_deg=visible_yaw(bq, square),
		home_roll=float(q_home[4]),
		n_cands=len(cands),
		cand_rolls=[float(c["roll"]) for c in cands],
	)
	if not cands:
		return {**rec, "ok": False, "reason": "no_clear_candidate"}
	c_plan = cands[0]  # the planner's choice (best clearance score; independent of the wrist roll)
	c_can, fell_back = canonical_pick(all_cands, float(q_home[4]), p.min_grasp_clearance_m)
	d = sorted(abs(c["roll"] - q_home[4]) for c in all_cands if c["gap_ok"])
	rec.update(
		planner_roll=float(c_plan["roll"]),
		canonical_roll=float(c_can["roll"]),
		canonical_fell_back=fell_back,
		planner_is_canonical=c_plan is c_can,
		canonical_margin_rad=float(d[1] - d[0]) if len(d) > 1 else None,
	)
	cand = c_can if roll_mode == "canonical" else c_plan
	ok, why = probe(case, cand)
	rec["probe"] = why
	if not ok:
		return {**rec, "ok": False, "reason": f"probe_{why}", "secs": time.perf_counter() - t0}

	# reverse plan: pre-grasp -> grasp hover (open) -> start pose, checked collision-free
	ep = case.episode(q_home)
	ex = case.expert(ep)
	q_pre = ex._ik(cand["target"] + np.array([0.0, 0.0, p.pregrasp_dz_m]), cand["q"], cand["roll"])
	q_pre[5] = cand["open_g"]
	hover = cand["target"] + np.array([0.0, 0.0, p.hover_z_m - cand["info"]["grasp_z_m"]])
	q_hov = ex._ik(hover, q_pre, cand["roll"])
	q_hov[5] = cand["open_g"]
	if mode == "near":
		q_home, near = near_start(rng, case, ex, cand)
		rec.update(near=near, home_roll=float(q_home[4]))
	back = min_jerk_path(q_pre, q_hov, p.descend_s, FPS)
	back += min_jerk_path(
		q_hov, q_home, move_secs(q_hov, q_home, 0.6 if mode in ("near", "student") else 1.2, 1.2), FPS
	)
	clear = case.path_clearance(ex, back[::3])
	if clear < 0.002 and mode == "student":
		lift = backoff_lift(case, ex, q_home)
		rec["backoff"] = {"direct_clearance_m": clear, "ik_ok": lift is not None}
		if lift is not None:
			q_up = lift[-1]
			top = min_jerk_path(q_pre, q_hov, p.descend_s, FPS)
			top += min_jerk_path(q_hov, q_up, move_secs(q_hov, q_up, 0.6, 1.2), FPS)
			z_home = float(ex.kin.site_pose(q_home)[0][2])
			risen = [q for q in lift if float(ex.kin.site_pose(q)[0][2]) - z_home >= BACKOFF_CHECK_FROM_M]
			clear_top = case.path_clearance(ex, [*top[::3], q_up])
			clear_lift = case.path_clearance(ex, risen[::2]) if risen else 0.05
			rec["backoff"].update(clearance_m=clear_top, lift_clearance_m=clear_lift)
			if clear_top >= 0.002 and clear_lift >= BACKOFF_LIFT_CLEAR_M:
				back = [*top, *lift[::-1][1:], q_home]  # pre-grasp -> hover -> up -> down to the start
				clear = clear_top
				rec["backoff"]["used"] = True
	rec["path_clearance_m"] = clear
	if clear < 0.002:
		return {**rec, "ok": False, "reason": "path_collision", "secs": time.perf_counter() - t0}
	fwd = [(q, 0, "approach") for q in [*back[::-1][1:], q_pre]]  # reversed path, ending at the pre-grasp pose
	plan = [(q_home.copy(), 0, "approach")] * 6 + fwd + grasp_tail(case, ex, cand, q_pre)

	spec = load_physics_spec()
	cfg = NonIdealityCfg(
		latency_frames=latency,
		backlash_rad=math.radians(backlash_deg),
		velocity_limit_rad_s=spec.arm_actuator.velocity_limit,
		encoder_ticks=4096,
	)
	roll_param = float(cand["roll"]) + math.radians(rng.normal(0.0, ROLL_PARAM_NOISE_DEG))
	path = out / "episodes" / (f"ep_{seed}-{tag}" if tag else f"ep_{seed}")
	ep = case.episode(q_home, cfg)
	z0 = float(case.cell.brick_pos()[2])
	trace, actions = record_episode(case, ep, plan, path, video, roll_param, all_cameras)
	ok, why = clamped_and_lifted(ep, z0, p)
	tel = ep.telemetry()
	pre_i = 6 + len(fwd) - 1
	rec.update(
		ok=ok,
		reason="ok" if ok else f"replay_{why}",
		n_rows=len(plan),
		roll_param_deg=math.degrees(roll_param),
		pregrasp_tcp_err_mm=float(1000 * np.linalg.norm(tel["tcp_pos"][pre_i] - ex.kin.site_pose(q_pre)[0])),
		cmd_state_lag_rad=float(np.mean(np.abs(np.array(actions)[:, :5] - tel["qpos"][:, :5]))),
		secs=time.perf_counter() - t0,
	)
	finish_episode(trace, path, ok, rec)
	return rec


STUDENT_VIDEO_CAMERAS = ("wrist", "top_rgb", "top_depth")  # what --student-cameras-only exports read


def record_episode(
	case: Case,
	ep,
	plan: list,
	path: Path,
	video: bool,
	roll_param: float,
	all_cameras: bool = False,
	hook=None,
):
	"""Execute ``plan`` and record it as an ``armigo-agent-episode/v1`` trace (agent/twin_record.EpisodeTrace) with
	a ``grasp`` segment (instruction roll ``roll_param``) and a ``lift`` segment, as the expert tracer writes them.
	``hook(i, plan, trace)`` (optional) runs after row ``i`` is executed; a list it returns replaces the rows after
	``i`` (M2b corrective demos). Returns (trace, commanded targets)."""
	import shutil

	from digital_twin_armigo.agent.student_rollout import roll_deg
	from digital_twin_armigo.agent.twin_record import EpisodeTrace, Segment
	from digital_twin_armigo.mujoco_cell.episode import observe

	if path.exists():
		shutil.rmtree(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	# The front camera and the composited replay are never exported for the student: skipping them halves the bytes
	# written per episode (unless --all-cameras).
	trace = EpisodeTrace(path, video=video, cameras=None if all_cameras else STUDENT_VIDEO_CAMERAS, replay=all_cameras)
	v3 = getattr(case.layout, "_scene_v3", None)
	variant = int(getattr(v3, "variant", 0) or 0)
	trace.start(case.cell)
	trace.initial(case.cell, ep.cell.joints())
	segs = [Segment("grasp", {"roll_deg": roll_deg(roll_param)}, variant=variant), Segment("lift", {}, variant=variant)]

	def begin(sid: int, frame: int) -> None:
		s = segs[sid]
		extra = {"variant": s.variant} if s.variant else {}
		trace.event(
			"segment",
			s.kind,
			0,
			frame,
			id=sid,
			segment_kind=s.kind,
			instruction=s.instruction,
			params=s.params,
			**extra,
		)
		trace.segment = sid

	def end(sid: int, frame: int, start: int) -> None:
		trace.event(
			"segment_end",
			segs[sid].kind,
			0,
			frame,
			id=sid,
			segment_kind=segs[sid].kind,
			frames=frame - start,
			reason="done",
		)

	actions, sid, start = [], -1, 0
	plan = list(plan)
	i = -1
	while i + 1 < len(plan):
		i += 1
		q, seg, phase = plan[i]
		want = 0 if seg < 2 else 1
		if want != sid:
			if sid >= 0:
				end(sid, i, start)
			sid, start = want, i
			begin(sid, i)
		obs = observe(case.cell, ep)
		target = np.asarray(q, dtype=np.float64)
		trace.command(
			obs["q"], target, phase, gripper_cmd=float(obs["gripper_cmd"]), effort_frac=float(obs["effort_frac"])
		)
		ep.step(target)
		trace.step(case.cell, segs[sid].kind)
		actions.append(target)
		if hook is not None and (rest := hook(i, plan, trace)) is not None:
			plan[i + 1 :] = rest
	end(sid, len(plan), start)
	trace.segment = -1
	return trace, actions


def finish_episode(trace, path: Path, ok: bool, rec: dict) -> None:
	"""Write the manifest; keep the episode only when the grasp clamped and lifted."""
	import shutil

	result = {
		"verdict": "SUCCESS" if ok else "FAILED",
		"student_eligible": bool(ok),
		"rewinds": 0,
		"scene": "v3",
		"reverse_grasp": {k: v for k, v in rec.items() if k != "secs"},
	}
	seed = rec["seed"]
	case_id = [seed, bool(seed % 2), seed % 6, {"scene": "v3", "split": "train", "cameras": "drift"}]
	provenance = {"student": False, "sensing": "truth", "case": case_id, "scene": "v3", "source": "reverse_grasp_demos"}
	trace.finish(result, provenance)
	if not ok:
		shutil.rmtree(path, ignore_errors=True)


def summarize(recs: list[dict]) -> dict:
	from collections import Counter

	n = len(recs)
	probed = [r for r in recs if r.get("probe") == "ok"]
	replayed = [r for r in probed if "n_rows" in r]
	with_c = [r for r in recs if "planner_is_canonical" in r]
	margins = [r["canonical_margin_rad"] for r in with_c if r.get("canonical_margin_rad") is not None]
	return {
		"cases": n,
		"ok": sum(r["ok"] for r in recs),
		"probe_ok": len(probed),
		"replay_ok_given_probe": f"{sum(r['ok'] for r in replayed)}/{len(replayed)}",
		"reasons": dict(Counter(r["reason"] for r in recs)),
		"planner_equals_canonical": f"{sum(r['planner_is_canonical'] for r in with_c)}/{len(with_c)}",
		"canonical_margin_lt_0.2rad": sum(m < 0.2 for m in margins),
		"canonical_fell_back": sum(bool(r.get("canonical_fell_back")) for r in with_c),
		"pregrasp_tcp_err_mm_median": float(np.median([r["pregrasp_tcp_err_mm"] for r in replayed]))
		if replayed
		else None,
		"mean_secs": float(np.mean([r.get("secs", 0.0) for r in recs])),
	}


def label_spread(seed: int, n: int = 8, xy_mm: float = 2.0, yaw_deg: float = 2.0) -> dict:
	"""Label uniqueness under a near-identical brick pose: perturb the brick by perception-sized amounts (and the
	home pose's other joints, keeping its wrist roll) and record the spread of both roll labels.

	A flip is a label jump > 0.5 rad between perturbations (a different symmetric solution); the smooth part
	(~ the yaw perturbation) is not a flip."""
	case = Case(seed, video=False)
	rng = np.random.default_rng([seed, 0x51D])
	q_home = sample_home(rng, case)
	plan, can = [], []
	fallbacks = 0
	for i in range(n):
		d = (0.0, 0.0) if i == 0 else tuple(rng.uniform(-xy_mm, xy_mm, 2) / 1000)
		dy = 0.0 if i == 0 else float(rng.uniform(-yaw_deg, yaw_deg))
		qh = q_home.copy()
		if i:
			qh[:4] += rng.normal(0.0, 0.08, 4)
		ex = case.expert(case.episode(qh, dxy=d, dyaw_deg=dy))
		all_cands = ex.grasp_candidates()
		cands = [c for c in all_cands if c["clearance_m"] >= case.p.min_grasp_clearance_m and c["gap_ok"]]
		if not cands:
			continue
		plan.append(cands[0]["roll"])
		c_can, fb = canonical_pick(all_cands, float(qh[4]), case.p.min_grasp_clearance_m)
		can.append(c_can["roll"])
		fallbacks += fb
	spread = lambda v: float(max(v) - min(v)) if v else None
	return {
		"seed": seed,
		"n": len(plan),
		"planner_spread": spread(plan),
		"canonical_spread": spread(can),
		"fallbacks": fallbacks,
	}


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, default=local_path("scratch", "reverse-act"))
	ap.add_argument("--n", type=int, default=200)
	ap.add_argument("--seed0", type=int, default=TRAIN_SEED0)
	ap.add_argument("--workers", type=int, default=8)
	ap.add_argument("--latency", type=int, default=2, help="command latency (frames)")
	ap.add_argument("--backlash-deg", type=float, default=0.5)
	ap.add_argument("--roll", choices=("canonical", "planner"), default="canonical")
	ap.add_argument("--start", choices=("mix", "ready", "near", "tucked", "student"), default="mix")
	ap.add_argument(
		"--start-file",
		type=Path,
		default=None,
		help="--start student: JSON list of {seed, tag, q} (arm states a student reached; one episode each)",
	)
	ap.add_argument("--no-video", action="store_true")
	ap.add_argument(
		"--all-cameras", action="store_true", help="Also write front.mkv and replay.mp4 (not used by student exports)"
	)
	ap.add_argument("--uniqueness", action="store_true", help="only the label-spread test (no physics replay)")
	a = ap.parse_args(argv)
	a.out.mkdir(parents=True, exist_ok=True)
	seeds = range(a.seed0, a.seed0 + a.n)
	if a.uniqueness:
		with ProcessPoolExecutor(max(1, a.workers)) as pool:
			res = [r for r in pool.map(label_spread, seeds) if r["n"]]
		summ = {
			"cases": len(res),
			"planner_flips": sum(r["planner_spread"] > 0.5 for r in res),
			"canonical_flips": sum(r["canonical_spread"] > 0.5 for r in res),
			"canonical_flips_without_fallback": sum(r["canonical_spread"] > 0.5 and not r["fallbacks"] for r in res),
			"cases_with_fallback": sum(bool(r["fallbacks"]) for r in res),
			"canonical_spread_median_rad": float(np.median([r["canonical_spread"] for r in res])),
		}
		(a.out / "uniqueness.json").write_text(json.dumps({"summary": summ, "cases": res}, indent=2), encoding="utf-8")
		print(json.dumps(summ, indent=2))
		return 0
	args = (a.out, not a.no_video, a.latency, a.backlash_deg, a.roll, a.start)
	if (a.start == "student") != (a.start_file is not None):
		ap.error("--start student and --start-file go together")
	# jobs: (seed, q_start, tag); a key per job for resume
	if a.start_file is not None:
		jobs = [(int(e["seed"]), e["q"], str(e["tag"])) for e in json.loads(a.start_file.read_text(encoding="utf-8"))]
	else:
		jobs = [(s, None, None) for s in seeds]
	res_path = a.out / "results.jsonl"
	done = {}
	if res_path.exists():  # resume: keep finished cases
		for line in res_path.read_text(encoding="utf-8").splitlines():
			r = json.loads(line)
			done[(r["seed"], r.get("tag"))] = r
	recs = list(done.values())
	jobs = [j for j in jobs if (j[0], j[2]) not in done]
	with res_path.open("a", encoding="utf-8") as fh:
		if a.workers <= 1:
			it = (run_case(s, *args, q_start=q, tag=t, all_cameras=a.all_cameras) for s, q, t in jobs)
		else:
			pool = ProcessPoolExecutor(a.workers)
			it = (
				f.result()
				for f in as_completed(
					[pool.submit(run_case, s, *args, q_start=q, tag=t, all_cameras=a.all_cameras) for s, q, t in jobs]
				)
			)
		for r in it:
			recs.append(r)
			fh.write(json.dumps(r) + "\n")
			fh.flush()
			print(r["seed"], r["reason"], flush=True)
	summ = summarize(recs)
	summ["config"] = {
		"latency": a.latency,
		"backlash_deg": a.backlash_deg,
		"roll": a.roll,
		"start": a.start,
		"video": not a.no_video,
	}
	(a.out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
	print(json.dumps(summ, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
