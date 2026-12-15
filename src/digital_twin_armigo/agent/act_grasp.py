"""ACT grasp skill: the expert runs every skill except the grasp, which an ACT student runs.

:class:`HybridTwin` is a :class:`~.student_rollout.StudentTwin` whose non-grasp motions go to the expert (with segment
markers, as :class:`~.student_rollout.ExpertTracer` writes them). Its grasp is planned on the perceived brick with
the *canonical* wrist roll: of the symmetric grasp solutions, the one nearest the current wrist roll (the rule the
reverse-planned demonstrations of ``scripts/vla/reverse_grasp_demos.py`` are labelled with), instead of the
planner's clearance-scored choice, which a student cannot see.

:func:`grasp_trial` runs one case up to and including the first grasp and lift (``prepare`` -> ``_grasp``) and
checks the outcome on simulator truth: the same trial for the scripted expert (``policy=None``) and for the student
is the ACT-vs-script grasp comparison.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .grasp_probe import CenteringProbe
from .handoff import DEFAULT_HANDOFF, GraspClock, HandoffParams
from .student_rollout import ExpertTracer, StudentTwin

LIFTED_M = 0.03  # brick centre this far above its resting height counts as lifted


def canonical_pick(cands: list[dict], wrist_roll: float, min_clear: float) -> tuple[dict | None, bool]:
	"""Nearest symmetric grasp solution to ``wrist_roll`` over every geometric candidate (clearance ignored, so the
	choice depends only on the brick yaw and the wrist roll); when that one is blocked, the nearest clear one.
	Returns (candidate, fell_back)."""
	geo = [c for c in cands if c["gap_ok"]]
	if not geo:
		return None, False

	def nearest(pool: list[dict]) -> dict:
		return pool[int(np.argmin([abs(c["roll"] - wrist_roll) for c in pool]))]

	c = nearest(geo)
	if c["clearance_m"] >= min_clear:
		return c, False
	clear = [c for c in geo if c["clearance_m"] >= min_clear]
	return (nearest(clear), True) if clear else (None, True)


CLOSED_CMD_RAD = 0.3  # a gripper command below this has started closing (open 0.85, hold 0.06)
MAX_OVERRIDE_FRAMES = 120  # cap on frames a grasp segment may run past an ignored end-step


class CloseBeforeDoneGuard:
	"""Wrap a :class:`~..vla.client_policy.ChunkClientPolicy`: in a ``grasp`` segment, an end-step that comes before
	the policy has commanded the gripper closed is ignored and the policy keeps acting (the grasp segment's end in
	the demonstrations is after the clamp, so an early end-step leaves the jaws open around nothing). Other segments
	pass through unchanged."""

	def __init__(self, inner) -> None:
		self.inner = inner
		self.overrides = 0  # end-steps ignored, all segments
		self._kind = None
		self._closed = False
		self._extra = 0

	def start(self, task: dict[str, Any], segment_id: int) -> None:
		self._kind, self._closed, self._extra = task.get("kind"), False, 0
		self.inner.start(task, segment_id)

	def act(self, obs):
		step = self.inner.act(obs)
		if self._kind == "grasp" and step.done and not self._closed and self._extra < MAX_OVERRIDE_FRAMES:
			self.overrides += 1
			with self.inner._lock:  # drop the planned stop (ChunkClientPolicy keeps it in _planned_stop_step)
				self.inner._planned_stop_step = None
			step = self.inner.act(obs)
		if self._kind == "grasp" and not step.done and step.target is not None:
			self._closed |= float(step.target[5]) < CLOSED_CMD_RAD
			if self.overrides:
				self._extra += 1
		return step

	def set_grasp_prior(self, prior) -> None:
		if hasattr(self.inner, "set_grasp_prior"):
			self.inner.set_grasp_prior(prior)

	def close(self) -> None:
		self.inner.close()


PRIOR_SOURCES = ("perceived", "truth", "none")
EXECUTORS = ("legacy", "public")
# Policy faults the public executor recovers from (an HTTP timeout or refused connection, a malformed / non-finite
# action chunk, a client in a bad state): everything else still propagates.
POLICY_FAULTS = (TimeoutError, OSError, ValueError, RuntimeError)


class _Timed:
	"""Feeds a :class:`~.handoff.GraspClock` (``self.clock``, None: off) with every observation and executed command;
	behaviour is unchanged."""

	clock: GraspClock | None = None
	# M2a shared perception bias (agent/grasp_perturb.PerturbPlan, condition "bias"): applied once to the brick
	# estimate of the first perception after the clock is armed (the grasp's own top-view perception).
	perceive_bias = None
	_bias_done = False

	def _perceive(self, est=None, source=None):
		error = super()._perceive(est, source)
		plan = self.perceive_bias
		if error or plan is None or self.clock is None or self._bias_done or self.brick_est is None:
			return error
		from dataclasses import replace

		self._bias_done = True
		before = self.brick_est
		pos = np.asarray(before.pos, dtype=np.float64).copy()
		pos[:2] += plan.offset_m
		self.brick_est = replace(before, pos=pos, yaw=float(before.yaw) + math.radians(plan.yaw_deg))
		true_xy = np.asarray(self.cell.brick_pos(), dtype=np.float64)[:2]
		self.event(
			"perceive_bias",
			planned_mm=np.round(plan.offset_m * 1000, 3).tolist(),
			yaw_deg=plan.yaw_deg,
			# truth diagnostics only: the estimate's error before and after the bias
			error_xy_mm_before=round(float(np.linalg.norm(np.asarray(before.pos)[:2] - true_xy) * 1000), 3),
			error_xy_mm=round(float(np.linalg.norm(pos[:2] - true_xy) * 1000), 3),
		)
		return error

	def _observe(self):
		obs = super()._observe()
		if self.clock is not None:
			pinch = self.ep.last("pinch_normal") if self.ep.n_frames else np.zeros(2)
			self.clock.observe(self.ep.n_frames, obs, pinch, float(self.cell.brick_pos()[2]))
		return obs

	def _apply_target(self, obs, target, phase, **kw):
		if self.clock is not None:
			seg = getattr(self, "_open_segment", None)
			self.clock.command(self.ep.n_frames, target, phase, None if seg is None else seg["kind"])
		return super()._apply_target(obs, target, phase, **kw)


class TimedExpert(_Timed, ExpertTracer):
	"""The scripted expert (:class:`~.student_rollout.ExpertTracer`) with the grasp clock."""


class HybridTwin(_Timed, StudentTwin, ExpertTracer):
	"""Expert everywhere, the student policy for ``grasp_and_lift`` (grasp + lift segments) only.

	``student_grasp`` switches the student on (default) or off: the step tools leave it off so ``present_bottom``
	and ``place`` keep the scripted grasp, and switch it on for the ``act_grasp`` tool only."""

	student_grasp = True
	# Grasp prior handed to a policy that takes one (vla/grasp_prior.py): ``perceived`` the controller's brick
	# estimate (the deployable input), ``truth`` the simulator's pose (upper bound), ``none`` valid=0.
	prior_source = "perceived"
	# Robustness probe: a fixed offset added to a valid prior (xy, in a direction drawn from ``prior_offset_seed``) and
	# a yaw offset of random sign. 0: the prior as perceived.
	prior_offset_mm = 0.0
	prior_yaw_offset_deg = 0.0
	prior_offset_seed = 0

	def _offset_prior(self, pos, yaw: float):
		if not (self.prior_offset_mm or self.prior_yaw_offset_deg):
			return pos, yaw
		rng = np.random.default_rng(self.prior_offset_seed)
		ang, sign = float(rng.uniform(0.0, 2.0 * math.pi)), (1.0 if rng.random() < 0.5 else -1.0)
		d = self.prior_offset_mm / 1000.0
		pos = np.asarray(pos, dtype=np.float64) + np.array([d * math.cos(ang), d * math.sin(ang), 0.0])
		return pos, float(yaw) + sign * math.radians(self.prior_yaw_offset_deg)

	def _grasp_prior(self):
		from ..vla.grasp_prior import encode_prior

		rot = self.cell.data.xmat[self.cell.brick_body].reshape(3, 3)
		true_pos, true_yaw = np.asarray(self.cell.brick_pos(), dtype=np.float64), math.atan2(rot[1, 0], rot[0, 0])
		true_size = tuple(self.layout.brick_size)
		if self.prior_source == "truth":
			pos, yaw, size = true_pos, true_yaw, true_size
		elif self.prior_source == "perceived" and self.brick_est is not None:
			pos, yaw, size = self.brick_est.pos, float(self.brick_est.yaw), tuple(self.brick_est.size)
		else:
			return encode_prior([0, 0, 0], 0.0, True, valid=False), {"source": self.prior_source, "valid": False}
		pos, yaw = self._offset_prior(pos, yaw)
		square = bool(size[0] == size[1])
		period = math.pi / 2 if square else math.pi
		dyaw = (yaw - true_yaw + period / 2) % period - period / 2
		info = {
			"source": self.prior_source,
			"valid": True,
			**(
				{"offset_mm": self.prior_offset_mm, "yaw_offset_deg": self.prior_yaw_offset_deg}
				if self.prior_offset_mm or self.prior_yaw_offset_deg
				else {}
			),
			"position_m": np.round(np.asarray(pos, dtype=np.float64), 5).tolist(),
			"yaw_deg": round(math.degrees(yaw), 3),
			"square": square,
			"error_xy_mm": round(float(np.linalg.norm(np.asarray(pos)[:2] - true_pos[:2]) * 1000), 3),
			"error_z_mm": round(float((np.asarray(pos)[2] - true_pos[2]) * 1000), 3),
			"error_yaw_deg": round(math.degrees(dyaw), 3),
		}
		return encode_prior(pos, yaw, square, valid=True), info

	# Segment executor: ``legacy`` ends grasp / lift segments on the policy's end head (with the clamp wait); ``public``
	# (agent/handoff.py) cuts the grasp once a close command has been executed and the grip evidence holds for
	# ``grip_frames`` frames, cuts the lift at the first stable hand-off, enforces the hand-off budget, and recovers
	# from policy faults (POLICY_FAULTS) by the actual grip state.
	executor = "legacy"
	# M2a frozen-wrist arm: None (live images), "grasp" (the wrist image of the grasp's first query, kept for the whole
	# grasp + lift) or "perturb" (live until a perturbation hook calls _freeze_wrist_now: the last image before it).
	# "grasp_approach" / "perturb_approach": the same, but live again from the first executed close command, so only the
	# approach (where a correction would happen) is blind, not the closing and lift.
	freeze_wrist = None
	_frozen_wrist = None

	def _images(self):
		imgs = super()._images()
		if self.freeze_wrist is None:
			return imgs
		seg = self._open_segment
		mode = str(self.freeze_wrist)
		if self._frozen_wrist is None and mode.startswith("grasp") and seg is not None and seg["kind"] == "grasp":
			self._frozen_wrist = np.array(imgs["wrist"], copy=True)
		if mode.endswith("_approach") and self.clock is not None and self.clock.close_cmd is not None:
			return imgs  # approach-only freeze: live again once a close command has been executed
		if self._frozen_wrist is not None and seg is not None and seg["kind"] in ("grasp", "lift"):
			return {**imgs, "wrist": self._frozen_wrist}
		return imgs

	def _freeze_wrist_now(self) -> None:
		if str(self.freeze_wrist).startswith("perturb") and self._frozen_wrist is None:
			self._frozen_wrist = np.array(StudentTwin._images(self)["wrist"], copy=True)

	def _event_cut(self, seg, clamp_run):
		clock = self.clock
		if self.executor != "public" or clock is None or seg.kind not in ("grasp", "lift"):
			return None
		if clock.over_budget(self.ep.n_frames):
			return "handoff_timeout", "HANDOFF_TIMEOUT"
		if seg.kind == "grasp" and clock.grasp_cut_ready:  # grip evidence counted from the first close command only
			return "event_cut", None
		if seg.kind == "lift" and clock.handoff_frame is not None:
			return "handoff", None
		return None

	def _grip_state(self) -> str:
		"""``held`` / ``empty`` / ``unknown`` from deployable signals only: the realistic jaw-contact estimate (gripper
		held open above its command) and the gripper's distance to its command."""
		obs = self._observe()
		est = np.asarray(obs["jaw_normal"], dtype=np.float64)
		gap = float(obs["q"][5]) - float(obs["gripper_cmd"])
		if est.min() >= self.expert.p.clamp_force_n:
			return "held"
		if float(obs["gripper_cmd"]) >= self.expert.p.open_g - 0.05 or gap < 0.03:
			return "empty"  # jaws open (never closed) or closed on nothing
		return "unknown"

	def _policy_fault(self, exc: BaseException) -> str | None:
		"""After a policy fault inside the student grasp: check the actual grip. Empty-handed: back off and run the
		scripted grasp from a fresh perception (one retry). Holding: continue as held with the scripted lift.
		Undecidable: stop (controlled exit)."""
		ex = self.expert
		if self._open_segment is not None:
			self._segment_end("policy_fault")
		state = self._grip_state()
		self.event("policy_fault", error=f"{type(exc).__name__}: {exc}"[:300], grip_state=state)
		self.policy_faults = getattr(self, "policy_faults", 0) + 1
		if state == "held":
			q = ex.last.copy()
			grasp = type("G", (), {"target": np.asarray(self.cell.tcp_pos(), dtype=np.float64), "roll": float(q[4]),
								   "corr": np.zeros(3)})()  # fmt: skip
			if self.realistic:
				self._grip_from_brick = np.linalg.inv(self._grip_pose()) @ self._table_belief_tf()
			saved = self.student_grasp
			self.student_grasp = False

			def grasp_and_lift():  # the name maps the frames to the lift segment (student_rollout._PARTS)
				q_lift = yield from ex._lift(grasp)
				self.held = (q_lift, grasp.roll)

			try:
				error = ExpertTracer._execute(self, grasp_and_lift())
			finally:
				self.student_grasp = saved
			return error or ("BRICK_LOST" if ex.lost else None)
		if state == "empty":
			ex.aborted = None
			saved = self.student_grasp
			self.student_grasp = False
			try:
				roll = float(ex.last[4])

				q_up = ex._ik(
					np.asarray(self.cell.tcp_pos(), dtype=np.float64) + np.array([0.0, 0.0, 0.05]), ex.last, roll
				)
				q_up[5] = ex.p.open_g

				def _go_ready():  # open, rise straight up, back to ready (labelled as a return_ready segment)
					yield from ex._move(q_up, ex.p.descend_s, "grasp")
					yield from ex._go_ready()

				if error := ExpertTracer._execute(self, _go_ready()):
					return error
				self.event("policy_fault_regrasp")
				return self._grasp()  # scripted (student_grasp off): fresh perception, then the expert's grasp
			finally:
				self.student_grasp = saved
		ex.aborted = "policy_fault_unknown_grip"
		return None

	def _student_grasp_and_lift(self, segs):
		setter = getattr(self.segment_policy, "set_grasp_prior", None)
		if setter is not None:
			vec, info = self._grasp_prior()
			self.event("grasp_prior", **info)
			setter(vec)
		try:
			return super()._student_grasp_and_lift(segs)
		except POLICY_FAULTS as exc:
			if self.executor != "public":
				raise
			return self._policy_fault(exc)
		finally:
			if setter is not None:
				setter(None)

	def _execute(self, generator):
		form, value = self._motion(generator)
		if self.student_grasp and form == "composite" and value[0] == "grasp_and_lift":
			return StudentTwin._execute(self, generator)
		return ExpertTracer._execute(self, generator)

	def _planned_grasp(self) -> tuple[np.ndarray, float, float]:
		"""The perceived brick's grasp at the canonical roll (nearest the current wrist roll)."""
		ex = self.expert
		obs = dict(ex.obs)
		if self.realistic:
			belief = self._brick_belief()
			if belief is not None:
				obs["brick_pos"], obs["brick_quat"] = belief
		elif self.brick_est is not None:
			obs["brick_pos"], obs["brick_quat"] = self.brick_est.pos.copy(), self.brick_est.quat_xyzw()
		saved = (ex.obs, ex.kin.data.qpos.copy())
		roll_now = float(ex.last[4])
		c, fell_back, open_g = None, False, float(ex._active_open_g)
		try:
			ex.obs = obs
			# As ClosedLoopExpert._grasp_plan: the full opening first, then the narrower rungs of open_ladder.
			for g in (open_g, *(g for g in ex.p.open_ladder if g < open_g - 1e-6)):
				c, fell_back = canonical_pick(ex.grasp_candidates(open_g=g), roll_now, ex.p.min_grasp_clearance_m)
				if c is not None:
					break
		finally:
			ex.obs, qpos = saved
			ex.kin.data.qpos[:] = qpos
		if c is None:  # nothing reachable at any opening: the planner's choice (recorded as such)
			self.event("canonical_grasp", roll_deg=None, fell_back=True, planner=True)
			return super()._planned_grasp()
		self.event(
			"canonical_grasp",
			roll_deg=round(math.degrees(c["roll"]), 1),
			fell_back=fell_back,
			open_g=round(float(c["open_g"]), 3),
		)
		return np.asarray(c["target"], dtype=np.float64).copy(), float(c["roll"]), float(c["open_g"])


class ActGraspTwin(HybridTwin):
	"""Full-agent twin: the ACT policy does each grasp until one fails, then the script does the rest of the episode.

	``act_grasps`` logs the ACT attempts. A policy fault (dead server) counts as a failure and marks the episode for a
	rerun (experiments/runner.py)."""

	executor = "public"

	def __init__(self, *args, clamp_wait: bool = True, clamp_wait_empty_rad: float | None = 0.03, **kwargs):
		"""The clamp wait is on as in the policy's evaluation (:func:`_build_twin`): its end head often fires a few
		frames before the clamp is confirmed."""
		self.act_grasps: list[dict] = []
		self.act_failed = False
		self._act_busy = False
		super().__init__(*args, clamp_wait=clamp_wait, clamp_wait_empty_rad=clamp_wait_empty_rad, **kwargs)

	def _grasp(self):
		if self.act_failed or self._act_busy:  # busy: the scripted regrasp inside _policy_fault
			self.student_grasp = False
			return super()._grasp()
		from .handoff import GraspClock

		self._act_busy, self.student_grasp = True, True
		self.clock = GraspClock()
		faults = getattr(self, "policy_faults", 0)
		try:
			error = super()._grasp()
		finally:
			self._act_busy, self.student_grasp, self.clock = False, False, None
		if error is None and self.held is None:
			error = "no_clamp"
		fault = getattr(self, "policy_faults", 0) > faults
		self.act_failed = error is not None or fault
		self.act_grasps.append({"error": error, "policy_fault": fault})
		return error

	def evaluate(self, label, views, failures):
		return {**super().evaluate(label, views, failures), "act_grasps": list(self.act_grasps)}


def _build_twin(
	case,
	out: Path,
	*,
	policy=None,
	hybrid: bool,
	sensing: str = "realistic",
	clamp_wait: bool = True,
	clamp_wait_empty_rad: float | None = 0.03,
	video: bool = False,
	expert_overrides: dict[str, Any] | None = None,
	ring_localise: bool = False,
	localise: str = "top",
	perception_llm=None,
	drift_alarm: bool = False,
	prior_source: str = "perceived",
	cell_factory=None,
	prior_offset_mm: float = 0.0,
	prior_yaw_offset_deg: float = 0.0,
	executor: str = "legacy",
	motion: str = "open",
	segmenter: str = "lab",
):
	"""``(twin, trace)`` of ``case``: the scripted expert (``hybrid=False``) or the hybrid student twin, whose policy
	may be None here and set later (``twin.segment_policy``). ``cell_factory``: the physics engine's cell (None:
	MuJoCo; ``isaac_bridge.mirror.mirror_cell_factory()``: Isaac PhysX + RTX through the bridge)."""
	from .twin_mujoco import sample_case
	from .twin_record import EpisodeTrace

	trace = EpisodeTrace(out, video=video)
	layout = sample_case(*case)
	if executor not in EXECUTORS:
		raise ValueError(f"executor must be one of {EXECUTORS}, got {executor!r}")
	if not hybrid:
		twin = TimedExpert(
			layout,
			None,
			trace,
			sensing=sensing,
			motion=motion,
			segmenter=segmenter,
			ring_localise=ring_localise,
			localise=localise,
			perception_llm=perception_llm,
			drift_alarm=drift_alarm,
			cell_factory=cell_factory,
		)
	else:
		twin = HybridTwin(
			layout,
			None,
			trace,
			policy,
			sensing=sensing,
			clamp_wait=clamp_wait,
			clamp_wait_empty_rad=clamp_wait_empty_rad,
			ring_localise=ring_localise,
			localise=localise,
			perception_llm=perception_llm,
			drift_alarm=drift_alarm,
			cell_factory=cell_factory,
		)
		if prior_source not in PRIOR_SOURCES:
			raise ValueError(f"prior_source must be one of {PRIOR_SOURCES}, got {prior_source!r}")
		twin.prior_source = prior_source
		twin.prior_offset_mm, twin.prior_yaw_offset_deg = float(prior_offset_mm), float(prior_yaw_offset_deg)
		twin.prior_offset_seed = int(case[0])  # the same offset direction for every arm on a seed
		twin.executor = executor
	if expert_overrides:  # e.g. {"descend_close_ratio": 1.3}: a planner variant for the scripted (and hybrid) arm
		from dataclasses import replace

		twin.expert.p = replace(twin.expert.p, **expert_overrides)
	return twin, trace


def _run_prefix(twin) -> tuple[float, str | None]:
	"""Everything before the grasp: ``prepare`` -> ``localise_brick`` (-> ``recalibrate`` -> ``localise_brick``).
	Returns the brick's resting height (before any motion) and the failure code, if any."""
	z0 = float(twin.cell.brick_pos()[2])
	error = twin.prepare()
	if not error:
		error = run_localize(twin)
	return z0, error


def run_localize(twin) -> str | None:
	"""The graph's ``localize`` node when the twin runs one (``localise="vote"``: vote, wrist confirmation, ring, pin),
	with the drift alarm's single ``recalibrate`` -> ``localize`` retry. None (or no node to run), or a failure code.
	Shared by the evaluation prefix and the Step-MCP ``act_grasp`` tool, so both start the grasp from the same state."""
	from .twin_graph import RECALIBRATE

	if not twin.can_localise():
		return None
	twin.enter("localize")
	error = twin.localise_brick()
	if error == RECALIBRATE:
		twin.enter("recalibrate")
		error = twin.recalibrate()
		if not error:
			twin.enter("localize")
			error = twin.localise_brick()
	return error


def _outcome(
	twin, trace, case, *, student: bool, z0: float, frames0: int, error, events_from: int = 0, probe=None
) -> dict[str, Any]:
	"""The ``grasp_trial`` result on simulator truth. ``events_from``: index of the first trace event of the grasp
	phase (a ``grasp_prior`` event before it belongs to an earlier rollout of a shared prefix)."""
	events = trace.events
	ring = next((e for e in reversed(events) if e.get("kind") == "ring_localised"), None)
	loc = next((e for e in reversed(events) if e.get("kind") == "brick_localised"), None)
	prior = next((e for e in events[events_from:] if e.get("kind") == "grasp_prior"), None)
	tel = twin.ep.telemetry()
	f = tel["pinch_normal"][-1] if len(tel["pinch_normal"]) else np.zeros(2)
	dz = float(twin.cell.brick_pos()[2] - z0)
	lifted = bool(dz > LIFTED_M and min(f) > twin.expert.p.lost_force_n)
	return {
		"case": list(case),
		"student": student,
		"lifted": lifted,
		"error": error,
		"aborted": twin.expert.aborted,
		"grasp_retries": int(twin.expert.grasp_retries),
		"grasp_frames": int(twin.ep.n_frames - frames0),
		"brick_dz_m": dz,
		"localised": None
		if loc is None
		else {
			k: loc.get(k)
			for k in ("found", "shape", "vlm", "agree", "confirms", "chosen", "correction_mm", "error_xy_mm")
		},
		"ring": None
		if ring is None
		else {
			k: ring.get(k)
			for k in ("poses", "fixes", "accepted", "innovation_xy_mm", "error_xy_mm_before", "error_xy_mm")
		},
		"grasp_prior": None
		if prior is None
		else {
			**{k: prior.get(k) for k in ("source", "valid", "error_xy_mm", "error_z_mm", "error_yaw_deg")},
			**{k: prior[k] for k in ("offset_mm", "yaw_offset_deg") if k in prior},
		},
		"centering": None if probe is None else probe.summary(),
		"verdict": "SUCCESS" if lifted else "FAILED",
		"student_eligible": False,
		"rewinds": 0,
		"grip_force": _grip_force_summary(tel, frames0),
	}


def _grip_force_summary(tel: dict[str, np.ndarray], frames0: int) -> dict[str, float | None]:
	"""Peak and holding jaw forces (N) and gripper servo torque of the grasp phase (frames from ``frames0``); additive
	telemetry that changes no outcome. ``jaw_peak_n``: largest per-frame jaw force (either jaw); ``pinch_peak_n``:
	largest per-substep pinch normal; ``hold_median_n``: median over frames with both jaws loaded (> 1 N) of the weaker
	jaw's force; ``torque_max_nm``: largest gripper servo torque."""
	try:
		jf = np.asarray(tel["jaw_forces"], dtype=np.float64)[frames0:]
		pn = np.asarray(tel["pinch_normal"], dtype=np.float64)[frames0:]
		tq = np.abs(np.asarray(tel["actuator_torques"], dtype=np.float64)[frames0:, 5])
		both = jf.min(axis=1) > 1.0
		return {
			"jaw_peak_n": float(jf.max()) if jf.size else None,
			"pinch_peak_n": float(pn.max()) if pn.size else None,
			"hold_median_n": float(np.median(jf.min(axis=1)[both])) if both.any() else None,
			"torque_max_nm": float(tq.max()) if tq.size else None,
		}
	except (KeyError, ValueError, IndexError):
		return {"jaw_peak_n": None, "pinch_peak_n": None, "hold_median_n": None, "torque_max_nm": None}


def grasp_trial(
	case,
	out: Path,
	*,
	policy=None,
	sensing: str = "realistic",
	clamp_wait: bool = True,
	clamp_wait_empty_rad: float | None = 0.03,
	video: bool = False,
	expert_overrides: dict[str, Any] | None = None,
	ring_localise: bool = False,
	localise: str = "top",
	perception_llm=None,
	drift_alarm: bool = False,
	prior_source: str = "perceived",
	cell_factory=None,
	prior_offset_mm: float = 0.0,
	prior_yaw_offset_deg: float = 0.0,
	executor: str = "legacy",
	handoff: HandoffParams = DEFAULT_HANDOFF,
	perturb=None,
	motion: str = "open",
	setup=None,
	segmenter: str = "lab",
) -> dict[str, Any]:
	"""``prepare`` then the first grasp and lift of ``case``; the scripted expert when ``policy`` is None, else the
	hybrid (student grasp). Returns the outcome on truth: ``lifted`` (brick up and between both jaws, the legacy
	criterion at the end of the lift), and ``handoff`` (agent/handoff.py: event frames and the first stable hand-off;
	after the lift the arm holds its last command until the stable window or ``handoff.verify_frames``).
	``cell_factory`` selects the physics engine (see :func:`_build_twin`). ``executor``: ``legacy`` or ``public``
	(event-cut segments, hand-off budget, policy-fault recovery; ACT arm only, the scripted grasp already lifts on
	``clamp_still_frames`` grip frames). ``perturb``: a frame hook installed after the prefix (agent/perturbations.py
	style ``hook(twin, obs, phase)``). ``motion``: the scripted arm's wrist-checked descent (agent/grasp_loop.VARIANTS:
	``open``, ``w2s``, ``w2a``, ...). ``setup``: called with the twin after the prefix, before the grasp (M2a: bias,
	frozen wrist, logging)."""
	twin, trace = _build_twin(
		case,
		out,
		policy=policy,
		hybrid=policy is not None,
		sensing=sensing,
		clamp_wait=clamp_wait,
		clamp_wait_empty_rad=clamp_wait_empty_rad,
		video=video,
		expert_overrides=expert_overrides,
		ring_localise=ring_localise,
		localise=localise,
		perception_llm=perception_llm,
		drift_alarm=drift_alarm,
		prior_source=prior_source,
		cell_factory=cell_factory,
		prior_offset_mm=prior_offset_mm,
		prior_yaw_offset_deg=prior_yaw_offset_deg,
		executor=executor,
		motion=motion,
		segmenter=segmenter,
	)
	z0, error = _run_prefix(twin)
	frames0 = twin.ep.n_frames
	probe = CenteringProbe() if twin.engine == "mujoco" else None  # reads the MuJoCo cell's data directly
	twin.on_frame = probe
	clock = GraspClock(handoff)
	clock.reset(z0=z0)
	twin.clock = clock
	if perturb is not None:
		twin.perturb = perturb
	if setup is not None:
		setup(twin)
	if not error:
		error = twin._grasp()
	result = _outcome(twin, trace, case, student=policy is not None, z0=z0, frames0=frames0, error=error, probe=probe)
	if not error and twin.held is not None and not twin.expert.lost:
		_verify_hold(twin, clock)
	result["handoff"] = clock.summary(twin.segments, student=policy is not None)
	result["executor"] = executor
	result["policy_faults"] = int(getattr(twin, "policy_faults", 0))
	twin.clock = None
	result["engine"] = twin.engine
	trace.finish(result, {"engine": twin.engine, "sensing": sensing, "case": list(case), "student": policy is not None})
	return result


def _verify_hold(twin, clock: GraspClock) -> None:
	"""Hold the last command after the lift until the clock's stable hand-off window completes, the hand-off budget
	runs out or ``verify_frames`` frames pass (no segment: a controller-side wait, timed like any other frame)."""
	hold = twin.expert.last.copy()
	for _ in range(clock.p.verify_frames):
		if clock.handoff_frame is not None or clock.over_budget(twin.ep.n_frames):
			return
		obs = twin._observe()
		if clock.handoff_frame is not None:
			return
		if twin._apply_target(obs, hold, "lift"):
			return


# --------------------------------------------------------------------------------------------------------------
# Prefix sharing: run the perception prefix of a case once, then start any number of grasps from it
# --------------------------------------------------------------------------------------------------------------

_IMMUTABLE = (type(None), bool, int, float, str, bytes)


def _plain_attrs(twin) -> dict[str, Any]:
	"""Python-level attributes of ``twin`` that are plain values (scalars, tuples of them, ndarrays), copied. These are
	the loose counters and flags the twin keeps outside the checkpoint (``_first_grasp_done``, ``_rest_view``, ...);
	containers that other objects alias (``bowls``) and every object (cell, trace, RNGs) are left to ``resume_state``."""
	out: dict[str, Any] = {}
	for k, v in vars(twin).items():
		if isinstance(v, _IMMUTABLE) or (isinstance(v, tuple) and all(isinstance(x, _IMMUTABLE) for x in v)):
			out[k] = v
		elif isinstance(v, np.ndarray):
			out[k] = v.copy()
	return out


_TRACE_LISTS = (
	"rows",
	"exact",
	"_gripper_cmd",
	"_effort_frac",
	"_is_blind",
	"_is_takeover",
	"_supervise_action",
	"noisy",
	"contacts",
)


class GraspPrefix:
	"""One case's pre-grasp perception (``prepare`` -> ``localise_brick`` (-> ``recalibrate``)) run once on a hybrid
	student twin, with an in-memory snapshot of everything the grasp depends on. :meth:`rollout` restores the snapshot
	and runs ``twin._grasp()`` with the given policy: each rollout starts from exactly the state the prefix ended in,
	so a group of rollouts differs only by what the policy does.

	The snapshot is the twin's own skill-boundary checkpoint (``_save``: physics ``mj_getState``, command filter,
	expert state, brick belief, calibration, bowls, depth RNGs, segment rows ...) applied with ``resume_state`` (the
	machinery of ``twin_resume``), plus the loose scalar attributes (:func:`_plain_attrs`), the telemetry history and
	the trace lengths. Nothing is deep-copied: no renderer or GL context is touched.

	``error`` is the prefix failure (e.g. ``BRICK_NOT_FOUND``): every rollout then returns that same failure without
	touching the policy."""

	def __init__(self, case, out: Path, **trial_kw: Any) -> None:
		self.case = case
		self.trial_kw = trial_kw
		self.twin, self.trace = _build_twin(case, out, policy=None, hybrid=True, **trial_kw)
		self.z0, self.error = _run_prefix(self.twin)
		self.frames0 = self.twin.ep.n_frames
		self.probe = CenteringProbe()
		self.twin.on_frame = self.probe
		self._snap = None
		if not self.error:
			self._take_snapshot()

	def _take_snapshot(self) -> None:
		twin, trace = self.twin, self.trace
		twin._save([])
		ep = twin.ep
		self._snap = {
			"checkpoint": twin.checkpoints[-1],
			"checkpoints": list(twin.checkpoints),
			"history": {
				**{f"tel_{k}": list(v) for k, v in ep._logs.items()},
				"jaw_env_force": list(ep.jaw_env_force),
				"phases": list(twin.phases),
				"targets": list(twin.targets),
			},
			"baseline_depth": None if not twin.realistic else np.array(twin._baseline_depth, dtype=np.float64),
			"plain": _plain_attrs(twin),
			"trace_len": {k: len(getattr(trace, k)) for k in _TRACE_LISTS},
			"n_events": len(trace.events),
			"branches": [dict(b) for b in trace.branches],
			"trace_branch": trace.branch,
		}

	def restore(self) -> None:
		"""Put the twin back at the end of the prefix (physics, filter, expert, sensing state, telemetry, trace)."""
		snap, twin, trace = self._snap, self.twin, self.trace
		ck = snap["checkpoint"]
		for k, v in snap["plain"].items():
			setattr(twin, k, v.copy() if isinstance(v, np.ndarray) else v)
		twin.resume_state(ck, list(snap["checkpoints"]), snap["history"], snap["baseline_depth"])
		twin.branch = twin.rewinds = ck.branch
		twin.retries = ck.retries
		twin.total_frames = ck.frame
		for k, n in snap["trace_len"].items():
			del getattr(trace, k)[n:]
		del trace.events[snap["n_events"] :]
		trace.branches = [dict(b) for b in snap["branches"]]
		trace.branch = snap["trace_branch"]
		trace._jaw_env_peak = 0.0
		trace.segment = -1

	def rollout(self, policy) -> dict[str, Any]:
		"""One grasp attempt from the shared prefix with ``policy`` (a fresh one per rollout: its client state is the
		rollout's own). Returns the ``grasp_trial`` result."""
		twin, trace = self.twin, self.trace
		if self.error:
			return _outcome(twin, trace, self.case, student=True, z0=self.z0, frames0=self.frames0, error=self.error)
		self.restore()
		twin.segment_policy = policy
		n_events = len(trace.events)
		self.probe.reset()
		error = twin._grasp()
		return _outcome(
			twin,
			trace,
			self.case,
			student=True,
			z0=self.z0,
			frames0=self.frames0,
			error=error,
			events_from=n_events,
			probe=self.probe,
		)

	def rollout_handoff(self, policy, condition: str, seed: int) -> dict[str, Any]:
		"""One grasp attempt from the shared prefix under the M3 contract (RL round 2026-11-30): the hand-off clock
		armed at ``z0``, the ``condition``'s perturbation (``agent/grasp_perturb.plan_for(seed, condition)``: a bias of
		the first perception, or a brick shift during the descent), the grasp, then the hand-off verification. Returns
		the ``grasp_trial`` result plus ``stable`` (handoff-v1), ``handoff_frames``, ``false_held``, ``tilt_deg`` and
		``moved_mm`` (brick xy from its pre-grasp place, after a shift: from where the shift put it); ``lifted`` is
		replaced by ``stable`` (the legacy value stays in ``lifted_legacy``)."""
		from .grasp_perturb import DescentShift, plan_for
		from .handoff import DEFAULT_HANDOFF, GraspClock

		twin, trace = self.twin, self.trace
		plan = plan_for(seed, condition)
		if self.error:
			out = _outcome(twin, trace, self.case, student=True, z0=self.z0, frames0=self.frames0, error=self.error)
			out.update(condition=condition, stable=False, lifted_legacy=out["lifted"], lifted=False)
			return out
		self.restore()
		twin.segment_policy = policy
		n_events = len(trace.events)
		self.probe.reset()
		pos0 = np.asarray(twin.cell.brick_pos(), dtype=np.float64).copy()
		clock = GraspClock(DEFAULT_HANDOFF)
		clock.reset(z0=self.z0)
		shift = DescentShift(plan) if condition == "shift" else None
		twin.clock, twin.perturb = clock, shift
		twin.perceive_bias = plan if condition == "bias" else None
		twin._bias_done = False
		try:
			error = twin._grasp()
			if not error and twin.held is not None and not twin.expert.lost:
				_verify_hold(twin, clock)
		finally:
			twin.clock = twin.perturb = twin.perceive_bias = None
		out = _outcome(
			twin,
			trace,
			self.case,
			student=True,
			z0=self.z0,
			frames0=self.frames0,
			error=error,
			events_from=n_events,
			probe=self.probe,
		)
		h = clock.summary(twin.segments, student=True)
		ref = pos0[:2] + (plan.offset_m if shift is not None and shift.fired_frame is not None else 0.0)
		pos = np.asarray(twin.cell.brick_pos(), dtype=np.float64)
		rot = np.asarray(twin.cell.data.xmat[twin.cell.brick_body], dtype=np.float64).reshape(3, 3)
		out.update(
			condition=condition,
			lifted_legacy=out["lifted"],
			stable=bool(h.get("stable_handoff")),
			lifted=bool(h.get("stable_handoff")),
			handoff_frames=h.get("handoff"),
			false_held=bool(h.get("false_held")),
			tilt_deg=round(float(np.degrees(np.arccos(np.clip(abs(rot[2, 2]), 0.0, 1.0)))), 2),
			moved_mm=round(float(np.linalg.norm(pos[:2] - ref) * 1000.0), 2),
			shift_fired=None if shift is None else shift.fired_frame is not None,
			fallback=any(e.get("kind") == "policy_fault_regrasp" for e in trace.events[n_events:]),
		)
		return out

	def close(self, result: dict[str, Any] | None = None) -> None:
		"""Finish the trace (the last rollout's ``result``, if given)."""
		self.trace.finish(
			result or {}, {"engine": "mujoco", "sensing": self.trial_kw.get("sensing", "realistic"), "student": True}
		)
