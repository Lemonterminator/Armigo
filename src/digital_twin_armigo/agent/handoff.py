"""Grasp timing and the first stable hand-off (ACT grasp speed / accuracy experiment, 2026-11-29).

:class:`GraspClock` follows one grasp attempt frame by frame (installed on the twin by ``agent/act_grasp.py``): every
observation and executed command after the perception prefix. It derives the event frames the experiment reports
and decides the **first stable hand-off**: the first frame after which, for ``stable_frames`` consecutive control
frames, the arm is at the downstream carry pose (gripper frame at least ``carry_z_min_m`` above the table), the arm
joints are still, and the deployable grip evidence holds (the gripper servo held open above its command: the realistic
contact estimate of ``agent/sensing.py``, both jaws at the clamp force). ``held_truth`` checks the same frame on
simulator truth (brick centre ``LIFTED_M`` above its resting height, both true jaw forces above the lost-contact
force) and is never read by the controller.

The public event-cut executor (``executor="public"``) reads two of the clock's signals to end segments early:
``grasp_cut_ready`` (a close command has been executed and the grip evidence has held for ``grip_frames`` frames:
the grasp segment may hand over to the lift, whatever the policy's end head says) and ``handoff_frame`` (the lift may
end). The legacy executor ends segments as before; the clock only measures it.

Times are control frames at 30 Hz from the first frame of the grasp segment. The thresholds are calibrated on the
development layouts and frozen in :data:`DEFAULT_HANDOFF` (``HANDOFF_VERSION`` names the frozen set in every result).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..core.constants import FPS

HANDOFF_VERSION = "handoff-v1"
LIFTED_M = 0.03  # brick centre this far above its resting height counts as lifted (as agent/act_grasp.LIFTED_M)
CLOSED_CMD_RAD = 0.3  # a gripper command below this has started closing (as agent/act_grasp.CLOSED_CMD_RAD)


@dataclass(frozen=True)
class HandoffParams:
	grip_frames: int = 4  # consecutive grip-evidence frames after a close command before the lift may start
	stable_frames: int = 10  # consecutive stable frames at the carry pose before control is handed back
	carry_z_min_m: float = 0.048  # gripper-frame height of the downstream carry pose (lift target 0.06 m - 12 mm)
	still_rad_s: float = 0.10  # arm joints (j0-j4) slower than this count as still
	grip_force_n: float = 1.5  # deployable jaw-force estimate both jaws must reach (ExpertParams.clamp_force_n)
	lost_force_n: float = 0.02  # true jaw force below this is no contact (ExpertParams.lost_force_n)
	contact_force_n: float = 0.2  # true jaw force of the first jaw-brick contact
	reach_tol_m: float = 0.002  # "first physical reach": gripper frame within this of where the close was commanded
	timeout_frames: int = 300  # grasp start -> hand-off budget (10 s); past it the attempt is a timeout
	verify_frames: int = 90  # longest hold after the lift that waits for the stable window (3 s)


DEFAULT_HANDOFF = HandoffParams()


class GraspClock:
	"""Per-frame recorder of one grasp attempt. ``observe`` gets every observation after the prefix (before the
	command of that frame), ``command`` every executed target with its segment kind."""

	def __init__(self, params: HandoffParams = DEFAULT_HANDOFF) -> None:
		self.p = params
		self.reset()

	def reset(self, z0: float | None = None) -> None:
		self.z0 = z0
		self.rows: list[dict[str, Any]] = []  # one per observation
		self.cmds: list[tuple[int, np.ndarray, str, str | None]] = []  # (frame, target, phase, segment kind)
		self._q_prev: np.ndarray | None = None
		self._stable_run = 0
		self._grip_run = 0
		self.grasp_start: int | None = None
		self.close_cmd: int | None = None
		self.grip_firm: int | None = None
		self.first_contact: int | None = None
		self.lift_start: int | None = None
		self.handoff_frame: int | None = None
		self.handoff_truth: dict[str, Any] | None = None

	# -- recording ---------------------------------------------------------------------------------------------------

	def observe(self, frame: int, obs: dict, true_pinch, brick_z: float) -> None:
		"""One observation: ``obs`` as the controller sees it (deployable fields only are used for decisions),
		``true_pinch`` / ``brick_z`` simulator truth for the truth columns."""
		p = self.p
		q = np.asarray(obs["q"], dtype=np.float64)
		tcp = np.asarray(obs["tcp"], dtype=np.float64)
		est = np.asarray(obs["jaw_normal"], dtype=np.float64)
		pinch = np.asarray(true_pinch, dtype=np.float64)
		speed = 0.0 if self._q_prev is None else float(np.max(np.abs(q[:5] - self._q_prev[:5])) * FPS)
		self._q_prev = q.copy()
		held_est = bool(est.min() >= p.grip_force_n)
		carry = bool(tcp[2] >= p.carry_z_min_m)
		still = speed < p.still_rad_s
		in_grasp = self.grasp_start is not None
		if in_grasp and self.close_cmd is not None:
			self._grip_run = self._grip_run + 1 if held_est else 0
			if self.grip_firm is None and self._grip_run >= p.grip_frames:
				self.grip_firm = frame
		if in_grasp and self.first_contact is None and float(pinch.max()) > p.contact_force_n:
			self.first_contact = frame
		stable = in_grasp and self.close_cmd is not None and held_est and carry and still
		self._stable_run = self._stable_run + 1 if stable else 0
		if self.handoff_frame is None and self._stable_run >= p.stable_frames:
			self.handoff_frame = frame
			dz = None if self.z0 is None else float(brick_z - self.z0)
			self.handoff_truth = {
				"brick_dz_m": dz,
				"pinch_min_n": float(pinch.min()),
				"held_truth": bool(dz is not None and dz > LIFTED_M and pinch.min() > p.lost_force_n),
			}
		self.rows.append(
			{
				"frame": frame,
				"tcp_z": float(tcp[2]),
				"speed": speed,
				"held_est": held_est,
				"pinch_min": float(pinch.min()),
				"brick_dz": None if self.z0 is None else float(brick_z - self.z0),
			}
		)

	def command(self, frame: int, target, phase: str, segment_kind: str | None) -> None:
		target = np.asarray(target, dtype=np.float64)
		self.cmds.append((frame, target.copy(), phase, segment_kind))
		if segment_kind == "grasp" and self.grasp_start is None:
			self.grasp_start = frame
		if self.grasp_start is not None and self.close_cmd is None and float(target[5]) < CLOSED_CMD_RAD:
			self.close_cmd = frame
		if segment_kind == "lift" and self.lift_start is None:
			self.lift_start = frame

	# -- signals the public executor reads ---------------------------------------------------------------------------

	@property
	def grasp_cut_ready(self) -> bool:
		return self.grip_firm is not None

	def over_budget(self, frame: int) -> bool:
		return self.grasp_start is not None and frame - self.grasp_start >= self.p.timeout_frames

	# -- summary -----------------------------------------------------------------------------------------------------

	def _tcp_at(self, frame: int) -> float | None:
		for r in self.rows:
			if r["frame"] == frame:
				return r["tcp_z"]
		return None

	def first_reach(self) -> int | None:
		"""First frame the gripper frame was within ``reach_tol_m`` (height) of where the close was commanded: the
		jaws had physically arrived at the grasp height."""
		if self.close_cmd is None or self.grasp_start is None:
			return None
		z_close = self._tcp_at(self.close_cmd)
		if z_close is None:
			return None
		for r in self.rows:
			if self.grasp_start <= r["frame"] <= self.close_cmd and r["tcp_z"] <= z_close + self.p.reach_tol_m:
				return r["frame"]
		return None

	def summary(self, segments: list[dict] | None = None, *, student: bool = True) -> dict[str, Any]:
		"""Event frames relative to the grasp start, the hand-off verdict and the segment end reasons. ``model_done``:
		the grasp segment ended on the policy's end head (student arms only)."""
		g0 = self.grasp_start

		def rel(f):
			return None if f is None or g0 is None else int(f - g0)

		seg_rows = [
			s
			for s in (segments or [])
			if s.get("kind") in ("grasp", "lift") and g0 is not None and s.get("start", -1) >= g0
		]
		grasp_row = next((s for s in seg_rows if s["kind"] == "grasp"), None)
		lift_rows = [s for s in seg_rows if s["kind"] == "lift"]
		lift_end = lift_rows[-1].get("end") if lift_rows else None
		model_done = None
		if student and grasp_row is not None and grasp_row.get("reason") == "done":
			model_done = grasp_row.get("end")
		in_budget = self.handoff_frame is not None and rel(self.handoff_frame) <= self.p.timeout_frames
		truth = self.handoff_truth or {}
		return {
			"version": HANDOFF_VERSION,
			"params": asdict(self.p),
			"grasp_start": g0,
			"first_reach": rel(self.first_reach()),
			"first_close_cmd": rel(self.close_cmd),
			"first_contact": rel(self.first_contact),
			"grip_firm": rel(self.grip_firm),
			"grasp_seg_end": rel(None if grasp_row is None else grasp_row.get("end")),
			"grasp_seg_reason": None if grasp_row is None else grasp_row.get("reason"),
			"model_done": rel(model_done),
			"lift_start": rel(self.lift_start),
			"lift_end": rel(lift_end),
			"lift_seg_reason": lift_rows[-1].get("reason") if lift_rows else None,
			"handoff": rel(self.handoff_frame),
			"handoff_in_budget": bool(in_budget),
			"held_verified": self.handoff_frame is not None,
			"held_truth": bool(truth.get("held_truth", False)),
			"handoff_brick_dz_m": truth.get("brick_dz_m"),
			"handoff_pinch_min_n": truth.get("pinch_min_n"),
			"false_held": bool(self.handoff_frame is not None and not truth.get("held_truth", False)),
			"stable_handoff": bool(in_budget and truth.get("held_truth", False)),
		}
