"""Grasp-time perturbations of the M2a experiment (frozen r1, five arms; docs/vla/ACT_GRASP_SPEED_ACCURACY_EXPERIMENT).

Three conditions on the same layout, the same physical numbers for every arm:

- ``static``: nothing is changed.
- ``bias``: a shared perception bias. Right after the grasp's top-view perception the controller's brick estimate is
  moved by ``shift_mm`` horizontally (direction ``angle``) and turned by a signed ``yaw_deg``; the scripted planner and
  the ACT grasp prior both start from that estimate, and later visual updates (wrist checks, ACT's own images) may
  correct it. Applied by :class:`~.act_grasp.HybridTwin` / ``TimedExpert`` (``perceive_bias``).
- ``shift``: a real brick displacement during the descent. When the gripper frame first comes within
  ``trigger_above_top_m`` of the brick's top face in the grasp segment, the brick is moved by ``shift_mm`` (yaw 0 for
  the pure translation test) through the physics state (:class:`DescentShift`, MuJoCo only).

:func:`plan_for` draws the numbers from the layout seed alone, so every arm and engine of a layout gets the same plan.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

CONDITIONS = ("static", "bias", "shift")
SHIFT_MM = (6.0, 8.0)  # horizontal size, uniform per layout
BIAS_YAW_DEG = 4.0  # signed yaw of the bias condition
TRIGGER_ABOVE_TOP_M = 0.040  # gripper frame above the brick top when the shift fires (between hover and 35 mm check)
SETTLE_FRAMES = 10  # frames after the shift over which the actual displacement is measured


@dataclass(frozen=True)
class PerturbPlan:
	condition: str
	seed: int
	shift_mm: float = 0.0
	angle_rad: float = 0.0
	yaw_deg: float = 0.0
	trigger_above_top_m: float = TRIGGER_ABOVE_TOP_M

	@property
	def offset_m(self) -> np.ndarray:
		d = self.shift_mm / 1000.0
		return np.array([d * math.cos(self.angle_rad), d * math.sin(self.angle_rad)])

	def as_dict(self) -> dict[str, Any]:
		return {**asdict(self), "offset_mm": np.round(self.offset_m * 1000, 3).tolist()}


def plan_for(seed: int, condition: str) -> PerturbPlan:
	"""The layout's plan for ``condition``: size, direction and yaw sign from ``seed`` only (the same draw for every
	condition, so bias and shift move the same way)."""
	if condition not in CONDITIONS:
		raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
	if condition == "static":
		return PerturbPlan("static", int(seed))
	rng = np.random.default_rng([int(seed), 20261129])
	shift = float(rng.uniform(*SHIFT_MM))
	angle = float(rng.uniform(0.0, 2.0 * math.pi))
	sign = 1.0 if rng.random() < 0.5 else -1.0
	yaw = sign * BIAS_YAW_DEG if condition == "bias" else 0.0
	return PerturbPlan(condition, int(seed), shift, angle, yaw)


@dataclass
class DescentShift:
	"""``perturb`` hook (``twin.perturb(twin, obs, phase)`` after every applied target) of the ``shift`` condition.
	Fires once; records the planned and the actual displacement (brick xy ``SETTLE_FRAMES`` frames later)."""

	plan: PerturbPlan
	fired_frame: int | None = None
	record: dict[str, Any] = field(default_factory=dict)
	_pos0: np.ndarray | None = None
	_wait: int = -1

	def __call__(self, twin, obs, phase) -> dict[str, Any] | None:
		cell = twin.cell
		if self.fired_frame is not None:
			if self._wait > 0:
				self._wait -= 1
				if self._wait == 0:
					pos = np.asarray(cell.brick_pos(), dtype=np.float64)
					d = (pos[:2] - self._pos0[:2]) * 1000
					u = self.plan.offset_m / max(np.linalg.norm(self.plan.offset_m), 1e-12)
					self.record.update(
						actual_mm=np.round(d, 3).tolist(),
						actual_along_mm=round(float(d @ u), 3),
						actual_norm_mm=round(float(np.linalg.norm(d)), 3),
					)
					return {"stage": "settled", **self.record}
			return None
		seg = getattr(twin, "_open_segment", None)
		if seg is None or seg["kind"] != "grasp":
			return None
		size = np.asarray(twin.layout.brick_size, dtype=np.float64)
		pos = np.asarray(cell.brick_pos(), dtype=np.float64)
		top = float(pos[2] + size[2] / 2.0)
		tcp_z = float(cell.tcp_pos()[2])
		if tcp_z - top > self.plan.trigger_above_top_m:
			return None
		from .perturbations import _set_brick_physics_state

		freeze = getattr(twin, "_freeze_wrist_now", None)
		if freeze is not None:
			freeze()  # the last wrist image before the shift (frozen-wrist arm)
		self._pos0 = pos.copy()
		pos1 = pos.copy()
		pos1[:2] += self.plan.offset_m
		quat = np.asarray(cell.brick_quat_xyzw(), dtype=np.float64)
		_set_brick_physics_state(cell, pos1, quat)
		self.fired_frame = int(twin.ep.n_frames)
		self._wait = SETTLE_FRAMES
		self.record = {
			"fire_frame": self.fired_frame,
			"tcp_above_top_m": round(tcp_z - top, 4),
			"planned_mm": np.round(self.plan.offset_m * 1000, 3).tolist(),
			"pos_before": np.round(pos, 5).tolist(),
		}
		return {"stage": "fired", **self.record}
