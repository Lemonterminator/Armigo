"""M2a perturbation plans and hooks (agent/grasp_perturb.py, the bias / frozen-wrist parts of agent/act_grasp.py)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from digital_twin_armigo.agent.grasp_perturb import (
	BIAS_YAW_DEG,
	SETTLE_FRAMES,
	DescentShift,
	plan_for,
)


def test_plans_are_seeded_and_shared_across_conditions():
	b, s = plan_for(9700001, "bias"), plan_for(9700001, "shift")
	assert b == plan_for(9700001, "bias")
	assert 6.0 <= b.shift_mm <= 8.0 and b.shift_mm == s.shift_mm and b.angle_rad == s.angle_rad
	assert abs(b.yaw_deg) == BIAS_YAW_DEG and s.yaw_deg == 0.0
	assert np.linalg.norm(b.offset_m) * 1000 == pytest.approx(b.shift_mm)
	assert plan_for(9700001, "static").shift_mm == 0.0
	assert plan_for(9700002, "shift").angle_rad != s.angle_rad
	with pytest.raises(ValueError):
		plan_for(1, "push")


class _Cell:
	def __init__(self):
		self.brick = np.array([0.2, 0.0, 0.01])
		self.tcp = np.array([0.2, 0.0, 0.10])

	def brick_pos(self):
		return self.brick.copy()

	def brick_quat_xyzw(self):
		return np.array([0, 0, 0, 1.0])

	def tcp_pos(self):
		return self.tcp.copy()


def test_descent_shift_fires_once_at_the_trigger_height(monkeypatch):
	import digital_twin_armigo.agent.perturbations as pert

	cell = _Cell()

	def fake_set(c, pos, quat):
		c.brick = np.asarray(pos, dtype=np.float64)

	monkeypatch.setattr(pert, "_set_brick_physics_state", fake_set)
	frozen = []
	twin = SimpleNamespace(
		cell=cell,
		layout=SimpleNamespace(brick_size=(0.03, 0.03, 0.02)),
		ep=SimpleNamespace(n_frames=0),
		_open_segment={"kind": "grasp"},
		_freeze_wrist_now=lambda: frozen.append(twin.ep.n_frames),
	)
	plan = plan_for(9700003, "shift")
	hook = DescentShift(plan)
	events = []
	for f, z in enumerate(np.linspace(0.10, 0.02, 40)):
		twin.ep.n_frames = f
		cell.tcp = np.array([0.2, 0.0, z])
		out = hook(twin, {}, "grasp")
		if out:
			events.append(out)
	assert hook.fired_frame is not None and frozen == [hook.fired_frame]
	assert events[0]["stage"] == "fired" and events[0]["tcp_above_top_m"] <= plan.trigger_above_top_m
	assert events[1]["stage"] == "settled"
	assert events[1]["actual_norm_mm"] == pytest.approx(plan.shift_mm, abs=1e-3)
	assert len(events) == 2 and SETTLE_FRAMES < 40


def test_descent_shift_ignores_frames_outside_the_grasp_segment():
	twin = SimpleNamespace(
		cell=_Cell(), _open_segment={"kind": "scan_view"}, layout=None, ep=SimpleNamespace(n_frames=0)
	)
	twin.cell.tcp = np.array([0.2, 0.0, 0.02])
	hook = DescentShift(plan_for(9700003, "shift"))
	assert hook(twin, {}, "approach") is None and hook.fired_frame is None


def test_frozen_wrist_replaces_only_the_wrist_image_in_grasp_and_lift(monkeypatch):
	from digital_twin_armigo.agent import act_grasp
	from digital_twin_armigo.agent.student_rollout import StudentTwin

	frames = iter(range(100))
	monkeypatch.setattr(StudentTwin, "_images", lambda self: {"wrist": np.full(2, next(frames)), "top_rgb": 0})
	twin = object.__new__(act_grasp.HybridTwin)
	twin.freeze_wrist = "grasp"
	twin._open_segment = {"kind": "scan_view"}
	assert twin._images()["wrist"][0] == 0  # before the grasp: live
	twin._open_segment = {"kind": "grasp"}
	first = twin._images()["wrist"][0]
	assert twin._images()["wrist"][0] == first  # frozen at the grasp's first query
	twin._open_segment = {"kind": "lift"}
	assert twin._images()["wrist"][0] == first
	live = object.__new__(act_grasp.HybridTwin)
	live._open_segment = {"kind": "grasp"}
	assert live._images()["wrist"][0] != live._images()["wrist"][0]


def test_perceive_bias_moves_the_estimate_once(monkeypatch):
	from digital_twin_armigo.agent import act_grasp
	from digital_twin_armigo.agent.student_rollout import ExpertTracer

	est = SimpleNamespace(pos=np.array([0.2, 0.0, 0.01]), yaw=0.1)
	monkeypatch.setattr(ExpertTracer, "_perceive", lambda self, est=None, source=None: None)
	import dataclasses

	@dataclasses.dataclass(frozen=True)
	class Est:
		pos: np.ndarray
		yaw: float

	twin = object.__new__(act_grasp.TimedExpert)
	twin.brick_est = Est(est.pos, est.yaw)
	twin.clock = object()
	twin.cell = SimpleNamespace(brick_pos=lambda: np.array([0.2, 0.0, 0.01]))
	events = []
	twin.event = lambda kind, **kw: events.append((kind, kw))
	plan = plan_for(9700004, "bias")
	twin.perceive_bias = plan
	assert twin._perceive() is None
	moved = twin.brick_est
	assert np.linalg.norm(moved.pos[:2] - est.pos[:2]) * 1000 == pytest.approx(plan.shift_mm)
	assert moved.yaw == pytest.approx(0.1 + math.radians(plan.yaw_deg))
	twin._perceive()
	assert twin.brick_est is moved and len(events) == 1
	assert events[0][1]["error_xy_mm"] == pytest.approx(plan.shift_mm, abs=1e-3)
