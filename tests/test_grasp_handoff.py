"""First stable hand-off and the public event-cut executor (agent/handoff.py, agent/act_grasp.py).

Unit tests drive :class:`GraspClock` with synthetic frames and the executor hooks of :class:`HybridTwin` on a twin
without a simulator; the simulator tests (marked slow) run one case through ``grasp_trial`` with fake predictors that
time out, return a non-finite chunk, or end the grasp before closing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from digital_twin_armigo.agent.handoff import GraspClock, HandoffParams

OPEN, HOLD = 0.85, 0.06


def _obs(z, q5=0.5, grip_est=0.0, q0=0.0):
	return {"q": np.array([q0, 0, 0, 0, 0, q5]), "tcp": np.array([0.2, 0.0, z]), "jaw_normal": np.array([grip_est] * 2)}


def _drive(clock, frames):
	"""``frames``: (cmd gripper, segment kind, z, grip estimate, true pinch, brick z) per frame."""
	for f, (g, kind, z, est, pinch, bz) in enumerate(frames):
		clock.observe(f, _obs(z, grip_est=est), [pinch, pinch], bz)
		clock.command(f, [0, 0, 0, 0, 0, g], "grasp" if kind == "grasp" else "lift", kind)


def _episode(lift_frames=20, hold_after=15, lost=False):
	frames = [(OPEN, "grasp", 0.06 - 0.002 * i, 0.0, 0.0, 0.01) for i in range(25)]  # descend
	frames += [(HOLD, "grasp", 0.01, 0.0, 0.5, 0.01)] * 2  # close command, no grip evidence yet
	frames += [(HOLD, "grasp", 0.01, 3.0, 2.0, 0.01)] * 4  # grip evidence
	for i in range(lift_frames):
		frames.append(
			(HOLD, "lift", 0.01 + 0.05 * (i + 1) / lift_frames, 3.0, 2.0, 0.01 + 0.05 * (i + 1) / lift_frames)
		)
	for _ in range(hold_after):
		frames.append((HOLD, None, 0.06, 3.0, 0.0 if lost else 2.0, 0.01 if lost else 0.06))
	return frames


def test_handoff_after_stable_window_at_the_carry_pose():
	clock = GraspClock(HandoffParams())
	clock.reset(z0=0.01)
	_drive(clock, _episode())
	s = clock.summary(
		[
			{"kind": "grasp", "start": 0, "end": 31, "reason": "event_cut"},
			{"kind": "lift", "start": 31, "end": 51, "reason": "handoff"},
		]
	)
	assert s["first_close_cmd"] == 25
	assert s["grip_firm"] == 27 + 3  # the 4th grip-evidence frame after the close command
	assert s["first_contact"] == 25
	assert s["handoff"] is not None and s["handoff"] >= 31
	assert s["stable_handoff"] and s["held_truth"] and not s["false_held"]
	assert s["model_done"] is None  # the grasp ended on the event cut, not on the policy's end head


def test_grip_evidence_before_the_close_command_does_not_count():
	clock = GraspClock(HandoffParams())
	clock.reset(z0=0.01)
	pre = [(0.5, "grasp", 0.01, 3.0, 0.5, 0.01)] * 6  # half-closed command, jaws touching: not a close command yet
	_drive(clock, pre)
	assert not clock.grasp_cut_ready and clock.close_cmd is None


def test_a_dropped_brick_is_a_false_hold_not_a_stable_handoff():
	clock = GraspClock(HandoffParams())
	clock.reset(z0=0.01)
	# deployable evidence still says "held" while the brick is back on the table: the verdict comes from truth
	_drive(clock, _episode(lift_frames=5, hold_after=20, lost=True))
	s = clock.summary()
	assert s["held_verified"] and not s["held_truth"]
	assert s["false_held"] and not s["stable_handoff"]


def test_budget_and_no_handoff_without_grip():
	clock = GraspClock(HandoffParams(timeout_frames=30))
	clock.reset(z0=0.01)
	frames = [(OPEN, "grasp", 0.06, 0.0, 0.0, 0.01)] * 5 + [(HOLD, "grasp", 0.01, 0.0, 0.0, 0.01)] * 40  # closed empty
	_drive(clock, frames)
	assert clock.over_budget(44)
	s = clock.summary()
	assert s["handoff"] is None and not s["stable_handoff"] and s["grip_firm"] is None


# -- executor hooks without a simulator ---------------------------------------------------------------------------


def _bare_twin(executor, clock, frame=100):
	from digital_twin_armigo.agent.act_grasp import HybridTwin

	twin = object.__new__(HybridTwin)
	twin.executor = executor
	twin.clock = clock
	twin.ep = SimpleNamespace(n_frames=frame)
	return twin


def _clock_at(close=True, grip=False, handoff=False, start=90):
	c = GraspClock(HandoffParams(timeout_frames=50))
	c.grasp_start = start
	c.close_cmd = 95 if close else None
	c.grip_firm = 99 if grip else None
	c.handoff_frame = 120 if handoff else None
	return c


def test_event_cut_is_off_for_the_legacy_executor():
	seg = SimpleNamespace(kind="grasp")
	assert _bare_twin("legacy", _clock_at(grip=True))._event_cut(seg, 10) is None


def test_public_executor_cuts_grasp_on_grip_and_lift_on_handoff():
	grasp, lift = SimpleNamespace(kind="grasp"), SimpleNamespace(kind="lift")
	assert _bare_twin("public", _clock_at(grip=False))._event_cut(grasp, 10) is None  # clamp_run alone is not enough
	assert _bare_twin("public", _clock_at(grip=True))._event_cut(grasp, 0) == ("event_cut", None)
	assert _bare_twin("public", _clock_at(handoff=False))._event_cut(lift, 0) is None
	assert _bare_twin("public", _clock_at(handoff=True))._event_cut(lift, 0) == ("handoff", None)
	assert _bare_twin("public", _clock_at(), frame=140)._event_cut(lift, 0) == ("handoff_timeout", "HANDOFF_TIMEOUT")
	assert _bare_twin("public", _clock_at(grip=True))._event_cut(SimpleNamespace(kind="scan_view"), 9) is None


@pytest.mark.parametrize(
	("est", "q5", "cmd", "state"),
	[(3.0, 0.40, 0.06, "held"), (0.0, 0.85, 0.85, "empty"), (0.0, 0.07, 0.06, "empty"), (0.0, 0.30, 0.06, "unknown")],
)
def test_grip_state_from_deployable_signals(est, q5, cmd, state):
	from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams

	twin = _bare_twin("public", None)
	twin.expert = SimpleNamespace(p=ExpertParams())
	twin._observe = lambda: {"jaw_normal": np.array([est, est]), "q": np.array([0, 0, 0, 0, 0, q5]), "gripper_cmd": cmd}
	assert twin._grip_state() == state


def test_unknown_grip_after_a_fault_is_a_controlled_exit():
	twin = _bare_twin("public", None)
	twin._open_segment = None
	twin._grip_state = lambda: "unknown"
	twin.expert = SimpleNamespace(aborted=None)
	events = []
	twin.event = lambda kind, **kw: events.append((kind, kw))
	assert twin._policy_fault(TimeoutError("timed out")) is None
	assert twin.expert.aborted == "policy_fault_unknown_grip"
	assert events[0][0] == "policy_fault" and events[0][1]["grip_state"] == "unknown"


# -- simulator: fault branches through grasp_trial ----------------------------------------------------------------

HORIZON = 100


class _Predictor:
	"""``mode``: ``timeout`` raises on the first call, ``nan`` returns a non-finite chunk, ``early`` holds the joints
	and ends the segment after 5 steps (an end-step before any close command)."""

	def __init__(self, mode: str) -> None:
		self.mode, self.calls = mode, 0

	def health(self):
		return {}

	def predict(self, payload):
		self.calls += 1
		if self.mode == "timeout":
			raise TimeoutError("simulated HTTP timeout")
		q = np.asarray(payload["q_t"], dtype=np.float64)
		acts = np.tile(q, (HORIZON, 1))
		probs = np.zeros(HORIZON + 2)
		probs[5 if self.mode == "early" else HORIZON + 1] = 1.0
		if self.mode == "nan":
			acts[:, 0] = np.nan
		return {"actions": acts.tolist(), "end_step_probs": probs.tolist()}


def _trial(tmp_path, mode, executor):
	pytest.importorskip("mujoco")
	import sys
	from pathlib import Path

	sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vla"))
	from eval_act_grasp import make_case

	from digital_twin_armigo.agent.act_grasp import grasp_trial
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy

	pol = ChunkClientPolicy(_Predictor(mode), replan_interval=50)
	try:
		return grasp_trial(make_case(6200003, "train", "drift"), tmp_path / mode, policy=pol, executor=executor)
	finally:
		pol.close()


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["timeout", "nan"])
def test_policy_fault_with_empty_jaws_regrasps_with_the_script(tmp_path, mode):
	r = _trial(tmp_path, mode, "public")
	assert r["policy_faults"] == 1
	assert r["lifted"] and r["handoff"]["stable_handoff"]


@pytest.mark.slow
def test_policy_fault_propagates_under_the_legacy_executor(tmp_path):
	with pytest.raises(TimeoutError):
		_trial(tmp_path, "timeout", "legacy")


@pytest.mark.slow
def test_early_done_before_closing_ends_empty_without_a_handoff(tmp_path):
	r = _trial(tmp_path, "early", "public")
	assert not r["lifted"] and r["aborted"] == "no_clamp"
	assert r["handoff"]["handoff"] is None and not r["handoff"]["stable_handoff"]
