"""SmolVLA placement inside the agent: what the twin does with each policy outcome."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest

from digital_twin_armigo.agent.student_rollout import ExpertTracer
from digital_twin_armigo.agent.twin_mujoco import REALISTIC_RELEASE_CLEARANCE_M, TwinMujoco, sample_case
from digital_twin_armigo.agent.twin_record import EpisodeTrace
from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams
from digital_twin_armigo.vla import sort_carry
from digital_twin_armigo.vla.sort_placer import SmolVLAPlacer

PROTOCOL = {"handoff_height_m": 0.02, "replan_interval": 10, "max_carry_frames": 420}


class _Expert:
	def __init__(self):
		self.last, self.lost, self.aborted = np.zeros(6), False, None
		self.p = ExpertParams()
		self.calls = []

	def _gen(self, name):
		self.calls.append(name)
		yield np.zeros(6), "place"

	def _move(self, q, secs, phase):
		return self._gen("raise")

	def _carry(self, frames):
		return frames

	def _carry_secs(self, q, secs):
		return secs

	def _place(self, q_lift):
		return self._gen("script_place")

	def _open_and_retreat(self, roll):
		return self._gen("open")

	def _go_home(self):
		return self._gen("home")


class _Placer:
	def __init__(self, outcome, *, lost=False, reason=None):
		self.outcome, self.lost, self.reason, self.slots = outcome, lost, reason, []

	def skip_reason(self, twin):
		return self.reason

	def carry(self, twin, slot):
		self.slots.append(slot)
		twin.expert.lost = self.lost
		return {"outcome": self.outcome, "carry_frames": 10}


def _twin(placer):
	"""``TwinMujoco.place`` on stubs: only the decision logic runs, no physics."""
	t = object.__new__(TwinMujoco)
	t.placer, t.placements, t.expert = placer, [], _Expert()
	t.held, t.realistic = (np.zeros(6), 0.0), True
	t.bowls = {"green": np.array([0.2, 0.1]), "pink": np.array([0.2, -0.1])}
	t.target_bowl = lambda label: "pink" if label == "defective" else "green"
	t._straight_clear = lambda a, b, held=False: True
	t._raise_pose = lambda: np.zeros(6)
	t.events = []
	t.event = lambda kind, **kw: t.events.append((kind, kw))
	t._execute = lambda gen: [None for _ in gen] and None
	t.cell = SimpleNamespace(brick_pos=lambda: np.array([0.2, 0.1, 0.01]))
	t._bowl_slots = lambda: ("green", "pink")
	t._true_bowl_xy = lambda name: t.bowls[name]
	t._top_depth = lambda: None
	t._baseline_depth = t._cam_k = t._cam_est = None
	return t


@pytest.fixture(autouse=True)
def _fill(monkeypatch):
	monkeypatch.setattr("digital_twin_armigo.agent.twin_mujoco.bowl_fill", lambda *a: 1)
	monkeypatch.setattr("digital_twin_armigo.agent.twin_mujoco.bowl_filled", lambda n: True)


def _kinds(t):
	return [k for k, _ in t.events]


def test_without_a_placer_the_script_places():
	t = _twin(None)
	assert t.place("normal") is None
	assert t.expert.calls == ["script_place", "home"]
	assert _kinds(t) == ["placement_check"]


def test_accepted_ready_over_the_target_releases_without_the_script():
	t = _twin(_Placer("ready_accepted"))
	assert t.place("defective") is None
	assert t.placer.slots == ["pink"]
	assert t.expert.calls == ["open", "home"]
	assert "takeover" not in _kinds(t)
	assert t.placements == [{"policy": "ready_accepted", "takeover": False}]


@pytest.mark.parametrize(
	"outcome", ["timeout", "ready_rejected:outside_plate", "wrong_plate_ready:pink", "policy_error"]
)
def test_the_script_takes_over_a_held_brick(outcome):
	t = _twin(_Placer(outcome))
	assert t.place("normal") is None
	assert t.expert.calls == ["raise", "script_place", "home"]  # the policy's jaws never opened
	assert [kw["reason"] for k, kw in t.events if k == "takeover"] == [outcome]
	assert t.placements == [{"policy": outcome, "takeover": True}]


@pytest.mark.parametrize(
	("outcome", "lost", "code"),
	[("brick_lost", True, "BRICK_LOST"), ("fault:ACTUATOR_STALL", False, "ACTUATOR_STALL")],
)
def test_a_lost_brick_or_a_motion_fault_goes_to_the_recovery_node(outcome, lost, code):
	t = _twin(_Placer(outcome, lost=lost))
	assert t.place("normal") == code
	assert t.expert.calls == []


def test_a_blocked_takeover_path_is_an_error():
	t = _twin(_Placer("timeout"))
	clear = iter([True, False])
	t._straight_clear = lambda a, b, held=False: next(clear)
	assert t.place("normal") == "TAKEOVER_PATH_BLOCKED"
	assert t.expert.calls == []


def test_unknown_colours_go_to_the_script():
	t = _twin(_Placer("ready_accepted", reason="bowl_colour"))
	assert t.place("normal") is None
	assert t.placer.slots == []
	assert t.expert.calls == ["script_place", "home"]
	assert ("placer_skipped", {"reason": "bowl_colour"}) in t.events


def _carry_twin(colours=("green", "pink"), bowls=("green", "pink")):
	names = dict(zip(("green", "pink"), colours, strict=True))
	return SimpleNamespace(
		bowls={b: np.zeros(2) for b in bowls},
		bowl_colour=names.__getitem__,
		layout=SimpleNamespace(defect_seed=7),
		record=SimpleNamespace(rows=[(np.ones(6), np.full(6, 2.0))]),
		expert=SimpleNamespace(lost=False),
		on_frame=None,
		total_frames=0,
		_grip_from_brick=np.eye(4),
	)


def _placer(predictor=None):
	return SmolVLAPlacer("http://x", PROTOCOL, None, predictor_factory=lambda url: contextlib.nullcontext(predictor))


def test_placer_scope():
	assert _placer().skip_reason(_carry_twin()) is None
	assert _placer().skip_reason(_carry_twin(colours=("green", "blue"))) == "bowl_colour"
	assert _placer().skip_reason(_carry_twin(colours=("pink", "green"))) == "bowl_colour"
	assert _placer().skip_reason(_carry_twin(bowls=("green",))) == "bowl_not_perceived"


def test_placer_never_releases_and_uses_the_deployed_settings(monkeypatch):
	seen = {}

	def fake(twin, meta, predictor, plate, height, **kw):
		seen.update(kw, plate=plate, height=height, meta=meta)
		return {"outcome": "ready_accepted", "carry_frames": 12, "inference_calls": 2, "latent_trace": {"w": [1]}}

	monkeypatch.setattr(sort_carry, "run_policy_carry_and_hold", fake)
	out = _placer().carry(_carry_twin(), "pink")
	assert seen["do_release"] is False
	assert (seen["plate"], seen["height"], seen["max_frames"]) == ("pink", 0.02, 420)
	assert (seen["replan_interval"], seen["ema_alpha"], seen["stop_commit_max_k"]) == (10, 0.35, 15)
	assert seen["meta"]["held_grip_cmd"] == 2.0
	assert out["outcome"] == "ready_accepted" and "latent_trace" not in out


def test_a_dead_policy_server_is_a_policy_error(monkeypatch):
	def fake(*a, **kw):
		raise ConnectionError("refused")

	monkeypatch.setattr(sort_carry, "run_policy_carry_and_hold", fake)
	out = _placer().carry(_carry_twin(), "green")
	assert out["outcome"] == "policy_error" and "refused" in out["error"]


def test_realistic_sensing_releases_higher_than_truth(tmp_path):
	for sensing, expected in (("realistic", REALISTIC_RELEASE_CLEARANCE_M), ("truth", 0.004)):
		trace = EpisodeTrace(tmp_path / sensing, video=False)
		twin = TwinMujoco(sample_case(1, False, 5), None, trace, sensing=sensing)
		try:
			assert twin.expert.p.release_clearance_m == expected
		finally:
			sort_carry.close_twin(twin)


class _Frozen:
	"""A policy that never moves and never says READY."""

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		return False

	def predict(self, payload):
		return {"actions": np.tile(payload["prev_action"], (50, 1)), "predicted_end_step": 51}


@pytest.mark.parametrize("label", ["normal", "defective"])
def test_takeover_finishes_a_real_episode(tmp_path, label):
	"""Physics: the policy times out with the brick held and the script puts it in the right bowl."""
	trace = EpisodeTrace(tmp_path / "ep", video=False)
	placer = SmolVLAPlacer(
		"http://x", {**PROTOCOL, "max_carry_frames": 30}, None, predictor_factory=lambda url: _Frozen()
	)
	twin = ExpertTracer(sample_case(1, label == "defective", 0), None, trace, sensing="realistic", placer=placer)
	try:
		twin.enter("prepare")
		assert twin.prepare() is None
		assert twin.place(label) is None
		assert twin.actual_destination == twin.target_bowl(label)
		assert twin.placements == [{"policy": "timeout", "takeover": True}]
		assert [s["kind"] for s in twin.segments][-4:] == [
			"carry_to_bowl",  # the policy's
			"return_to_lift",
			"carry_to_bowl",
			"release_in_bowl",
		]
		assert [s.get("actor") for s in twin.segments][-4:] == ["smolvla", None, None, None]
		assert twin._health(twin._true_bowl_xy(twin.target_bowl(label)))["verdict"] == "SUCCESS"
	finally:
		sort_carry.close_twin(twin)
