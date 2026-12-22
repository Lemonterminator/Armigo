"""Learned policies in the full agent: the ACT grasp rule, the service options and the runner identity."""

import argparse
import json
from types import SimpleNamespace

import pytest

from digital_twin_armigo.agent import act_grasp, twin_mcp
from digital_twin_armigo.agent.act_grasp import ActGraspTwin, HybridTwin
from digital_twin_armigo.experiments import runner


def _twin(results, monkeypatch):
	"""``ActGraspTwin`` whose parent ``_grasp`` replays ``results`` = [(error, held, policy faults)]."""
	t = object.__new__(ActGraspTwin)
	t.act_grasps, t.act_failed, t._act_busy, t.held, t.policy_faults = [], False, False, None, 0
	t.expert = SimpleNamespace(lost=False)
	actors, it = [], iter(results)

	def grasp(self):
		actors.append("act" if self.student_grasp else "script")
		error, held, faults = next(it)
		self.held, self.policy_faults = ("q", 0.0) if held else None, self.policy_faults + faults
		return error

	monkeypatch.setattr(HybridTwin, "_grasp", grasp)
	return t, actors


def test_act_keeps_grasping_until_one_grasp_fails(monkeypatch):
	t, actors = _twin([(None, True, 0), (None, True, 0), ("no_clamp", False, 0), (None, True, 0)], monkeypatch)
	assert [t._grasp() for _ in range(4)] == [None, None, "no_clamp", None]
	assert actors == ["act", "act", "act", "script"]
	assert [g["error"] for g in t.act_grasps] == [None, None, "no_clamp"]
	assert t.clock is None


def test_a_grasp_that_holds_nothing_is_a_failure(monkeypatch):
	t, actors = _twin([(None, False, 0), (None, True, 0)], monkeypatch)
	assert t._grasp() == "no_clamp"
	assert t._grasp() is None
	assert actors == ["act", "script"]


def test_a_policy_fault_hands_the_episode_to_the_script(monkeypatch):
	t, actors = _twin([(None, True, 1), (None, True, 0)], monkeypatch)
	assert t._grasp() is None and t._grasp() is None
	assert actors == ["act", "script"]
	assert t.act_grasps == [{"error": None, "policy_fault": True}]


def test_the_scripted_regrasp_inside_a_fault_is_not_an_act_attempt(monkeypatch):
	t, actors = _twin([(None, True, 0)], monkeypatch)
	t._act_busy, t.student_grasp = True, False
	assert t._grasp() is None
	assert actors == ["script"] and t.act_grasps == []


def test_act_runs_with_the_clamp_wait_it_was_evaluated_with(monkeypatch):
	"""Without it the policy's end head closes the grasp segment before the clamp is confirmed (5 of 14 grasps)."""
	seen = {}
	monkeypatch.setattr(HybridTwin, "__init__", lambda self, *a, **kw: seen.update(kw))
	ActGraspTwin("layout", sensing="realistic")
	assert (seen["clamp_wait"], seen["clamp_wait_empty_rad"]) == (True, 0.03)
	assert ActGraspTwin.executor == "public" and ActGraspTwin.prior_source == "perceived"


# -- service ------------------------------------------------------------------------------------------------------


@pytest.fixture
def detector(tmp_path):
	path = tmp_path / "detector.json"
	path.write_text(json.dumps({"crop_size": 256}), encoding="utf-8")
	return path


def _built(monkeypatch, tmp_path, detector, options, policies):
	"""Class and keyword arguments of the twin ``TwinService.run`` builds."""
	seen = {}

	class Stop(Exception):
		pass

	def make(name):
		def build(*args, **kw):
			seen.update(name=name, args=args, kw=kw)
			raise Stop

		return build

	monkeypatch.setattr(twin_mcp, "ExpertTracer", make("expert"))
	monkeypatch.setattr(act_grasp, "ActGraspTwin", make("act"))
	monkeypatch.setattr("digital_twin_armigo.vla.sort_placer.SmolVLAPlacer", lambda *a: ("placer", *a))
	service = twin_mcp.TwinService(
		tmp_path / "out", detector, scorer=object(), sensing="realistic", agent_options=options, policies=policies
	)
	with pytest.raises(Stop):
		service.run((1, False, 5), twin_mcp.Policy(), tmp_path / "ep", video=False)
	return seen


def test_the_service_builds_the_script_by_default(monkeypatch, tmp_path, detector):
	seen = _built(monkeypatch, tmp_path, detector, {"strategy": "B"}, None)
	assert seen["name"] == "expert" and "placer" not in seen["kw"] and seen["kw"]["strategy"] == "B"


def test_the_service_builds_the_placer_and_the_act_twin(monkeypatch, tmp_path, detector):
	options = {"strategy": "B", "placer": {"name": "smolvla"}, "grasp_policy": {"name": "act-r1"}}
	policies = {"placer": {"url": "http://s", "protocol": "p.json", "actor": "a.npz"}, "grasp": {"url": "http://a"}}
	seen = _built(monkeypatch, tmp_path, detector, options, policies)
	assert seen["name"] == "act"
	assert seen["kw"]["placer"] == ("placer", "http://s", "p.json", "a.npz")
	assert "grasp_policy" not in seen["kw"] and seen["kw"]["strategy"] == "B"


# -- runner -------------------------------------------------------------------------------------------------------


def _args(**kw):
	base = dict(
		sensing="realistic", camera="drift", strategy="B", detector="v7bot", policy=None, max_scored_views=None,
		boundary="belief_cell", review_llm_url=None, review_model="m",
	)  # fmt: skip
	return argparse.Namespace(**{**base, **kw})


@pytest.fixture
def policy_files(tmp_path, monkeypatch):
	(tmp_path / "ckpt").mkdir()
	for name in ("ckpt/model.safetensors", "protocol.json", "actor.npz"):
		(tmp_path / name).write_bytes(name.encode())
	sha = {n: runner._sha256(tmp_path / n) for n in ("ckpt/model.safetensors", "protocol.json", "actor.npz")}
	spec = {
		"smolvla": {
			"checkpoint": str(tmp_path / "ckpt"),
			"checkpoint_sha256": sha["ckpt/model.safetensors"],
			"protocol": str(tmp_path / "protocol.json"),
			"protocol_sha256": sha["protocol.json"],
			"actor": str(tmp_path / "actor.npz"),
			"actor_sha256": sha["actor.npz"],
		},
		"act-r1": {"checkpoint": str(tmp_path / "ckpt"), "checkpoint_sha256": sha["ckpt/model.safetensors"]},
	}
	path = tmp_path / "policies.json"
	path.write_text(json.dumps(spec), encoding="utf-8")
	monkeypatch.setattr(runner, "POLICIES", path)
	return tmp_path, spec


def test_scripted_groups_keep_their_name_and_options():
	group, setup = runner._group_setup(_args())
	assert group == "realistic-drift-B-v7bot-loc-vote-alarm"
	assert not {"placer", "grasp_policy"} & set(setup["agent_options"])
	assert runner._policies(_args()) is None


def test_policies_enter_the_group_name_and_identity_but_not_the_url(policy_files):
	_, spec = policy_files
	a = _args(placer="smolvla", grasp="act-r1", sort_url="http://127.0.0.1:1", act_url="http://127.0.0.1:2")
	group, setup = runner._group_setup(a)
	assert group == "realistic-drift-B-v7bot-loc-vote-alarm-g-act-r1-p-smolvla"
	opts = setup["agent_options"]
	assert opts["placer"] == {
		"name": "smolvla",
		**{k: spec["smolvla"][k] for k in ("checkpoint_sha256", "protocol_sha256", "actor_sha256")},
	}
	assert opts["grasp_policy"]["name"] == "act-r1"
	assert "127.0.0.1" not in json.dumps(setup)
	assert runner._policies(a) == {
		"placer": {
			"url": "http://127.0.0.1:1",
			"protocol": spec["smolvla"]["protocol"],
			"actor": spec["smolvla"]["actor"],
		},
		"grasp": {"url": "http://127.0.0.1:2"},
	}


def test_a_policy_file_may_have_a_download_folder_and_a_second_published_version(policy_files, monkeypatch):
	root, spec = policy_files
	monkeypatch.setenv("ARMIGO_MODELS", str(root / "models"))
	first = spec["smolvla"]["protocol"]
	sha = spec["smolvla"]["protocol_sha256"]
	spec["smolvla"].update(
		protocol=["{models}/protocol_v3.json", first],
		protocol_sha256=["0" * 64, runner._sha256(root / "actor.npz"), sha],
	)
	runner.POLICIES.write_text(json.dumps(spec), encoding="utf-8")
	assert runner._policy_spec("smolvla")["protocol"] == first
	(root / "models").mkdir()
	(root / "models/protocol_v3.json").write_bytes((root / "actor.npz").read_bytes())
	found = runner._policy_spec("smolvla")
	assert found["protocol"] == str(root / "models" / "protocol_v3.json")
	assert found["protocol_sha256"] == runner._sha256(root / "actor.npz")


def test_a_changed_policy_file_or_a_missing_url_is_refused(policy_files):
	root, _ = policy_files
	with pytest.raises(SystemExit, match="--sort-url"):
		runner._policies(_args(placer="smolvla"))
	(root / "actor.npz").write_bytes(b"other")
	with pytest.raises(SystemExit, match="actor"):
		runner._group_setup(_args(placer="smolvla", sort_url="http://x"))


@pytest.mark.parametrize(
	("result", "state"),
	[
		({"verdict": "SUCCESS", "placements": [{"policy": "timeout", "takeover": True}]}, "done"),
		({"verdict": "SUCCESS", "placements": [{"policy": "policy_error", "takeover": True}]}, "infra_failed"),
		({"verdict": "SUCCESS", "act_grasps": [{"error": None, "policy_fault": True}]}, "infra_failed"),
	],
)
def test_an_episode_with_a_policy_server_error_is_rerun(monkeypatch, tmp_path, result, state):
	monkeypatch.setattr(runner, "_service", lambda config: SimpleNamespace(run=lambda *a, **kw: result))
	job = {"case": [1, False, 5], "path": str(tmp_path / "ep"), "experiment": {"case_id": "L1-N"}}
	assert runner.run_job({"engine": "mujoco", "policy": {}}, job)["state"] == state
	assert json.loads((tmp_path / "ep/run_status.json").read_text())["state"] == state
