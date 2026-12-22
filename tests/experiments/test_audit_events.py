import json
import math
from pathlib import Path

import numpy as np
import pytest

from digital_twin_armigo.experiments import audit_events as ae

GREEN = [0.10, 0.20]
PINK = [0.24, -0.10]
BRICK = [0.18, 0.03]
REST_Z = 0.0104
SIDE_Z = 0.0159


def quat_about_x(deg):
	h = math.radians(deg) / 2
	return [math.sin(h), 0.0, 0.0, math.cos(h)]  # xyzw


def write_episode(
	tmp: Path, track, phase, *, expected_defective=False, failures=(), label="normal", error_xy=20.0, cam_mm=20.0
):
	"""A minimal episode directory: replay (table + brick), actions with phases, events, episode.json, task.json."""
	n = len(track)
	(tmp / "replay").mkdir(parents=True)
	(tmp / "branch-0").mkdir()
	poses = np.zeros((n, 2, 7))
	poses[:, 0, 6] = 1.0
	poses[:, 1] = np.asarray(track)
	np.savez(tmp / "replay" / "motion.npz", poses=poses, timestamps=np.arange(n) / 30)
	scene = {
		"nodes": [{"name": "table"}, {"name": "brick"}],
		"layout": {"green": GREEN, "pink": PINK, "brick_xy": BRICK, "defective": expected_defective},
	}
	(tmp / "replay" / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
	np.savez(tmp / "branch-0" / "actions.npz", phase=np.asarray(phase), gripper_cmd=np.full(n, 0.5))
	events = [
		{
			"seq": 0,
			"kind": "camera_calibrated",
			"frame": 0,
			"actual_cam_pos_err_mm": cam_mm,
			"actual_cam_axis_err_deg": 0.5,
		},
		{"seq": 1, "kind": "brick_perceived", "frame": 5, "error_xy_mm": error_xy},
	]
	events += [
		{"seq": 2 + i, "kind": "failure", "frame": f, "code": "no_clamp", "skill": "grasp"}
		for i, f in enumerate(failures)
	]
	(tmp / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
	verdict = "FAILED" if failures else "SUCCESS"
	(tmp / "episode.json").write_text(json.dumps({"result": {"verdict": verdict, "label": label}}), encoding="utf-8")
	(tmp / "task.json").write_text(json.dumps({"case": [1, expected_defective, 0]}), encoding="utf-8")
	return tmp


def at(xy, z, deg=0.0):
	return [xy[0], xy[1], z, *quat_about_x(deg)]


def phases(*spans):
	out = []
	for name, k in spans:
		out += [name] * k
	return out


def test_up_tilt_is_relative_to_the_first_frame():
	q = np.array([quat_about_x(30), quat_about_x(30), quat_about_x(120)])
	assert ae.up_tilt_deg(q) == pytest.approx([0.0, 0.0, 90.0], abs=1e-6)
	assert ae.resting_face(90.0) == "on_side" and ae.resting_face(3.0) == "upright"


def test_knocked_over_during_grasp_is_a_toppled_grasp_failure(tmp_path):
	track = [at(BRICK, REST_Z)] * 50
	# grasp: the jaw hits the brick right after frame 50, it pops up and lands on its side
	for k in range(10):
		track.append(at([BRICK[0] + 0.002 * k, BRICK[1]], REST_Z + 0.012 * math.sin(math.pi * k / 10), 9 * k))
	track += [at([BRICK[0] + 0.02, BRICK[1]], SIDE_Z, 90.0)] * 90
	ph = phases(("approach", 50), ("grasp", 60), ("approach", 40))
	ev = ae.extract(write_episode(tmp_path, track, ph, failures=(100,)))
	assert ev["physical_outcome"] == "table" and ev["physical_success"] is False
	assert [d["kind"] for d in ev["disturbances"]] == ["knocked_over"]
	assert ev["disturbances"][0]["frame"] == 51 and ev["final_face"] == "on_side"
	assert ev["attempts"] == [
		{
			"index": 1,
			"frame": 50,
			"end_frame": 109,
			"lifted": False,
			"disturbed": ["knocked_over"],
			"face_before": "upright",
		}
	]
	d = ae.draft(ev)
	assert d["root_cause"] == "grasp_or_path_failure" and d["mechanism"] == "brick_pose_error"
	assert d["proposed_mechanism"] == "brick_toppled" and d["confidence"] == "high"
	assert d["look_at"][0]["event_frame"] == 51 and d["look_at"][0]["frame"] == 51 - ae.LOOK_PAD


def test_failed_then_recovered_into_the_right_bowl_is_not_a_failure(tmp_path):
	ph = phases(("approach", 20), ("grasp", 20), ("approach", 20), ("grasp", 20), ("lift", 20), ("place", 60))
	track = [at(BRICK, REST_Z)] * 80
	track += [at(BRICK, REST_Z + 0.001 * k) for k in range(20)]  # lift to 2 cm
	for k in range(60):  # carry into the green bowl and set down
		f = k / 59
		xy = [BRICK[0] + f * (GREEN[0] - BRICK[0]), BRICK[1] + f * (GREEN[1] - BRICK[1])]
		track.append(at(xy, REST_Z + 0.02 * (1 - f)))
	ev = ae.extract(write_episode(tmp_path, track, ph, failures=(40,)))
	assert ev["agent_verdict"] == "FAILED" and ev["physical_outcome"] == "green_bowl" and ev["physical_success"]
	assert [a["lifted"] for a in ev["attempts"]] == [False, True]
	d = ae.draft(ev)
	assert d["root_cause"] == "none" and d["recovered"] is True


def test_clean_misses_with_a_large_pose_error_under_drift_are_calibration_stale(tmp_path):
	ph = phases(("approach", 20), ("grasp", 20), ("approach", 20), ("grasp", 20))
	ev = ae.extract(
		write_episode(tmp_path, [at(BRICK, REST_Z)] * 80, ph, failures=(40, 79), error_xy=31.0, cam_mm=29.0)
	)
	assert ev["disturbances"] == [] and [a["lifted"] for a in ev["attempts"]] == [False, False]
	d = ae.draft(ev)
	assert d["root_cause"] == "calibration_stale" and d["mechanism"] == "brick_pose_error"
	assert [x["event_frame"] for x in d["look_at"]] == [20, 60]


def test_no_grasp_at_all_points_at_the_views_not_the_physics(tmp_path):
	ev = ae.extract(write_episode(tmp_path, [at(BRICK, REST_Z)] * 40, ["approach"] * 40, label="unknown"))
	d = ae.draft(ev)
	assert ev["attempts"] == [] and d["root_cause"] == "target_face_not_in_view" and d["confidence"] == "low"


def test_missing_replay_raises(tmp_path):
	with pytest.raises(FileNotFoundError):
		ae.extract(tmp_path)


def test_draft_module_does_not_import_the_automatic_attribution():
	src = Path(ae.__file__).read_text(encoding="utf-8")
	for name in ("triage", "attribution", "precursors"):
		assert f"from .{name}" not in src and f"import {name}" not in src


def test_lifted_then_dropped_on_the_table_is_a_drop(tmp_path):
	ph = phases(("approach", 20), ("grasp", 20), ("lift", 30), ("approach", 30))
	track = [at(BRICK, REST_Z)] * 40
	track += [at(BRICK, REST_Z + 0.001 * k) for k in range(30)]  # lifted 3 cm
	track += [at([BRICK[0] + 0.03, BRICK[1]], REST_Z)] * 30  # falls back onto the table, away from the bowls
	ev = ae.extract(write_episode(tmp_path, track, ph, failures=(75,)))
	assert ev["attempts"][0]["lifted"] and ev["drops"] == [{"frame": 70, "phase": "approach"}]
	d = ae.draft(ev)
	assert d["root_cause"] == "grasp_or_path_failure" and d["look_at"][0]["event_frame"] == 70


def test_a_clean_sort_into_the_wrong_bowl_is_a_label_error(tmp_path):
	ph = phases(("approach", 20), ("grasp", 20), ("lift", 20), ("place", 40))
	track = [at(BRICK, REST_Z)] * 40 + [at(BRICK, REST_Z + 0.001 * k) for k in range(20)]
	track += [at(PINK, REST_Z + 0.02 * (1 - k / 39)) for k in range(40)]
	ev = ae.extract(write_episode(tmp_path, track, ph, label="defective"))
	assert ev["physical_outcome"] == "pink_bowl" and ev["physical_success"] is False and ev["drops"] == []
	assert ae.draft(ev)["root_cause"] == "false_positive_visible"


class _RunsOnLoad:
	def __init__(self, marker):
		self.marker = marker

	def __reduce__(self):
		return Path.touch, (self.marker,)


def test_extract_refuses_pickled_actions(tmp_path):
	ep = write_episode(tmp_path / "ep", [at(BRICK, REST_Z)] * 3, ["settle"] * 3)
	marker = tmp_path / "executed"
	phase = np.empty(3, dtype=object)
	phase[:] = _RunsOnLoad(marker)
	np.savez(ep / "branch-0" / "actions.npz", phase=phase, gripper_cmd=np.full(3, 0.5))
	with pytest.raises(ValueError, match="allow_pickle"):
		ae.extract(ep)
	assert not marker.exists()
