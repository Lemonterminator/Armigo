"""``render`` reuses a finished episode only for the same request and an intact NPZ; the renderer itself is stubbed."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo.core.camera import CameraPose
from digital_twin_armigo.mujoco_cell import pipeline
from digital_twin_armigo.mujoco_cell.layout import sample_layout

SHAPES = {"front": [2, 2, 3], "top_rgb_v2": [2, 2, 3], "top_depth_v2": [2, 2, 3], "wrist": [2, 2, 3]}
LENGTH = 7
NAME = "sim_0000_v00.npz"


class FakeCell:
	"""Just enough of ``Cell`` for ``_render_one``; every construction is one rendered episode."""

	built = 0

	def __init__(self, layout, menagerie):
		type(self).built += 1
		self.data = SimpleNamespace(qpos=np.zeros(8), geom_xpos=np.zeros((2, 3)))
		self.model = SimpleNamespace(geom_rbound=np.ones(2))
		self.robot_geoms = np.array([0, 1])
		self.renderer = SimpleNamespace(close=lambda: None)

	def set_camera(self, name, pose):
		pass

	def top_images(self):
		return np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8)

	def rgb(self, name):
		return np.zeros((2, 2, 3), np.uint8)

	def visibility(self, name, crop, full=True):
		return {"defect": 1, "brick": 100, "brick_full": 100}


@pytest.fixture(autouse=True)
def stub_renderer(monkeypatch):
	FakeCell.built = 0
	monkeypatch.setattr(pipeline, "Cell", FakeCell)
	monkeypatch.setattr(pipeline, "CAMERA_SHAPES", SHAPES)
	monkeypatch.setattr(pipeline, "mujoco", SimpleNamespace(mj_kinematics=lambda *a: None, mj_forward=lambda *a: None))
	monkeypatch.setattr(pipeline, "top_view_ok", lambda *a, **k: (True, ""))
	monkeypatch.setattr(pipeline, "camera_view_ok", lambda *a, **k: (True, ""))
	monkeypatch.setattr(pipeline, "project", lambda *a, **k: (np.full((3, 2), 100.0), np.ones(3, bool)))


def write_source(sim, state_offset=0.0):
	camera = json.loads((REPO_ROOT / "config/sim/top_camera_joint.json").read_text())["camera"]
	layout = sample_layout(np.random.default_rng(0), CameraPose(**camera), False)
	meta = {
		"name": "sim_0000",
		"length": LENGTH,
		"success": True,
		"defective": False,
		"task": "Pick up the brick and place it in the green bowl.",
		"defect_face": 0,
		"presented": False,
		"top_camera": camera,
		"layout": {k: v for k, v in asdict(layout).items() if k not in ("top", "front")},
	}
	sim.mkdir(exist_ok=True)
	(sim / "sim_0000.json").write_text(json.dumps(meta), encoding="utf-8")
	state = np.arange(LENGTH * 6, dtype=np.float32).reshape(LENGTH, 6) + state_offset
	np.savez(
		sim / "sim_0000.npz",
		qpos=np.zeros((LENGTH, 8)),
		state=state,
		action=state,
		tcp=np.zeros((LENGTH, 3)),
		phase=np.zeros(LENGTH, np.uint8),
	)


@pytest.fixture
def rig(tmp_path):
	sim, menagerie = tmp_path / "sim", tmp_path / "menagerie"
	menagerie.mkdir()
	(menagerie / "so101.xml").write_text("<mujoco/>", encoding="utf-8")
	write_source(sim)
	camera = tmp_path / "camera.json"
	camera.write_text((REPO_ROOT / "config/sim/top_camera_joint.json").read_text(), encoding="utf-8")

	def render(out=None, views=1, seed=1, stride=1, sim_dir=None, camera_file=None):
		return pipeline.render_views(
			menagerie, camera_file or camera, sim_dir or sim, out or tmp_path / "out", views, seed, stride
		)

	return SimpleNamespace(render=render, sim=sim, out=tmp_path / "out", camera=camera, menagerie=menagerie)


def check_matches_request(rig, index, stride):
	"""Every listed episode holds ceil(L / stride) frames of the source, and the index fps is the true one."""
	want = -(-LENGTH // stride)
	assert index["fps"] == 30 / stride
	for entry in index["episodes"]:
		assert entry["length"] == want and entry["stride"] == stride
		with np.load(rig.out / entry["file"]) as z:
			assert {len(z[k]) for k in z.files} == {want}
			source = np.load(rig.sim / f"{entry['sim_episode']}.npz")["state"][::stride]
			assert np.array_equal(z["state"], source)


def test_same_request_is_reused_without_rendering(rig):
	first = rig.render()
	assert FakeCell.built == 1
	files = {p.name: p.stat().st_mtime_ns for p in rig.out.iterdir() if p.name != "index.json"}
	second = rig.render()
	assert FakeCell.built == 1
	assert second == first
	assert files == {p.name: p.stat().st_mtime_ns for p in rig.out.iterdir() if p.name != "index.json"}


def test_changed_stride_renders_again_with_the_right_length_and_fps(rig):
	check_matches_request(rig, rig.render(stride=1), 1)
	check_matches_request(rig, rig.render(stride=2), 2)
	assert FakeCell.built == 2
	check_matches_request(rig, rig.render(stride=3), 3)
	assert rig.render(stride=4)["fps"] == 7.5


def test_changed_seed_source_or_camera_renders_again(rig):
	rig.render(seed=1)
	rig.render(seed=2)
	assert FakeCell.built == 2
	write_source(rig.sim, state_offset=1.0)
	index = rig.render(seed=2)
	assert FakeCell.built == 3
	check_matches_request(rig, index, 1)
	assert np.load(rig.out / NAME)["state"][0, 0] == 1.0
	data = json.loads(rig.camera.read_text())
	data["camera"]["height"] += 0.02
	rig.camera.write_text(json.dumps(data), encoding="utf-8")
	rig.render(seed=2)
	assert FakeCell.built == 4


def test_changed_robot_model_renders_again(rig):
	rig.render()
	(rig.menagerie / "so101.xml").write_text("<mujoco model='b'/>", encoding="utf-8")
	rig.render()
	assert FakeCell.built == 2


def test_changed_object_mesh_renders_again(rig, monkeypatch, tmp_path):
	meshes = tmp_path / "meshes"
	meshes.mkdir()
	(meshes / "brick.obj").write_text("v 0 0 0", encoding="utf-8")
	monkeypatch.setattr(pipeline, "SIM_ASSETS_DIR", meshes)
	first = rig.render()["episodes"][0]["fingerprint"]
	(meshes / "brick.obj").write_text("v 0 0 1", encoding="utf-8")
	assert rig.render()["episodes"][0]["fingerprint"] != first


@pytest.mark.parametrize("damage", ["missing", "truncated", "corrupted", "emptied"])
def test_damaged_npz_is_rendered_again(rig, caplog, damage):
	rig.render()
	path = rig.out / NAME
	data = path.read_bytes()
	if damage == "missing":
		path.unlink()
	elif damage == "truncated":
		path.write_bytes(data[: len(data) // 2])
	elif damage == "corrupted":
		path.write_bytes(data[:50] + bytes(b ^ 0xFF for b in data[50:60]) + data[60:])
	else:
		path.write_bytes(b"")
	with caplog.at_level(logging.INFO, logger=pipeline.logger.name):
		index = rig.render()
	assert FakeCell.built == 2
	assert any(NAME in r.getMessage() for r in caplog.records if r.levelno >= logging.INFO and "rendering" in r.message)
	check_matches_request(rig, index, 1)


def test_truncated_sidecar_is_rendered_again_and_the_message_names_the_file(rig, caplog):
	rig.render()
	sidecar = rig.out / f"{NAME}.json"
	sidecar.write_text('{"file": "sim_0000_v0', encoding="utf-8")
	with caplog.at_level(logging.INFO, logger=pipeline.logger.name):
		index = rig.render()
	assert FakeCell.built == 2
	assert any(sidecar.name in r.getMessage() and "unreadable" in r.getMessage() for r in caplog.records)
	check_matches_request(rig, index, 1)


def test_sidecar_without_fingerprint_is_not_trusted(rig, caplog):
	rig.render()
	sidecar = rig.out / f"{NAME}.json"
	old = json.loads(sidecar.read_text())
	for key in ("fingerprint", "request", "render_format", "npz_size", "npz_sha256", "stride"):
		old.pop(key)
	sidecar.write_text(json.dumps(old), encoding="utf-8")
	with caplog.at_level(logging.INFO, logger=pipeline.logger.name):
		rig.render()
	assert FakeCell.built == 2
	assert any("no request fingerprint" in r.getMessage() for r in caplog.records)
	assert "fingerprint" in json.loads(sidecar.read_text())


def test_interrupted_write_leaves_no_result_and_is_repaired(rig, monkeypatch):
	real = np.savez_compressed

	def killed(file, **arrays):
		if hasattr(file, "write"):
			file.write(b"PK\x03\x04 half an archive")
		else:
			Path(file).write_bytes(b"PK\x03\x04 half an archive")
		raise KeyboardInterrupt

	monkeypatch.setattr(np, "savez_compressed", killed)
	with pytest.raises(KeyboardInterrupt):
		rig.render()
	assert not (rig.out / NAME).exists()
	assert not (rig.out / f"{NAME}.json").exists()
	monkeypatch.setattr(np, "savez_compressed", real)
	index = rig.render()
	check_matches_request(rig, index, 1)
	assert not any(p.name.endswith(".tmp") for p in rig.out.iterdir())


def test_leftover_temporary_files_are_never_results(rig):
	rig.out.mkdir()
	(rig.out / f"{NAME}.tmp").write_bytes(b"junk")
	(rig.out / f"{NAME}.json.tmp").write_text('{"file": "x"}', encoding="utf-8")
	index = rig.render()
	assert [e["file"] for e in index["episodes"]] == [NAME]
	check_matches_request(rig, index, 1)


def test_index_lists_only_the_current_request_and_keeps_other_files(rig):
	assert len(rig.render(views=2)["episodes"]) == 2
	index = rig.render(views=1)
	assert [e["file"] for e in index["episodes"]] == [NAME]
	assert (rig.out / "sim_0000_v01.npz").is_file()
	assert json.loads((rig.out / "index.json").read_text())["episodes"] == index["episodes"]


def test_entries_carry_the_fingerprint_and_the_hash_of_the_file(rig):
	entry = rig.render()["episodes"][0]
	assert entry["render_format"] >= 1 and len(entry["fingerprint"]) == 64
	assert entry["request"]["stride"] == 1 and entry["request"]["seed"] == 1 and entry["request"]["view"] == 0
	assert entry["npz_size"] == (rig.out / NAME).stat().st_size
	assert json.loads((rig.out / f"{NAME}.json").read_text()) == entry


@pytest.mark.parametrize("stride", [0, -5])
def test_bad_stride_is_refused_before_anything_is_written(rig, stride):
	with pytest.raises(ValueError, match="stride"):
		rig.render(stride=stride)
	assert not rig.out.exists()


def test_missing_or_empty_source_is_an_error_and_keeps_an_existing_index(rig, tmp_path):
	rig.render()
	before = (rig.out / "index.json").read_text()
	with pytest.raises(FileNotFoundError):
		rig.render(sim_dir=tmp_path / "no_such_dir")
	(tmp_path / "empty").mkdir()
	with pytest.raises(ValueError, match="no successful"):
		rig.render(sim_dir=tmp_path / "empty")
	assert (rig.out / "index.json").read_text() == before


def test_unreadable_source_json_names_the_file(rig):
	(rig.sim / "sim_0000.json").write_text('{"name": "sim_0', encoding="utf-8")
	with pytest.raises(ValueError, match=r"sim_0000\.json"):
		rig.render()


def test_changed_code_renders_again(rig, monkeypatch):
	rig.render()
	monkeypatch.setattr(pipeline.render_cache, "code_sha256", lambda: "another version")
	rig.render()
	assert FakeCell.built == 2
	rig.render()
	assert FakeCell.built == 2


def test_code_hash_covers_the_modules_that_make_the_pixels(tmp_path):
	for name in ("core/a.py", "mujoco_cell/b.py", "vla/c.py"):
		(tmp_path / name).parent.mkdir(exist_ok=True)
		(tmp_path / name).write_text("x = 1\n", encoding="utf-8")
	before = pipeline.render_cache.hash_code(tmp_path)
	(tmp_path / "vla/c.py").write_text("x = 2\n", encoding="utf-8")
	assert pipeline.render_cache.hash_code(tmp_path) == before
	for name in ("core/a.py", "mujoco_cell/b.py"):
		(tmp_path / name).write_text("x = 2\n", encoding="utf-8")
		after = pipeline.render_cache.hash_code(tmp_path)
		assert after != before
		before = after
