"""Tests for core.paths: checkout mode, installed mode (simulated), the robot cache copy and the data root."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from digital_twin_armigo.core import paths

SRC = Path(paths.__file__).resolve().parents[2]


def _fake_install(tmp_path: Path) -> Path:
	"""A package folder like ``site-packages/digital_twin_armigo`` with ``_data`` and no checkout above it."""
	pkg = tmp_path / "venv" / "Lib" / "site-packages" / "digital_twin_armigo"
	robot = pkg / "_data" / "assets" / "so101_mjcf"
	(robot / "assets").mkdir(parents=True)
	(robot / "so101.xml").write_text("<mujoco/>", encoding="utf-8")
	(robot / "assets" / "base.stl").write_bytes(b"mesh-one")
	(pkg / "_data" / "config" / "sim").mkdir(parents=True)
	return pkg


@pytest.fixture
def installed(tmp_path, monkeypatch):
	pkg = _fake_install(tmp_path)
	monkeypatch.setattr(paths, "_PACKAGE_DIR", pkg)
	monkeypatch.setattr(paths, "_model_cache", {})
	monkeypatch.setenv(paths.CACHE_ENV, str(tmp_path / "cache"))
	monkeypatch.delenv(paths.DATA_ROOT_ENV, raising=False)
	return pkg


def test_checkout_mode_keeps_repository_paths():
	root = paths.checkout_root()
	assert root == Path(__file__).resolve().parents[2]
	assert paths.is_checkout()
	assert paths.assets_dir() == root / "assets"
	assert paths.config_dir() == root / "config"
	assert paths.project_root() == root
	assert paths.robot_workdir() == root / "assets" / "so101_mjcf"
	assert paths.require_checkout("x") == root


def test_checkout_mode_ignores_data_root_variable(monkeypatch, tmp_path):
	monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path))
	assert paths.project_root() == paths.checkout_root()


def test_installed_mode_uses_packaged_resources(installed):
	assert paths.checkout_root() is None
	assert paths.assets_dir() == installed / "_data" / "assets"
	assert paths.config_dir() == installed / "_data" / "config"
	with pytest.raises(RuntimeError, match="needs a source checkout"):
		paths.require_checkout("the benchmark suites")


def test_data_root_order(installed, tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	assert paths.project_root() == Path.cwd()
	monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path / "from-env"))
	assert paths.project_root() == tmp_path / "from-env"
	assert paths.project_root(tmp_path / "explicit") == tmp_path / "explicit"
	# Never inside the interpreter's folders.
	monkeypatch.delenv(paths.DATA_ROOT_ENV)
	assert installed not in paths.project_root().parents


def test_robot_workdir_copies_once_and_never_writes_into_the_package(installed, tmp_path):
	before = sorted(p.relative_to(installed) for p in installed.rglob("*"))
	work = paths.robot_workdir()
	assert work.parent == tmp_path / "cache" and work.name.startswith("so101-")
	assert (work / "so101.xml").read_text(encoding="utf-8") == "<mujoco/>"
	assert (work / "assets" / "base.stl").read_bytes() == b"mesh-one"
	(work / "_marker_10.png").write_bytes(b"generated")  # the cell writes next to so101.xml
	assert paths.robot_workdir() == work
	assert sorted(p.relative_to(installed) for p in installed.rglob("*")) == before
	assert [p.name for p in (tmp_path / "cache").iterdir()] == [work.name]


def test_generated_files_in_the_package_do_not_change_the_copy(installed, tmp_path):
	first = paths.robot_workdir()
	robot = installed / "_data" / "assets" / "so101_mjcf"
	(robot / "_marker_11.png").write_bytes(b"stale")
	(robot / "_sorting_cell_5.xml").write_text("<x/>", encoding="utf-8")
	paths._model_cache.clear()
	second = paths.robot_workdir()
	assert second == first
	assert not (second / "_marker_11.png").exists()


def test_changed_model_gets_a_new_folder(installed, monkeypatch):
	first = paths.robot_workdir()
	(installed / "_data" / "assets" / "so101_mjcf" / "assets" / "base.stl").write_bytes(b"mesh-two")
	paths._model_cache.clear()
	second = paths.robot_workdir()
	assert second != first and (second / "assets" / "base.stl").read_bytes() == b"mesh-two"


@pytest.mark.parametrize("damage", ["missing_file", "wrong_size", "no_marker"])
def test_incomplete_copy_is_rebuilt(installed, damage):
	work = paths.robot_workdir()
	if damage == "missing_file":
		(work / "assets" / "base.stl").unlink()
	elif damage == "wrong_size":
		(work / "so101.xml").write_text("<mujoco>cut", encoding="utf-8")
	else:
		(work / paths._COMPLETE_MARKER).unlink()
	again = paths.robot_workdir()
	assert again == work
	assert (work / "assets" / "base.stl").read_bytes() == b"mesh-one"
	assert (work / "so101.xml").read_text(encoding="utf-8") == "<mujoco/>"
	assert json.loads((work / paths._COMPLETE_MARKER).read_text(encoding="utf-8"))["files"]
	assert [p.name for p in work.parent.iterdir()] == [work.name]


def test_many_processes_starting_at_once_share_one_copy(installed, tmp_path):
	code = (
		"import sys; from pathlib import Path; from digital_twin_armigo.core import paths; "
		"paths._PACKAGE_DIR = Path(sys.argv[1]); print(paths.robot_workdir())"
	)
	env = {**os.environ, "PYTHONPATH": str(SRC), paths.CACHE_ENV: str(tmp_path / "cache")}
	procs = [
		subprocess.Popen([sys.executable, "-c", code, str(installed)], env=env, stdout=subprocess.PIPE, text=True)
		for _ in range(8)
	]
	outs = [p.communicate(timeout=120)[0].strip() for p in procs]
	assert all(p.returncode == 0 for p in procs)
	assert len(set(outs)) == 1
	folders = [p.name for p in (tmp_path / "cache").iterdir()]
	assert folders == [Path(outs[0]).name]  # no temporary or broken leftovers
	assert (Path(outs[0]) / "assets" / "base.stl").read_bytes() == b"mesh-one"


def test_cache_root_default_is_a_user_folder(monkeypatch):
	monkeypatch.delenv(paths.CACHE_ENV, raising=False)
	root = paths.cache_root()
	assert root.is_absolute() and "armigo" in root.parts
	assert Path(sys.prefix) not in root.parents


def test_missing_robot_files_give_a_clear_error(installed):
	for p in sorted((installed / "_data" / "assets" / "so101_mjcf").rglob("*"), reverse=True):
		p.unlink() if p.is_file() else p.rmdir()
	with pytest.raises(FileNotFoundError, match="installation is damaged"):
		paths.robot_workdir()


def test_texture_write_failure_names_the_real_cause(tmp_path):
	pytest.importorskip("cv2")
	from digital_twin_armigo.mujoco_cell.scene import write_marker_textures

	with pytest.raises(OSError, match="does not exist"):
		write_marker_textures(tmp_path / "missing", {10})
