import json

import pytest

from digital_twin_armigo.core import local_paths as lp


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
	for var, _ in lp.LOCATIONS.values():
		monkeypatch.delenv(var, raising=False)
	monkeypatch.setenv(lp.CONFIG_ENV, str(tmp_path / "local.json"))
	return tmp_path / "local.json"


def test_default_is_below_the_project_root():
	assert lp.local_path("scratch", "a", "b") == lp.project_root() / "data" / "scratch" / "a" / "b"


def test_environment_wins_over_the_file_and_the_file_over_the_default(clean, monkeypatch):
	clean.write_text(json.dumps({"scratch": "/from/file"}), encoding="utf-8")
	assert lp.local_path("scratch").as_posix() == "/from/file"
	monkeypatch.setenv("ARMIGO_SCRATCH", "/from/env")
	assert lp.local_path("scratch", "x").as_posix() == "/from/env/x"


def test_export_python_falls_back_to_the_lerobot_python(clean, monkeypatch):
	monkeypatch.setenv("ARMIGO_LEROBOT_PYTHON", "/envs/lerobot/python")
	assert lp.local_path("lerobot_export_python").as_posix() == "/envs/lerobot/python"
	clean.write_text(json.dumps({"lerobot_export_python": "/envs/export/python"}), encoding="utf-8")
	assert lp.local_path("lerobot_export_python").as_posix() == "/envs/export/python"


@pytest.mark.parametrize("text", ["{", "[]", '{"scrach": "/x"}'])
def test_a_broken_or_misspelt_file_is_an_error(clean, text):
	clean.write_text(text, encoding="utf-8")
	with pytest.raises(ValueError, match="local.json"):
		lp.local_path("scratch")


def test_a_missing_python_names_the_variable(monkeypatch, tmp_path):
	monkeypatch.setenv("ARMIGO_ISAAC_PYTHON", str(tmp_path / "nope"))
	with pytest.raises(FileNotFoundError, match="ARMIGO_ISAAC_PYTHON"):
		lp.local_python("isaac_python")
