import tomllib

import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo import cli


def test_every_command_has_an_entry():
	scripts = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
	assert set(scripts) == set(cli.COMMANDS)
	assert all(callable(getattr(cli, target.split(":")[1])) for target in scripts.values())


def test_missing_packages_name_the_extras(monkeypatch, capsys):
	monkeypatch.setattr(cli, "_installed", lambda module: module != "langgraph")
	assert cli.mcp() == 2
	err = capsys.readouterr().err
	assert "langgraph" in err and "--extra mujoco --extra agent --extra twin" in err


def test_a_package_only_one_subcommand_needs_is_named_too(monkeypatch, capsys):
	def main():
		raise ModuleNotFoundError("No module named 'uvicorn'", name="uvicorn")

	monkeypatch.setattr(cli.importlib, "import_module", lambda _: type("M", (), {"main": staticmethod(main)}))
	assert cli.data() == 2
	assert "--extra catalog" in capsys.readouterr().err


def test_an_unknown_import_error_is_not_hidden(monkeypatch):
	def main():
		raise ModuleNotFoundError("No module named 'typo'", name="typo")

	monkeypatch.setattr(cli.importlib, "import_module", lambda _: type("M", (), {"main": staticmethod(main)}))
	with pytest.raises(ModuleNotFoundError):
		cli.data()
