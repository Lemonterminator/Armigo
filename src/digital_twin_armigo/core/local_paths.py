"""Where this machine keeps its other Python environments and its large data folders.

The library runs next to three separate Python environments (detector, Isaac Lab, LeRobot) and writes run data that is
too large for the repository. Each location has a name and is looked up in this order:

1. the environment variable of that name (see ``LOCATIONS``),
2. the JSON file ``~/.armigo/local.json`` (or the file ``ARMIGO_LOCAL_CONFIG`` points to), for example
   ``{"lerobot_python": "D:/envs/lerobot/Scripts/python.exe", "scratch": "D:/armigo"}``,
3. the default: an environment folder or ``data/...`` below :func:`~.paths.project_root`.

Standard library only: ``core`` imports nothing from the rest of the library, and the other environments use this file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .paths import project_root

CONFIG_ENV = "ARMIGO_LOCAL_CONFIG"
_PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"

# name -> (environment variable, default relative to the project root)
LOCATIONS: dict[str, tuple[str, str]] = {
	"anomaly_python": ("ARMIGO_ANOMALY_PYTHON", f".venv-detector/{_PYTHON}"),
	"isaac_python": ("ARMIGO_ISAAC_PYTHON", f".venv-isaac/{_PYTHON}"),
	"lerobot_python": ("ARMIGO_LEROBOT_PYTHON", f".venv-lerobot/{_PYTHON}"),
	# a second LeRobot environment that only exports datasets; without its own entry it is ``lerobot_python``
	"lerobot_export_python": ("ARMIGO_LEROBOT_EXPORT_PYTHON", f".venv-lerobot/{_PYTHON}"),
	"models": ("ARMIGO_MODELS", "models"),
	"scratch": ("ARMIGO_SCRATCH", "data/scratch"),
	"runs": ("ARMIGO_RUNS", "data/runs/v2"),
	"runs_r2": ("ARMIGO_RUNS_R2", "data/runs/v2_r2"),
	"runs_e2e": ("ARMIGO_RUNS_E2E", "data/runs/e2e"),
	"runs_v3": ("ARMIGO_RUNS_V3", "data/runs/v3"),
}
_FALLBACK = {"lerobot_export_python": "lerobot_python"}


def config_file() -> Path:
	return Path(os.environ.get(CONFIG_ENV) or Path.home() / ".armigo" / "local.json")


def _config() -> dict[str, str]:
	path = config_file()
	if not path.is_file():
		return {}
	try:
		data = json.loads(path.read_text(encoding="utf-8-sig"))
	except ValueError as exc:
		raise ValueError(f"{path} is not valid JSON: {exc}") from exc
	unknown = sorted(set(data) - set(LOCATIONS)) if isinstance(data, dict) else ["<not an object>"]
	if unknown:
		raise ValueError(f"{path}: unknown names {unknown}; known: {sorted(LOCATIONS)}")
	return data


def local_path(name: str, *parts: str) -> Path:
	"""The configured location ``name``, with ``parts`` joined below it. Nothing is checked or created."""
	config = _config()
	wanted: str | None = name
	while wanted is not None:
		value = os.environ.get(LOCATIONS[wanted][0]) or config.get(wanted)
		if value:
			return Path(value).expanduser().joinpath(*parts)
		wanted = _FALLBACK.get(wanted)
	return (project_root() / LOCATIONS[name][1]).joinpath(*parts)


def local_python(name: str) -> Path:
	"""Like :func:`local_path` for an environment's Python, but it must exist; the error says how to set it."""
	path = local_path(name)
	if not path.is_file():
		raise FileNotFoundError(
			f"no Python at {path}. Set {LOCATIONS[name][0]} to the Python of that environment, or add "
			f'"{name}" to {config_file()}. README.md describes the environments.'
		)
	return path
