"""The console commands. Each one checks its optional packages first and names the extras to install."""

from __future__ import annotations

import importlib
import importlib.util
import sys

# command -> (module with ``main``, extras it needs, modules those extras bring)
COMMANDS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
	"armigo-sim": ("mujoco_cell.cli", ("mujoco",), ("mujoco", "cv2")),
	"armigo-data": ("catalog.cli", (), ()),
	"armigo-mcp": (
		"agent.twin_mcp",
		("mujoco", "agent", "twin"),
		("mujoco", "cv2", "httpx", "langgraph", "langgraph.checkpoint.sqlite", "PIL", "mcp", "av"),
	),
	"armigo-view": ("viewer.cli", (), ()),
	"armigo-track": ("tracking.cli", (), ()),
	"armigo-inventory": ("inventory.cli", (), ()),
}
# packages that only some subcommands need -> the extra that brings them
OPTIONAL = {
	"av": "calibration",
	"cv2": "mujoco",
	"fastapi": "catalog",
	"mlflow": "tracking",
	"mujoco": "mujoco",
	"pyarrow": "calibration",
	"rerun": "viewer",
	"scipy": "calibration",
	"uvicorn": "catalog",
}


def _installed(module: str) -> bool:
	try:
		return importlib.util.find_spec(module) is not None
	except ModuleNotFoundError:  # a parent package is missing
		return False


def _hint(command: str, missing: list[str], extras: tuple[str, ...]) -> str:
	flags = " ".join(f"--extra {e}" for e in extras)
	return (
		f"{command}: missing Python packages: {', '.join(missing)}. In a clone run `uv sync {flags}` (add the extras "
		f"you already use); for an installed wheel install digital-twin-armigo[{','.join(extras)}]."
	)


def run(command: str) -> int | None:
	module, extras, needed = COMMANDS[command]
	if missing := [m for m in needed if not _installed(m)]:
		print(_hint(command, missing, extras), file=sys.stderr)
		return 2
	try:
		return importlib.import_module(f"digital_twin_armigo.{module}").main()
	except ModuleNotFoundError as exc:
		extra = OPTIONAL.get((exc.name or "").split(".")[0])
		if extra is None:
			raise
		print(_hint(command, [exc.name or ""], (extra,)), file=sys.stderr)
		return 2


def sim() -> int | None:
	return run("armigo-sim")


def data() -> int | None:
	return run("armigo-data")


def mcp() -> int | None:
	return run("armigo-mcp")


def view() -> int | None:
	return run("armigo-view")


def track() -> int | None:
	return run("armigo-track")


def inventory() -> int | None:
	return run("armigo-inventory")
