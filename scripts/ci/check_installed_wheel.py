"""Build the wheel, install it (not editable) in a clean venv and use it from an empty folder.

Checks that the installed package finds its own model files, writes only into the cache and the working folder, and
leaves the venv untouched. One cell is built and stepped without rendering, so no GL is needed.

    uv run python scripts/ci/check_installed_wheel.py            # build, install, check
    uv run python scripts/ci/check_installed_wheel.py --wheel dist/x.whl   # check an existing wheel

Needs ``uv`` on PATH. Uses a temporary folder for everything it creates.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = """
import sys
from pathlib import Path

import numpy as np

import digital_twin_armigo
from digital_twin_armigo.core import paths
from digital_twin_armigo.mujoco_cell.cell import Cell
from digital_twin_armigo.mujoco_cell.layout import Layout

package = Path(digital_twin_armigo.__file__).resolve()
assert "site-packages" in package.parts, package
assert not paths.is_checkout(), paths.checkout_root()
work = paths.robot_workdir()
assert Path(sys.argv[1]) in work.parents, work
layout = Layout(
	green=(0.22, 0.16), pink=(0.41, 0.20), brick_xy=(0.33, 0.0), brick_yaw_deg=20.0, defective=True,
	brick_rgb=(0.55, 0.8, 0.15), brick_size=(0.0318, 0.0318, 0.0192),
)
cell = Cell(layout, work, render_enabled=False)
q = cell.joints()
for _ in range(10):
	cell.step(q)
assert np.all(np.isfinite(cell.joints()))
print("cell stepped, robot folder", work)
"""


def run(cmd: list[str | Path], **kw) -> subprocess.CompletedProcess:
	print("+", " ".join(str(c) for c in cmd), flush=True)
	return subprocess.run([str(c) for c in cmd], check=True, **kw)


def listing(root: Path) -> set[str]:
	return {str(p.relative_to(root)) for p in root.rglob("*") if "__pycache__" not in p.parts}


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--wheel", type=Path, help="check this wheel instead of building one")
	args = parser.parse_args()
	work = Path(tempfile.mkdtemp(prefix="armigo-wheel-check-"))
	try:
		wheel = args.wheel
		if wheel is None:
			# uv builds the sdist first and the wheel from it, so this also checks the sdist.
			run(["uv", "build", "--out-dir", work / "dist"], cwd=REPO)
			wheel = next((work / "dist").glob("*.whl"))
		venv, empty, cache = work / "venv", work / "empty", work / "cache"
		empty.mkdir()
		run(["uv", "venv", venv])
		python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
		run(["uv", "pip", "install", "--python", python, f"{Path(wheel).resolve()}[mujoco]"])
		before = listing(venv)
		env = {**os.environ, "ARMIGO_CACHE_DIR": str(cache), "PYTHONDONTWRITEBYTECODE": "1"}
		env.pop("PYTHONPATH", None)
		run([python, "-I", "-c", PROBE, str(cache)], cwd=empty, env=env)
		bin_dir = python.parent
		for tool, args_ in (("armigo-data", ["summary"]), ("armigo-inventory", ["scan"])):
			run([bin_dir / tool, *args_], cwd=empty, env=env, stdout=subprocess.DEVNULL)
		added = listing(venv) - before
		if added:
			print("files appeared in the venv:", *sorted(added)[:20], sep="\n  ")
			return 1
		print("ok: nothing written into the venv; working folder holds", sorted(p.name for p in empty.iterdir()))
		return 0
	finally:
		shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
	sys.exit(main())
