"""The one place that decides where files live: in a source checkout or in an installed package.

In a checkout (the folder two levels above ``src`` holds ``pyproject.toml`` and ``assets/so101_mjcf``) every path is
what it always was: ``assets/``, ``config/`` and ``results/`` in the repository. In an installed wheel the read-only
resources sit inside the package (``digital_twin_armigo/_data``), the writable robot folder is a copy in a cache
folder, and the default data root is the current folder. Nothing here writes into the package or the interpreter, and
nothing is copied or checked on import.

Standard library only: ``core`` imports nothing from the rest of the library.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import uuid
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parents[1]
CACHE_ENV = "ARMIGO_CACHE_DIR"
DATA_ROOT_ENV = "ARMIGO_DATA_ROOT"
_COMPLETE_MARKER = ".armigo-complete.json"
# Files the cell writes next to so101.xml; they are never part of the packaged or hashed robot model.
_GENERATED_PREFIXES = ("_marker_", "_calib_card", "_sorting_cell_")
_lock = threading.Lock()
_model_cache: dict[Path, tuple[dict[str, Path], str]] = {}


def checkout_root() -> Path | None:
	"""The repository root when running from a source checkout, otherwise ``None``."""
	root = _PACKAGE_DIR.parents[1]
	if (root / "pyproject.toml").is_file() and (root / "assets" / "so101_mjcf").is_dir():
		return root
	return None


def is_checkout() -> bool:
	return checkout_root() is not None


def require_checkout(what: str) -> Path:
	"""The repository root, or a clear error naming what needs a checkout (``what``)."""
	root = checkout_root()
	if root is None:
		raise RuntimeError(
			f"{what} needs a source checkout of the repository (scripts/, results/ and benchmark suites are not part of "
			"the installed package). Clone the repository and run it from there."
		)
	return root


def _packaged(name: str) -> Path:
	return _PACKAGE_DIR / "_data" / name


def assets_dir() -> Path:
	"""Read-only model assets: ``assets/`` in a checkout, ``_data/assets`` in the package."""
	root = checkout_root()
	return root / "assets" if root else _packaged("assets")


def config_dir() -> Path:
	"""Read-only configuration: ``config/`` in a checkout, ``_data/config`` in the package."""
	root = checkout_root()
	return root / "config" if root else _packaged("config")


def project_root(explicit: str | os.PathLike[str] | None = None) -> Path:
	"""Default root for data and output folders.

	An explicit argument always wins. In a checkout it is the repository root, as before. Installed, it is
	``ARMIGO_DATA_ROOT`` if set, otherwise the current folder; never a folder inside the interpreter.
	"""
	if explicit is not None:
		return Path(explicit)
	root = checkout_root()
	if root is not None:
		return root
	env = os.environ.get(DATA_ROOT_ENV)
	return Path(env) if env else Path.cwd()


def _is_generated(name: str) -> bool:
	return name.startswith(_GENERATED_PREFIXES) or name.endswith(".tmp.png")


def _model_files(source: Path) -> dict[str, Path]:
	"""Model files of the robot folder by posix relative path, without generated files."""
	files: dict[str, Path] = {}
	for path in sorted(source.rglob("*")):
		if path.is_file() and not _is_generated(path.name):
			files[path.relative_to(source).as_posix()] = path
	return files


def _content_hash(files: dict[str, Path]) -> str:
	digest = hashlib.sha256()
	for rel, path in files.items():
		digest.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(path.read_bytes()).digest())
	return digest.hexdigest()


def cache_root() -> Path:
	"""``ARMIGO_CACHE_DIR``, otherwise the user cache folder of the OS."""
	env = os.environ.get(CACHE_ENV)
	if env:
		return Path(env)
	if sys.platform == "win32":
		base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
		return Path(base) / "armigo" / "cache"
	if sys.platform == "darwin":
		return Path.home() / "Library" / "Caches" / "armigo"
	return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "armigo"


def _copy_is_complete(folder: Path) -> bool:
	"""True when the marker is there and every file it lists exists with the recorded size."""
	try:
		listed = json.loads((folder / _COMPLETE_MARKER).read_text(encoding="utf-8"))["files"]
		return all((folder / rel).is_file() and (folder / rel).stat().st_size == size for rel, size in listed.items())
	except (OSError, ValueError, KeyError, AttributeError):
		return False


def _build_copy(files: dict[str, Path], target: Path) -> None:
	"""Copy to a temporary sibling, mark it complete, then rename it to ``target``."""
	target.parent.mkdir(parents=True, exist_ok=True)
	tmp = target.parent / f"{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
	try:
		for rel, src in files.items():
			dst = tmp / rel
			dst.parent.mkdir(parents=True, exist_ok=True)
			shutil.copyfile(src, dst)
		marker = {"files": {rel: (tmp / rel).stat().st_size for rel in files}}
		(tmp / _COMPLETE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
		try:
			os.replace(tmp, target)
		except OSError:
			# Another process renamed its copy first (or a broken folder is in the way); use the winner's copy.
			if not _copy_is_complete(target):
				raise
	finally:
		shutil.rmtree(tmp, ignore_errors=True)


def robot_workdir() -> Path:
	"""The robot folder the cell may write into (generated XML and textures sit next to ``so101.xml``).

	In a checkout it is ``assets/so101_mjcf``, as before. Installed, it is a copy of the packaged files in
	``<cache>/so101-<hash>``; the copy is made on first use, safe for many processes starting at once, and rebuilt when
	it is incomplete. The package is never written to.
	"""
	source = assets_dir() / "so101_mjcf"
	if is_checkout():
		return source
	with _lock:
		if source not in _model_cache:
			files = _model_files(source)
			if not files:
				raise FileNotFoundError(f"no robot model files under {source}; the installation is damaged")
			_model_cache[source] = (files, _content_hash(files)[:12])
		files, key = _model_cache[source]
		target = cache_root() / f"so101-{key}"
		if not _copy_is_complete(target):
			if target.exists():
				broken = target.with_name(f"{target.name}.broken-{uuid.uuid4().hex[:8]}")
				try:
					os.replace(target, broken)
				except OSError:
					pass  # another process already replaced it
				shutil.rmtree(broken, ignore_errors=True)
			_build_copy(files, target)
	return target
