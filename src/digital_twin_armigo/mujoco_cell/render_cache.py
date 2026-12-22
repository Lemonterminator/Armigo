"""Finished-episode bookkeeping for ``render``: request fingerprints, atomic writes, and the reuse check.

A rendered episode is an NPZ plus a sidecar ``<name>.npz.json``. The sidecar holds the fingerprint of the request that
made the NPZ, and the NPZ size and SHA-256. A result is reused only when the fingerprint matches and the NPZ on disk is
the file the sidecar describes. Files are written to ``<name>.tmp`` in the same folder and moved into place with
``os.replace``, NPZ first, sidecar second, so a killed run leaves either the old files or no file under the final name.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

# Bump to discard older results although neither the request, the code (``code_sha256``) nor the models changed.
RENDER_FORMAT = 1


def sha256_file(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as fh:
		while chunk := fh.read(1 << 20):
			digest.update(chunk)
	return digest.hexdigest()


def sha256_json(value) -> str:
	return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def model_sha256(directory: Path) -> str:
	"""Hash of the robot model folder (paths and bytes). Files starting with ``_`` are generated per run and skipped."""
	files = sorted(p for p in directory.rglob("*") if p.is_file() and not p.name.startswith("_"))
	return sha256_json([[p.relative_to(directory).as_posix(), sha256_file(p)] for p in files])


def hash_code(package: Path) -> str:
	"""Hash of the modules that build, render and store an episode: ``core`` and ``mujoco_cell`` below ``package``."""
	from ..runtime.snapshot import hash_tree

	return hash_tree(package, ["core/*.py", "mujoco_cell/*.py"])


@lru_cache(maxsize=1)
def code_sha256() -> str:
	"""``hash_code`` of the running library, read once per process."""
	return hash_code(Path(__file__).resolve().parents[1])


def read_json(path: Path, what: str) -> dict:
	"""A JSON object from ``path``; the error names the file."""
	try:
		value = json.loads(path.read_text(encoding="utf-8"))
	except (OSError, ValueError) as exc:
		raise ValueError(f"{what} {path} is unreadable ({exc})") from exc
	if not isinstance(value, dict):
		raise ValueError(f"{what} {path} is not a JSON object")
	return value


def write_json(path: Path, value: dict) -> None:
	tmp = path.with_name(path.name + ".tmp")
	with tmp.open("w", encoding="utf-8", newline="\n") as fh:
		fh.write(json.dumps(value, indent=2) + "\n")
		fh.flush()
		os.fsync(fh.fileno())
	os.replace(tmp, path)


def write_npz(path: Path, arrays: dict) -> tuple[int, str]:
	"""Write a compressed NPZ atomically; returns its size and SHA-256 as stored."""
	tmp = path.with_name(path.name + ".tmp")
	with tmp.open("wb") as fh:  # an open file, so numpy does not append ".npz" to the name
		np.savez_compressed(fh, **arrays)
		fh.flush()
		os.fsync(fh.fileno())
	size, digest = tmp.stat().st_size, sha256_file(tmp)
	os.replace(tmp, path)
	return size, digest


def finished(out: Path, name: str, fingerprint: str, request: dict) -> tuple[dict | None, str]:
	"""The sidecar entry of ``name`` if it can be reused, else ``None`` and the reason to render it again."""
	sidecar, npz = out / f"{name}.json", out / name
	if not sidecar.exists():
		return None, "no earlier result"
	try:
		entry = read_json(sidecar, "sidecar")
	except ValueError as exc:
		return None, str(exc)
	if "fingerprint" not in entry:
		return None, f"{sidecar.name} has no request fingerprint (written by an older version)"
	if entry["fingerprint"] != fingerprint:
		old = entry.get("request") if isinstance(entry.get("request"), dict) else {}
		changed = sorted(k for k in request.keys() | old.keys() if request.get(k) != old.get(k))
		return None, f"{sidecar.name} was made for another request (changed: {', '.join(changed) or 'unknown'})"
	if not isinstance(entry.get("npz_size"), int) or not isinstance(entry.get("npz_sha256"), str):
		return None, f"{sidecar.name} does not record the size and SHA-256 of {name}"
	if not npz.is_file():
		return None, f"{name} is missing"
	if npz.stat().st_size != entry["npz_size"]:
		return None, f"{name} has {npz.stat().st_size} bytes, the sidecar records {entry['npz_size']}"
	if sha256_file(npz) != entry["npz_sha256"]:
		return None, f"{name} does not match the SHA-256 in {sidecar.name}"
	return entry, ""
