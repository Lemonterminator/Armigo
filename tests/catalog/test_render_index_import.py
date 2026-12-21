"""Importing a render ``index.json`` never turns a missing or damaged observations file into a SUCCESS."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from digital_twin_armigo.catalog.store import Catalog


@pytest.fixture
def catalog(tmp_path):
	return Catalog(tmp_path, tmp_path / "data/catalog")


def make_recording(root, hashed=True, name="rec"):
	"""One episode as ``armigo-sim render`` writes it; ``hashed=False`` is the format before size and hash were recorded."""
	folder = root / name
	folder.mkdir()
	npz = folder / "sim_0000_v00.npz"
	np.savez_compressed(npz, state=np.arange(12, dtype=np.float32).reshape(2, 6))
	row = {"file": npz.name, "length": 2, "success": True, "task": "t", "rejected_cameras": 0}
	if hashed:
		row.update(npz_size=npz.stat().st_size, npz_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
	(folder / "index.json").write_text(json.dumps({"fps": 30, "source": "mujoco-sim", "episodes": [row]}), "utf-8")
	return folder, npz


def imported(catalog, folder):
	ids = catalog.import_path(folder)["ids"]
	assert len(ids) == 1
	return ids[0]


@pytest.mark.parametrize("hashed", [True, False])
def test_intact_recording_imports_as_success_and_verifies(catalog, hashed):
	folder, _ = make_recording(catalog.root, hashed)
	ident = imported(catalog, folder)
	assert catalog.episode(ident)["verdict"] == "SUCCESS"
	assert catalog.verify([ident])["ok"]


@pytest.mark.parametrize("hashed", [True, False])
def test_missing_npz_is_not_success_and_verify_fails(catalog, hashed):
	folder, npz = make_recording(catalog.root, hashed)
	npz.unlink()
	ident = imported(catalog, folder)
	assert catalog.episode(ident)["verdict"] == "UNKNOWN"
	result = catalog.verify([ident])
	assert not result["ok"] and "observations" in result["errors"][0]["error"]


@pytest.mark.parametrize("hashed", [True, False])
def test_truncated_npz_is_not_success_and_does_not_become_the_reference(catalog, hashed):
	folder, npz = make_recording(catalog.root, hashed)
	data = npz.read_bytes()
	npz.write_bytes(data[: len(data) // 2])
	ident = imported(catalog, folder)
	assert catalog.episode(ident)["verdict"] == "UNKNOWN"
	assert catalog.episode(ident)["artifacts"] == [] or all(
		a["role"] != "observations" for a in catalog.episode(ident)["artifacts"]
	)
	assert not catalog.verify([ident])["ok"]


def test_npz_that_differs_from_the_recorded_hash_is_not_success(catalog):
	folder, npz = make_recording(catalog.root)
	data = npz.read_bytes()
	npz.write_bytes(data[:40] + bytes(b ^ 0xFF for b in data[40:50]) + data[50:])
	ident = imported(catalog, folder)
	assert catalog.episode(ident)["verdict"] == "UNKNOWN"
	assert not catalog.verify([ident])["ok"]


def test_npz_replaced_after_import_fails_verify(catalog):
	folder, npz = make_recording(catalog.root)
	ident = imported(catalog, folder)
	npz.write_bytes(b"")
	assert not catalog.verify([ident])["ok"]


def test_old_catalog_row_without_observations_artifact_fails_verify(catalog):
	"""A catalog made before this check: the index declares a file, the catalog holds no artifact for it."""
	folder, npz = make_recording(catalog.root, hashed=False)
	ident = imported(catalog, folder)
	with catalog.connect() as db:
		db.execute(
			"DELETE FROM episode_artifacts WHERE episode_id=? AND artifact_id IN (SELECT id FROM artifacts WHERE role='observations')",
			(ident,),
		)
	result = catalog.verify([ident])
	assert not result["ok"]
	assert any(e["error"] == "observations_not_recorded" for e in result["errors"])


def test_torn_index_in_a_directory_import_is_an_error(catalog):
	folder, _ = make_recording(catalog.root)
	(folder / "index.json").write_text('{"fps": 30, "episo', encoding="utf-8")
	with pytest.raises(ValueError, match=r"index\.json"):
		catalog.import_path(folder)
