"""Damaged observation files: partial import, repeated imports in both directions, old catalogs, CLI and web replies."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from digital_twin_armigo.catalog import store
from digital_twin_armigo.catalog.cli import main
from digital_twin_armigo.catalog.store import Catalog

KINDS = ("last_member", "missing", "empty", "truncated", "not_an_archive", "directory", "pickled")
HASHED_KINDS = ("same_size", "other_readable")


@pytest.fixture
def catalog(tmp_path):
	return Catalog(tmp_path, tmp_path / "data/catalog")


def write_npz(path, seed=1, save=np.savez_compressed):
	rng = np.random.default_rng(seed)
	save(path, state=rng.random((2, 6)), action=rng.random((2, 6)))


def make_folder(root, name="rec", files=("bad.npz", "good.npz"), hashed=False, success=True, save=np.savez_compressed):
	folder = root / name
	folder.mkdir()
	rows = []
	for file in files:
		write_npz(folder / file, save=save)
		row = {"file": file, "length": 2, "success": success}
		if hashed:
			data = (folder / file).read_bytes()
			row.update(npz_size=len(data), npz_sha256=hashlib.sha256(data).hexdigest())
		rows.append(row)
	(folder / "index.json").write_text(json.dumps({"fps": 30, "source": "mujoco-sim", "episodes": rows}), "utf-8")
	return folder


def damage_last_member(path):
	"""Change one stored byte in the middle of the last array. The archive still opens and lists every array."""
	data = path.read_bytes()
	with zipfile.ZipFile(path) as archive:
		item = archive.infolist()[-1]
	head = item.header_offset
	start = head + 30 + int.from_bytes(data[head + 26 : head + 28], "little")
	start += int.from_bytes(data[head + 28 : head + 30], "little")
	at = start + item.compress_size // 2
	path.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :])
	with np.load(path, allow_pickle=False) as archive:
		assert archive.files == ["state", "action"]
		archive["state"]
		with pytest.raises(Exception, match=r"CRC|decompress"):
			archive["action"]


def damage(path, kind):
	data = path.read_bytes()
	if kind == "last_member":
		damage_last_member(path)
	elif kind == "missing":
		path.unlink()
	elif kind == "empty":
		path.write_bytes(b"")
	elif kind == "truncated":
		path.write_bytes(data[: len(data) // 2])
	elif kind == "not_an_archive":
		path.write_bytes(b"\x93NUMPY" + b"\x00" * 200)
	elif kind == "directory":
		path.unlink()
		path.mkdir()
	elif kind == "pickled":
		np.savez(path, state=np.zeros(3), action=np.array([{"a": 1}], dtype=object))
	elif kind == "same_size":
		path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
	elif kind == "other_readable":
		write_npz(path, seed=2)


def restore(path, data):
	if path.is_dir():
		path.rmdir()
	path.write_bytes(data)


def by_alias(catalog, result):
	return {e["alias"]: e for e in map(catalog.episode, result["ids"])}


def observations(episode):
	return [a for a in episode["artifacts"] if a["role"] == "observations"]


def assert_state(catalog, result, bad, verdict="SUCCESS"):
	"""One bad and one good row: import result, show, list, summary and verify agree."""
	episodes = by_alias(catalog, result)
	assert episodes["bad.npz"]["verdict"] == ("UNKNOWN" if bad else verdict)
	assert episodes["good.npz"]["verdict"] == verdict
	assert {i["alias"]: i["verdict"] for i in catalog.list()["items"]} == {k: e["verdict"] for k, e in episodes.items()}
	assert catalog.summary()["verdicts"] == ({"UNKNOWN": 1, verdict: 1} if bad else {verdict: 2})
	assert result["ok"] is (not bad)
	assert result["error_count"] == len(result["errors"]) == int(bad)
	assert len(observations(episodes["bad.npz"])) == int(not bad)
	assert len(observations(episodes["good.npz"])) == 1
	assert ("verdict_reason" in episodes["bad.npz"]["raw"]) is bad
	assert catalog.verify([episodes["bad.npz"]["id"]])["ok"] is (not bad)
	assert catalog.verify(result["ids"])["ok"] is (not bad)
	assert catalog.verify([episodes["good.npz"]["id"]])["ok"]


@pytest.mark.parametrize("save", [np.savez, np.savez_compressed])
def test_damage_behind_the_first_array_is_found_without_a_hash(catalog, save):
	folder = make_folder(catalog.root, save=save)
	damage_last_member(folder / "bad.npz")
	result = catalog.import_path(folder)
	assert_state(catalog, result, bad=True)
	error = result["errors"][0]
	assert error["episode"] == by_alias(catalog, result)["bad.npz"]["id"]
	assert error["index"] == "rec/index.json" and error["file"] == "bad.npz"
	assert "action" in error["detail"]


def test_checksum_is_checked_when_the_array_does_not_fill_its_member(catalog):
	"""Bytes behind the array data belong to the member: reading only the array would miss their damage."""
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	with zipfile.ZipFile(path) as archive:
		members = {i.filename: archive.read(i) for i in archive.infolist()}
	with zipfile.ZipFile(path, "w") as archive:
		for name, data in members.items():
			archive.writestr(name, data + b"tail")
	data = path.read_bytes()
	at = data.rindex(b"tail")
	path.write_bytes(data[:at] + b"tale" + data[at + 4 :])
	assert_state(catalog, catalog.import_path(folder), bad=True)


@pytest.mark.parametrize(
	("hashed", "kind"),
	[(h, k) for h in (False, True) for k in KINDS] + [(True, k) for k in HASHED_KINDS],
)
def test_first_import_of_a_bad_file_then_repair(catalog, hashed, kind):
	folder = make_folder(catalog.root, hashed=hashed)
	path = folder / "bad.npz"
	data = path.read_bytes()
	damage(path, kind)
	first = catalog.import_path(folder)
	assert_state(catalog, first, bad=True)
	restore(path, data)
	second = catalog.import_path(folder)
	assert second["ids"] == first["ids"]
	assert_state(catalog, second, bad=False)


@pytest.mark.parametrize(
	("hashed", "kind"),
	[(h, k) for h in (False, True) for k in KINDS] + [(True, k) for k in HASHED_KINDS],
)
@pytest.mark.parametrize("success", [True, False])
def test_good_then_bad_then_repaired_keeps_ids_and_the_task_result(catalog, hashed, kind, success):
	folder = make_folder(catalog.root, hashed=hashed, success=success)
	path = folder / "bad.npz"
	data = path.read_bytes()
	verdict = "SUCCESS" if success else "FAILURE"
	first = catalog.import_path(folder)
	assert_state(catalog, first, bad=False, verdict=verdict)
	damage(path, kind)
	assert not catalog.verify([first["ids"][0]])["ok"], "verify must notice before the next import"
	for _ in range(2):
		result = catalog.import_path(folder / "index.json")
		assert result["ids"] == first["ids"]
		assert_state(catalog, result, bad=True, verdict=verdict)
	restore(path, data)
	assert not catalog.verify([first["ids"][0]])["ok"], "the row stays UNKNOWN until the index is imported again"
	for _ in range(2):
		result = catalog.import_path(folder)
		assert result["ids"] == first["ids"]
		assert_state(catalog, result, bad=False, verdict=verdict)


def snapshot(catalog):
	with catalog.connect() as db:
		return {
			table: [tuple(r) for r in db.execute(f"SELECT * FROM {table} ORDER BY 1,2")]
			for table in ("sources", "episodes", "artifacts", "episode_artifacts")
		}


@pytest.mark.parametrize("bad", [True, False])
def test_the_same_state_imported_twice_changes_nothing(catalog, bad):
	folder = make_folder(catalog.root)
	if bad:
		damage(folder / "bad.npz", "last_member")
	catalog.import_path(folder)
	before = snapshot(catalog)
	catalog.import_path(folder)
	assert snapshot(catalog) == before


def test_file_that_cannot_be_opened_is_reported_not_raised(catalog, monkeypatch):
	folder = make_folder(catalog.root, hashed=True)
	ids = catalog.import_path(folder)["ids"]
	real = store.sha256_file

	def refuse(path):
		if Path(path).name == "bad.npz":
			raise PermissionError(13, "Permission denied")
		return real(path)

	monkeypatch.setattr(store, "sha256_file", refuse)
	assert not catalog.verify(ids[:1])["ok"]
	assert_state(catalog, catalog.import_path(folder), bad=True)


@pytest.mark.parametrize(
	"fields",
	[{"npz_sha256": None}, {"npz_size": None}, {"npz_sha256": None, "npz_size": None}, {"npz_size": 1}],
)
def test_a_broken_hash_record_is_not_read_as_the_format_without_hashes(catalog, fields):
	folder = make_folder(catalog.root, hashed=True)
	index = json.loads((folder / "index.json").read_text("utf-8"))
	index["episodes"][0].update(fields)
	(folder / "index.json").write_text(json.dumps(index), "utf-8")
	assert_state(catalog, catalog.import_path(folder), bad=True)


def test_a_row_that_points_outside_the_project_is_bad_and_not_read(tmp_path):
	catalog = Catalog(tmp_path / "project")
	folder = make_folder(catalog.root)
	write_npz(tmp_path / "outside.npz")
	index = json.loads((folder / "index.json").read_text("utf-8"))
	index["episodes"][0]["file"] = "../../outside.npz"
	(folder / "index.json").write_text(json.dumps(index), "utf-8")
	result = catalog.import_path(folder)
	assert result["error_count"] == 1 and "project" in result["errors"][0]["detail"]
	assert not catalog.verify(result["ids"][:1])["ok"]
	assert catalog.verify(result["ids"][1:])["ok"]


def test_errors_of_several_folders_are_counted_per_row(catalog):
	(catalog.root / "all").mkdir()
	a = make_folder(catalog.root / "all", "a")
	b = make_folder(catalog.root / "all", "b", files=("late.npz",), hashed=True)
	damage(a / "bad.npz", "last_member")
	damage(b / "late.npz", "truncated")
	result = catalog.import_path("all")
	assert (result["files"], result["episodes"], result["error_count"], result["ok"]) == (2, 3, 2, False)
	assert {(e["index"], e["file"]) for e in result["errors"]} == {
		("all/a/index.json", "bad.npz"),
		("all/b/index.json", "late.npz"),
	}
	assert catalog.summary()["verdicts"] == {"SUCCESS": 1, "UNKNOWN": 2}


def test_a_changed_file_does_not_replace_the_checked_reference(catalog):
	"""Without a hash in the index the catalog's own record of the first sound file is the reference."""
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	catalog.import_path(folder)
	for kind in ("other_readable", "truncated", "other_readable"):
		restore(path, data)
		damage(path, kind)
		assert_state(catalog, catalog.import_path(folder), bad=True)
	restore(path, data)
	assert_state(catalog, catalog.import_path(folder), bad=False)


def test_result_from_stage2_metrics_survives_damage(catalog):
	(catalog.root / "stage2_metrics.json").write_text(json.dumps({"verdict": "INFEASIBLE", "info": {}}), "utf-8")
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	damage(path, "truncated")
	assert_state(catalog, catalog.import_path(folder), bad=True, verdict="INFEASIBLE")
	restore(path, data)
	(catalog.root / "stage2_metrics.json").unlink()
	assert_state(catalog, catalog.import_path(folder), bad=False, verdict="INFEASIBLE")


def test_annotations_survive_a_refresh(catalog):
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	ident = catalog.import_path(folder)["ids"][0]
	catalog.evaluate([ident], {"pinch_force_N": 12})
	with catalog.connect() as db:
		db.execute("UPDATE episodes SET role='legacy_held_out' WHERE id=?", (ident,))
	kept = ("quality", "quality_status", "quality_evaluations", "role", "source_id", "alias")
	before = catalog.episode(ident)
	damage(path, "truncated")
	catalog.import_path(folder)
	assert {k: catalog.episode(ident)[k] for k in kept} == {k: before[k] for k in kept}
	restore(path, data)
	catalog.import_path(folder)
	assert catalog.episode(ident) == before


def make_old(catalog, ident, linked, verdict="SUCCESS", reason=None, metrics=None):
	"""Rewrite one row as the version before this check stored it, with the current file as a trusted artifact."""
	episode = catalog.episode(ident)
	provenance = {k: v for k, v in episode["provenance"].items() if k != "observations"}
	raw = {k: v for k, v in episode["raw"].items() if k not in ("verdict", "verdict_reason")}
	if reason:
		raw.update(verdict="UNKNOWN", verdict_reason=reason)
	with catalog.connect() as db:
		db.execute(
			"UPDATE episodes SET verdict=?,raw=?,provenance=? WHERE id=?",
			(verdict, store.dumps(raw), store.dumps({**provenance, "original_metrics": metrics}), ident),
		)
		db.execute(
			"DELETE FROM episode_artifacts WHERE episode_id=? AND artifact_id IN (SELECT id FROM artifacts WHERE role='observations')",
			(ident,),
		)
	for path in linked:
		catalog.add_artifact(ident, path, "observations")


def test_old_catalog_that_trusted_a_damaged_file(catalog):
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	damage(path, "last_member")
	ids = catalog.import_path(folder)["ids"]
	make_old(catalog, ids[0], [path])
	assert catalog.episode(ids[0])["verdict"] == "SUCCESS" and observations(catalog.episode(ids[0]))
	assert not catalog.verify(ids[:1])["ok"]
	assert_state(catalog, catalog.import_path(folder), bad=True)
	restore(path, data)
	result = catalog.import_path(folder)
	assert_state(catalog, result, bad=False)
	assert "warnings" not in result, "the replaced hash is known to belong to a damaged file"


def test_old_catalog_repaired_before_the_first_new_import(catalog):
	"""The old hash was never confirmed by a full read, so a sound file may replace it, but not silently."""
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	damage(path, "last_member")
	ids = catalog.import_path(folder)["ids"]
	make_old(catalog, ids[0], [path])
	old = observations(catalog.episode(ids[0]))[0]["sha256"]
	restore(path, data)
	result = catalog.import_path(folder)
	assert_state(catalog, result, bad=False)
	assert [w["episode"] for w in result["warnings"]] == [ids[0]]
	assert old in json.dumps(catalog.episode(ids[0])["provenance"]["observations"])
	again = catalog.import_path(folder)
	assert_state(catalog, again, bad=False)
	assert "warnings" not in again


def test_old_unknown_row_returns_to_its_task_result(catalog):
	"""The old version stored UNKNOWN over the metrics' own verdict and never refreshed it."""
	(catalog.root / "stage2_metrics.json").write_text(json.dumps({"verdict": "INFEASIBLE"}), "utf-8")
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	ids = catalog.import_path(folder)["ids"]
	reason = "bad.npz is missing"
	make_old(
		catalog,
		ids[0],
		[path],
		verdict="UNKNOWN",
		reason=reason,
		metrics={"verdict": "UNKNOWN", "verdict_reason": reason},
	)
	assert_state(catalog, catalog.import_path(folder), bad=False, verdict="INFEASIBLE")


def test_import_file_still_returns_the_ids(catalog):
	folder = make_folder(catalog.root)
	damage(folder / "bad.npz", "truncated")
	ids = catalog.import_file(folder / "index.json")
	assert isinstance(ids, list) and ids == catalog.import_path(folder)["ids"]


def cli(capsys, catalog, *args):
	code = main(["--root", str(catalog.root), *map(str, args)])
	captured = capsys.readouterr()
	return code, json.loads(captured.out), captured.err


def test_cli_reports_a_partial_import_with_json_and_exit_code(catalog, capsys):
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	damage(path, "last_member")
	code, result, err = cli(capsys, catalog, "import", folder)
	assert code == 1 and result["episodes"] == 2 and result["error_count"] == 1
	assert "1 of 2" in err and "UNKNOWN" in err
	assert cli(capsys, catalog, "verify", "--ids", *result["ids"])[0] == 1
	restore(path, data)
	code, result, err = cli(capsys, catalog, "import", folder)
	assert code == 0 and result["ok"] and err == ""


def test_cli_output_stays_json_on_a_console_without_unicode(catalog, monkeypatch):
	import io
	import sys

	folder = make_folder(catalog.root, "渲染")
	damage(folder / "bad.npz", "missing")
	raw = io.BytesIO()
	monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
	assert main(["--root", str(catalog.root), "import", "渲染"]) == 1
	sys.stdout.flush()
	assert json.loads(raw.getvalue().decode("cp1252"))["errors"][0]["index"] == "渲染/index.json"


def test_web_import_passes_the_errors_through(catalog):
	pytest.importorskip("fastapi")
	pytest.importorskip("httpx")
	from fastapi.testclient import TestClient

	from digital_twin_armigo.catalog.web import create_app

	folder = make_folder(catalog.root)
	damage(folder / "bad.npz", "last_member")
	with TestClient(create_app(catalog)) as client:
		assert client.post("/api/import", json={"path": "rec"}).status_code == 403
		headers = {"X-Catalog-Token": client.get("/api/token").json()["token"]}
		reply = client.post("/api/import", json={"path": "rec"}, headers=headers)
		assert reply.status_code == 200
		body = reply.json()
		assert (body["ok"], body["episodes"], body["error_count"]) == (False, 2, 1)
		assert body["errors"][0]["file"] == "bad.npz" and body["errors"][0]["detail"]
		assert client.get("/api/summary").json()["verdicts"] == {"SUCCESS": 1, "UNKNOWN": 1}
