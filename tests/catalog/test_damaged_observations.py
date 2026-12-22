"""Damaged observation files: partial import, repeated imports in both directions, old catalogs, CLI and web replies."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from digital_twin_armigo.catalog import store
from digital_twin_armigo.catalog.cli import main
from digital_twin_armigo.catalog.store import Catalog

KINDS = ("last_member", "missing", "empty", "truncated", "not_an_archive", "directory", "pickled", "prefixed")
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
	elif kind == "prefixed":
		path.write_bytes(b"\0" + data)
		with zipfile.ZipFile(path) as archive:
			assert archive.testzip() is None, "every member is intact, only numpy refuses the file"
		with pytest.raises(ValueError):
			np.load(path, allow_pickle=False)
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


def test_the_file_name_does_not_decide_whether_it_is_read(catalog):
	folder = make_folder(catalog.root, files=("bad.npz", "good.npz"))
	(folder / "bad.npz").rename(folder / "bad.dat")
	index = (folder / "index.json").read_text("utf-8").replace("bad.npz", "bad.dat")
	(folder / "index.json").write_text(index, "utf-8")
	ids = catalog.import_path(folder)["ids"]
	assert catalog.verify(ids)["ok"]
	damage(folder / "bad.dat", "not_an_archive")
	result = catalog.import_path(folder)
	assert [e["file"] for e in result["errors"]] == ["bad.dat"] and "unreadable" in result["errors"][0]["detail"]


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


def test_a_file_only_numpy_refuses_is_counted_and_never_becomes_the_reference(catalog):
	folder = make_folder(catalog.root, files=("bad.npz", "good.npz", "gone.npz"))
	data = {name: (folder / name).read_bytes() for name in ("bad.npz", "gone.npz")}
	damage(folder / "bad.npz", "prefixed")
	damage(folder / "gone.npz", "missing")
	result = catalog.import_path(folder)
	assert {e["file"] for e in result["errors"]} == set(data) and result["error_count"] == 2
	detail = next(e["detail"] for e in result["errors"] if e["file"] == "bad.npz")
	assert "NPZ archive" in detail and "pickle" not in detail, "numpy's own text advises to load the file unsafely"
	assert by_alias(catalog, result)["bad.npz"]["provenance"]["observations"]["reference_sha256"] is None
	for name, content in data.items():
		restore(folder / name, content)
	again = catalog.import_path(folder)
	assert again["ok"] and again["ids"] == result["ids"] and catalog.verify(again["ids"])["ok"]
	assert catalog.summary()["verdicts"] == {"SUCCESS": 3}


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


OLD_REASONS = (
	"bad.npz is missing",
	"bad.npz holds no arrays",
	"bad.npz is unreadable (EOFError: No data left in file)",
	"bad.npz does not match the size and SHA-256 recorded in the index",
)


@pytest.mark.parametrize("reason", OLD_REASONS)
@pytest.mark.parametrize("linked", [True, False])
def test_old_task_result_is_found_again_when_the_metrics_were_away(catalog, reason, linked):
	"""An older version stored UNKNOWN over the verdict in stage2_metrics.json, and the first new import lacks that file."""
	metrics = catalog.root / "stage2_metrics.json"
	metrics.write_text(json.dumps({"verdict": "FAILURE", "info": {"step": 3}}), "utf-8")
	content = metrics.read_bytes()
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	ids = catalog.import_path(folder)["ids"]
	stored = {"verdict": "UNKNOWN", "verdict_reason": reason, "info": {"step": 3}}
	make_old(catalog, ids[0], [path] if linked else [], verdict="UNKNOWN", reason=reason, metrics=stored)
	metrics.unlink()
	damage(path, "empty")
	assert catalog.import_path(folder)["error_count"] == 1
	restore(path, data)
	for _ in range(2):
		waiting = catalog.import_path(folder)
		episode = catalog.episode(ids[0])
		assert waiting["ok"] and episode["verdict"] == "UNKNOWN" and observations(episode)
		assert "stage2_metrics.json" in episode["raw"]["verdict_reason"]
		assert [(w["episode"], w["error"]) for w in waiting["warnings"]] == [(ids[0], "task_result_unknown")]
	metrics.write_text(json.dumps({"verdict": "SUCCESS", "info": {"step": 4}}), "utf-8")
	catalog.import_path(folder)
	assert catalog.episode(ids[0])["verdict"] == "UNKNOWN", "the result of another run is not taken over"
	metrics.write_bytes(content)
	for _ in range(2):
		result = catalog.import_path(folder)
		assert "warnings" not in result
		assert_state(catalog, result, bad=False, verdict="FAILURE")
		assert catalog.episode(ids[0])["provenance"]["original_metrics"] == json.loads(content)
	metrics.unlink()
	assert_state(catalog, catalog.import_path(folder), bad=False, verdict="FAILURE")


@pytest.mark.parametrize("old", [True, False])
@pytest.mark.parametrize("reason", ["bad.npz task unsuccessful", "bad.npz is missing the target", "task unsuccessful"])
def test_a_task_reason_that_looks_like_a_file_problem_is_kept(catalog, reason, old):
	metrics = {"verdict": "FAILURE", "verdict_reason": reason, "info": {}}
	(catalog.root / "stage2_metrics.json").write_text(json.dumps(metrics), "utf-8")
	folder = make_folder(catalog.root)
	path = folder / "bad.npz"
	data = path.read_bytes()
	ids = catalog.import_path(folder)["ids"]
	if old:
		make_old(catalog, ids[0], [path], verdict="FAILURE", metrics=metrics)
	(catalog.root / "stage2_metrics.json").unlink()
	damage(path, "empty")
	assert not catalog.import_path(folder)["ok"]
	assert catalog.episode(ids[0])["raw"]["verdict_reason"].startswith("bad.npz is unreadable")
	restore(path, data)
	assert catalog.import_path(folder)["ok"]
	episode = catalog.episode(ids[0])
	assert (episode["verdict"], episode["raw"]["verdict_reason"]) == ("FAILURE", reason)
	assert episode["provenance"]["original_metrics"] == metrics


def link_folder(link, target):
	"""A folder link that needs no administrator rights: a junction on Windows, a symbolic link elsewhere."""
	if sys.platform == "win32":
		import _winapi

		_winapi.CreateJunction(str(target), str(link))
	else:
		link.symlink_to(target, target_is_directory=True)


def test_a_folder_link_that_now_leads_elsewhere(catalog):
	"""The index and the ids stay the same, but its row names another file on disk."""
	target = catalog.root / "original"
	target.mkdir()
	write_npz(target / "e.npz")
	data = (target / "e.npz").read_bytes()
	folder = catalog.root / "rec"
	folder.mkdir()
	link_folder(folder / "obs", target)
	row = {"file": "obs/e.npz", "length": 2, "success": True}
	(folder / "index.json").write_text(json.dumps({"source": "mujoco-sim", "episodes": [row]}), "utf-8")
	ids = catalog.import_path(folder)["ids"]
	assert catalog.verify(ids)["ok"]
	(folder / "obs").rename(folder / "old_link")
	(folder / "obs").mkdir()
	(folder / "obs/e.npz").write_bytes(data)
	assert not catalog.verify(ids)["ok"], "the stored link still names the file in the old folder"
	result = catalog.import_path(folder)
	assert result["ok"] and result["ids"] == ids and catalog.verify(ids)["ok"]
	assert [a["path_ref"] for a in observations(catalog.episode(ids[0]))] == ["rec/obs/e.npz"]
	(target / "e.npz").unlink()
	assert catalog.import_path(folder)["ok"] and catalog.verify(ids)["ok"]
	(target / "e.npz").write_bytes(data)
	write_npz(folder / "obs/e.npz", seed=2)
	assert not catalog.verify(ids)["ok"]
	assert not catalog.import_path(folder)["ok"]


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
