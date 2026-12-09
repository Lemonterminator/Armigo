"""Synthetic inventory episodes and the catalog tree fixture shared by inventory, audit and viewer tests."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

from digital_twin_armigo.inventory import scan, taxonomy

OLD = 1_700_000_000.0  # before realistic sensing existed
NEW = taxonomy.SENSING_MODE_INTRODUCED + 1000


def _result(verdict="SUCCESS", consulted=0):
	return {
		"verdict": verdict,
		"sim_frames": 300,
		"views": 3,
		"rewinds": 0,
		"retries": 0,
		"llm": {"consulted": consulted},
	}


# -- taxonomy -------------------------------------------------------------------------------------------------------------
def _episode(directory, provenance, result=None, *, case=(7, True, 2), extra=None, age=NEW):
	directory.mkdir(parents=True)
	body = {
		"schema": scan.AGENT_SCHEMA,
		"fps": 30,
		"branches": [{"id": 0, "start_frame": 0, "actions": 300}],
		"video": False,
		"provenance": {**provenance, "case": list(case)} if case else provenance,
		"result": result or _result(),
		**(extra or {}),
	}
	f = directory / "episode.json"
	f.write_text(json.dumps(body), encoding="utf-8")
	(directory / "events.jsonl").write_text(
		json.dumps({"seq": 0, "kind": "node", "wall_time_s": 1.5})
		+ "\n"
		+ json.dumps({"seq": 1, "kind": "node", "wall_time_s": 4.25})
		+ "\n",
		encoding="utf-8",
	)
	(directory / "branch-0").mkdir()
	(directory / "branch-0" / "actions.npz").write_bytes(b"x")
	(directory / "keyframes").mkdir()
	os.utime(f, (age, age))
	return f


def _catalog_db(path):
	con = sqlite3.connect(path)
	con.executescript(
		"""create table sources(id text primary key, path text, sha256 text, imported_at text);
		create table episodes(id text primary key, source_id text, locator text, alias text, engine text, verdict text,
			condition text, quality_status text, layout_group text, role text, raw text, provenance text);
		create table artifacts(id text primary key, path text, sha256 text, size integer, role text);
		create table episode_artifacts(episode_id text, artifact_id text);
		create table datasets(id text primary key, name text, seed integer, created_at text, manifest text);
		create table memberships(dataset_id text, episode_id text, layout_group text, split text);"""
	)
	layout = {"brick_size": [0.03, 0.03, 0.02], "brick_xy": [0.1, 0.2], "defective": False, "n_clutter": 4}
	con.execute("insert into sources values ('s1', 'results/physics-expert-v2/a.json', 'h', 't')")
	for i, engine in enumerate(("mujoco", "isaac")):
		con.execute(
			"insert into episodes values (?, 's1', ?, ?, ?, 'SUCCESS', null, 'PASS', null, 'development', ?, ?)",
			(
				f"e{i}" * 8,
				f"#{i}",
				f"alias{i}",
				engine,
				json.dumps({"layout": layout, "info": {"n_frames": 840}}),
				json.dumps({"layout_seed": 1000}),
			),
		)
	con.execute("insert into artifacts values ('a1', 'm.npz', 'h', 1, 'motion')")
	con.execute("insert into episode_artifacts values ('e0e0e0e0e0e0e0e0', 'a1')")
	con.execute("insert into datasets values ('d1', 'dataset-v1', 0, 't', '{}')")
	con.execute("insert into memberships values ('d1', 'e0e0e0e0e0e0e0e0', 'g', 'train')")
	con.commit()
	con.close()


@pytest.fixture
def tree(tmp_path):
	root = tmp_path / "data"
	_episode(root / "agent/run-a/case-0000", {"engine": "mujoco", "sensing": "truth"})
	_episode(root / "agent/run-a/case-0001", {"engine": "mujoco", "sensing": "truth"}, case=(8, False, 1))
	_episode(
		root / "agent/run-b/case-0000", {"engine": "mujoco", "sensing": "realistic"}, _result("FAILURE", consulted=1)
	)
	_episode(
		root / "roll/student/case-0000",
		{"sensing": "realistic", "student": True},
		_result("FAILED"),
		case=(9, False, 0),
	)
	_episode(root / "roll/takeover/case-0000", {"sensing": "realistic", "student": True, "dagger_takeover": True},
		extra={"takeover": {"triggered": True, "frame": 120, "gate": "joint_deviation"}})  # fmt: skip
	_episode(root / "old/case-0000", {"engine": "mujoco"}, age=OLD)
	_episode(
		root / "old/case-0001", {"engine": "mujoco"}, case=(11, False, 3), age=NEW
	)  # same content as case-0000 modulo nothing: unknown sensing
	# identical bytes to agent/run-a/case-0000, as a copy would be
	copy = root / "copy/case-0000"
	copy.mkdir(parents=True)
	(copy / "episode.json").write_bytes((root / "agent/run-a/case-0000/episode.json").read_bytes())
	# not an agent episode: ignored
	(root / "other").mkdir()
	(root / "other/episode.json").write_text(json.dumps({"schema": "something-else"}), encoding="utf-8")
	# a render dataset and a LeRobot export
	ds = root / "anomaly/dataset-x"
	ds.mkdir(parents=True)
	(ds / "layouts.jsonl").write_text(
		json.dumps({"layout_index": 0, "split": "train", "defective": True, "defect_kind": "cross_var", "defect_face": 2, "defect_seed": 5, "brick_size": [1, 1, 1], "status": "ok"})
		+ "\n"
		+ json.dumps({"layout_index": 1, "split": "test", "defective": False, "status": "ok"})
		+ "\n",
		encoding="utf-8",
	)  # fmt: skip
	(ds / "metadata.jsonl").write_text("", encoding="utf-8")
	(ds / "summary.json").write_text(json.dumps({"n_crops": 12}), encoding="utf-8")
	lr = root / "lerobot-x"
	(lr / "meta").mkdir(parents=True)
	(lr / "data").mkdir()
	(lr / "meta/info.json").write_text(
		json.dumps({"total_episodes": 3, "total_frames": 900, "fps": 30}), encoding="utf-8"
	)
	_catalog_db(root / "catalog.sqlite")
	return root
