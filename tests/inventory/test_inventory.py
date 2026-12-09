"""Inventory of synthetic trajectories and scenes: provenance categories, adapters, overrides, tables."""

# ruff: noqa: F811  (the imported `tree` fixture is re-requested by name as a test argument)
from __future__ import annotations

import csv
import json
import sqlite3

import pytest
from inventory_helpers import NEW, OLD, _catalog_db, _episode, _result, tree  # noqa: F401  (tree is a fixture)

from digital_twin_armigo.inventory import cli, scan, store, taxonomy


# -- taxonomy -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
	("prov", "result", "written", "category", "control", "sensing", "basis"),
	[
		({"engine": "mujoco", "sensing": "truth"}, _result(), NEW, "agent_omniscient", "agent_rule", "truth", "inferred"),
		({"engine": "mujoco", "sensing": "realistic"}, _result(consulted=2), NEW, "agent_realistic", "agent_llm", "realistic", "inferred"),
		({"engine": "mujoco"}, _result(), OLD, "agent_omniscient", "agent_rule", "truth", "inferred"),  # predates the field
		({"engine": "mujoco"}, _result(), NEW, "agent_unknown", "agent_rule", "unknown", "inferred"),
		({"sensing": "realistic", "student": True, "case": [1, False, 0]}, _result(), NEW, "model", "model_policy", "realistic", "inferred"),
		({"sensing": "realistic", "student": True, "dagger_takeover": True}, _result(), NEW, "model_takeover", "model_policy", "realistic", "inferred"),
		({"sensing": "realistic", "student": False}, _result(), NEW, "scripted", "script_expert_tracer", "realistic", "inferred"),
		({"sensing": "truth", "actor": {"category": "model", "control": "x", "sensing": "truth"}}, _result(), NEW, "model", "x", "truth", "explicit"),
	],
)  # fmt: skip
def test_classification_rules(prov, result, written, category, control, sensing, basis):
	got = taxonomy.classify_provenance(prov, result, written_at=written)
	assert (got["category"], got["control"], got["sensing"], got["basis"]) == (category, control, sensing, basis)


def test_catalog_records_are_scripted_with_privileged_state():
	got = taxonomy.classify_catalog("isaac")
	assert got["category"] == "scripted" and got["sensing"] == "privileged" and got["control"].endswith("isaac")


# -- fixtures -------------------------------------------------------------------------------------------------------------
def _rows(out, sql, *params):
	con = sqlite3.connect(out / "inventory.sqlite")
	con.row_factory = sqlite3.Row
	try:
		return [dict(r) for r in con.execute(sql, params)]
	finally:
		con.close()


# -- scan -----------------------------------------------------------------------------------------------------------------
def test_scan_categorises_every_source_and_writes_the_tables(tree, tmp_path):
	out = tmp_path / "inv"
	info = store.build([("d", tree)], out, overrides=tmp_path / "none.json")
	assert info["trajectories"] == 8 + 2  # 8 agent episode dirs (incl. the byte copy) + 2 catalog rows
	by_path = {
		r["path"].replace("\\", "/").split("/data/")[-1]: r
		for r in _rows(out, "select * from trajectories where record_kind='agent_episode'")
	}
	assert by_path["agent/run-a/case-0000"]["category"] == "agent_omniscient"
	assert (
		by_path["agent/run-b/case-0000"]["category"] == "agent_realistic"
		and by_path["agent/run-b/case-0000"]["llm_consulted"] == 1
	)
	assert by_path["roll/student/case-0000"]["category"] == "model"
	take = by_path["roll/takeover/case-0000"]
	assert (
		take["category"] == "model_takeover"
		and take["takeover_gate"] == "joint_deviation"
		and take["takeover_frame"] == 120
	)
	assert by_path["old/case-0000"]["category"] == "agent_omniscient"  # predates the sensing field
	assert by_path["old/case-0001"]["category"] == "agent_unknown"
	run = by_path["agent/run-a/case-0000"]
	assert run["scene_id"] == "case:7:1:2" and run["defective"] == 1 and run["defect_face"] == 2 and run["seed"] == 7
	assert (
		run["sim_s"] == 10.0
		and run["wall_s"] == 4.25
		and run["has_actions"] == 1
		and run["has_keyframes"] == 1
		and run["has_motion"] == 0
	)
	assert by_path["copy/case-0000"]["same_as"] == run["traj_id"] and info["duplicates"] == 1
	assert "other" not in " ".join(by_path)

	catalog = _rows(out, "select * from trajectories where record_kind='catalog_episode' order by engine")
	assert [r["category"] for r in catalog] == ["scripted", "scripted"]
	isaac, mujoco = catalog
	assert (
		mujoco["has_motion"] == 1
		and isaac["has_motion"] == 0
		and mujoco["sim_frames"] == 840
		and mujoco["split_hint"] == "dataset-v1:train"
	)
	assert (
		mujoco["scene_id"].startswith("layout:") and mujoco["scene_id"] == isaac["scene_id"]
	)  # same geometry, same scene


def test_scenes_aggregate_cases_layouts_and_render_datasets(tree, tmp_path):
	out = tmp_path / "inv"
	store.build([("d", tree)], out, overrides=tmp_path / "none.json")
	scenes = {r["scene_id"]: r for r in _rows(out, "select * from scenes")}
	case = scenes["case:7:1:2"]
	assert case["scene_kind"] == "case" and case["n_trajectories"] == 5  # run-a, run-b, takeover, old/0 and the copy
	assert json.loads(case["categories"]) == {"agent_omniscient": 3, "agent_realistic": 1, "model_takeover": 1}
	layout = next(s for s in scenes.values() if s["scene_kind"] == "layout")
	assert layout["n_trajectories"] == 2 and json.loads(layout["layout"])["n_clutter"] == 4
	render = [s for s in scenes.values() if s["scene_kind"] == "render_layout"]
	assert (
		len(render) == 2
		and {s["split"] for s in render} == {"train", "test"}
		and all(s["dataset_id"].endswith("anomaly/dataset-x") for s in render)
	)
	datasets = {d["kind"]: d for d in _rows(out, "select * from datasets")}
	assert datasets["render_dataset"]["n_scenes"] == 2 and datasets["render_dataset"]["n_items"] == 12
	assert datasets["lerobot_export"]["n_items"] == 3


def test_csv_exports_have_the_same_rows_and_open_in_excel(tree, tmp_path):
	out = tmp_path / "inv"
	info = store.build([("d", tree)], out, overrides=tmp_path / "none.json")
	raw = (out / "trajectories.csv").read_bytes()
	assert raw.startswith(b"\xef\xbb\xbf")  # BOM so Excel reads UTF-8
	with open(out / "trajectories.csv", encoding="utf-8-sig", newline="") as f:
		rows = list(csv.DictReader(f))
	assert len(rows) == info["trajectories"] and set(rows[0]) == set(store.TRAJECTORY_COLUMNS)
	summary = (out / "SUMMARY.md").read_text(encoding="utf-8")
	assert "纯脚本" in summary and "全知 agent" in summary and "需人工确认" in summary


def test_overrides_relabel_by_path_glob_and_are_marked(tree, tmp_path):
	rules = tmp_path / "rules.json"
	rules.write_text(
		json.dumps(
			[
				{"match": "*/old/case-0001", "set": {"category": "agent_realistic", "sensing": "realistic", "note": "from the run log", "tags": ["manual"]}},
			]
		),
		encoding="utf-8",
	)  # fmt: skip
	out = tmp_path / "inv"
	info = store.build([("d", tree)], out, overrides=rules)
	assert info["overrides_applied"] == 1
	row = _rows(out, "select * from trajectories where path like '%old%case-0001'")[0]
	assert (row["category"], row["sensing"], row["category_basis"], row["category_note"]) == (
		"agent_realistic",
		"realistic",
		"override",
		"from the run log",
	)
	assert json.loads(row["tags"]) == ["manual"]
	rules.write_text(json.dumps([{"match": "*", "set": {"category": "nonsense"}}]), encoding="utf-8")
	with pytest.raises(ValueError, match="unknown category"):
		store.build([("d", tree)], out, overrides=rules)


def test_scan_never_modifies_the_scanned_data(tree, tmp_path):
	before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in tree.rglob("*") if p.is_file()}
	store.build([("d", tree)], tmp_path / "inv", overrides=tmp_path / "none.json")
	assert before == {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in tree.rglob("*") if p.is_file()}


def test_missing_root_is_an_error(tmp_path):
	with pytest.raises(FileNotFoundError):
		store.build([("x", tmp_path / "nope")], tmp_path / "inv")


# -- cli and freezing ---------------------------------------------------------------------------------------------------------
def test_cli_scan_summary_show_label(tree, tmp_path, capsys):
	out, rules = tmp_path / "inv", tmp_path / "rules.json"
	assert cli.main(["--out", str(out), "scan", "--root", f"d={tree}", "--overrides", str(rules)]) == 0
	capsys.readouterr()
	assert cli.main(["--out", str(out), "summary"]) == 0
	text = capsys.readouterr().out
	assert "agent_omniscient" in text and "scripted" in text and "scenes:" in text
	assert cli.main(["--out", str(out), "show", "old/case-0001"]) == 0
	assert "agent_unknown" in capsys.readouterr().out
	assert (
		cli.main(
			[
				"--out",
				str(out),
				"label",
				"--match",
				"*/old/case-0001",
				"--category",
				"agent_realistic",
				"--overrides",
				str(rules),
			]
		)
		== 0
	)
	assert cli.main(["--out", str(out), "label", "--match", "*", "--category", "bogus", "--overrides", str(rules)]) == 2
	capsys.readouterr()
	assert cli.main(["--out", str(out), "scan", "--root", f"d={tree}", "--overrides", str(rules)]) == 0
	assert json.loads(capsys.readouterr().out)["overrides_applied"] == 1


def test_trace_finish_freezes_the_actor_into_provenance(tmp_path):
	from digital_twin_armigo.agent.twin_record import EpisodeTrace

	trace = EpisodeTrace(tmp_path / "ep", video=False)
	trace.finish(_result("SUCCESS", consulted=3), {"engine": "mujoco", "sensing": "realistic", "case": [1, False, 0]})
	ep = json.loads((tmp_path / "ep" / "episode.json").read_text(encoding="utf-8"))
	actor = ep["provenance"]["actor"]
	assert (actor["category"], actor["control"], actor["sensing"]) == ("agent_realistic", "agent_llm", "realistic")
	assert "basis" not in actor and actor["rules_version"] == taxonomy.RULES_VERSION
	row = scan.agent_episode(tmp_path / "ep", "t", tmp_path)
	assert row["category"] == "agent_realistic" and row["category_basis"] == "explicit"


def test_scan_single_agent_episode_joins_auto_attribution(tmp_path):
	from digital_twin_armigo.agent.twin_record import EpisodeTrace

	runs = tmp_path / "runs"
	ep_dir = runs / "b1" / "mujoco" / "g" / "ep"
	trace = EpisodeTrace(ep_dir, video=False)
	trace.finish(_result("FAILED", consulted=1), {"engine": "mujoco", "sensing": "realistic", "case": [1, False, 0]})
	rep = tmp_path / "reports" / "b1"
	rep.mkdir(parents=True)
	score_row = {
		"path": str(ep_dir),
		"root_cause": "recovery_failure",
		"mechanism": "brick_pose_error",
		"upstream": "calibration_drift",
	}
	(rep / "scores.jsonl").write_text(json.dumps(score_row) + "\n", encoding="utf-8")
	rows = list(scan.scan_agent_episodes(runs, "t"))
	assert len(rows) == 1
	assert rows[0]["auto_root_cause"] == "recovery_failure"
	assert rows[0]["auto_mechanism"] == "brick_pose_error"
	assert rows[0]["auto_upstream"] == "calibration_drift"


def test_auto_attribution_is_joined_from_reports(tmp_path):
	from digital_twin_armigo.inventory import query, scan, store

	runs = tmp_path / "runs"
	ep = runs / "b1" / "mujoco" / "g" / "L7-N"
	ep.mkdir(parents=True)
	rep = tmp_path / "reports" / "b1"
	rep.mkdir(parents=True)
	row = {
		"path": str(ep),
		"root_cause": "recovery_failure",
		"mechanism": "brick_pose_error",
		"upstream": "calibration_drift",
	}
	(rep / "scores.jsonl").write_text(json.dumps(row) + "\n")
	auto = scan.load_auto_attribution(runs)
	assert auto[str(ep.resolve()).lower()] == {"auto_root_cause": "recovery_failure", "auto_mechanism": "brick_pose_error",
		"auto_upstream": "calibration_drift"}  # fmt: skip
	assert set(scan.AUTO_COLUMNS) <= set(store.TRAJECTORY_COLUMNS)
	assert set(scan.AUTO_COLUMNS) <= set(query.FILTERS["trajectories"]) and set(scan.AUTO_COLUMNS) <= set(
		query.FACETS["trajectories"]
	)


def test_audit_mechanism_is_optional_and_validated(tmp_path):
	from digital_twin_armigo.inventory import audit

	db = tmp_path / "reviews.sqlite"
	audit.append(db, "t1", {"reviewer": "x", "state": "confirmed", "root_cause": "recovery_failure",
		"mechanism": "brick_pose_error"}, expected_latest_id=None, code_version=None)  # fmt: skip
	assert audit.latest(db, "t1")["mechanism"] == "brick_pose_error"
	with pytest.raises(audit.ValidationError):
		audit.append(
			db,
			"t2",
			{"reviewer": "x", "state": "confirmed", "mechanism": "bogus"},
			expected_latest_id=None,
			code_version=None,
		)
	assert (
		audit.append(db, "t3", {"reviewer": "x", "state": "confirmed"}, expected_latest_id=None, code_version=None)[
			"mechanism"
		]
		is None
	)
	assert "brick_pose_error" in audit.enums()["mechanism"]


def test_audit_migrates_legacy_db_without_mechanism_column(tmp_path):
	from digital_twin_armigo.inventory import audit

	db = tmp_path / "legacy.sqlite"
	con = sqlite3.connect(db)
	con.executescript(
		"""
		create table reviews (
			id integer primary key autoincrement,
			traj_id text not null,
			created_at text not null,
			reviewer text not null,
			state text not null,
			root_cause text,
			physical_outcome text,
			note text,
			refs text not null default '[]',
			code_version text,
			replaces integer
		);
		"""
	)
	con.commit()
	con.close()
	row = audit.append(
		db,
		"t1",
		{"reviewer": "x", "state": "confirmed", "mechanism": "calibration_drift"},
		expected_latest_id=None,
		code_version=None,
	)
	assert row["mechanism"] == "calibration_drift"
