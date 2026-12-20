"""Statistics of the SmolVLA placement acceptance (scripts/experiments/e2e/report.py)."""

import importlib.util
import json

from repo_paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("e2e_report", REPO_ROOT / "scripts/experiments/e2e/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def _rows(arm, outcomes):
	base = dict(
		arm=arm, policy_only=False, placements=[], act_grasps=[], root_cause="none", reason_codes=[], failures=[],
		sim_s=60.0, target_side="left", in_view=True, self_clearance_mm=5.0, gl_renderer="g", attempt=1,
	)  # fmt: skip
	out = []
	for i, ok in enumerate(outcomes):
		out.append({**base, "case_id": f"L{i // 2}-{i % 2}", "layout_id": f"L{i // 2}", "strict": ok, "physical": ok})
	out[-1]["target_side"], out[-1]["in_view"] = "right", False
	return out


def test_policy_only_needs_every_carry_to_be_the_policys():
	ok = {"policy": "ready_accepted", "takeover": False}
	assert report.policy_only(True, [ok])
	assert not report.policy_only(True, [])
	assert not report.policy_only(False, [ok])
	assert not report.policy_only(True, [ok, {"policy": "timeout", "takeover": True}])


def test_paired_difference_is_matched_on_the_case():
	a, b = _rows("A", [True] * 100), _rows("B", [True] * 90 + [False] * 10)
	d = report.paired(a, b[::-1], "strict")
	assert round(d["diff_pp"], 6) == -10.0 and (d["lost"], d["won"], d["n"]) == (10, 0, 100)
	assert d["ci_pp"][0] < -10.0 < d["ci_pp"][1]


def test_the_gate_needs_a_complete_batch():
	rows = _rows("A", [True] * 100) + _rows("B", [True] * 100)
	assert report.summarise(rows, {"A": [], "B": []})["gate"]["passed"]
	assert not report.summarise(rows, {"A": [], "B": ["L7-0"]})["gate"]["passed"]
	worse = _rows("A", [True] * 100) + _rows("B", [True] * 90 + [False] * 10)
	assert not report.summarise(worse, {"A": [], "B": []})["gate"]["passed"]


def test_only_finished_attempts_count(tmp_path):
	for name, state in (("L1-N", "infra_failed"), ("L1-N-a2", "done"), ("L2-N", "infra_failed")):
		(tmp_path / name).mkdir()
		(tmp_path / name / "run_status.json").write_text(json.dumps({"state": state}))
	found = report.latest_attempts(tmp_path, ["L1-N", "L2-N", "L3-N"])
	assert found["L1-N"].name == "L1-N-a2" and found["L2-N"] is None and found["L3-N"] is None
