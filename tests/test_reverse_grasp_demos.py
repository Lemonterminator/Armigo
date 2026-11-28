"""Smoke test of scripts/vla/reverse_grasp_demos.py: one v3 train case, no video, CPU only."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vla" / "reverse_grasp_demos.py"


def _load():
	spec = importlib.util.spec_from_file_location("reverse_grasp_demos", SCRIPT)
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod


def test_canonical_pick_prefers_nearest_clear_roll():
	mod = _load()
	cands = [
		{"roll": -2.0, "clearance_m": 0.02, "gap_ok": True},
		{"roll": 1.1, "clearance_m": 0.0, "gap_ok": True},
		{"roll": 0.9, "clearance_m": 0.02, "gap_ok": False},
	]
	c, fell_back = mod.canonical_pick(cands, 1.0, 0.002)
	assert fell_back and c["roll"] == -2.0
	cands[1]["clearance_m"] = 0.01
	c, fell_back = mod.canonical_pick(cands, 1.0, 0.002)
	assert not fell_back and c["roll"] == 1.1


def test_one_case_writes_episode(tmp_path):
	pytest.importorskip("mujoco")
	mod = _load()
	rec = mod.run_case(mod.TRAIN_SEED0, tmp_path, False, 2, 0.5, "canonical", "near")
	assert rec["ok"], rec
	ep = tmp_path / "episodes" / f"ep_{mod.TRAIN_SEED0}"
	rows = np.load(ep / "branch-0" / "actions.npz")
	assert rows["action"].shape == rows["state"].shape == (rec["n_rows"], 6)
	assert set(rows["segment"].tolist()) == {0, 1}  # grasp, lift

	from digital_twin_armigo.agent.twin_record import segment_labels

	labels = segment_labels(ep)
	assert [s["kind"] for s in labels["segments"]] == ["grasp", "lift"]
	assert "wrist roll" in labels["segments"][0]["instruction"]


def test_backoff_lift_rises_straight_up_from_the_grasp_pose():
	pytest.importorskip("mujoco")
	mod = _load()
	try:
		case = mod.Case(mod.TRAIN_SEED0, False)
		ex = case.expert(case.episode(np.array([*case.p.ready_q, case.p.open_g])))
		cand = next(c for c in ex.grasp_candidates() if c["gap_ok"])
		q_home = np.array([*cand["q"][:5], case.p.open_g])  # jaws open around the brick, as a student closing there
		lift = mod.backoff_lift(case, ex, q_home)
		assert lift is not None
		p0 = ex.kin.site_pose(q_home)[0]
		pts = np.array([ex.kin.site_pose(q)[0] for q in lift])
		assert np.all(np.diff(pts[:, 2]) >= -1e-4)  # monotone up
		assert abs(pts[-1, 2] - p0[2] - mod.BACKOFF_DZ_M) < mod.BACKOFF_IK_TOL_M
		assert np.max(np.linalg.norm(pts[:, :2] - p0[:2], axis=1)) < mod.BACKOFF_IK_TOL_M
		assert all(abs(q[4] - q_home[4]) < 0.05 and q[5] == case.p.open_g for q in lift)
	finally:
		while mod._OPEN:
			mod._OPEN.pop().cell.close()
