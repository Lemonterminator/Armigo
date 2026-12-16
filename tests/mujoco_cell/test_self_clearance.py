"""The planned grasp and the hover views must not press the wrist camera into the robot's own shoulder or upper arm.

Both layouts come from the 3200-episode run of 2026-12-15, where the arm stalled against itself."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from digital_twin_armigo.agent.twin_mujoco import INITIAL_Q, TABLE_SCAN_MODES, TwinMujoco, sample_case
from digital_twin_armigo.core.constants import SO101_MJCF_DIR
from digital_twin_armigo.mujoco_cell import physics_expert
from digital_twin_armigo.mujoco_cell._mj import mujoco
from digital_twin_armigo.mujoco_cell.cell import Cell
from digital_twin_armigo.mujoco_cell.orbit_scan import self_clearance
from digital_twin_armigo.mujoco_cell.physics_expert import ClosedLoopExpert, ExpertParams
from digital_twin_armigo.mujoco_cell.table_relocation import SCAN_FACES, plan_table_scan


def _expert(case, *, render=False):
	cell = Cell(sample_case(*case), SO101_MJCF_DIR, render_enabled=render, face_probes=render)
	cell.set_joints(INITIAL_Q)
	for _ in range(300):
		mujoco.mj_step(cell.model, cell.data)
	ex = ClosedLoopExpert(cell, INITIAL_Q, (0.22, 0.12), ExpertParams())
	quat = cell.data.xquat[cell.brick_body]
	ex.obs = {"brick_pos": cell.brick_pos().copy(), "brick_quat": quat[[1, 2, 3, 0]].copy()}
	return cell, ex


@pytest.mark.parametrize("case", [(4300139, False, 0), (4300314, False, 1)])
def test_planned_grasp_keeps_the_camera_off_the_arm(case):
	cell, ex = _expert(case)
	_, _, q = ex._grasp_plan(open_g=ex._active_open_g)
	assert self_clearance(cell, ex.kin, [q], 0.02) >= ex.p.min_grasp_clearance_m
	assert ex.grasp_info["clearance_m"] > 0  # and off the bowls (4300314 has no grasp with 2 mm to both)


def test_a_cautious_bowl_margin_does_not_bring_back_the_grasp_on_the_arm(monkeypatch):
	"""The realistic agent keeps about 6 mm extra to the perceived bowls, so in this layout every grasp counts as
	blocked. The distance to the own arm is exact: a grasp that touches it must still lose."""
	cell, ex = _expert((4300314, False, 1))
	true_clearance = ex._clearance
	monkeypatch.setattr(ex, "_clearance", lambda qs: true_clearance(qs) - 0.0064)
	_, _, q = ex._grasp_plan(open_g=ex._active_open_g)
	assert self_clearance(cell, ex.kin, [q], 0.02) >= ex.p.min_grasp_clearance_m


@pytest.mark.parametrize("case", [(4300185, True, 4), (4300125, True, 4)])
def test_grasp_that_is_already_off_the_arm_is_not_replaced(case, monkeypatch):
	"""More distance to the own arm than the minimum is worth nothing: turning the gripper round for it only moves the
	tight fixed jaw to the other side of the brick (L4300185-D4 of 2026-12-16 came down on the brick that way)."""
	cell, ex = _expert(case)
	_, roll, q = ex._grasp_plan(open_g=ex._active_open_g)
	cap = ex.p.clearance_cap_m
	assert ex.p.min_grasp_clearance_m <= self_clearance(cell, ex.kin, [q], cap) < cap
	monkeypatch.setattr(physics_expert, "self_clearance", lambda *a: cap)
	assert ex._grasp_plan(open_g=ex._active_open_g)[1] == roll


def test_grasp_away_from_the_base_is_scored_as_before():
	"""The arm is far from itself: a candidate's clearance is still the one to bowls and clutter."""
	cell, ex = _expert((4300001, False, 0))
	for c in ex.grasp_candidates():
		sweep = []
		for g in np.linspace(c["close_g"], ex.p.hold_g, ex.p.clearance_sweep_samples):
			q = c["q"].copy()
			q[5] = g
			sweep.append(q)
		assert c["self_clearance_m"] == ex.p.clearance_cap_m
		assert c["clearance_m"] <= ex._clearance(sweep)


@pytest.mark.parametrize("mode", TABLE_SCAN_MODES)
def test_hover_views_keep_the_camera_off_the_arm(mode):
	cell, ex = _expert((4300140, True, 1), render=True)
	views, _ = plan_table_scan(cell, ex.kin, INITIAL_Q, gripper=ex.p.open_g, **mode)
	assert views
	covered = {f for v in views for f in SCAN_FACES if v.faces_px[f] >= 800}
	assert covered >= {4}
	assert min(self_clearance(cell, ex.kin, [v.q], 0.02) for v in views) >= 0.01


def test_review_drops_a_view_whose_path_grazes_the_arm():
	cell, ex = _expert((4300140, True, 1))
	free = np.array(INITIAL_Q, dtype=np.float64)
	rng = np.random.default_rng(0)
	lo, hi = cell.jnt_range[:, 0], cell.jnt_range[:, 1]

	def clear(q):
		return self_clearance(cell, ex.kin, [q], 0.02) >= 0.01

	def path_clear(a, b):
		return all(clear(a + t * (b - a)) for t in np.linspace(0, 1, 40))

	ends = [q for q in rng.uniform(lo, hi, (4000, 6)) if clear(q)]
	grazing = next(q for q in ends if not path_clear(free, q))
	safe = next(q for q in ends if path_clear(free, q) and np.linalg.norm(q - grazing) > 0.5)
	twin = SimpleNamespace(
		expert=ex, cell=cell, _straight_clear=lambda a, b, held: True, _self_clear=TwinMujoco._self_clear
	)
	twin._self_clear = lambda a, b: TwinMujoco._self_clear(twin, a, b)
	ex.last = free
	view = lambda q: SimpleNamespace(q=q, camera="wrist_cam", faces_px={0: 2000}, brick_px=2000)  # noqa: E731
	pool = [("hover0", view(grazing), [grazing]), ("hover1", view(safe), [safe])]
	public, paths = TwinMujoco._rank_candidates(twin, pool, [0], [], held=False, min_px=800)
	assert [c["planner"] for c in public] == ["hover1"]
	assert all(path_clear(a, b) for _, path in paths.values() for a, b in itertools.pairwise([free, *path]))
