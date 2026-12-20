import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

pytest.importorskip("mujoco")

from digital_twin_armigo.agent.act_grasp import grasp_trial


def test_ring_localise_replaces_top_view_xy(tmp_path):
	case = [3001201, True, 3001201 % 6, {"scene": "v3", "split": "train", "cameras": "drift", "oracle": "bowls"}]
	r = grasp_trial(case, tmp_path / "ep", expert_overrides={"descend_close_ratio": 1.3}, ring_localise=True)
	ring = r["ring"]
	assert ring["poses"] >= 6 and ring["fixes"] >= 3 and ring["accepted"]
	assert ring["error_xy_mm"] < 3.0 < ring["error_xy_mm_before"]
	events = (tmp_path / "ep" / "events.jsonl").read_text(encoding="utf-8")
	assert '"kind": "ring_localised"' in events


def _ring(radius_m):
	"""Ring poses over a brick ``radius_m`` in front of the base, and the arm's own clearance (m) at a joint pose."""
	from types import SimpleNamespace

	import numpy as np

	from digital_twin_armigo.agent.twin_mujoco import INITIAL_Q
	from digital_twin_armigo.agent.wrist_ring import ring_poses
	from digital_twin_armigo.core.constants import SO101_MJCF_DIR
	from digital_twin_armigo.mujoco_cell._mj import mujoco
	from digital_twin_armigo.mujoco_cell.cell import Cell
	from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics
	from digital_twin_armigo.mujoco_cell.ik import ik_reach
	from digital_twin_armigo.mujoco_cell.layout import Layout
	from digital_twin_armigo.mujoco_cell.orbit_scan import _body_geoms, _min_distance

	layout = Layout(
		green=(0.24, 0.25), pink=(0.24, -0.25), brick_xy=(radius_m, 0.0), brick_yaw_deg=0.0, defective=False
	)
	cell = Cell(layout, SO101_MJCF_DIR, render_enabled=False)
	cell.set_joints(INITIAL_Q)
	kin = Kinematics(cell)

	def _ik(target, q0, roll):
		q = ik_reach(kin, np.asarray(target, dtype=np.float64), q0, roll)
		q[5] = q0[5]
		return q

	distal = _body_geoms(cell, ("gripper", "camera_mount", "moving_jaw_so101_v1"))
	proximal = _body_geoms(cell, ("base", "shoulder", "upper_arm"))

	def clearance(q):
		kin.data.qpos[kin.qadr] = q
		mujoco.mj_kinematics(cell.model, kin.data)
		return _min_distance(cell.model, kin.data, distal, proximal, 0.05)

	return ring_poses(SimpleNamespace(kin=kin, _ik=_ik), cell, (radius_m, 0.0), 0.0192), clearance


@pytest.mark.parametrize("radius_m", [0.17, 0.18])
def test_ring_near_the_base_keeps_the_wrist_camera_off_the_shoulder(radius_m):
	"""L4100526: the camera mount hit the shoulder housing at 69 deg roll and the wrist roll stalled for 4.5 s."""
	import itertools

	import numpy as np

	from digital_twin_armigo.agent.wrist_ring import RING_MIN_FIXES, RING_SELF_CLEARANCE_M

	poses, clearance = _ring(radius_m)
	assert RING_MIN_FIXES <= len(poses) < 8
	for a, b in itertools.pairwise(poses):
		assert b[4] > a[4]  # still one sweep in roll order
		for t in np.linspace(0.0, 1.0, 21):
			assert clearance(a + t * (b - a)) >= RING_SELF_CLEARANCE_M - 1e-4


def test_ring_away_from_the_base_keeps_all_views():
	poses, _ = _ring(0.24)
	assert len(poses) == 8


def test_fuse_ring_removes_the_mount_error_of_a_partial_ring():
	"""On an arc of the circle the mount error no longer cancels in the median: fit it with the position."""
	from types import SimpleNamespace

	import numpy as np

	from digital_twin_armigo.agent.wrist_ring import RING_VIEWS, fuse_ring

	xy, mount = np.array([0.17, 0.02]), np.array([0.004, -0.002])

	def fixes(headings):
		c, s = np.cos(headings), np.sin(headings)
		turned = np.stack([c * mount[0] - s * mount[1], s * mount[0] + c * mount[1]], axis=1)
		return [SimpleNamespace(pos_xy=xy + t) for t in turned]

	arc = np.radians([-157.0, -112.0, -67.0, -22.0])
	assert np.linalg.norm(np.median([f.pos_xy for f in fixes(arc)], axis=0) - xy) > 0.002
	np.testing.assert_allclose(fuse_ring(fixes(arc), arc, views=len(arc)), xy, atol=1e-9)

	ring = np.linspace(-np.pi, np.pi, RING_VIEWS, endpoint=False)
	full = fixes(ring)
	full[3].pos_xy = xy + 0.03  # a stray view
	np.testing.assert_array_equal(fuse_ring(full, ring, views=RING_VIEWS), np.median([f.pos_xy for f in full], axis=0))
