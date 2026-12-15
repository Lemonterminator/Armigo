"""Wrist-camera ring over the brick: brick localisation from several wrist views at different wrist rolls.

With the jaws straight down over the believed brick, the wrist roll swings the wrist camera (about 57 mm off the jaw
axis, looking inwards and down) around the brick, so its views see the top face from every side. Each view is
localised with :func:`~.wrist_localize.localize_from_wrist` (camera pose from the joint readings and the *designed*
mount). The wrist mount error moves each fix by a vector that turns with the roll, so the median over a ring cancels
most of it (a ring cut short by the arm itself fits that vector instead, :func:`fuse_ring`): offline (``scripts/vla/wrist_orbit_localise.py``, 43 v3 drift cases) the fused xy error was 0.6 mm
median against 14.9 mm for the top view; a single view was about 3 mm.
"""

from __future__ import annotations

import math

import numpy as np

from ..mujoco_cell._mj import mujoco
from ..mujoco_cell.orbit_scan import self_clearance

RING_TIP_M = 0.04  # jaw tips above the believed top face (30-60 mm localise alike; 40 mm aims the axis nearest)
RING_VIEWS = 8
RING_ENTRY_DZ_M = 0.06  # the first ring pose is entered from this much higher, straight down
RING_GATE_M = 0.04  # a fused fix farther than this from the prior is rejected (as FuseCfg.gate_xy_m)
RING_MIN_FIXES = 3
RING_SELF_CLEARANCE_M = 0.01  # gripper and wrist camera to the base, shoulder and upper arm (as OrbitParams)
RING_PATH_STEP_RAD = 0.08  # joint step between the poses checked along the way from one view to the next


def _axis_hit(cell, kin_data, top_z: float) -> np.ndarray:
	"""Where the believed wrist optical axis meets the plane z = ``top_z`` (x, y)."""
	from .wrist_localize import believed_wrist_from_cam

	w2c = believed_wrist_from_cam(cell, kin_data)
	o, a = w2c[:3, 3], w2c[:3, 2]
	t = (top_z - o[2]) / a[2] if abs(a[2]) > 1e-6 else 0.0
	return (o + t * a)[:2]


def view_heading(cell, kin_data) -> float:
	"""Heading (rad) in the table plane of the believed wrist optical axis."""
	from .wrist_localize import believed_wrist_from_cam

	axis = believed_wrist_from_cam(cell, kin_data)[:3, 2]
	return math.atan2(float(axis[1]), float(axis[0]))


def ring_poses(
	ex, cell, centre_xy, top_z: float, tip: float = RING_TIP_M, n: int = RING_VIEWS, aim: bool = False
) -> list[np.ndarray]:
	"""Jaws-down joint poses (IK in ``ex.kin``) over ``centre_xy`` with the tips ``tip`` above ``top_z``, at ``n``
	wrist rolls spread over the roll range (one turn at most), in roll order. ``aim`` shifts the jaw axis so the
	believed optical axis meets ``centre_xy``. Poses the IK cannot reach (jaws off vertical, height off, roll
	clipped) are left out, and so are views the arm would hit itself at or on the way to (:func:`_self_clear_arc`)."""
	lo, hi = (float(v) for v in cell.jnt_range[4])
	span = min(hi - lo, 2 * math.pi * (n - 1) / n)
	mid = 0.5 * (lo + hi)
	centre_xy = np.asarray(centre_xy, dtype=np.float64)
	q_seed = cell.joints()
	out = []
	for roll in np.linspace(mid - span / 2, mid + span / 2, n):
		xy = centre_xy.copy()
		q = None
		for _ in range(4 if aim else 1):
			q = ex._ik(np.array([*xy, top_z + tip]), q_seed if q is None else q, float(roll))
			if aim:
				ex.kin.data.qpos[ex.kin.qadr] = q
				xy = xy - (_axis_hit(cell, ex.kin.data, top_z) - centre_xy)
		ex.kin.data.qpos[ex.kin.qadr] = q
		mujoco.mj_kinematics(ex.kin.model, ex.kin.data)
		site = ex.kin.data.site_xpos[ex.kin.site]
		down = float(-ex.kin.data.site_xmat[ex.kin.site].reshape(3, 3)[2, 0])
		if down < math.cos(math.radians(8)) or abs(site[2] - (top_z + tip)) > 0.006 or abs(float(q[4]) - roll) > 0.05:
			continue
		out.append(q)
	return _self_clear_arc(ex, cell, out)


def _self_clear_arc(ex, cell, poses: list[np.ndarray]) -> list[np.ndarray]:
	"""The longest run of ``poses`` (in roll order) that keeps the gripper and the wrist camera
	``RING_SELF_CLEARANCE_M`` off the base, shoulder and upper arm, at the views and on the straight joint path between
	them. Over a brick within about 0.19 m of the base the camera mount meets the shoulder housing at some rolls and
	the wrist roll stalls against it, so the sweep must stay on one side of those rolls."""

	def clear(qs) -> bool:
		return self_clearance(cell, ex.kin, qs, 2 * RING_SELF_CLEARANCE_M) >= RING_SELF_CLEARANCE_M

	arcs: list[list[np.ndarray]] = []
	for q in poses:
		if not clear([q]):
			continue
		if arcs:
			last = arcs[-1][-1]
			n = math.ceil(float(np.max(np.abs(q - last))) / RING_PATH_STEP_RAD)
			if clear(last + t * (q - last) for t in np.linspace(0.0, 1.0, n + 1)[1:-1]):
				arcs[-1].append(q)
				continue
		arcs.append([q])
	return max(arcs, key=len, default=[])


def fuse_ring(fixes, headings, views: int) -> np.ndarray:
	"""Fused brick centre (x, y) of the ring's fixes, taken at the camera ``headings`` (:func:`view_heading`).

	A whole ring (``views`` = ``RING_VIEWS``): the per-axis median, robust to a stray view. A shorter one covers only an
	arc, where the mount error does not cancel: least squares over ``fix = xy + R(heading) @ mount`` (4 unknowns, two
	equations per fix). On 21 partial rings of 40 round-3 drift layouts: median error 2.1 -> 0.5 mm, largest 6.4 ->
	1.4 mm."""
	xy = np.array([f.pos_xy for f in fixes], dtype=np.float64)
	if views >= RING_VIEWS:
		return np.median(xy, axis=0)
	c, s = np.cos(headings), np.sin(headings)
	one, zero = np.ones(len(xy)), np.zeros(len(xy))
	a = np.stack([np.stack([one, zero, c, -s], axis=1), np.stack([zero, one, s, c], axis=1)], axis=1).reshape(-1, 4)
	return np.linalg.lstsq(a, xy.reshape(-1), rcond=None)[0][:2]
