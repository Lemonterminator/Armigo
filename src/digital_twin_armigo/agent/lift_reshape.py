"""Bound the first lift block's vertical command acceleration without moving its endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.constants import FPS

if TYPE_CHECKING:
	from ..mujoco_cell.grasp_geometry import Kinematics


LIFT_FRAMES = 24
_MOVABLE = slice(2, LIFT_FRAMES)
_D2 = np.diff(np.eye(LIFT_FRAMES + 2), n=2, axis=0)
_CONSTRAINTS = np.concatenate((_D2[:, _MOVABLE], -_D2[:, _MOVABLE]))
_SUM_WEIGHTS = np.arange(LIFT_FRAMES, 0, -1, dtype=np.float64)
_QP_TOL_M = 1e-10
_IK_TOL_M = 1e-10
_ACCEL_TOL_M_S2 = 1e-6
_MAX_POSITION_ERROR_M = 0.0005
_MAX_ROTATION_ERROR_RAD = np.deg2rad(1.0)
_MAX_ADDED_JOINT_STEP_RAD = 0.03


def command_peak(kin: Kinematics, previous: np.ndarray, native: np.ndarray) -> float:
	"""Maximum absolute 30 Hz vertical acceleration of the clamped TCP targets, including the entry seam."""
	q = np.concatenate((previous, native[:LIFT_FRAMES]))
	z = np.array([kin.site_pose(row)[0][2] for row in q])
	return float(np.max(np.abs(np.diff(z, n=2))) * FPS**2)


def _feasible_accels(z: np.ndarray, radius: float) -> np.ndarray | None:
	"""Construct an acceleration sequence with the two positional boundary constraints.

	Fixing the endpoint velocity fixes the sum of accelerations. Moving the available
	acceleration mass to either end gives the extremal endpoint positions at that sum.
	"""
	v0, v1 = z[1] - z[0], z[-1] - z[-2]
	v_change = v1 - v0
	if abs(v_change) > LIFT_FRAMES * radius + _QP_TOL_M:
		return None
	if radius == 0:
		return np.zeros(LIFT_FRAMES) if abs(z[-1] - z[1] - LIFT_FRAMES * v0) <= _QP_TOL_M else None

	mass = np.clip(v_change + LIFT_FRAMES * radius, 0.0, 2 * LIFT_FRAMES * radius)
	front = np.clip(mass - 2 * radius * np.arange(LIFT_FRAMES), 0.0, 2 * radius) - radius
	back = front[::-1]
	max_pos, min_pos = float(_SUM_WEIGHTS @ front), float(_SUM_WEIGHTS @ back)
	wanted = z[-1] - z[1] - LIFT_FRAMES * v0
	if wanted < min_pos - _QP_TOL_M or wanted > max_pos + _QP_TOL_M:
		return None
	span = max_pos - min_pos
	if span <= _QP_TOL_M:
		return front
	return back + np.clip((wanted - min_pos) / span, 0.0, 1.0) * (front - back)


def _project(z: np.ndarray, radius: float) -> tuple[np.ndarray | None, str]:
	"""Project onto the acceleration slabs with a feasible, deterministic active-set QP."""
	a0 = _feasible_accels(z, radius)
	if a0 is None:
		return None, "endpoints_infeasible"
	v0 = z[1] - z[0]
	change = (z[1] + np.cumsum(v0 + np.cumsum(a0)))[:-2] - z[_MOVABLE]
	reference_a = _D2 @ z
	bounds = radius - np.concatenate((reference_a, -reference_a))
	active: list[int] = []
	for _ in range(256):
		normals = _CONSTRAINTS[active]
		if active:
			multipliers = np.linalg.lstsq(normals.T, -change, rcond=None)[0]
			step = -change - normals.T @ multipliers
		else:
			step = -change
		if np.max(np.abs(step)) <= _QP_TOL_M:
			if not active or np.min(multipliers) >= -_QP_TOL_M:
				result = z.copy()
				result[_MOVABLE] += change
				if np.max(np.abs(np.diff(result, n=2))) <= radius + _QP_TOL_M:
					return result, "applied"
				break
			del active[int(np.argmin(multipliers))]
			continue

		rate = _CONSTRAINTS @ step
		rate[active] = 0.0
		room = bounds - _CONSTRAINTS @ change
		fractions = np.full(rate.shape, np.inf)
		np.divide(np.maximum(room, 0.0), rate, out=fractions, where=rate > _QP_TOL_M)
		blocked = int(np.argmin(fractions))
		length = float(fractions[blocked])
		change += min(1.0, length) * step
		if length < 1.0:
			active.append(blocked)
	return None, "projection_unconverged"


def _arm_at_height(kin: Kinematics, q: np.ndarray, target: np.ndarray) -> np.ndarray | None:
	"""Solve TCP xyz while fixing roll, jaw, and the sum of the three parallel pitch joints."""
	result = q.copy()
	for _ in range(12):
		pos, _ = kin.site_pose(result)
		error = target - pos
		if np.max(np.abs(error)) <= _IK_TOL_M:
			return result
		jac = np.empty((3, 3))
		for i in range(3):
			delta = result.copy()
			delta[i] += 1e-6
			if i:
				delta[3] -= 1e-6
			jac[:, i] = (kin.site_pose(delta)[0] - pos) / 1e-6
		try:
			step = np.linalg.solve(jac, error)
		except np.linalg.LinAlgError:
			return None
		step *= 0.1 / max(0.1, float(np.max(np.abs(step))))
		result[:3] += step
		result[3] = q[3] - (result[1] - q[1]) - (result[2] - q[2])
	return None


def reshape_lift(
	kin: Kinematics, previous: np.ndarray, native: np.ndarray, acceleration_cap: float
) -> tuple[np.ndarray, str]:
	"""Return a preflighted block or the entire original block with the reason for bypassing.

	The caller passes the two preceding prefilter command targets and the native
	ACT targets clipped to executor joint limits. All commands after frame 22,
	roll, and the gripper are returned exactly as provided.
	"""
	original = np.array(native, dtype=np.float64, copy=True)
	previous = np.asarray(previous, dtype=np.float64)
	if original.ndim != 2 or original.shape[1] != 6 or previous.shape != (2, 6):
		return original, "invalid_command_shape"
	if not np.isfinite(original).all() or not np.isfinite(previous).all():
		return original, "nonfinite_command"
	if len(original) < LIFT_FRAMES:
		return original, "short_chunk"
	if not np.isfinite(acceleration_cap) or acceleration_cap <= 0.0:
		return original, "invalid_acceleration_cap"

	poses = [kin.site_pose(row) for row in np.concatenate((previous, original[:LIFT_FRAMES]))]
	z = np.array([pos[2] for pos, _ in poses])
	if np.max(np.abs(np.diff(z, n=2))) * FPS**2 <= acceleration_cap:
		return original, "within_cap"
	reshaped, status = _project(z, acceleration_cap / FPS**2)
	if reshaped is None:
		return original, status

	result = original.copy()
	lower, upper = np.asarray(kin.jnt_range).T
	for i, (pos, rotation) in enumerate(poses[_MOVABLE]):
		if abs(reshaped[i + 2] - pos[2]) <= _IK_TOL_M:
			continue
		target = pos.copy()
		target[2] = reshaped[i + 2]
		q = _arm_at_height(kin, original[i], target)
		if q is None or not np.isfinite(q).all() or np.any(q < lower) or np.any(q > upper):
			return original, "ik_or_joint_limit"
		applied_pos, applied_rotation = kin.site_pose(q)
		rot_cos = np.clip((np.trace(applied_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)
		if (
			np.linalg.norm(applied_pos[:2] - target[:2]) > _MAX_POSITION_ERROR_M
			or abs(applied_pos[2] - target[2]) > _MAX_POSITION_ERROR_M
			or np.arccos(rot_cos) > _MAX_ROTATION_ERROR_RAD
		):
			return original, "ik_pose_error"
		result[i] = q

	added_motion = np.diff(result[:LIFT_FRAMES, :4] - original[:LIFT_FRAMES, :4], axis=0, prepend=0.0)
	if np.max(np.abs(added_motion)) > _MAX_ADDED_JOINT_STEP_RAD:
		return original, "command_discontinuity"
	if command_peak(kin, previous, result) > acceleration_cap + _ACCEL_TOL_M_S2:
		return original, "fk_acceleration_exceeded"
	return result, "applied"
