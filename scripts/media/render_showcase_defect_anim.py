"""Render 3 looping 3D MP4 animations + 1 dashed-bowl reachability plot for #defect-motion.

Outputs under ``showcase/media/``:
  1. motion_orbit_direct.mp4    (960x640, 24 fps, 96 frames, H.264 avc1)
  2. motion_orbit_eccentric.mp4 (960x640, 24 fps, 96 frames, H.264 avc1)
  3. motion_bottom_check.mp4    (960x640, 24 fps, 96 frames, H.264 avc1)
  4. decision_map_bowls.png     (1080x760, 2x supersampled light-editorial plot)
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts" / "bench"
for _p in (SRC_DIR, SCRIPTS_DIR):
	if str(_p) not in sys.path:
		sys.path.insert(0, str(_p))

from digital_twin_armigo.core.camera import CameraPose
from digital_twin_armigo.core.constants import (
	BOWL_R,
	CONFIG_DIR,
	DUPLO_2X2,
	DUPLO_2X4,
	REST_U,
	SO101_MJCF_DIR,
)
from digital_twin_armigo.core.crop import square_crop
from digital_twin_armigo.core.joints import normalized_to_rad
from digital_twin_armigo.mujoco_cell import Cell
from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics
from digital_twin_armigo.mujoco_cell.ik import ik
from digital_twin_armigo.mujoco_cell.inspection_views import HeldBrickPoser, _brick_bbox
from digital_twin_armigo.mujoco_cell.orbit_scan import (
	OrbitParams,
	_Poser,
	jaw_axis_xy,
	ring_point,
	top_face,
)
from digital_twin_armigo.mujoco_cell.table_relocation import (
	max_tip_reach,
	plan_bottom_view,
	shoulder_anchor,
)
from digital_twin_armigo.core.physics import load_physics_spec

from render_showcase_defect import (
	OUT_DIR,
	_add_scene_box,
	_add_scene_capsule,
	_add_scene_sphere,
	_build_showcase_cell,
	_camera_mjcf,
	_draw_eccentric_minimap,
	_draw_legend_badge,
	_solve_orbit_ring,
)


class _Avc1Writer:
	"""Context-managed H.264 avc1 video writer using OpenCV CAP_MSMF."""

	def __init__(self, path: Path, width: int = 960, height: int = 640, fps: float = 24.0) -> None:
		self.path = path
		self.width = width
		self.height = height
		self.fps = fps
		self.path.parent.mkdir(parents=True, exist_ok=True)
		fourcc = cv2.VideoWriter_fourcc(*"avc1")
		self.writer = cv2.VideoWriter(str(path), cv2.CAP_MSMF, fourcc, fps, (width, height))
		if not self.writer.isOpened():
			raise RuntimeError(f"Failed to open cv2.VideoWriter(CAP_MSMF, avc1) for {path}")
		self.count = 0

	def write_rgb(self, rgb: np.ndarray) -> None:
		assert rgb.shape[:2] == (self.height, self.width), f"Unexpected shape {rgb.shape}"
		self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
		self.count += 1

	def close(self) -> None:
		self.writer.release()

	def __enter__(self) -> _Avc1Writer:
		return self

	def __exit__(self, *args) -> None:
		self.close()


def _verify_mp4(path: Path, expected_frames: int) -> None:
	cap = cv2.VideoCapture(str(path))
	if not cap.isOpened():
		raise RuntimeError(f"VideoCapture failed to open {path}")
	n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
	fps = float(cap.get(cv2.CAP_PROP_FPS))
	ok, _ = cap.read()
	cap.release()
	if not ok or n != expected_frames or (w, h) != (960, 640):
		raise RuntimeError(f"Verification failed for {path}: ok={ok}, n={n}, size={w}x{h}, fps={fps}")
	print(f"Verified {path} ({w}x{h}, {n} frames @ {fps:.1f} fps, {path.stat().st_size} bytes)")


def _solve_dense_orbit_96(
	cell: Cell,
	rmodel: mujoco.MjModel,
	rdata: mujoco.MjData,
	brick_size: tuple[float, float, float],
	standoff_m: float,
	tip_height_m: float,
	n_frames: int = 96,
	gripper_open: float = 0.65,
) -> tuple[list[dict], float, object]:
	"""Solve a seamless 96-frame 0->2pi orbit trajectory using unwrapped wrist_roll continuity."""
	samples_48, mount_m = _solve_orbit_ring(
		cell,
		brick_size,
		standoff_m=standoff_m,
		tip_height_m=tip_height_m,
		n_az=48,
		gripper_open=gripper_open,
	)
	if len(samples_48) < 20:
		raise RuntimeError(f"Too few orbit seed poses solved: {len(samples_48)}/48")

	phis_s = np.array([s["phi"] for s in samples_48], dtype=np.float64)
	qs_s = np.array([s["q"] for s in samples_48], dtype=np.float64)
	qs_s[:, 4] = np.unwrap(qs_s[:, 4])

	# Periodic wrap padding across 0 / 2pi so start and end align seamlessly
	q_left = qs_s[-1].copy()
	q_left[4] -= 2.0 * math.pi
	q_right = qs_s[0].copy()
	q_right[4] += 2.0 * math.pi

	phis_pad = np.concatenate(([phis_s[-1] - 2.0 * math.pi], phis_s, [phis_s[0] + 2.0 * math.pi]))
	qs_pad = np.vstack((q_left[None, :], qs_s, q_right[None, :]))

	mujoco.mj_forward(cell.model, cell.data)
	bpos = cell.data.xpos[cell.brick_body].copy()
	brot = cell.data.xmat[cell.brick_body].reshape(3, 3).copy()
	top = top_face(bpos, brot, brick_size)
	site_z = float(top.centre[2] + tip_height_m)

	kin = Kinematics(cell)
	site_id = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_SITE, "jaw_tip")
	cam_id = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
	badr = rmodel.jnt_qposadr[mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_JOINT, "brick")]
	bquat = cell.data.xquat[cell.brick_body].copy()

	dense: list[dict] = []
	prev_q: np.ndarray | None = None
	for k in range(n_frames):
		phi = 2.0 * math.pi * k / n_frames
		q_interp = np.array([np.interp(phi, phis_pad, qs_pad[:, j]) for j in range(6)], dtype=np.float64)
		q_seed = q_interp.copy() if prev_q is None else np.array([*prev_q[:4], q_interp[4], gripper_open])
		target_xy = jaw_axis_xy(top, phi, standoff_m, mount_m)
		target_3d = np.array([target_xy[0], target_xy[1], site_z], dtype=np.float64)
		q = ik(kin, target_3d, q_seed, float(q_interp[4]), iters=180)
		q = q.copy()
		q[4] = float(q_interp[4])
		q[5] = gripper_open
		prev_q = q

		rdata.qpos[cell.qadr] = q
		rdata.qpos[badr : badr + 3] = bpos
		rdata.qpos[badr + 3 : badr + 7] = bquat
		mujoco.mj_forward(rmodel, rdata)

		dense.append(
			{
				"idx": k,
				"phi": phi,
				"q": q,
				"site": rdata.site_xpos[site_id].copy(),
				"cam": rdata.cam_xpos[cam_id].copy(),
			}
		)

	return dense, mount_m, top


def _composite_pip_card(
	canvas: np.ndarray,
	pip_rgb: np.ndarray,
	title: str,
	x0: int,
	y0: int,
	pw: int,
	border_rgb: tuple[int, int, int] = (42, 200, 232),
) -> None:
	"""Draw a crisp dark-lab PiP inset card onto an RGB frame."""
	inner_w = pw - 12
	inner_h = int(round(inner_w * pip_rgb.shape[0] / pip_rgb.shape[1]))
	ph = 26 + inner_h + 6
	pip_resized = cv2.resize(pip_rgb, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
	card = np.full((ph, pw, 3), (20, 22, 27), dtype=np.uint8)
	card[26 : 26 + inner_h, 6 : 6 + inner_w] = pip_resized
	cv2.rectangle(card, (0, 0), (pw - 1, ph - 1), border_rgb, 2)
	cv2.putText(card, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (242, 241, 236), 1, cv2.LINE_AA)
	canvas[y0 : y0 + ph, x0 : x0 + pw] = card


def render_motion_orbit_direct_mp4() -> None:
	"""1. motion_orbit_direct.mp4 (960x640, 24fps, 96f): concentric orbit + live wrist_cam PiP."""
	brick_xy = (0.20, 0.0)
	cam_eye = np.array([0.52, -0.34, 0.30], dtype=np.float64)
	cam_target = np.array([0.16, 0.0, 0.090], dtype=np.float64)
	cam_xml = _camera_mjcf("overview", cam_eye, cam_target, 39.0)

	rmodel, rdata, cell = _build_showcase_cell(
		brick_xy=brick_xy,
		brick_size=DUPLO_2X2,
		brick_yaw_deg=15.0,
		defective=True,
		defect_face=4,
		defect_seed=14,
		extra_cams_xml=cam_xml,
	)
	try:
		standoff_m = 0.0411
		tip_h = 0.038
		frames, mount_m, _ = _solve_dense_orbit_96(
			cell, rmodel, rdata, DUPLO_2X2, standoff_m=standoff_m, tip_height_m=tip_h, n_frames=96
		)
		print(f"Direct orbit MP4 solved {len(frames)}/96 frames (mount={mount_m*1000:.1f}mm)")

		r_ov = mujoco.Renderer(rmodel, 640, 960)
		r_wc = mujoco.Renderer(rmodel, 240, 320)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

		b_top_z = DUPLO_2X2[2]
		cam_z = float(np.mean([f["cam"][2] for f in frames]))
		cam_ring = [
			np.array([brick_xy[0] + mount_m * math.cos(p), brick_xy[1] + mount_m * math.sin(p), cam_z])
			for p in np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
		]

		out_path = OUT_DIR / "motion_orbit_direct.mp4"
		with _Avc1Writer(out_path, 960, 640, 24.0) as vw:
			for f in frames:
				rdata.qpos[cell.qadr] = f["q"]
				mujoco.mj_forward(rmodel, rdata)

				r_wc.update_scene(rdata, camera="wrist_cam", scene_option=opt)
				wc_rgb = r_wc.render().copy()

				r_ov.update_scene(rdata, camera="overview", scene_option=opt)

				# Full cyan camera ring + 12 reference nodes
				for k in range(len(cam_ring)):
					_add_scene_capsule(r_ov.scene, cam_ring[k], cam_ring[(k + 1) % len(cam_ring)], 0.0017, (0.12, 0.84, 0.96, 1.0))
				for node in frames[::8]:
					_add_scene_sphere(r_ov.scene, node["cam"], 0.0030, (0.12, 0.84, 0.96, 0.85))
					_add_scene_capsule(r_ov.scene, node["cam"], [brick_xy[0], brick_xy[1], b_top_z * 0.72], 0.0005, (0.12, 0.84, 0.96, 0.35))

				# Amber vertical jaw rotation axis rod + concentric indicator ring
				axis_xy = f["site"][:2]
				_add_scene_capsule(r_ov.scene, [axis_xy[0], axis_xy[1], b_top_z + 0.002], [axis_xy[0], axis_xy[1], 0.175], 0.0024, (0.98, 0.70, 0.12, 1.0))
				_add_scene_sphere(r_ov.scene, [axis_xy[0], axis_xy[1], f["cam"][2]], 0.0040, (0.98, 0.70, 0.12, 1.0))
				ring_z = b_top_z + 0.018
				ring_r = 0.015
				for k in range(24):
					a0 = 2.0 * math.pi * k / 24
					a1 = 2.0 * math.pi * (k + 1) / 24
					_add_scene_capsule(
						r_ov.scene,
						[axis_xy[0] + ring_r * math.cos(a0), axis_xy[1] + ring_r * math.sin(a0), ring_z],
						[axis_xy[0] + ring_r * math.cos(a1), axis_xy[1] + ring_r * math.sin(a1), ring_z],
						0.0013,
						(0.98, 0.70, 0.12, 1.0),
					)

				# Active white radial mount lever + bright cyan camera sphere + active viewing ray
				_add_scene_capsule(r_ov.scene, [axis_xy[0], axis_xy[1], f["cam"][2]], f["cam"], 0.0018, (0.96, 0.97, 1.0, 1.0))
				_add_scene_sphere(r_ov.scene, f["cam"], 0.0056, (0.12, 0.94, 1.0, 1.0))
				_add_scene_capsule(r_ov.scene, f["cam"], [brick_xy[0], brick_xy[1], b_top_z * 0.75], 0.0011, (0.12, 0.94, 1.0, 0.95))

				rgb = r_ov.render().copy()
				_draw_legend_badge(
					rgb,
					[
						((250, 178, 32), "Amber = Vertical Jaw Rotation Axis"),
						((30, 214, 245), f"Cyan = wrist_cam Orbit (r = {mount_m*1000:.1f} mm)"),
						((242, 245, 250), f"White = {mount_m*1000:.1f} mm Mount Lever"),
					],
					x=20,
					y=24,
				)
				_composite_pip_card(rgb, wc_rgb, "wrist_cam Live Feed", 960 - 236 - 20, 24, 236)
				vw.write_rgb(rgb)

		_verify_mp4(out_path, 96)
	finally:
		cell.close()


def render_motion_orbit_eccentric_mp4() -> None:
	"""2. motion_orbit_eccentric.mp4 (960x640, 24fps, 96f): eccentric 2x4 orbit + live XY mini-map."""
	brick_xy = (0.20, 0.0)
	cam_eye = np.array([0.54, -0.36, 0.31], dtype=np.float64)
	cam_target = np.array([0.16, 0.0, 0.090], dtype=np.float64)
	cam_xml = _camera_mjcf("overview", cam_eye, cam_target, 39.0)

	rmodel, rdata, cell = _build_showcase_cell(
		brick_xy=brick_xy,
		brick_size=DUPLO_2X4,
		brick_yaw_deg=0.0,
		defective=True,
		defect_face=4,
		defect_seed=28,
		extra_cams_xml=cam_xml,
	)
	try:
		standoff_m = 0.032
		tip_h = 0.025
		frames, mount_m, top = _solve_dense_orbit_96(
			cell, rmodel, rdata, DUPLO_2X4, standoff_m=standoff_m, tip_height_m=tip_h, n_frames=96
		)
		print(f"Eccentric orbit MP4 solved {len(frames)}/96 frames (mount={mount_m*1000:.1f}mm)")

		r_ov = mujoco.Renderer(rmodel, 640, 960)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

		cam_z = float(np.mean([f["cam"][2] for f in frames]))
		jaw_z = float(np.mean([f["site"][2] for f in frames]))
		n_curve = 64
		phis = np.linspace(0.0, 2.0 * math.pi, n_curve, endpoint=False)
		cam_loop = [np.array([*ring_point(top, float(p), standoff_m), cam_z]) for p in phis]
		jaw_loop = [np.array([*jaw_axis_xy(top, float(p), standoff_m, mount_m), cam_z]) for p in phis]
		jaw_loop_tip = [np.array([*jaw_axis_xy(top, float(p), standoff_m, mount_m), jaw_z]) for p in phis]

		out_path = OUT_DIR / "motion_orbit_eccentric.mp4"
		with _Avc1Writer(out_path, 960, 640, 24.0) as vw:
			for f in frames:
				rdata.qpos[cell.qadr] = f["q"]
				mujoco.mj_forward(rmodel, rdata)
				r_ov.update_scene(rdata, camera="overview", scene_option=opt)

				for k in range(n_curve):
					_add_scene_capsule(r_ov.scene, cam_loop[k], cam_loop[(k + 1) % n_curve], 0.0018, (0.12, 0.84, 0.96, 1.0))
					_add_scene_capsule(r_ov.scene, jaw_loop[k], jaw_loop[(k + 1) % n_curve], 0.0018, (0.98, 0.70, 0.12, 1.0))
					_add_scene_capsule(r_ov.scene, jaw_loop_tip[k], jaw_loop_tip[(k + 1) % n_curve], 0.0011, (0.98, 0.70, 0.12, 0.60))

				for node in frames[::12]:
					_add_scene_sphere(r_ov.scene, node["cam"], 0.0028, (0.12, 0.84, 0.96, 0.8))
					_add_scene_capsule(r_ov.scene, node["cam"], [brick_xy[0], brick_xy[1], DUPLO_2X4[2] * 0.75], 0.0005, (0.12, 0.84, 0.96, 0.35))

				act_j = f["site"][:2]
				_add_scene_capsule(r_ov.scene, [act_j[0], act_j[1], jaw_z - 0.004], [act_j[0], act_j[1], 0.175], 0.0024, (0.98, 0.70, 0.12, 1.0))
				_add_scene_sphere(r_ov.scene, [act_j[0], act_j[1], f["cam"][2]], 0.0040, (0.98, 0.70, 0.12, 1.0))
				_add_scene_capsule(r_ov.scene, [act_j[0], act_j[1], f["cam"][2]], f["cam"], 0.0019, (0.98, 0.98, 1.0, 1.0))
				_add_scene_sphere(r_ov.scene, f["cam"], 0.0056, (0.12, 0.94, 1.0, 1.0))
				_add_scene_capsule(r_ov.scene, f["cam"], [brick_xy[0], brick_xy[1], DUPLO_2X4[2] * 0.75], 0.0011, (0.12, 0.94, 1.0, 0.95))

				rgb = r_ov.render().copy()
				_draw_legend_badge(
					rgb,
					[
						((250, 178, 32), "Amber = Eccentric Jaw-Axis Loop"),
						((30, 214, 245), "Cyan = Outer Camera Ellipse (2x4 Brick)"),
						((242, 245, 250), f"White = {mount_m*1000:.0f} mm Radial Mount Strut"),
					],
					x=20,
					y=24,
				)
				_draw_eccentric_minimap(rgb, top, frames, f, mount_m, standoff_m)
				vw.write_rgb(rgb)

		_verify_mp4(out_path, 96)
	finally:
		cell.close()


def _cos_blend(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
	w = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, t))))
	return (1.0 - w) * q0 + w * q1


def render_motion_bottom_check_mp4() -> None:
	"""3. motion_bottom_check.mp4 (960x640, 24fps, 96f): smooth lift -> bottom_view -> return + live PiP."""
	brick_xy = (0.22, 0.0)
	_, _, probe_cell = _build_showcase_cell(
		brick_xy=brick_xy,
		brick_size=DUPLO_2X2,
		brick_yaw_deg=0.0,
		defective=True,
		defect_face=5,
		defect_seed=9,
		extra_cams_xml="",
	)
	try:
		mujoco.mj_forward(probe_cell.model, probe_cell.data)
		anchor = shoulder_anchor(probe_cell)
		reach = max_tip_reach(probe_cell)
	finally:
		probe_cell.close()

	elev = math.radians(45.0)
	ext_pos = anchor + 1.2 * reach * np.array([math.cos(elev), 0.0, math.sin(elev)])
	ext_look = np.array([anchor[0] + 0.22, anchor[1], 0.14])
	f_ext = (ext_look - ext_pos) / np.linalg.norm(ext_look - ext_pos)
	ext_cam = CameraPose(
		x=float(ext_pos[0]),
		y=float(ext_pos[1]),
		height=float(ext_pos[2]),
		yaw_deg=math.degrees(math.atan2(f_ext[1], f_ext[0])),
		tilt_deg=math.degrees(math.acos(-f_ext[2])),
		roll_deg=0.0,
		focal_px=612.47,
	)

	# Slightly pulled-back overview framing so external 45deg camera housing & robot fit unclipped
	overview_eye = np.array([0.82, -0.66, 0.50], dtype=np.float64)
	overview_target = np.array([0.24, 0.0, 0.23], dtype=np.float64)
	overview_xml = _camera_mjcf("overview", overview_eye, overview_target, 41.0)

	rmodel, rdata, cell = _build_showcase_cell(
		brick_xy=brick_xy,
		brick_size=DUPLO_2X2,
		brick_yaw_deg=0.0,
		defective=True,
		defect_face=5,
		defect_seed=9,
		extra_cams_xml=overview_xml,
		top_cam_pose=ext_cam,
	)
	try:
		kin = Kinematics(cell)
		q_seed = normalized_to_rad(np.array(REST_U, dtype=np.float64))
		hold_g = 0.28
		q_grasp = ik(kin, np.array([brick_xy[0], brick_xy[1], DUPLO_2X2[2] / 2.0]), q_seed, 0.0, iters=500)
		q_grasp[5] = hold_g

		badr = cell.brick_qadr
		cell.data.qpos[cell.qadr] = q_grasp
		cell.data.qpos[badr : badr + 7] = [brick_xy[0], brick_xy[1], DUPLO_2X2[2] / 2.0, 1.0, 0.0, 0.0, 0.0]
		mujoco.mj_forward(cell.model, cell.data)

		poser = HeldBrickPoser(cell)
		q_lift = ik(kin, np.array([brick_xy[0], brick_xy[1], 0.13]), q_grasp, 0.0, iters=500)
		q_lift[5] = hold_g

		best = plan_bottom_view(cell, q_lift, gripper=hold_g, samples=800, clearance_m=0.05, seed=3)
		if best is None:
			raise RuntimeError("plan_bottom_view failed to find a bottom-view pose")
		print(f"Bottom check MP4 planned: face5_px={best.faces_px[5]}, vis={best.visible_fraction:.2f}")

		# Build 96-frame ping-pong joint trajectory: grasp -> lift -> bottom -> hold -> lift -> grasp
		qs: list[np.ndarray] = []
		for k in range(96):
			if k < 12:
				q = _cos_blend(q_grasp, q_lift, k / 12.0)
			elif k < 40:
				q = _cos_blend(q_lift, best.q, (k - 12) / 28.0)
			elif k < 56:
				q = best.q.copy()
			elif k < 84:
				q = _cos_blend(best.q, q_lift, (k - 56) / 28.0)
			else:
				q = _cos_blend(q_lift, q_grasp, (k - 84) / 12.0)
			q[5] = hold_g
			qs.append(q)

		# Verify no interpolated pose pushes brick below table
		min_bz = min((poser.at(q), poser.brick_min_z())[1] for q in qs)
		print(f"Bottom check trajectory min brick_z = {min_bz*1000:.2f} mm")

		r_ext = mujoco.Renderer(rmodel, 480, 640)
		r_ov = mujoco.Renderer(rmodel, 640, 960)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

		rbadr = rmodel.jnt_qposadr[mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_JOINT, "brick")]
		brick_body_id = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_BODY, "brick")
		r_cam, u_cam, f_cam = ext_cam.frame()
		cam_rot = np.column_stack([r_cam, u_cam, f_cam])

		out_path = OUT_DIR / "motion_bottom_check.mp4"
		last_bbox = (200, 140, 120, 120)
		with _Avc1Writer(out_path, 960, 640, 24.0) as vw:
			for q in qs:
				dd = poser.at(q)
				bpos = dd.xpos[cell.brick_body].copy()
				bquat = dd.xquat[cell.brick_body].copy()

				rdata.qpos[cell.qadr] = q
				rdata.qpos[rbadr : rbadr + 3] = bpos
				rdata.qpos[rbadr + 3 : rbadr + 7] = bquat
				mujoco.mj_forward(rmodel, rdata)

				r_ext.update_scene(rdata, camera="top", scene_option=opt)
				ext_rgb = r_ext.render().copy()
				bbox = _brick_bbox(cell, "top", None, dd)
				if bbox is not None:
					last_bbox = bbox
				pip_rgb = square_crop(ext_rgb, last_bbox, pad=0.65, size=220, clamp=True)

				r_ov.update_scene(rdata, camera="overview", scene_option=opt)
				_add_scene_box(r_ov.scene, ext_pos - 0.022 * f_cam, cam_rot, (0.022, 0.016, 0.018), (0.14, 0.17, 0.22, 1.0))
				_add_scene_capsule(r_ov.scene, ext_pos - 0.005 * f_cam, ext_pos + 0.018 * f_cam, 0.012, (0.10, 0.78, 0.92, 1.0))

				brot = rdata.xmat[brick_body_id].reshape(3, 3)
				bot_center = bpos + brot @ np.array([0.0, 0.0, -DUPLO_2X2[2] / 2.0])
				_add_scene_capsule(r_ov.scene, ext_pos + 0.018 * f_cam, bot_center, 0.0015, (0.12, 0.88, 0.98, 0.95))
				for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
					corner = bpos + brot @ np.array([sx * DUPLO_2X2[0] / 2.0, sy * DUPLO_2X2[1] / 2.0, -DUPLO_2X2[2] / 2.0])
					_add_scene_capsule(r_ov.scene, ext_pos + 0.018 * f_cam, corner, 0.0008, (0.12, 0.84, 0.96, 0.55))

				rgb_ov = r_ov.render().copy()
				_draw_legend_badge(
					rgb_ov,
					[
						((30, 214, 245), f"External 45deg Cam (1.2x reach = {1.2*reach:.3f} m)"),
						((250, 178, 32), f"Bottom Face 5 Peak ({best.faces_px[5]} px)"),
					],
					x=20,
					y=24,
				)
				_composite_pip_card(rgb_ov, pip_rgb, "External Cam View (Face 5)", 960 - 240 - 18, 640 - 260 - 18, 240)
				vw.write_rgb(rgb_ov)

		_verify_mp4(out_path, 96)
	finally:
		cell.close()


def _draw_dashed_circle_rgb(
	img: np.ndarray,
	center: tuple[float, float],
	radius_px: float,
	color_rgb: tuple[int, int, int],
	thickness: int = 4,
	n_dashes: int = 36,
) -> None:
	"""Draw a crisp anti-aliased dashed circle in RGB space."""
	cx, cy = center
	for k in range(n_dashes):
		a0 = 2.0 * math.pi * k / n_dashes
		a1 = 2.0 * math.pi * (k + 0.58) / n_dashes
		pts = np.array(
			[
				[
					int(round(cx + radius_px * math.cos(a))),
					int(round(cy + radius_px * math.sin(a))),
				]
				for a in np.linspace(a0, a1, 10)
			],
			dtype=np.int32,
		)
		cv2.polylines(img, [pts], False, color_rgb, thickness, cv2.LINE_AA)


def render_decision_map_bowls() -> None:
	"""4. decision_map_bowls.png (1080x760): light-editorial plot with dashed green/pink bowls."""
	import bench_physics_expert as bpe

	summary = json.loads((ROOT / "results" / "scan-zone" / "summary.json").read_text(encoding="utf-8"))
	layout_seed = int(summary["config"]["layout_seed"])
	rows = [
		json.loads(line)
		for line in (ROOT / "results" / "scan-zone" / "positions.jsonl").read_text(encoding="utf-8").splitlines()
		if line.strip()
	]

	lay = bpe.sample_layouts(1, layout_seed, bpe.load_top_camera())[0]
	cell = Cell(lay, SO101_MJCF_DIR, physics=load_physics_spec(), assisted_grasp=False, face_probes=True)
	try:
		mujoco.mj_forward(cell.model, cell.data)
		jid = mujoco.mj_name2id(cell.model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan")
		pan_xy = cell.data.xanchor[jid, :2].copy()
	finally:
		cell.close()

	green_xy = tuple(float(v) for v in lay.green)
	pink_xy = tuple(float(v) for v in lay.pink)
	print(f"Scan-zone seed={layout_seed}: green={green_xy}, pink={pink_xy}, BOWL_R={BOWL_R}, pan={pan_xy.tolist()}")

	by_xy: dict[tuple[float, float], list[dict]] = defaultdict(list)
	for r in rows:
		by_xy[(r["radius"], r["azimuth_deg"])].append(r)

	grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
	for grp in by_xy.values():
		x, y = float(grp[0]["xy"][0]), float(grp[0]["xy"][1])
		if any(r["over_bowl"] for r in grp):
			grouped["over_bowl"].append((x, y))
		elif all(r["scan_vertical"] for r in grp):
			grouped["scan_vertical"].append((x, y))
		elif all(r["scan_any"] for r in grp):
			grouped["scan_outside"].append((x, y))
		elif all(r["graspable"] for r in grp):
			grouped["relocate"].append((x, y))
		else:
			grouped["unreachable"].append((x, y))

	# 2x supersampled canvas (2160 x 1520) -> downsample to 1080 x 760
	W, H = 2160, 1520
	canvas = np.full((H, W, 3), (247, 246, 242), dtype=np.uint8)

	# World extent matching data [-0.01..0.52] x [-0.51..0.51] with equal aspect ratio
	x_min, x_max = -0.02, 0.54
	y_min, y_max = -0.52, 0.52
	# Keep equal meters-per-pixel scale!
	px_per_m = 1180.0 / (y_max - y_min)  # ~1134.6 px/m
	plot_w = int(round((x_max - x_min) * px_per_m))  # ~635 px
	plot_h = int(round((y_max - y_min) * px_per_m))  # 1180 px
	px0 = 560
	py0 = 220

	def w2p(wx: float, wy: float) -> tuple[int, int]:
		return int(round(px0 + (wx - x_min) * px_per_m)), int(round(py0 + (y_max - wy) * px_per_m))

	# Plot background & subtle grid
	cv2.rectangle(canvas, (px0, py0), (px0 + plot_w, py0 + plot_h), (255, 255, 255), -1)

	# Soft translucent bowl interior fill inside plot before grid/points
	overlay = canvas.copy()
	gx_px, gy_px = w2p(*green_xy)
	pkx_px, pky_px = w2p(*pink_xy)
	bowl_r_px = int(round(BOWL_R * px_per_m))
	cv2.circle(overlay, (gx_px, gy_px), bowl_r_px, (220, 248, 228), -1, cv2.LINE_AA)
	cv2.circle(overlay, (pkx_px, pky_px), bowl_r_px, (252, 228, 240), -1, cv2.LINE_AA)
	# Clip overlay strictly to plot rect
	canvas[py0 : py0 + plot_h, px0 : px0 + plot_w] = cv2.addWeighted(
		overlay[py0 : py0 + plot_h, px0 : px0 + plot_w],
		0.55,
		canvas[py0 : py0 + plot_h, px0 : px0 + plot_w],
		0.45,
		0.0,
	)

	# Grid lines
	for xv in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
		tx, _ = w2p(xv, 0.0)
		cv2.line(canvas, (tx, py0), (tx, py0 + plot_h), (229, 231, 235), 2)
		cv2.line(canvas, (tx, py0 + plot_h), (tx, py0 + plot_h + 10), (31, 41, 55), 3)
		lbl = f"{xv:.1f}"
		tw = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0][0]
		cv2.putText(canvas, lbl, (tx - tw // 2, py0 + plot_h + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (31, 41, 55), 2, cv2.LINE_AA)

	for yv in (-0.4, -0.2, 0.0, 0.2, 0.4):
		_, ty = w2p(0.0, yv)
		cv2.line(canvas, (px0, ty), (px0 + plot_w, ty), (229, 231, 235), 2)
		cv2.line(canvas, (px0 - 10, ty), (px0, ty), (31, 41, 55), 3)
		lbl = f"{yv:.1f}"
		tw, th = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0]
		cv2.putText(canvas, lbl, (px0 - tw - 18, ty + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (31, 41, 55), 2, cv2.LINE_AA)

	# Dashed Green & Pink Bowl boundaries (R = 100mm)
	_draw_dashed_circle_rgb(canvas, (gx_px, gy_px), bowl_r_px, (22, 163, 74), thickness=5, n_dashes=32)
	_draw_dashed_circle_rgb(canvas, (pkx_px, pky_px), bowl_r_px, (219, 39, 119), thickness=5, n_dashes=32)

	# Plot points in crisp order
	palette = [
		("unreachable", (220, 38, 38), False),
		("relocate", (249, 115, 22), False),
		("scan_outside", (180, 178, 28), False),
		("scan_vertical", (34, 154, 62), False),
		("over_bowl", (255, 255, 255), True),
	]
	for key, col, is_hollow in palette:
		for x, y in grouped[key]:
			px, py = w2p(x, y)
			if is_hollow:
				cv2.circle(canvas, (px, py), 11, (255, 255, 255), -1, cv2.LINE_AA)
				cv2.circle(canvas, (px, py), 11, (24, 24, 27), 3, cv2.LINE_AA)
			else:
				cv2.circle(canvas, (px, py), 11, col, -1, cv2.LINE_AA)

	# Robot base pan axis triangle
	bx_px, by_px = w2p(float(pan_xy[0]), float(pan_xy[1]))
	tri = np.array([[bx_px, by_px - 22], [bx_px - 20, by_px + 16], [bx_px + 20, by_px + 16]], dtype=np.int32)
	cv2.fillPoly(canvas, [tri], (17, 24, 39), cv2.LINE_AA)

	# Clean crisp plot border drawn on top
	cv2.rectangle(canvas, (px0, py0), (px0 + plot_w, py0 + plot_h), (31, 41, 55), 3)

	# Axis labels & Title
	title_1 = "Pre-grasp inspection: what to do at each brick position"
	title_2 = "(worst case over brick yaws, with 100mm sorting bowl footprints)"
	t1_w = cv2.getTextSize(title_1, cv2.FONT_HERSHEY_SIMPLEX, 1.35, 3)[0][0]
	t2_w = cv2.getTextSize(title_2, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2)[0][0]
	cv2.putText(canvas, title_1, ((W - t1_w) // 2, 84), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (17, 24, 39), 3, cv2.LINE_AA)
	cv2.putText(canvas, title_2, ((W - t2_w) // 2, 144), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (75, 85, 99), 2, cv2.LINE_AA)

	xlbl = "x (m)"
	xw = cv2.getTextSize(xlbl, cv2.FONT_HERSHEY_SIMPLEX, 0.98, 2)[0][0]
	cv2.putText(canvas, xlbl, (px0 + (plot_w - xw) // 2, py0 + plot_h + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.98, (17, 24, 39), 2, cv2.LINE_AA)

	# Vertical y (m) label rotated 90 deg CCW (wide buffer so ')' is never clipped)
	ytmp = np.full((80, 240, 3), (247, 246, 242), dtype=np.uint8)
	ytxt = "y (m)"
	(ytw, yth), _ = cv2.getTextSize(ytxt, cv2.FONT_HERSHEY_SIMPLEX, 0.98, 2)
	cv2.putText(ytmp, ytxt, ((240 - ytw) // 2, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.98, (17, 24, 39), 2, cv2.LINE_AA)
	ytmp_rot = cv2.rotate(ytmp, cv2.ROTATE_90_COUNTERCLOCKWISE)
	yl_x0 = px0 - 185
	yl_y0 = py0 + (plot_h - ytmp_rot.shape[0]) // 2
	canvas[yl_y0 : yl_y0 + ytmp_rot.shape[0], yl_x0 : yl_x0 + ytmp_rot.shape[1]] = ytmp_rot

	# Right-side clean legend card
	lx0 = px0 + plot_w + 56
	ly0 = py0 + 18
	lw, lh = 650, 560
	cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (255, 255, 255), -1)
	cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (203, 213, 225), 2)

	items = [
		("dot", (34, 154, 62), f"scan_vertical ({len(grouped['scan_vertical'])})"),
		("dot", (180, 178, 28), f"scan_outside ({len(grouped['scan_outside'])})"),
		("dot", (249, 115, 22), f"relocate ({len(grouped['relocate'])})"),
		("dot", (220, 38, 38), f"unreachable ({len(grouped['unreachable'])})"),
		("hollow", (24, 24, 27), f"over a bowl ({len(grouped['over_bowl'])})"),
		("tri", (17, 24, 39), "robot base (pan axis)"),
		("dash_green", (22, 163, 74), "Green / Pass Bowl (R=100mm)"),
		("dash_pink", (219, 39, 119), "Pink / Defect Bowl (R=100mm)"),
	]
	for idx, (kind, col, text) in enumerate(items):
		iy = ly0 + 54 + idx * 62
		icx = lx0 + 48
		if kind == "dot":
			cv2.circle(canvas, (icx, iy - 6), 12, col, -1, cv2.LINE_AA)
		elif kind == "hollow":
			cv2.circle(canvas, (icx, iy - 6), 12, (255, 255, 255), -1, cv2.LINE_AA)
			cv2.circle(canvas, (icx, iy - 6), 12, col, 3, cv2.LINE_AA)
		elif kind == "tri":
			tpts = np.array([[icx, iy - 22], [icx - 15, iy + 8], [icx + 15, iy + 8]], dtype=np.int32)
			cv2.fillPoly(canvas, [tpts], col, cv2.LINE_AA)
		elif kind.startswith("dash_"):
			for dx in (-22, -4, 14):
				cv2.line(canvas, (icx + dx, iy - 6), (icx + dx + 12, iy - 6), col, 5, cv2.LINE_AA)
		cv2.putText(canvas, text, (lx0 + 92, iy + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (17, 24, 39), 2, cv2.LINE_AA)

	# Bowl coordinate caption footer inside right panel below legend
	fy = ly0 + lh + 60
	cv2.putText(
		canvas,
		f"Layout seed {layout_seed} (BOWL_R = 0.100 m):",
		(lx0, fy),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.80,
		(75, 85, 99),
		2,
		cv2.LINE_AA,
	)
	cv2.putText(
		canvas,
		f"Green: ({green_xy[0]:.3f}, {green_xy[1]:.3f}) m",
		(lx0, fy + 44),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.78,
		(22, 163, 74),
		2,
		cv2.LINE_AA,
	)
	cv2.putText(
		canvas,
		f"Pink:  ({pink_xy[0]:.3f}, +{pink_xy[1]:.3f}) m",
		(lx0, fy + 86),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.78,
		(219, 39, 119),
		2,
		cv2.LINE_AA,
	)

	out_img = cv2.resize(canvas, (1080, 760), interpolation=cv2.INTER_AREA)
	out_path = OUT_DIR / "decision_map_bowls.png"
	if not cv2.imwrite(str(out_path), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)):
		raise OSError(f"Failed to write {out_path}")
	print(f"Saved {out_path} ({out_img.shape[1]}x{out_img.shape[0]}, {out_path.stat().st_size} bytes)")


def main() -> None:
	OUT_DIR.mkdir(parents=True, exist_ok=True)
	render_motion_orbit_direct_mp4()
	render_motion_orbit_eccentric_mp4()
	render_motion_bottom_check_mp4()
	render_decision_map_bowls()


if __name__ == "__main__":
	main()
