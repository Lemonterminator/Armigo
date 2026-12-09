"""Run real Eye-to-Hand ArUco calibration and render 3D MuJoCo animation, poster, and extrinsics JSON.

Outputs under ``showcase/media/``:
  1. stage2_handeye_calib.json (real solved extrinsics, R, t, Euler RPY, reprojection & truth errors)
  2. stage2_handeye_calib.mp4  (960x640, 24 fps, 252 frames = 10.5 s, H.264 avc1 via CAP_MSMF)
  3. stage2_handeye_calib.png  (960x640 mid-calibration poster with detected ArUco overlay)
"""

from __future__ import annotations

import json
import math
import os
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

import bench_physics_expert as bp

from digital_twin_armigo.core.constants import HANDOFF_Q, SO101_MJCF_DIR, TOP_FULL
from digital_twin_armigo.mujoco_cell import handeye as he
from digital_twin_armigo.mujoco_cell.handeye_rig import CalibrationCfg, Rig
from digital_twin_armigo.mujoco_cell.scene import scene_xml
from digital_twin_armigo.core.physics import load_physics_spec

OUT_DIR = ROOT / "showcase" / "media"


def _rot_to_rpy_deg(r: np.ndarray) -> tuple[float, float, float]:
	"""Convert 3x3 rotation matrix to extrinsic XYZ (roll, pitch, yaw) degrees."""
	sy = math.sqrt(float(r[0, 0] ** 2 + r[1, 0] ** 2))
	if sy > 1e-6:
		roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
		pitch = math.atan2(float(-r[2, 0]), sy)
		yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
	else:
		roll = math.atan2(float(-r[1, 2]), float(r[1, 1]))
		pitch = math.atan2(float(-r[2, 0]), sy)
		yaw = 0.0
	return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _select_8_waypoints(poses: list[tuple]) -> list[np.ndarray]:
	"""Pick 8 spatially diverse arm poses (preferring 4-marker visibility) and order for smooth travel."""
	scored = []
	for q, obj, img, _ in poses:
		n_markers = len(obj) // 4
		scored.append((n_markers, q))
	pool = [q for n, q in scored if n == 4]
	if len(pool) < 8:
		pool = [q for _, q in scored]

	# Greedy farthest-point sampling from pose closest to HANDOFF_Q
	q_ref = np.array(HANDOFF_Q, dtype=np.float64)
	chosen = [min(pool, key=lambda q: float(np.linalg.norm(q - q_ref)))]
	while len(chosen) < 8:
		nxt = max(pool, key=lambda q: min(float(np.linalg.norm(q - c)) for c in chosen))
		chosen.append(nxt)

	# Nearest-neighbor TSP order starting from the first waypoint
	ordered = [chosen.pop(0)]
	while chosen:
		cur = ordered[-1]
		idx = min(range(len(chosen)), key=lambda i: float(np.linalg.norm(chosen[i] - cur)))
		ordered.append(chosen.pop(idx))
	return ordered


def _cos_blend(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
	w = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, t))))
	return (1.0 - w) * q0 + w * q1


def _add_scene_capsule(scene, p0: np.ndarray, p1: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
	if scene.ngeom >= scene.maxgeom:
		return
	p0 = np.asarray(p0, dtype=np.float64)
	p1 = np.asarray(p1, dtype=np.float64)
	if np.linalg.norm(p1 - p0) < 1e-6:
		return
	g = scene.geoms[scene.ngeom]
	mujoco.mjv_initGeom(
		g,
		mujoco.mjtGeom.mjGEOM_CAPSULE,
		np.zeros(3, dtype=np.float64),
		np.zeros(3, dtype=np.float64),
		np.eye(3, dtype=np.float64).ravel(),
		np.asarray(rgba, dtype=np.float32),
	)
	mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(radius), p0, p1)
	scene.ngeom += 1


def _add_scene_box(
	scene, pos: np.ndarray, mat3: np.ndarray, half_size: tuple[float, float, float], rgba: tuple[float, float, float, float]
) -> None:
	if scene.ngeom >= scene.maxgeom:
		return
	g = scene.geoms[scene.ngeom]
	mujoco.mjv_initGeom(
		g,
		mujoco.mjtGeom.mjGEOM_BOX,
		np.asarray(half_size, dtype=np.float64),
		np.asarray(pos, dtype=np.float64),
		np.asarray(mat3, dtype=np.float64).ravel(),
		np.asarray(rgba, dtype=np.float32),
	)
	scene.ngeom += 1


def _draw_top_cam_frustum(scene, truth_tf: np.ndarray, card_center: np.ndarray) -> None:
	"""Draw floating top-camera housing + cyan wireframe frustum + amber optical axis line."""
	cam_pos = truth_tf[:3, 3]
	cam_rot = truth_tf[:3, :3]  # OpenCV convention: +X right, +Y down, +Z forward
	z_fwd = cam_rot[:, 2]
	x_right = cam_rot[:, 0]
	y_down = cam_rot[:, 1]

	# Camera housing + lens barrel
	_add_scene_box(scene, cam_pos - 0.020 * z_fwd, cam_rot, (0.024, 0.017, 0.018), (0.12, 0.15, 0.21, 1.0))
	_add_scene_capsule(scene, cam_pos - 0.004 * z_fwd, cam_pos + 0.018 * z_fwd, 0.012, (0.14, 0.80, 0.92, 1.0))

	# Compact wireframe frustum pyramid extending 0.24 m along optical axis
	dist = 0.24
	half_w = dist * (TOP_FULL[0] / 2.0) / 612.47
	half_h = dist * (TOP_FULL[1] / 2.0) / 612.47
	fc = cam_pos + dist * z_fwd
	corners = [
		fc - half_w * x_right - half_h * y_down,
		fc + half_w * x_right - half_h * y_down,
		fc + half_w * x_right + half_h * y_down,
		fc - half_w * x_right + half_h * y_down,
	]
	for k in range(4):
		_add_scene_capsule(scene, cam_pos, corners[k], 0.0014, (0.15, 0.86, 0.96, 0.90))
		_add_scene_capsule(scene, corners[k], corners[(k + 1) % 4], 0.0013, (0.15, 0.86, 0.96, 0.85))

	# Subtle amber optical axis ray toward the card / workspace
	_add_scene_capsule(scene, cam_pos + 0.018 * z_fwd, card_center, 0.0009, (0.98, 0.70, 0.14, 0.75))


def _load_clean_render_model(layout, spec) -> mujoco.MjModel:
	"""Build moire-free studio scene with calib_card mocap body and clean finite table."""
	he.write_card_texture(SO101_MJCF_DIR)
	xml = scene_xml(layout, use_visual_meshes=True, physics=spec, face_probes=False, extra_xml=he.card_xml())
	xml = xml.replace('<global offwidth="640" offheight="480"/>', '<global offwidth="1280" offheight="720"/>')
	xml = xml.replace('<quality shadowsize="1024"/>', '<quality shadowsize="4096"/>')
	xml = xml.replace(
		'<geom name="table" type="plane" size="3 3 0.05" material="table"/>',
		'<geom name="table" type="box" size="1.2 1.2 0.02" pos="0.25 0 -0.02" rgba="0.80 0.82 0.85 1"/>',
	)
	xml = xml.replace(
		'rgb1="0.75 0.75 0.78" rgb2="0.45 0.45 0.5"',
		'rgb1="0.92 0.93 0.96" rgb2="0.80 0.82 0.86"',
	)
	tmp = SO101_MJCF_DIR / f"_showcase_handeye_tmp_{os.getpid()}.xml"
	tmp.write_text(xml, encoding="utf-8")
	try:
		return mujoco.MjModel.from_xml_path(str(tmp))
	finally:
		tmp.unlink(missing_ok=True)


def _draw_top_left_hud(
	img: np.ndarray,
	samples_done: int,
	total_samples: int,
	status_text: str,
	converged: bool = False,
) -> None:
	x, y, w, h = 18, 18, 356, 102
	overlay = img.copy()
	cv2.rectangle(overlay, (x, y), (x + w, y + h), (17, 19, 23), -1)
	img[:] = cv2.addWeighted(overlay, 0.86, img, 0.14, 0.0)
	border_col = (73, 179, 108) if converged else (62, 68, 82)
	cv2.rectangle(img, (x, y), (x + w, y + h), border_col, 1)

	cv2.putText(img, "Eye-to-Hand Calibration (40 Poses)", (x + 14, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (242, 241, 236), 1, cv2.LINE_AA)
	cv2.putText(img, "Park-Martin Init + LM Refinement", (x + 14, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 170, 182), 1, cv2.LINE_AA)

	# Progress bar + count
	bx0, by0, bw, bh = x + 14, y + 62, 206, 12
	cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (38, 42, 52), -1)
	fill_w = int(round(bw * min(1.0, samples_done / max(1, total_samples))))
	if fill_w > 0:
		bar_col = (73, 179, 108) if converged else (69, 196, 214)
		cv2.rectangle(img, (bx0, by0), (bx0 + fill_w, by0 + bh), bar_col, -1)
	cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (66, 72, 86), 1)
	cv2.putText(img, f"Samples: {samples_done:2d} / {total_samples}", (bx0 + bw + 12, by0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (242, 241, 236), 1, cv2.LINE_AA)
	cv2.putText(img, status_text, (x + 14, y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (73, 179, 108) if converged else (69, 196, 214), 1, cv2.LINE_AA)


def _draw_top_right_pip(
	img: np.ndarray,
	top_rgb: np.ndarray,
	markers: dict[int, np.ndarray],
	flash: bool,
) -> None:
	annotated = top_rgb.copy()
	# Draw emerald outlines & IDs for detected card markers (20..23)
	for mid in he.CARD_IDS:
		if mid in markers:
			pts = np.round(markers[mid]).astype(np.int32).reshape(-1, 1, 2)
			cv2.polylines(annotated, [pts], True, (34, 215, 105), 3, cv2.LINE_AA)
			tl = pts[0, 0]
			cv2.putText(annotated, str(mid), (int(tl[0]), max(18, int(tl[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (34, 215, 105), 2, cv2.LINE_AA)

	pw, inner_w, inner_h = 292, 280, 210
	ph = 26 + inner_h + 6
	x0, y0 = img.shape[1] - pw - 18, 18
	pip = cv2.resize(annotated, (inner_w, inner_h), interpolation=cv2.INTER_AREA)

	card = np.full((ph, pw, 3), (17, 19, 23), dtype=np.uint8)
	card[26 : 26 + inner_h, 6 : 6 + inner_w] = pip
	border_col = (69, 224, 240) if flash else (62, 68, 82)
	cv2.rectangle(card, (0, 0), (pw - 1, ph - 1), border_col, 2 if flash else 1)
	n_seen = sum(1 for mid in he.CARD_IDS if mid in markers)
	cv2.putText(card, f"Top Camera | ArUco 2x2 ({n_seen}/4)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (242, 241, 236), 1, cv2.LINE_AA)
	if flash:
		cv2.circle(card, (pw - 16, 13), 5, (69, 224, 240), -1, cv2.LINE_AA)
	img[y0 : y0 + ph, x0 : x0 + pw] = card


def _draw_extrinsics_card(
	img: np.ndarray,
	est: np.ndarray,
	rpy_deg: tuple[float, float, float],
	pos_err_mm: float,
	rot_err_deg: float,
	rms_px: float,
	lm_iters: int,
	alpha: float,
) -> None:
	if alpha <= 0.01:
		return
	cw, ch = 486, 294
	cx0 = 18
	cy0 = img.shape[0] - ch - 18

	overlay = img.copy()
	cv2.rectangle(overlay, (cx0, cy0), (cx0 + cw, cy0 + ch), (17, 19, 23), -1)
	blend_a = 0.90 * alpha
	img[:] = cv2.addWeighted(overlay, blend_a, img, 1.0 - blend_a, 0.0)

	# Draw crisp text & borders onto a clean layer and blend for smooth fade-in
	fg = img.copy()
	cv2.rectangle(fg, (cx0, cy0), (cx0 + cw, cy0 + ch), (69, 196, 214), 2)
	cv2.rectangle(fg, (cx0, cy0), (cx0 + cw, cy0 + 36), (24, 28, 35), -1)
	cv2.line(fg, (cx0, cy0 + 36), (cx0 + cw, cy0 + 36), (48, 56, 70), 1)
	cv2.putText(fg, "CAMERA EXTRINSICS CALIBRATED [CONVERGED]", (cx0 + 14, cy0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (73, 215, 132), 1, cv2.LINE_AA)

	cv2.putText(fg, "4x4 Transform  T (base <- cam):", (cx0 + 16, cy0 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (69, 196, 214), 1, cv2.LINE_AA)
	for r in range(4):
		row_str = f"[ {est[r, 0]:7.4f}  {est[r, 1]:7.4f}  {est[r, 2]:7.4f} | {est[r, 3]:7.4f} ]"
		cv2.putText(fg, row_str, (cx0 + 22, cy0 + 85 + r * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (242, 241, 236), 1, cv2.LINE_AA)

	cv2.line(fg, (cx0 + 16, cy0 + 180), (cx0 + cw - 16, cy0 + 180), (48, 56, 70), 1)

	tx, ty, tz = est[:3, 3] * 1000.0
	roll, pitch, yaw = rpy_deg
	cv2.putText(
		fg,
		f"Translation (mm): X={tx:6.1f}  Y={ty:6.1f}  Z={tz:6.1f}",
		(cx0 + 16, cy0 + 204),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.44,
		(242, 241, 236),
		1,
		cv2.LINE_AA,
	)
	cv2.putText(
		fg,
		f"Rotation (deg):   R={roll:6.2f}  P={pitch:6.2f}  Y={yaw:6.2f}",
		(cx0 + 16, cy0 + 228),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.44,
		(242, 241, 236),
		1,
		cv2.LINE_AA,
	)
	cv2.putText(
		fg,
		f"Vs Truth: Pos Err = {pos_err_mm:.2f} mm | Rot Err = {rot_err_deg:.2f} deg",
		(cx0 + 16, cy0 + 254),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.44,
		(73, 215, 132),
		1,
		cv2.LINE_AA,
	)
	cv2.putText(
		fg,
		f"Reproj RMS = {rms_px:.2f} px | Poses = 40 | LM Iters = {lm_iters}",
		(cx0 + 16, cy0 + 278),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.42,
		(165, 170, 182),
		1,
		cv2.LINE_AA,
	)
	img[:] = cv2.addWeighted(fg, alpha, img, 1.0 - alpha, 0.0)


def _verify_mp4(path: Path, expected_frames: int) -> tuple[int, int, int, float]:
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
	return w, h, n, fps


def main() -> int:
	OUT_DIR.mkdir(parents=True, exist_ok=True)
	seed = 7
	cfg = CalibrationCfg(poses=40, spread=2.0, pixel_noise=2.0, joint_noise_deg=0.1, joint_bias_deg=0.5, offsets=True)
	lay = bp.sample_layouts(1, seed, bp.load_top_camera())[0]

	# 1. Run REAL Eye-to-Hand calibration via Rig + handeye.calibrate
	rng = np.random.default_rng(seed + 20_000)
	rig = Rig(lay, seed)
	try:
		poses, tries = rig.collect(cfg.poses, rng, cfg.pixel_noise, cfg.spread)
		obs, bias = rig.observations(poses, rng, cfg.joint_noise_deg, cfg.joint_bias_deg)
		cal = he.calibrate(rig.k, obs, fk=rig.grip, offset_joints=he.OFFSET_JOINTS)
		est = he.inverse(rig.robot_from_world(bias[0])) @ cal.world_from_cam
		truth = rig.truth.copy()
		grip_from_card = rig.grip_from_card.copy()
	finally:
		rig.close()

	pos_err_mm = float(np.linalg.norm(est[:3, 3] - truth[:3, 3]) * 1000.0)
	rot_err_deg = float(he.rotation_error_deg(est, truth))
	rpy_deg = _rot_to_rpy_deg(est[:3, :3])
	t_m = est[:3, 3]
	t_mm = t_m * 1000.0

	calib_json = {
		"seed": seed,
		"poses_used": len(poses),
		"tries": tries,
		"reproj_px": round(float(cal.rms_px), 4),
		"iterations": int(cal.iterations),
		"pos_err_mm": round(pos_err_mm, 3),
		"rot_err_deg": round(rot_err_deg, 4),
		"T_base_from_cam": np.round(est, 6).tolist(),
		"R": np.round(est[:3, :3], 6).tolist(),
		"t_m": np.round(t_m, 6).tolist(),
		"t_mm": np.round(t_mm, 3).tolist(),
		"rpy_deg": [round(float(v), 4) for v in rpy_deg],
		"bias_deg": np.degrees(bias).round(4).tolist(),
		"joint_offsets_deg": np.degrees(cal.joint_offsets).round(4).tolist(),
		"camera_truth": {
			"T_base_from_cam": np.round(truth, 6).tolist(),
			"x_m": round(float(lay.top.x), 6),
			"y_m": round(float(lay.top.y), 6),
			"height_m": round(float(lay.top.height), 6),
			"yaw_deg": round(float(lay.top.yaw_deg), 4),
			"tilt_deg": round(float(lay.top.tilt_deg), 4),
			"roll_deg": round(float(lay.top.roll_deg), 4),
			"focal_px": round(float(lay.top.focal_px), 4),
		},
	}
	json_path = OUT_DIR / "stage2_handeye_calib.json"
	json_path.write_text(json.dumps(calib_json, indent=2), encoding="utf-8")

	# 2. Prepare 252-frame (10.5 s @ 24 fps) 3D animation trajectory
	waypoints = _select_8_waypoints(poses)
	q_handoff = np.array(HANDOFF_Q, dtype=np.float64)

	# Build Phase 1 (0..167, 8 * 21 frames: 17 move + 4 capture hold) & Phase 2 (168..251)
	frame_plan: list[tuple[np.ndarray, int, bool, str, float]] = []
	# Each entry: (q5, sample_count, flash, status_text, card_alpha)
	prev_q = waypoints[0]
	for w_idx, w_q in enumerate(waypoints):
		for m in range(17):
			q = _cos_blend(prev_q, w_q, m / 17.0)
			cnt = int(round(w_idx * 5 + 4 * (m / 17.0)))
			frame_plan.append((q, cnt, False, "Collecting ArUco 2x2 poses...", 0.0))
		cnt_done = (w_idx + 1) * 5
		for h in range(4):
			frame_plan.append((w_q.copy(), cnt_done, h < 3, f"Captured sample batch {w_idx + 1}/8", 0.0))
		prev_q = w_q

	# Phase 2 (168..251): ease to HANDOFF_Q over 20 frames, solve -> fade in extrinsics card over 12 frames, hold
	for k in range(84):
		if k < 20:
			q = _cos_blend(waypoints[-1], q_handoff, k / 19.0)
		else:
			q = q_handoff.copy()
		if k < 16:
			status = "Solving AX=XB + LM refinement..."
			conv = False
			alpha = 0.0
		elif k < 28:
			status = f"Converged in {cal.iterations} LM iters (RMS {cal.rms_px:.2f} px)"
			conv = True
			alpha = (k - 15) / 12.0
		else:
			status = f"Converged in {cal.iterations} LM iters (RMS {cal.rms_px:.2f} px)"
			conv = True
			alpha = 1.0
		frame_plan.append((q, 40, False, status, alpha))

	assert len(frame_plan) == 252

	# 3. Render 3D scene + live OpenCV ArUco PiP + HUD + extrinsics overlay
	spec = load_physics_spec()
	rmodel = _load_clean_render_model(lay, spec)
	rdata = mujoco.MjData(rmodel)
	r_ov = mujoco.Renderer(rmodel, 640, 960)
	r_top = mujoco.Renderer(rmodel, TOP_FULL[1], TOP_FULL[0])

	arm_jids = [mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
	qadr = np.array([rmodel.jnt_qposadr[j] for j in arm_jids], dtype=int)
	site_id = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_SITE, "jaw_tip")
	card_body = mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_BODY, "calib_card")
	mocap_id = int(rmodel.body_mocapid[card_body])

	# Clean 3/4 overview camera: keeps robot on left-center, top cam frustum in upper-center clear of HUD/PiP
	cam = mujoco.MjvCamera()
	cam.type = mujoco.mjtCamera.mjCAMERA_FREE
	cam.lookat[:] = (0.31, 0.04, 0.25)
	cam.distance = 1.12
	cam.azimuth = -82.0
	cam.elevation = -20.0
	opt = mujoco.MjvOption()
	opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

	mp4_path = OUT_DIR / "stage2_handeye_calib.mp4"
	png_path = OUT_DIR / "stage2_handeye_calib.png"
	writer = cv2.VideoWriter(str(mp4_path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), 24.0, (960, 640))
	if not writer.isOpened():
		raise RuntimeError(f"Failed to open cv2.VideoWriter(CAP_MSMF, avc1) for {mp4_path}")

	best_poster: tuple[int, np.ndarray] = (-1, np.zeros((640, 960, 3), dtype=np.uint8))
	try:
		for f_idx, (q5, cnt, flash, status_txt, card_alpha) in enumerate(frame_plan):
			rdata.qpos[qadr] = np.array([*q5, 0.6], dtype=np.float64)
			mujoco.mj_kinematics(rmodel, rdata)
			g_tf = he.transform(rdata.site_xmat[site_id].reshape(3, 3).copy(), rdata.site_xpos[site_id].copy())
			c_tf = g_tf @ grip_from_card
			rdata.mocap_pos[mocap_id] = c_tf[:3, 3]
			quat = np.zeros(4)
			mujoco.mju_mat2Quat(quat, c_tf[:3, :3].flatten())
			rdata.mocap_quat[mocap_id] = quat
			mujoco.mj_forward(rmodel, rdata)

			r_top.update_scene(rdata, camera="top", scene_option=opt)
			top_rgb = np.ascontiguousarray(r_top.render())
			markers = he.detect_markers(top_rgb)

			r_ov.update_scene(rdata, cam, scene_option=opt)
			_draw_top_cam_frustum(r_ov.scene, truth, c_tf[:3, 3])
			ov_rgb = np.ascontiguousarray(r_ov.render())

			_draw_top_left_hud(ov_rgb, cnt, 40, status_txt, converged=(card_alpha > 0.01))
			_draw_top_right_pip(ov_rgb, top_rgb, markers, flash)
			_draw_extrinsics_card(ov_rgb, est, rpy_deg, pos_err_mm, rot_err_deg, float(cal.rms_px), int(cal.iterations), card_alpha)

			writer.write(cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR))

			# Pick a clean mid-calibration poster frame with 4/4 markers detected
			if 55 <= f_idx <= 145 and flash:
				n_seen = sum(1 for mid in he.CARD_IDS if mid in markers)
				if n_seen > best_poster[0]:
					best_poster = (n_seen, ov_rgb.copy())
	finally:
		writer.release()

	if best_poster[0] < 0:
		raise RuntimeError("No candidate poster frame captured")
	if not cv2.imwrite(str(png_path), cv2.cvtColor(best_poster[1], cv2.COLOR_RGB2BGR)):
		raise OSError(f"Failed to write {png_path}")

	w, h, n_vid, fps_out = _verify_mp4(mp4_path, 252)
	print(
		json.dumps(
			{
				"mp4": {"path": str(mp4_path), "size": f"{w}x{h}", "frames": n_vid, "fps": fps_out, "bytes": mp4_path.stat().st_size},
				"poster": {"path": str(png_path), "markers_seen": best_poster[0], "bytes": png_path.stat().st_size},
				"json": {"path": str(json_path), "bytes": json_path.stat().st_size},
				"calib": {
					"poses_used": len(poses),
					"rms_px": round(float(cal.rms_px), 4),
					"iterations": int(cal.iterations),
					"pos_err_mm": round(pos_err_mm, 3),
					"rot_err_deg": round(rot_err_deg, 4),
					"t_mm": np.round(t_mm, 2).tolist(),
					"rpy_deg": [round(float(v), 2) for v in rpy_deg],
				},
			},
			indent=2,
		)
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
