"""Render the 8 Armigo Digital Twin defect-generation & inspection-motion PNGs via MuJoCo 4.0.1.

Outputs under ``showcase/media/``:
  Group A — Brick & Randomized cross_var Defect Renders:
    1. brick_normal_clean.png   (640x480)
    2. brick_defect_top.png     (640x480)
    3. brick_defect_side.png    (640x480)
    4. brick_defect_bottom.png  (640x480)
    5. defect_cross_var_grid.png (1280x640)
  Group B — Inspection Motion & 3D Trajectory Visualizations:
    6. motion_orbit_direct.png    (960x640)
    7. motion_orbit_eccentric.png (960x640)
    8. motion_bottom_check.png    (960x640)
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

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
	BRICK_COLOURS,
	CONFIG_DIR,
	DUPLO_2X2,
	DUPLO_2X3,
	DUPLO_2X4,
	REST_U,
	SIM_ASSETS_DIR,
	SO101_MJCF_DIR,
)
from digital_twin_armigo.core.crop import square_crop
from digital_twin_armigo.core.joints import normalized_to_rad
from digital_twin_armigo.mujoco_cell import Cell
from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics
from digital_twin_armigo.mujoco_cell.inspection_views import HeldBrickPoser, _brick_bbox
from digital_twin_armigo.mujoco_cell.layout import Layout
from digital_twin_armigo.mujoco_cell.orbit_scan import OrbitParams, _Poser, jaw_axis_xy, ring_point, top_face
from digital_twin_armigo.mujoco_cell.scene import PROBE_GROUP, _brick, _visual_mesh_assets, scene_xml
from digital_twin_armigo.mujoco_cell.table_relocation import max_tip_reach, plan_bottom_view, shoulder_anchor
from digital_twin_armigo.core.physics import load_physics_spec

OUT_DIR = ROOT / "showcase" / "media"


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
		raise OSError(f"Failed to write {path}")
	print(f"Saved {path} ({rgb.shape[1]}x{rgb.shape[0]}, {path.stat().st_size} bytes)")


def _camera_axes(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	fwd = target - eye
	fwd /= np.linalg.norm(fwd)
	right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
	if np.linalg.norm(right) < 1e-6:
		right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
	else:
		right /= np.linalg.norm(right)
	up_cam = np.cross(right, fwd)
	up_cam /= np.linalg.norm(up_cam)
	return right, up_cam, fwd


def _camera_mjcf(name: str, eye: np.ndarray, target: np.ndarray, fovy_deg: float) -> str:
	right, up_cam, _ = _camera_axes(eye, target)
	xy = " ".join(f"{v:.6f}" for v in (*right, *up_cam))
	pos = " ".join(f"{v:.6f}" for v in eye)
	return f'<camera name="{name}" pos="{pos}" xyaxes="{xy}" fovy="{fovy_deg:.4f}"/>'


def _load_mujoco_xml_next_to_so101(xml_str: str) -> mujoco.MjModel:
	tmp_path = SO101_MJCF_DIR / f"_showcase_defect_tmp_{os.getpid()}.xml"
	tmp_path.write_text(xml_str, encoding="utf-8")
	try:
		return mujoco.MjModel.from_xml_path(str(tmp_path))
	finally:
		tmp_path.unlink(missing_ok=True)


def _standalone_brick_render(
	*,
	brick_size: tuple[float, float, float],
	brick_rgb: tuple[float, float, float],
	defective: bool,
	defect_face: int,
	defect_seed: int,
	eye: tuple[float, float, float],
	target: tuple[float, float, float],
	fovy_deg: float = 36.0,
	width: int = 640,
	height: int = 480,
	brick_euler_rad: tuple[float, float, float] = (0.0, 0.0, 0.35),
	brick_pos_z: float | None = None,
	key_dir: tuple[float, float, float] = (0.25, -0.35, -1.0),
) -> np.ndarray:
	"""Render a single brick on a clean neutral studio table using scene.py's _brick builder."""
	layout = Layout(
		green=(0.0, 0.0),
		pink=(0.0, 0.0),
		brick_xy=(0.0, 0.0),
		brick_yaw_deg=math.degrees(brick_euler_rad[2]),
		defective=defective,
		brick_rgb=brick_rgb,
		brick_size=brick_size,
		defect_face=defect_face,
		defect_kind="cross_var",
		defect_seed=defect_seed,
	)
	brick_xml = _brick(layout, use_visual_mesh=True)
	if brick_pos_z is not None or brick_euler_rad[:2] != (0.0, 0.0):
		pz = brick_size[2] / 2.0 if brick_pos_z is None else brick_pos_z
		ex, ey, ez = brick_euler_rad
		# Replace pos/euler on the brick body cleanly
		start_idx = brick_xml.index(">") + 1
		brick_xml = (
			f'<body name="brick" pos="0 0 {pz:.5f}" euler="{ex:.5f} {ey:.5f} {ez:.5f}">'
			+ brick_xml[start_idx:]
		)
	else:
		# Set resting z without floating
		brick_xml = brick_xml.replace(
			f"0.0000 0.0000 {brick_size[2] / 2 + 0.0005:.4f}",
			f"0.0000 0.0000 {brick_size[2] / 2:.5f}",
		)

	cam_xml = _camera_mjcf("cam", np.array(eye, dtype=np.float64), np.array(target, dtype=np.float64), fovy_deg)
	ld = " ".join(f"{v:.3f}" for v in key_dir)
	xml = f"""<mujoco model="brick_studio">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <visual>
    <headlight diffuse="0.48 0.48 0.48" ambient="0.44 0.44 0.44" specular="0.08 0.08 0.08"/>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.91 0.92 0.95" rgb2="0.78 0.80 0.84" width="256" height="1536"/>
    {_visual_mesh_assets(SIM_ASSETS_DIR)}
  </asset>
  <worldbody>
    <light pos="0.15 -0.20 0.60" dir="{ld}" directional="true" diffuse="0.58 0.58 0.58" castshadow="true"/>
    <geom name="table" type="box" size="0.40 0.40 0.02" pos="0 0 -0.02" rgba="0.75 0.77 0.80 1"/>
    {brick_xml}
    {cam_xml}
  </worldbody>
</mujoco>"""
	model = mujoco.MjModel.from_xml_string(xml)
	data = mujoco.MjData(model)
	mujoco.mj_forward(model, data)

	renderer = mujoco.Renderer(model, height, width)
	opt = mujoco.MjvOption()
	# Group 5 (PROBE_GROUP) is hidden! Only groups 0, 1, 2 are visible.
	opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
	renderer.update_scene(data, camera="cam", scene_option=opt)
	return renderer.render().copy()


def render_group_a() -> None:
	"""Render 5 Group A brick & cross_var defect images."""
	# 1. brick_normal_clean.png (640x480)
	clean_eye = (0.056, -0.062, 0.056)
	clean_target = (0.0, 0.0, 0.011)
	rgb_clean = _standalone_brick_render(
		brick_size=DUPLO_2X2,
		brick_rgb=BRICK_COLOURS[0],
		defective=False,
		defect_face=4,
		defect_seed=7,
		eye=clean_eye,
		target=clean_target,
		fovy_deg=35.0,
		brick_euler_rad=(0.0, 0.0, 0.35),
	)
	_save_rgb(OUT_DIR / "brick_normal_clean.png", rgb_clean)

	# 2. brick_defect_top.png (640x480) — exact same framing as #1
	rgb_top = _standalone_brick_render(
		brick_size=DUPLO_2X2,
		brick_rgb=BRICK_COLOURS[0],
		defective=True,
		defect_face=4,
		defect_seed=14,
		eye=clean_eye,
		target=clean_target,
		fovy_deg=35.0,
		brick_euler_rad=(0.0, 0.0, 0.35),
	)
	_save_rgb(OUT_DIR / "brick_defect_top.png", rgb_top)

	# 3. brick_defect_side.png (640x480) — face 0 (+X) clearly facing camera
	rgb_side = _standalone_brick_render(
		brick_size=DUPLO_2X2,
		brick_rgb=BRICK_COLOURS[0],
		defective=True,
		defect_face=0,
		defect_seed=21,
		eye=(0.072, -0.044, 0.036),
		target=(0.0, 0.0, 0.010),
		fovy_deg=34.0,
		brick_euler_rad=(0.0, 0.0, -0.22),
		key_dir=(-0.45, 0.20, -1.0),
	)
	_save_rgb(OUT_DIR / "brick_defect_side.png", rgb_side)

	# 4. brick_defect_bottom.png (640x480) — flipped upside down (180 deg around X) resting on studs, revealing face 5
	# Face 5 (-Z in brick local) points +Z when rotated pi around X; stud height ~3.5 mm so center z = sz/2 + 0.0035
	rgb_bottom = _standalone_brick_render(
		brick_size=DUPLO_2X2,
		brick_rgb=BRICK_COLOURS[0],
		defective=True,
		defect_face=5,
		defect_seed=9,
		eye=(0.056, -0.062, 0.060),
		target=(0.0, 0.0, 0.013),
		fovy_deg=35.0,
		brick_euler_rad=(math.pi, 0.0, 0.35),
		brick_pos_z=DUPLO_2X2[2] / 2.0 + 0.0035,
	)
	_save_rgb(OUT_DIR / "brick_defect_bottom.png", rgb_bottom)

	# 5. defect_cross_var_grid.png (1280x640): 2x4 montage (each panel 320x320)
	panels_spec = [
		(DUPLO_2X2, "2x2", BRICK_COLOURS[0], 4, 3, "face 4 (top)", (0.054, -0.058, 0.056), (0, 0, 0.35), None),
		(DUPLO_2X3, "2x3", BRICK_COLOURS[1], 4, 17, "face 4 (top)", (0.068, -0.066, 0.064), (0, 0, 0.30), None),
		(DUPLO_2X4, "2x4", BRICK_COLOURS[2], 4, 28, "face 4 (top)", (0.082, -0.072, 0.072), (0, 0, 0.25), None),
		(DUPLO_2X2, "2x2", BRICK_COLOURS[4], 0, 11, "face 0 (+X)", (0.072, -0.042, 0.036), (0, 0, -0.20), None),
		(DUPLO_2X4, "2x4", BRICK_COLOURS[3], 2, 42, "face 2 (+Y)", (0.058, 0.100, 0.050), (0, 0, -0.15), None),
		(DUPLO_2X3, "2x3", BRICK_COLOURS[0], 1, 55, "face 1 (-X)", (-0.078, -0.046, 0.040), (0, 0, 0.20), None),
		(DUPLO_2X2, "2x2", BRICK_COLOURS[2], 5, 63, "face 5 (bot)", (0.056, -0.060, 0.060), (math.pi, 0, 0.40), DUPLO_2X2[2] / 2.0 + 0.0035),
		(DUPLO_2X4, "2x4", BRICK_COLOURS[1], 5, 77, "face 5 (bot)", (0.080, -0.074, 0.074), (math.pi, 0, 0.25), DUPLO_2X4[2] / 2.0 + 0.0035),
	]
	grid = np.zeros((640, 1280, 3), dtype=np.uint8)
	for idx, (bsize, slabel, brgb, face, seed, flabel, eye, euler_r, pz) in enumerate(panels_spec):
		# Adjust key light direction when viewing -X or +Y faces so the face is well lit
		kdir = (0.25, -0.35, -1.0)
		if face == 1:
			kdir = (0.55, 0.25, -1.0)
		elif face == 2:
			kdir = (-0.20, -0.55, -1.0)
		elif face == 0:
			kdir = (-0.50, 0.25, -1.0)
		panel = _standalone_brick_render(
			brick_size=bsize,
			brick_rgb=brgb,
			defective=True,
			defect_face=face,
			defect_seed=seed,
			eye=eye,
			target=(0.0, 0.0, 0.011),
			fovy_deg=35.0,
			width=320,
			height=320,
			brick_euler_rad=euler_r,
			brick_pos_z=pz,
			key_dir=kdir,
		)
		# Add clean dark header strip on panel
		cv2.rectangle(panel, (0, 0), (320, 28), (21, 23, 28), -1)
		cv2.putText(
			panel,
			f"seed={seed} | {slabel} | {flabel}",
			(10, 19),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.45,
			(242, 241, 236),
			1,
			cv2.LINE_AA,
		)
		cv2.rectangle(panel, (0, 0), (319, 319), (46, 50, 58), 1)
		r, c = divmod(idx, 4)
		grid[r * 320 : (r + 1) * 320, c * 320 : (c + 1) * 320] = panel
	_save_rgb(OUT_DIR / "defect_cross_var_grid.png", grid)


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


def _add_scene_sphere(scene, pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
	if scene.ngeom >= scene.maxgeom:
		return
	g = scene.geoms[scene.ngeom]
	mujoco.mjv_initGeom(
		g,
		mujoco.mjtGeom.mjGEOM_SPHERE,
		np.array([float(radius), 0.0, 0.0], dtype=np.float64),
		np.asarray(pos, dtype=np.float64),
		np.eye(3, dtype=np.float64).ravel(),
		np.asarray(rgba, dtype=np.float32),
	)
	scene.ngeom += 1


def _add_scene_box(scene, pos: np.ndarray, mat3: np.ndarray, half_size: tuple[float, float, float], rgba: tuple[float, float, float, float]) -> None:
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


def _build_showcase_cell(
	*,
	brick_xy: tuple[float, float],
	brick_size: tuple[float, float, float],
	brick_yaw_deg: float,
	defective: bool,
	defect_face: int,
	defect_seed: int,
	extra_cams_xml: str,
	top_cam_pose: CameraPose | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, Cell]:
	"""Build a Cell with clean studio table (no infinite-plane moire) and bowls tucked behind the base."""
	top_cfg = json.loads((CONFIG_DIR / "top_camera_joint.json").read_text(encoding="utf-8"))["camera"]
	top_pose = top_cam_pose or CameraPose(**top_cfg)
	layout = Layout(
		green=(2.50, 2.50),
		pink=(2.50, -2.50),
		brick_xy=brick_xy,
		brick_yaw_deg=brick_yaw_deg,
		defective=defective,
		brick_rgb=BRICK_COLOURS[0],
		table_rgb=(0.76, 0.76, 0.76),
		light_dir=(0.18, -0.15, -1.0),
		light_level=0.95,
		brick_size=brick_size,
		defect_face=defect_face,
		defect_kind="cross_var",
		defect_seed=defect_seed,
		top=top_pose,
	)
	spec = load_physics_spec()
	# Build temporary Cell for Kinematics/Poser/HeldBrickPoser
	cell = Cell(layout, SO101_MJCF_DIR, physics=spec, assisted_grasp=False, face_probes=True, extra_xml=("", extra_cams_xml))

	# Patch a clean finite-table model for crisp 960x640 rendering without infinite-plane moire
	xml = scene_xml(layout, use_visual_meshes=True, physics=spec, face_probes=True, extra_xml=("", extra_cams_xml))
	xml = xml.replace('<global offwidth="640" offheight="480"/>', '<global offwidth="1280" offheight="720"/>')
	xml = xml.replace('<quality shadowsize="1024"/>', '<quality shadowsize="4096"/>')
	xml = xml.replace(
		'<geom name="table" type="plane" size="3 3 0.05" material="table"/>',
		'<geom name="table" type="box" size="0.9 0.9 0.02" pos="0.25 0 -0.02" rgba="0.82 0.84 0.87 1"/>',
	)
	xml = xml.replace(
		'rgb1="0.75 0.75 0.78" rgb2="0.45 0.45 0.5"',
		'rgb1="0.92 0.93 0.96" rgb2="0.80 0.82 0.86"',
	)
	render_model = _load_mujoco_xml_next_to_so101(xml)
	render_data = mujoco.MjData(render_model)
	return render_model, render_data, cell


def _solve_orbit_ring(
	cell: Cell,
	brick_size: tuple[float, float, float],
	standoff_m: float,
	tip_height_m: float = 0.025,
	n_az: int = 36,
	gripper_open: float = 0.65,
) -> tuple[list[dict], float]:
	"""Solve real vertical-jaw IK poses along an orbit_scan ring around the brick."""
	kin = Kinematics(cell)
	params = OrbitParams(tip_heights_m=(tip_height_m,), standoffs_m=(standoff_m,), azimuths=n_az)
	poser = _Poser(cell, kin, params)

	mujoco.mj_forward(cell.model, cell.data)
	pos = cell.data.xpos[cell.brick_body].copy()
	rot = cell.data.xmat[cell.brick_body].reshape(3, 3).copy()
	top = top_face(pos, rot, brick_size)
	site_z = float(top.centre[2] + tip_height_m)

	q_seed = normalized_to_rad(np.array(REST_U, dtype=np.float64))
	q_seed[5] = gripper_open
	seeds = [q_seed] + list(
		np.random.default_rng(7).uniform(cell.jnt_range[:, 0], cell.jnt_range[:, 1], (10, 6))
	)
	mount_m = poser.mount(q_seed)

	samples: list[dict] = []
	prev = None
	for k, phi in enumerate(np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)):
		cam_xy = ring_point(top, float(phi), standoff_m)
		q = None
		for s in ([prev] if prev is not None else seeds):
			q = poser.solve(cam_xy, top.centre[:2], site_z, s, mount_m)
			if q is not None:
				break
		if q is None and prev is not None:
			for s in seeds:
				q = poser.solve(cam_xy, top.centre[:2], site_z, s, mount_m)
				if q is not None:
					break
		if q is None:
			prev = None
			continue
		q = q.copy()
		q[5] = gripper_open
		site, _, cam = poser.fk(q)
		samples.append(
			{
				"idx": k,
				"phi": float(phi),
				"q": q,
				"site": site,
				"cam": cam,
				"cam_xy_planned": cam_xy,
				"jaw_xy_planned": jaw_axis_xy(top, float(phi), standoff_m, mount_m),
			}
		)
		prev = q
	return samples, mount_m


def _draw_legend_badge(img: np.ndarray, lines: list[tuple[tuple[int, int, int], str]], x: int = 18, y: int = 18) -> None:
	"""Draw a crisp dark-lab legend card in RGB image space."""
	line_h = 24
	w = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)[0][0] for _, txt in lines) + 46
	h = 16 + line_h * len(lines)
	overlay = img.copy()
	cv2.rectangle(overlay, (x, y), (x + w, y + h), (20, 22, 27), -1)
	img[:] = cv2.addWeighted(overlay, 0.84, img, 0.16, 0.0)
	cv2.rectangle(img, (x, y), (x + w, y + h), (58, 64, 76), 1)
	for i, (col_rgb, txt) in enumerate(lines):
		cy = y + 18 + i * line_h
		cv2.circle(img, (x + 16, cy - 4), 6, col_rgb, -1, cv2.LINE_AA)
		cv2.putText(img, txt, (x + 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (242, 241, 236), 1, cv2.LINE_AA)


def _draw_eccentric_minimap(
	img: np.ndarray,
	top,
	samples: list[dict],
	active: dict,
	mount_m: float,
	standoff_m: float,
) -> None:
	"""Composite a crisp top-down XY kinematic mini-map inset in the top-right corner."""
	mw, mh = 256, 226
	mx0, my0 = img.shape[1] - mw - 16, 16
	panel = np.full((mh, mw, 3), (20, 22, 27), dtype=np.uint8)
	cv2.rectangle(panel, (0, 0), (mw - 1, mh - 1), (62, 68, 82), 1)
	cv2.rectangle(panel, (0, 0), (mw - 1, 28), (28, 31, 38), -1)
	cv2.putText(panel, "Top-Down XY Orbit (mm)", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (242, 241, 236), 1, cv2.LINE_AA)

	cx, cy = mw // 2, 126
	scale = 1.45  # px per mm (spans +-85mm cleanly)

	def to_px(xy: np.ndarray) -> tuple[int, int]:
		rel = (xy - top.centre[:2]) * 1000.0
		return int(round(cx + rel[0] * scale)), int(round(cy - rel[1] * scale))

	# Axes crosshair
	cv2.line(panel, (16, cy), (mw - 16, cy), (44, 48, 56), 1)
	cv2.line(panel, (cx, 38), (cx, mh - 14), (44, 48, 56), 1)

	# 2x4 brick rectangle
	corners = np.array(
		[
			top.centre[:2] + sx * top.half_u * top.u[:2] + sy * top.half_v * top.v[:2]
			for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
		]
	)
	pts_brick = np.array([to_px(p) for p in corners], dtype=np.int32)
	cv2.fillPoly(panel, [pts_brick], (190, 82, 18))
	cv2.polylines(panel, [pts_brick], True, (248, 145, 55), 1, cv2.LINE_AA)

	# Full theoretical curves over 96 azimuths so closed loops are complete
	phis = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
	cam_pts = np.array([to_px(ring_point(top, float(p), standoff_m)) for p in phis], dtype=np.int32)
	jaw_pts = np.array([to_px(jaw_axis_xy(top, float(p), standoff_m, mount_m)) for p in phis], dtype=np.int32)
	cv2.polylines(panel, [cam_pts], True, (38, 212, 245), 2, cv2.LINE_AA)
	cv2.polylines(panel, [jaw_pts], True, (250, 178, 32), 2, cv2.LINE_AA)

	# Active 57mm strut + nodes
	p_jaw = to_px(active["site"][:2])
	p_cam = to_px(active["cam"][:2])
	cv2.line(panel, p_jaw, p_cam, (235, 238, 244), 2, cv2.LINE_AA)
	cv2.circle(panel, p_jaw, 5, (250, 178, 32), -1, cv2.LINE_AA)
	cv2.circle(panel, p_cam, 5, (38, 212, 245), -1, cv2.LINE_AA)

	# Footer mini legend
	cv2.circle(panel, (16, mh - 14), 4, (250, 178, 32), -1, cv2.LINE_AA)
	cv2.putText(panel, "Jaw Axis", (24, mh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 222, 226), 1, cv2.LINE_AA)
	cv2.circle(panel, (104, mh - 14), 4, (38, 212, 245), -1, cv2.LINE_AA)
	cv2.putText(panel, "Cam Ellipse", (112, mh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 222, 226), 1, cv2.LINE_AA)
	cv2.line(panel, (194, mh - 14), (206, mh - 14), (235, 238, 244), 2, cv2.LINE_AA)
	cv2.putText(panel, f"{mount_m*1000:.0f}mm", (210, mh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 222, 226), 1, cv2.LINE_AA)

	img[my0 : my0 + mh, mx0 : mx0 + mw] = panel


def render_motion_orbit_direct() -> None:
	"""6. motion_orbit_direct.png (960x640): concentric direct vertical-jaw orbit over 2x2 brick."""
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
		samples, mount_m = _solve_orbit_ring(cell, DUPLO_2X2, standoff_m=0.0411, tip_height_m=0.038, n_az=36)
		print(f"Direct orbit solved {len(samples)}/36 poses (mount={mount_m*1000:.1f}mm)")
		# Pick an azimuth where the open jaw gap faces toward camera and wrist_cam sits off to the side
		active = min(samples, key=lambda s: abs(s["phi"] - math.radians(195.0)))
		rdata.qpos[cell.qadr] = active["q"]
		# Brick resting on table
		badr = rmodel.jnt_qposadr[mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_JOINT, "brick")]
		hy = math.radians(15.0) / 2.0
		rdata.qpos[badr : badr + 7] = [brick_xy[0], brick_xy[1], DUPLO_2X2[2] / 2.0, math.cos(hy), 0.0, 0.0, math.sin(hy)]
		mujoco.mj_forward(rmodel, rdata)

		renderer = mujoco.Renderer(rmodel, 640, 960)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
		renderer.update_scene(rdata, camera="overview", scene_option=opt)

		# Amber vertical jaw rotation axis rod + concentric wrist-roll indicator ring in the open clearance gap
		b_top_z = DUPLO_2X2[2]
		axis_xy = active["site"][:2]
		_add_scene_capsule(renderer.scene, [axis_xy[0], axis_xy[1], b_top_z + 0.002], [axis_xy[0], axis_xy[1], 0.175], 0.0024, (0.98, 0.70, 0.12, 1.0))
		_add_scene_sphere(renderer.scene, [axis_xy[0], axis_xy[1], active["cam"][2]], 0.0042, (0.98, 0.70, 0.12, 1.0))
		# Amber concentric rotation ring just below jaw tips (clearly visible above brick top)
		ring_z = b_top_z + 0.018
		ring_r = 0.015
		for k in range(24):
			a0 = 2.0 * math.pi * k / 24
			a1 = 2.0 * math.pi * (k + 1) / 24
			_add_scene_capsule(
				renderer.scene,
				[axis_xy[0] + ring_r * math.cos(a0), axis_xy[1] + ring_r * math.sin(a0), ring_z],
				[axis_xy[0] + ring_r * math.cos(a1), axis_xy[1] + ring_r * math.sin(a1), ring_z],
				0.0014,
				(0.98, 0.70, 0.12, 1.0),
			)

		# Cyan circular wrist_cam trajectory + sampled nodes + inward viewing rays
		cam_z = float(np.mean([s["cam"][2] for s in samples]))
		cam_ring = []
		for p in np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False):
			cam_ring.append(np.array([brick_xy[0] + mount_m * math.cos(p), brick_xy[1] + mount_m * math.sin(p), cam_z]))
		for k in range(len(cam_ring)):
			_add_scene_capsule(renderer.scene, cam_ring[k], cam_ring[(k + 1) % len(cam_ring)], 0.0018, (0.12, 0.84, 0.96, 1.0))

		for s in samples[::3]:
			_add_scene_sphere(renderer.scene, s["cam"], 0.0035, (0.12, 0.84, 0.96, 1.0))
			_add_scene_capsule(renderer.scene, s["cam"], [brick_xy[0], brick_xy[1], b_top_z * 0.7], 0.0007, (0.12, 0.84, 0.96, 0.55))

		# Active camera highlight + 57mm radial mount lever
		_add_scene_sphere(renderer.scene, active["cam"], 0.0055, (0.12, 0.92, 1.0, 1.0))
		_add_scene_capsule(renderer.scene, [axis_xy[0], axis_xy[1], active["cam"][2]], active["cam"], 0.0016, (0.95, 0.96, 0.98, 1.0))

		rgb = renderer.render().copy()
		_draw_legend_badge(
			rgb,
			[
				((250, 178, 32), "Amber = Vertical Jaw Rotation Axis"),
				((30, 214, 245), f"Cyan = wrist_cam Orbit (r = {mount_m*1000:.1f} mm)"),
				((242, 245, 250), f"White = {mount_m*1000:.1f} mm Camera Mount Lever"),
			],
		)
		_save_rgb(OUT_DIR / "motion_orbit_direct.png", rgb)
	finally:
		cell.close()


def render_motion_orbit_eccentric() -> None:
	"""7. motion_orbit_eccentric.png (960x640): eccentric elliptical orbit over 2x4 brick + XY mini-map."""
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
		samples, mount_m = _solve_orbit_ring(cell, DUPLO_2X4, standoff_m=standoff_m, tip_height_m=0.025, n_az=36)
		print(f"Eccentric orbit solved {len(samples)}/36 poses (mount={mount_m*1000:.1f}mm)")

		bpos = np.array([brick_xy[0], brick_xy[1], DUPLO_2X4[2] / 2.0])
		top = top_face(bpos, np.eye(3), DUPLO_2X4)

		# Pick a pose near phi ~ 210 deg where jaw_xy is clearly offset along -X and camera sits clear of view
		active = min(samples, key=lambda s: abs(s["phi"] - math.radians(200.0)))
		rdata.qpos[cell.qadr] = active["q"]
		badr = rmodel.jnt_qposadr[mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_JOINT, "brick")]
		rdata.qpos[badr : badr + 7] = [brick_xy[0], brick_xy[1], DUPLO_2X4[2] / 2.0, 1.0, 0.0, 0.0, 0.0]
		mujoco.mj_forward(rmodel, rdata)

		renderer = mujoco.Renderer(rmodel, 640, 960)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
		renderer.update_scene(rdata, camera="overview", scene_option=opt)

		cam_z = float(np.mean([s["cam"][2] for s in samples]))
		jaw_z = float(np.mean([s["site"][2] for s in samples]))

		# Draw full closed loops from analytic top_face + mount_m so both loops are silky smooth
		n_curve = 64
		phis = np.linspace(0.0, 2.0 * math.pi, n_curve, endpoint=False)
		cam_loop = [np.array([*ring_point(top, float(p), standoff_m), cam_z]) for p in phis]
		jaw_loop = [np.array([*jaw_axis_xy(top, float(p), standoff_m, mount_m), cam_z]) for p in phis]
		jaw_loop_tip = [np.array([*jaw_axis_xy(top, float(p), standoff_m, mount_m), jaw_z]) for p in phis]

		for k in range(n_curve):
			# Outer cyan elliptical camera orbit
			_add_scene_capsule(renderer.scene, cam_loop[k], cam_loop[(k + 1) % n_curve], 0.0019, (0.12, 0.84, 0.96, 1.0))
			# Inner amber eccentric jaw-axis loop (at camera height & jaw tip height)
			_add_scene_capsule(renderer.scene, jaw_loop[k], jaw_loop[(k + 1) % n_curve], 0.0019, (0.98, 0.70, 0.12, 1.0))
			_add_scene_capsule(renderer.scene, jaw_loop_tip[k], jaw_loop_tip[(k + 1) % n_curve], 0.0012, (0.98, 0.70, 0.12, 0.65))

		# Sampled 57mm lever bars & vertical axis rods at 8 azimuths
		for s in samples[::4]:
			jxy = s["site"][:2]
			cpos = s["cam"]
			_add_scene_sphere(renderer.scene, cpos, 0.0033, (0.12, 0.84, 0.96, 1.0))
			_add_scene_sphere(renderer.scene, [jxy[0], jxy[1], cpos[2]], 0.0028, (0.98, 0.70, 0.12, 1.0))
			_add_scene_capsule(renderer.scene, [jxy[0], jxy[1], cpos[2]], cpos, 0.0011, (0.92, 0.94, 0.98, 0.85))
			_add_scene_capsule(renderer.scene, cpos, [brick_xy[0], brick_xy[1], DUPLO_2X4[2] * 0.75], 0.0006, (0.12, 0.84, 0.96, 0.45))

		# Vertical jaw axis rods at 4 cardinal points + active pose
		for p_card in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
			jxy = jaw_axis_xy(top, p_card, standoff_m, mount_m)
			_add_scene_capsule(renderer.scene, [jxy[0], jxy[1], jaw_z], [jxy[0], jxy[1], cam_z + 0.015], 0.0011, (0.98, 0.70, 0.12, 0.70))

		act_j = active["site"][:2]
		_add_scene_capsule(renderer.scene, [act_j[0], act_j[1], jaw_z - 0.005], [act_j[0], act_j[1], 0.175], 0.0022, (0.98, 0.70, 0.12, 1.0))
		_add_scene_capsule(renderer.scene, [act_j[0], act_j[1], active["cam"][2]], active["cam"], 0.0018, (0.98, 0.98, 1.0, 1.0))
		_add_scene_sphere(renderer.scene, active["cam"], 0.0052, (0.12, 0.92, 1.0, 1.0))

		rgb = renderer.render().copy()
		_draw_legend_badge(
			rgb,
			[
				((250, 178, 32), "Amber = Eccentric Jaw-Axis Loop"),
				((30, 214, 245), "Cyan = Outer Camera Ellipse (2x4 Brick)"),
				((242, 245, 250), f"White = {mount_m*1000:.0f} mm Radial Mount Strut"),
			],
		)
		_draw_eccentric_minimap(rgb, top, samples, active, mount_m, standoff_m)
		_save_rgb(OUT_DIR / "motion_orbit_eccentric.png", rgb)
	finally:
		cell.close()


def render_motion_bottom_check() -> None:
	"""8. motion_bottom_check.png (960x640): held brick lifted toward 45deg external camera + PiP inset."""
	# External 45 deg camera at 1.2x max reach from shoulder anchor, per relocate_experiment.py
	brick_xy = (0.22, 0.0)
	probe_model, probe_data, probe_cell = _build_showcase_cell(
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

	overview_eye = np.array([0.74, -0.58, 0.44], dtype=np.float64)
	overview_target = np.array([0.24, 0.0, 0.21], dtype=np.float64)
	overview_xml = _camera_mjcf("overview", overview_eye, overview_target, 38.0)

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
		# Put the arm in a vertical grasp pose over the brick and attach brick rigidly via HeldBrickPoser
		kin = Kinematics(cell)
		from digital_twin_armigo.mujoco_cell.ik import ik

		q_seed = normalized_to_rad(np.array(REST_U, dtype=np.float64))
		hold_g = 0.28  # snugly gripping 31.8mm 2x2 brick
		q_grasp = ik(kin, np.array([brick_xy[0], brick_xy[1], DUPLO_2X2[2] / 2.0]), q_seed, 0.0, iters=500)
		q_grasp[5] = hold_g
		cell.data.qpos[cell.qadr] = q_grasp
		badr = cell.brick_qadr
		cell.data.qpos[badr : badr + 7] = [brick_xy[0], brick_xy[1], DUPLO_2X2[2] / 2.0, 1.0, 0.0, 0.0, 0.0]
		mujoco.mj_forward(cell.model, cell.data)

		# Record held transform at grasp, then lift above clearance before calling plan_bottom_view
		poser = HeldBrickPoser(cell)
		q_lift = ik(kin, np.array([brick_xy[0], brick_xy[1], 0.12]), q_grasp, 0.0, iters=500)
		q_lift[5] = hold_g

		best = plan_bottom_view(cell, q_lift, gripper=hold_g, samples=800, clearance_m=0.05, seed=3)
		if best is None:
			raise RuntimeError("plan_bottom_view failed to find a bottom-view pose")
		print(f"Bottom view planned: face5_px={best.faces_px[5]}, vis={best.visible_fraction:.2f}")

		# Apply solved pose and rigidly attach held brick on BOTH cell and render_model
		d_cell_held = poser.at(best.q)
		bpos = d_cell_held.xpos[cell.brick_body].copy()
		bquat = d_cell_held.xquat[cell.brick_body].copy()

		rdata.qpos[cell.qadr] = best.q
		rbadr = rmodel.jnt_qposadr[mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_JOINT, "brick")]
		rdata.qpos[rbadr : rbadr + 3] = bpos
		rdata.qpos[rbadr + 3 : rbadr + 7] = bquat
		mujoco.mj_forward(rmodel, rdata)

		# 1. Capture actual external 45 deg camera ("top") image and tight crop around held brick for PiP
		r_ext = mujoco.Renderer(rmodel, 480, 640)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
		r_ext.update_scene(rdata, camera="top", scene_option=opt)
		ext_rgb = r_ext.render().copy()
		bbox = _brick_bbox(cell, "top", None, d_cell_held)
		if bbox is not None:
			pip_rgb = square_crop(ext_rgb, bbox, pad=0.55, size=220, clamp=True)
		else:
			pip_rgb = cv2.resize(ext_rgb, (220, 220))

		# 2. Render 960x640 overview with 3D external camera housing + frustum rays onto held brick bottom face
		r_ov = mujoco.Renderer(rmodel, 640, 960)
		r_ov.update_scene(rdata, camera="overview", scene_option=opt)

		r_cam, u_cam, f_cam = ext_cam.frame()
		cam_rot = np.column_stack([r_cam, u_cam, f_cam])
		# Camera housing box + lens barrel at ext_pos
		_add_scene_box(r_ov.scene, ext_pos - 0.022 * f_cam, cam_rot, (0.022, 0.016, 0.018), (0.14, 0.17, 0.22, 1.0))
		_add_scene_capsule(r_ov.scene, ext_pos - 0.005 * f_cam, ext_pos + 0.018 * f_cam, 0.012, (0.10, 0.78, 0.92, 1.0))

		# Sightline rays from external camera to bottom face (face 5) of held brick
		brot = rdata.xmat[mujoco.mj_name2id(rmodel, mujoco.mjtObj.mjOBJ_BODY, "brick")].reshape(3, 3)
		bot_center = bpos + brot @ np.array([0.0, 0.0, -DUPLO_2X2[2] / 2.0])
		_add_scene_capsule(r_ov.scene, ext_pos + 0.018 * f_cam, bot_center, 0.0014, (0.12, 0.88, 0.98, 0.95))
		for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
			corner = bpos + brot @ np.array([sx * DUPLO_2X2[0] / 2.0, sy * DUPLO_2X2[1] / 2.0, -DUPLO_2X2[2] / 2.0])
			_add_scene_capsule(r_ov.scene, ext_pos + 0.018 * f_cam, corner, 0.0008, (0.12, 0.84, 0.96, 0.55))

		rgb_ov = r_ov.render().copy()
		_draw_legend_badge(
			rgb_ov,
			[
				((30, 214, 245), f"External 45deg Cam (1.2x reach = {1.2*reach:.3f} m)"),
				((250, 178, 32), f"Bottom Face 5 Exposed ({best.faces_px[5]} px)"),
			],
		)

		# Composite PiP inset in bottom-right corner
		pw = 240
		inner = pw - 12
		ph = 26 + inner + 6
		px0 = rgb_ov.shape[1] - pw - 16
		py0 = rgb_ov.shape[0] - ph - 16
		pip_resized = cv2.resize(pip_rgb, (inner, inner), interpolation=cv2.INTER_AREA)
		pip_card = np.full((ph, pw, 3), (20, 22, 27), dtype=np.uint8)
		pip_card[26 : 26 + inner, 6 : 6 + inner] = pip_resized
		cv2.rectangle(pip_card, (0, 0), (pw - 1, ph - 1), (42, 200, 232), 2)
		cv2.putText(pip_card, "External Cam View (Face 5)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (242, 241, 236), 1, cv2.LINE_AA)
		rgb_ov[py0 : py0 + ph, px0 : px0 + pw] = pip_card

		_save_rgb(OUT_DIR / "motion_bottom_check.png", rgb_ov)
	finally:
		cell.close()


def main() -> None:
	OUT_DIR.mkdir(parents=True, exist_ok=True)
	render_group_a()
	render_motion_orbit_direct()
	render_motion_orbit_eccentric()
	render_motion_bottom_check()


if __name__ == "__main__":
	main()
