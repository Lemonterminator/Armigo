"""Render the 8 Armigo Digital Twin showcase images (MuJoCo 4.0.1 & Isaac Sim 6.2 RTX).

Outputs under ``showcase/media/``:
  Group A (1280x720 full cell, matched 3/4 view):
    1. sim_mujoco_visual.png
    2. sim_mujoco_mesh.png
    3. sim_isaac_visual.png
    4. sim_isaac_mesh.png
  Group B (960x640 GreenPlate close-up, matched fovy=38 deg):
    5. bowl_mujoco_hull.png
    6. bowl_mujoco_r0.png
    7. bowl_mujoco_r6.png
    8. bowl_isaac_mesh.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

OUT_DIR = ROOT / "showcase" / "media"
CONFIG_DIR = ROOT / "config" / "sim"
ASSETS_DIR = ROOT / "assets"
SIM_ASSETS_DIR = ASSETS_DIR / "meshes"
SO101_MJCF_DIR = ASSETS_DIR / "so101_mjcf"

FULL_RES = (1280, 720)
BOWL_RES = (960, 640)

CELL_EYE = (0.825, -0.280, 0.387)
CELL_TARGET = (0.310, 0.145, 0.040)
CELL_H_APERTURE = 20.955
CELL_FOCAL_MM = 18.0
CELL_FOVY_DEG = 2.0 * math.degrees(
	math.atan((CELL_H_APERTURE * FULL_RES[1] / FULL_RES[0]) / (2.0 * CELL_FOCAL_MM))
)

BOWL_FOVY_DEG = 38.0
BRICK_YAW_DEG = 20.0
MIN_BOWL_CENTER_DIST_M = 0.240  # 40 mm rim gap between 200 mm plates


def _separate_bowls(
	green_xy: tuple[float, float],
	pink_xy: tuple[float, float],
	min_dist: float = MIN_BOWL_CENTER_DIST_M,
) -> tuple[tuple[float, float], tuple[float, float]]:
	"""Push pink bowl away from green bowl along their connecting axis if rims overlap or sit too close."""
	gx, gy = green_xy
	px, py = pink_xy
	dx, dy = px - gx, py - gy
	dist = math.hypot(dx, dy)
	if dist < 1e-9 or dist >= min_dist:
		return green_xy, pink_xy
	scale = min_dist / dist
	return (gx, gy), (gx + dx * scale, gy + dy * scale)


def _load_showcase_pose() -> tuple[dict, tuple[float, float], np.ndarray]:
	"""Load ep2 plate centers, ep2 brick XY, and frame 3217 SO-101 joint angles (rad)."""
	import numpy as np
	from digital_twin_armigo.core.joints import normalized_to_rad

	prior = json.loads((CONFIG_DIR / "prior_grasp.json").read_text(encoding="utf-8"))
	ep2_prior = next(p for p in prior if p["episode"] == 2)
	grasp_rows = json.loads((CONFIG_DIR / "grasp_points.json").read_text(encoding="utf-8"))
	ep2_grasp = next(r for r in grasp_rows if r["episode"] == 2)
	frame_meta = json.loads((CONFIG_DIR / "frame_3217_state.json").read_text(encoding="utf-8"))
	q_rad = normalized_to_rad(np.array(frame_meta["observation.state"], dtype=np.float64))
	brick_xy = (float(ep2_grasp["jaw_centre"][0]), float(ep2_grasp["jaw_centre"][1]))
	return ep2_prior, brick_xy, q_rad


def _camera_axes(eye, target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Return OpenGL/MuJoCo camera axes (right, up_cam, forward)."""
	import numpy as np

	eye_v = np.asarray(eye, dtype=np.float64)
	target_v = np.asarray(target, dtype=np.float64)
	fwd = target_v - eye_v
	fwd /= np.linalg.norm(fwd)
	right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
	right /= np.linalg.norm(right)
	up_cam = np.cross(right, fwd)
	up_cam /= np.linalg.norm(up_cam)
	return right, up_cam, fwd


def _camera_mjcf(name: str, eye, target, fovy_deg: float) -> str:
	right, up_cam, _ = _camera_axes(eye, target)
	xy = " ".join(f"{v:.6f}" for v in (*right, *up_cam))
	pos = " ".join(f"{v:.6f}" for v in eye)
	return f'<camera name="{name}" pos="{pos}" xyaxes="{xy}" fovy="{fovy_deg:.4f}"/>'


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
	import cv2

	path.parent.mkdir(parents=True, exist_ok=True)
	ok = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
	if not ok:
		raise OSError(f"Failed to write {path}")
	print(f"Saved {path} ({rgb.shape[1]}x{rgb.shape[0]}, {path.stat().st_size} bytes)")


def _mujoco_wireframe_composite(
	model,
	data,
	renderer,
	cam_name: str,
	opt,
	edge_dark_rgb: tuple[int, int, int] = (18, 24, 32),
	edge_strength: float = 0.72,
) -> np.ndarray:
	"""Render shaded solid pass blended with depth-occluded crisp wireframe edges."""
	import mujoco
	import numpy as np

	solid_rgba_backup = model.geom_rgba.copy()
	solid_grp_backup = model.geom_group.copy()

	renderer.update_scene(data, camera=cam_name, scene_option=opt)
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = 0
	solid = renderer.render().copy()

	renderer.enable_depth_rendering()
	renderer.update_scene(data, camera=cam_name, scene_option=opt)
	depth_solid = renderer.render().copy()
	renderer.disable_depth_rendering()

	wire_rgba = solid_rgba_backup.copy()
	table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
	if table_gid >= 0:
		model.geom_group[table_gid] = 5
	for g in range(model.ngeom):
		if g != table_gid:
			wire_rgba[g] = [1.0, 1.0, 1.0, 1.0]
	model.geom_rgba[:] = wire_rgba

	renderer.update_scene(data, camera=cam_name, scene_option=opt)
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = 1
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 1
	wire = renderer.render().copy()

	renderer.enable_depth_rendering()
	renderer.update_scene(data, camera=cam_name, scene_option=opt)
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = 1
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 1
	depth_wire = renderer.render().copy()
	renderer.disable_depth_rendering()

	model.geom_rgba[:] = solid_rgba_backup
	model.geom_group[:] = solid_grp_backup
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = 0
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
	renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1

	edge = np.clip(wire.max(axis=-1).astype(np.float32) / 255.0, 0.0, 1.0)
	visible_mask = (depth_wire <= depth_solid + 8e-4).astype(np.float32)
	alpha = (edge * visible_mask * edge_strength)[..., None]
	dark = np.array(edge_dark_rgb, dtype=np.float32).reshape(1, 1, 3)
	out = solid.astype(np.float32) * (1.0 - alpha) + dark * alpha
	return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _load_mujoco_xml(xml_str: str):
	import mujoco

	tmp_path = SO101_MJCF_DIR / f"_showcase_tmp_{os.getpid()}.xml"
	tmp_path.write_text(xml_str, encoding="utf-8")
	try:
		return mujoco.MjModel.from_xml_path(str(tmp_path))
	finally:
		tmp_path.unlink(missing_ok=True)


def render_mujoco(group: str = "all") -> None:
	import mujoco
	import numpy as np
	from digital_twin_armigo.core.constants import BRICK_COLOURS, DUPLO_2X2, JOINTS
	from digital_twin_armigo.mujoco_cell.layout import Layout
	from digital_twin_armigo.mujoco_cell.scene import scene_xml

	sys.path.insert(0, str(ROOT / "scripts" / "bowl_experiments"))
	from candidates import build_candidate

	OUT_DIR.mkdir(parents=True, exist_ok=True)
	ep2_prior, brick_xy, q_rad = _load_showcase_pose()
	(gx, gy), (px, py) = _separate_bowls(
		(float(ep2_prior["green"][0]), float(ep2_prior["green"][1])),
		(float(ep2_prior["pink"][0]), float(ep2_prior["pink"][1])),
	)

	layout = Layout(
		green=(gx, gy),
		pink=(px, py),
		brick_xy=brick_xy,
		brick_yaw_deg=BRICK_YAW_DEG,
		defective=False,
		brick_rgb=BRICK_COLOURS[0],
		table_rgb=(0.66, 0.68, 0.71),
		light_dir=(0.18, -0.15, -1.0),
		light_level=0.84,
		tile_m=0.35,
	)

	cell_cam_xml = _camera_mjcf("showcase_cell", CELL_EYE, CELL_TARGET, CELL_FOVY_DEG)
	bowl_eye = np.array([gx + 0.165, gy - 0.175, 0.155], dtype=np.float64)
	bowl_target = np.array([gx, gy, 0.010], dtype=np.float64)
	bowl_cam_xml = _camera_mjcf("showcase_bowl", bowl_eye, bowl_target, BOWL_FOVY_DEG)

	xml = scene_xml(
		layout,
		use_visual_meshes=True,
		extra_xml=("", cell_cam_xml + bowl_cam_xml),
	)
	xml = xml.replace('<global offwidth="640" offheight="480"/>', '<global offwidth="1280" offheight="720"/>')
	xml = xml.replace('<quality shadowsize="1024"/>', '<quality shadowsize="4096"/>')
	xml = xml.replace(
		'<headlight diffuse="0.27 0.27 0.27" ambient="0.32 0.32 0.32" specular="0 0 0"/>',
		'<headlight diffuse="0.39 0.39 0.39" ambient="0.37 0.37 0.37" specular="0 0 0"/>',
	)
	xml = xml.replace(
		'<geom name="table" type="plane" size="3 3 0.05" material="table"/>',
		'<geom name="table" type="box" size="0.9 0.9 0.02" pos="0.25 0 -0.02" rgba="0.65 0.67 0.71 1"/>',
	)
	xml = xml.replace(
		'rgb1="0.75 0.75 0.78" rgb2="0.45 0.45 0.5"',
		'rgb1="0.72 0.74 0.78" rgb2="0.58 0.60 0.64"',
	)

	model = _load_mujoco_xml(xml)
	data = mujoco.MjData(model)

	for jname, qval in zip(JOINTS, q_rad, strict=True):
		jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
		data.qpos[model.jnt_qposadr[jid]] = float(qval)

	brick_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "brick")
	badr = model.jnt_qposadr[brick_jid]
	half_yaw = math.radians(BRICK_YAW_DEG) / 2.0
	data.qpos[badr : badr + 7] = [
		brick_xy[0],
		brick_xy[1],
		DUPLO_2X2[2] / 2.0,
		math.cos(half_yaw),
		0.0,
		0.0,
		math.sin(half_yaw),
	]
	mujoco.mj_forward(model, data)

	if group in ("all", "cell"):
		# 1. sim_mujoco_visual.png (1280x720)
		renderer_full = mujoco.Renderer(model, FULL_RES[1], FULL_RES[0])
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
		renderer_full.update_scene(data, camera="showcase_cell", scene_option=opt)
		rgb_vis = renderer_full.render().copy()
		_save_rgb(OUT_DIR / "sim_mujoco_visual.png", rgb_vis)

		# 2. sim_mujoco_mesh.png (1280x720)
		for g in range(model.ngeom):
			gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
			if gname == "table":
				model.geom_matid[g] = -1
				model.geom_rgba[g] = [0.65, 0.67, 0.71, 1.0]
				continue
			if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
				model.geom_group[g] = 2
				continue

			model.geom_matid[g] = -1
			body_id = int(model.geom_bodyid[g])
			body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
			gtype = int(model.geom_type[g])
			grp = int(model.geom_group[g])

			if body_name in ("green_bowl", "pink_bowl"):
				if gtype == mujoco.mjtGeom.mjGEOM_BOX:
					model.geom_rgba[g] = [0.96, 0.66, 0.10, 1.0]
				else:
					data_id = int(model.geom_dataid[g])
					mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, data_id) or ""
					parts = mname.split("_")
					p_idx = int(parts[2]) if len(parts) >= 4 else 0
					k_idx = int(parts[3]) if len(parts) >= 4 else g
					model.geom_rgba[g] = [0.10, 0.72, 0.45, 1.0] if (p_idx + k_idx) % 2 == 0 else [0.06, 0.52, 0.60, 1.0]
			elif gname == "brick_col":
				model.geom_rgba[g] = [0.98, 0.40, 0.05, 1.0]
			elif grp == 4:
				model.geom_rgba[g] = [0.95, 0.34, 0.32, 1.0]
			elif grp == 3:
				if "jaw" in gname or "camera" in gname:
					model.geom_rgba[g] = [0.95, 0.48, 0.28, 1.0]
				else:
					model.geom_rgba[g] = [0.14, 0.74, 0.88, 1.0]

		opt_mesh = mujoco.MjvOption()
		opt_mesh.geomgroup[:] = [1, 0, 0, 1, 1, 0]
		rgb_mesh = _mujoco_wireframe_composite(model, data, renderer_full, "showcase_cell", opt_mesh)
		_save_rgb(OUT_DIR / "sim_mujoco_mesh.png", rgb_mesh)

	if group not in ("all", "bowl"):
		return

	def _standalone_bowl_xml(assets_xml: str, body_xml: str) -> str:
		return f"""<mujoco model="standalone_bowl">
  <option timestep="0.0041667" cone="elliptic" impratio="10"/>
  <visual>
    <headlight diffuse="0.38 0.38 0.38" ambient="0.36 0.36 0.36" specular="0 0 0"/>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.94 0.96" rgb2="0.82 0.84 0.88" width="256" height="1536"/>
    {assets_xml}
  </asset>
  <worldbody>
    <light pos="0.2 0 1.2" dir="0.18 -0.15 -1.0" directional="true" diffuse="0.52 0.52 0.52" castshadow="true"/>
    <geom name="table" type="box" size="0.8 0.8 0.02" pos="{gx:.4f} {gy:.4f} -0.02" rgba="0.72 0.75 0.79 1"/>
    {body_xml}
    {bowl_cam_xml}
  </worldbody>
</mujoco>"""

	# 5. bowl_mujoco_hull.png (960x640)
	hull_assets = (
		f'<mesh name="plate_200mm" file="{(SIM_ASSETS_DIR / "plate_200mm.obj").as_posix()}"/>'
		f'<mesh name="duplo_2x2" file="{(SIM_ASSETS_DIR / "duplo_2x2.obj").as_posix()}"/>'
	)
	hull_bodies = f"""
    <body name="green_bowl">
      <geom name="plate_hull" type="mesh" mesh="plate_200mm" pos="{gx:.6f} {gy:.6f} 0" rgba="0.14 0.56 0.30 1"/>
    </body>
    <body name="brick" pos="{gx:.6f} {gy:.6f} 0.036" euler="0 0 {math.radians(BRICK_YAW_DEG):.5f}">
      <freejoint name="brick"/>
      <geom name="brick_vis" type="mesh" mesh="duplo_2x2" contype="0" conaffinity="0" mass="0" rgba="0.96 0.40 0.05 1"/>
      <geom name="brick_col" type="box" size="{DUPLO_2X2[0]/2:.5f} {DUPLO_2X2[1]/2:.5f} {DUPLO_2X2[2]/2:.5f}" mass="0.008" rgba="0.96 0.40 0.05 0"/>
    </body>"""
	m_hull = mujoco.MjModel.from_xml_string(_standalone_bowl_xml(hull_assets, hull_bodies))
	d_hull = mujoco.MjData(m_hull)
	for _ in range(180):
		mujoco.mj_step(m_hull, d_hull)
	mujoco.mj_forward(m_hull, d_hull)

	r_hull = mujoco.Renderer(m_hull, BOWL_RES[1], BOWL_RES[0])
	opt_vis = mujoco.MjvOption()
	r_hull.update_scene(d_hull, camera="showcase_bowl", scene_option=opt_vis)
	rgb_concave = r_hull.render().copy()

	plate_gid = mujoco.mj_name2id(m_hull, mujoco.mjtObj.mjOBJ_GEOM, "plate_hull")
	brick_vis_gid = mujoco.mj_name2id(m_hull, mujoco.mjtObj.mjOBJ_GEOM, "brick_vis")
	m_hull.geom_group[plate_gid] = 5
	opt_no_plate = mujoco.MjvOption()
	opt_no_plate.geomgroup[5] = 0
	r_hull.enable_depth_rendering()
	r_hull.update_scene(d_hull, camera="showcase_bowl", scene_option=opt_no_plate)
	depth_brick_table = r_hull.render().copy()
	r_hull.disable_depth_rendering()
	m_hull.geom_group[plate_gid] = 0

	m_hull.geom_group[brick_vis_gid] = 5
	m_hull.geom_rgba[plate_gid] = [0.92, 0.30, 0.24, 1.0]
	opt_hull = mujoco.MjvOption()
	opt_hull.geomgroup[5] = 0
	opt_hull.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = 1
	rgb_hull_lid = _mujoco_wireframe_composite(
		m_hull, d_hull, r_hull, "showcase_bowl", opt_hull, edge_dark_rgb=(110, 18, 18), edge_strength=0.58
	)
	r_hull.enable_depth_rendering()
	r_hull.update_scene(d_hull, camera="showcase_bowl", scene_option=opt_hull)
	depth_hull_lid = r_hull.render().copy()
	r_hull.disable_depth_rendering()

	hull_in_front = depth_hull_lid < depth_brick_table - 2e-4
	rgb_hull_out = rgb_concave.astype(np.float32)
	rgb_hull_out[hull_in_front] = (
		0.42 * rgb_concave[hull_in_front].astype(np.float32)
		+ 0.58 * rgb_hull_lid[hull_in_front].astype(np.float32)
	)
	_save_rgb(OUT_DIR / "bowl_mujoco_hull.png", np.clip(np.round(rgb_hull_out), 0, 255).astype(np.uint8))

	# 6. bowl_mujoco_r0.png (960x640)
	cand_r0 = build_candidate("R0_current")
	r0_body = cand_r0.bowl_body_xml("green_bowl", (gx, gy), "0.25 0.65 0.30 1", use_visual_mesh=False)
	r0_body = r0_body.replace("<geom ", '<geom group="3" ')
	m_r0 = mujoco.MjModel.from_xml_string(_standalone_bowl_xml(cand_r0.assets_xml, r0_body))
	d_r0 = mujoco.MjData(m_r0)
	mujoco.mj_forward(m_r0, d_r0)
	wall_idx = 0
	for g in range(m_r0.ngeom):
		gname = mujoco.mj_id2name(m_r0, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
		if gname == "table":
			continue
		if m_r0.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
			m_r0.geom_rgba[g] = [0.96, 0.66, 0.10, 1.0]
		else:
			m_r0.geom_rgba[g] = [0.92, 0.36, 0.32, 1.0] if wall_idx % 2 == 0 else [0.08, 0.56, 0.64, 1.0]
			wall_idx += 1
	r_r0 = mujoco.Renderer(m_r0, BOWL_RES[1], BOWL_RES[0])
	opt_r0 = mujoco.MjvOption()
	opt_r0.geomgroup[:] = [1, 0, 0, 1, 0, 0]
	rgb_r0 = _mujoco_wireframe_composite(m_r0, d_r0, r_r0, "showcase_bowl", opt_r0)
	_save_rgb(OUT_DIR / "bowl_mujoco_r0.png", rgb_r0)

	# 7. bowl_mujoco_r6.png (960x640)
	cand_r6 = build_candidate("R6_box_floor_wedge_walls")
	r6_body = cand_r6.bowl_body_xml("green_bowl", (gx, gy), "0.25 0.65 0.30 1", use_visual_mesh=False)
	r6_body = r6_body.replace("<geom ", '<geom group="3" ')
	m_r6 = mujoco.MjModel.from_xml_string(_standalone_bowl_xml(cand_r6.assets_xml, r6_body))
	d_r6 = mujoco.MjData(m_r6)
	mujoco.mj_forward(m_r6, d_r6)
	for g in range(m_r6.ngeom):
		gname = mujoco.mj_id2name(m_r6, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
		if gname == "table":
			continue
		if m_r6.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
			m_r6.geom_rgba[g] = [0.96, 0.66, 0.10, 1.0]
		else:
			data_id = int(m_r6.geom_dataid[g])
			mname = mujoco.mj_id2name(m_r6, mujoco.mjtObj.mjOBJ_MESH, data_id) or ""
			parts = mname.split("_")
			p_idx = int(parts[2]) if len(parts) >= 4 else 0
			k_idx = int(parts[3]) if len(parts) >= 4 else g
			m_r6.geom_rgba[g] = [0.10, 0.72, 0.45, 1.0] if (p_idx + k_idx) % 2 == 0 else [0.06, 0.52, 0.60, 1.0]
	r_r6 = mujoco.Renderer(m_r6, BOWL_RES[1], BOWL_RES[0])
	opt_r6 = mujoco.MjvOption()
	opt_r6.geomgroup[:] = [1, 0, 0, 1, 0, 0]
	rgb_r6 = _mujoco_wireframe_composite(m_r6, d_r6, r_r6, "showcase_bowl", opt_r6)
	_save_rgb(OUT_DIR / "bowl_mujoco_r6.png", rgb_r6)


def _isaac_quat_xyzw(eye, target) -> tuple[float, float, float, float]:
	import numpy as np
	from scipy.spatial.transform import Rotation

	right, up_cam, fwd = _camera_axes(eye, target)
	rot_mat = np.column_stack([right, up_cam, -fwd])
	return tuple(float(v) for v in Rotation.from_matrix(rot_mat).as_quat())


def _create_flat_material(stage, path: str, rgb: tuple[float, float, float], roughness: float = 0.80):
	from pxr import Gf, Sdf, UsdShade

	# UsdPreviewSurface diffuseColor is linear RGB in Isaac RTX; convert from sRGB so hues stay rich
	lin = tuple(float(max(0.0, c) ** 2.2) for c in rgb)
	mat = UsdShade.Material.Define(stage, path)
	shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
	shader.CreateIdAttr("UsdPreviewSurface")
	shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*lin))
	shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
	shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
	mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
	return mat


def _build_wireframe_curves(
	stage,
	prim_path: str,
	points_list: list,
	edge_pairs: list[tuple[int, int]],
	width: float = 0.00045,
	mat=None,
	color: tuple[float, float, float] = (0.04, 0.05, 0.08),
) -> None:
	from pxr import Gf, UsdGeom, UsdShade, Vt

	if not edge_pairs:
		return
	curves = UsdGeom.BasisCurves.Define(stage, prim_path)
	curves.CreateTypeAttr(UsdGeom.Tokens.linear)
	curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
	pts = []
	counts = []
	for a, b in edge_pairs:
		pa = points_list[a]
		pb = points_list[b]
		pts.append(Gf.Vec3f(float(pa[0]), float(pa[1]), float(pa[2])))
		pts.append(Gf.Vec3f(float(pb[0]), float(pb[1]), float(pb[2])))
		counts.append(2)
	curves.CreatePointsAttr(Vt.Vec3fArray(pts))
	curves.CreateCurveVertexCountsAttr(Vt.IntArray(counts))
	curves.CreateWidthsAttr(Vt.FloatArray([float(width)] * len(pts)))
	curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
	curves.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))
	if mat is not None:
		UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(mat)


def _extract_mesh_edges_from_usd(mesh_prim) -> tuple[list, list[tuple[int, int]]]:
	from pxr import UsdGeom

	mesh = UsdGeom.Mesh(mesh_prim)
	pts = list(mesh.GetPointsAttr().Get() or [])
	counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
	indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
	edges_set: set[tuple[int, int]] = set()
	cursor = 0
	for c in counts:
		face = indices[cursor : cursor + c]
		cursor += c
		for i in range(c):
			a, b = int(face[i]), int(face[(i + 1) % c])
			edges_set.add((min(a, b), max(a, b)))
	return pts, sorted(edges_set)


def render_isaac(remaining_argv: list[str], group: str = "all") -> None:
	os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
	from isaaclab.app import add_launcher_args, launch_simulation

	parser = argparse.ArgumentParser(description="Isaac Sim showcase renderer")
	add_launcher_args(parser)
	args_cli = parser.parse_args(remaining_argv)
	args_cli.enable_cameras = True
	args_cli.visualizer = []

	import isaaclab.sim as sim_utils
	import numpy as np
	import torch
	from isaaclab.actuators import ImplicitActuatorCfg
	from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
	from isaaclab.scene import InteractiveSceneCfg
	from isaaclab.sensors import CameraCfg
	from isaaclab.utils import configclass

	from digital_twin_armigo.core.constants import JOINTS
	from digital_twin_armigo.core.physics import load_physics_spec

	_phys = load_physics_spec()
	ep2_prior, brick_xy, q_rad = _load_showcase_pose()
	(gx, gy), (px, py) = _separate_bowls(
		(float(ep2_prior["green"][0]), float(ep2_prior["green"][1])),
		(float(ep2_prior["pink"][0]), float(ep2_prior["pink"][1])),
	)

	bowl_eye = np.array([gx + 0.165, gy - 0.175, 0.155], dtype=np.float64)
	bowl_target = np.array([gx, gy, 0.010], dtype=np.float64)
	bowl_focal_mm = 24.0
	bowl_v_ap = 2.0 * bowl_focal_mm * math.tan(math.radians(BOWL_FOVY_DEG / 2.0))
	bowl_h_ap = bowl_v_ap * (BOWL_RES[0] / BOWL_RES[1])

	@configclass
	class ShowcaseSceneCfg(InteractiveSceneCfg):
		table = AssetBaseCfg(
			prim_path="/World/Table",
			spawn=sim_utils.CuboidCfg(
				size=(1.8, 1.8, 0.04),
				collision_props=sim_utils.CollisionPropertiesCfg(),
				visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.17, 0.20), roughness=0.90),
			),
			init_state=AssetBaseCfg.InitialStateCfg(pos=(0.25, 0.0, -0.02)),
		)
		dome_light = AssetBaseCfg(
			prim_path="/World/DomeLight",
			spawn=sim_utils.DomeLightCfg(intensity=360.0, color=(0.74, 0.77, 0.82)),
		)
		sun_light = AssetBaseCfg(
			prim_path="/World/SunLight",
			spawn=sim_utils.DistantLightCfg(intensity=1150.0, color=(1.0, 0.98, 0.95), angle=2.5),
			init_state=AssetBaseCfg.InitialStateCfg(rot=(0.22, 0.12, 0.0, 0.968)),
		)
		robot = ArticulationCfg(
			prim_path="{ENV_REGEX_NS}/Robot",
			spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "so101_usd" / "so101_physx.usda")),
			actuators={
				"sts3215_arm": ImplicitActuatorCfg(
					joint_names_expr=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
					stiffness=_phys.arm_actuator.stiffness,
					damping=_phys.arm_actuator.damping,
					effort_limit_sim=_phys.arm_actuator.effort_limit,
					velocity_limit_sim=_phys.arm_actuator.velocity_limit,
					armature=_phys.arm_actuator.armature,
					friction=_phys.arm_actuator.frictionloss,
					dynamic_friction=_phys.arm_actuator.frictionloss,
					viscous_friction=_phys.arm_actuator.joint_damping,
				),
				"sts3215_gripper": ImplicitActuatorCfg(
					joint_names_expr=["gripper"],
					stiffness=_phys.gripper_actuator.stiffness,
					damping=_phys.gripper_actuator.damping,
					effort_limit_sim=_phys.gripper_actuator.effort_limit,
					velocity_limit_sim=_phys.gripper_actuator.velocity_limit,
					armature=_phys.gripper_actuator.armature,
					friction=_phys.gripper_actuator.frictionloss,
					dynamic_friction=_phys.gripper_actuator.frictionloss,
					viscous_friction=_phys.gripper_actuator.joint_damping,
				),
			},
		)
		green_plate = RigidObjectCfg(
			prim_path="{ENV_REGEX_NS}/GreenPlate",
			spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "props" / "green_plate.usda")),
			init_state=RigidObjectCfg.InitialStateCfg(pos=(gx, gy, 0.0)),
		)
		pink_plate = RigidObjectCfg(
			prim_path="{ENV_REGEX_NS}/PinkPlate",
			spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "props" / "pink_plate.usda")),
			init_state=RigidObjectCfg.InitialStateCfg(pos=(px, py, 0.0)),
		)
		brick = RigidObjectCfg(
			prim_path="{ENV_REGEX_NS}/Brick",
			spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "props" / "duplo_2x2_orange.usda")),
			init_state=RigidObjectCfg.InitialStateCfg(
				pos=(brick_xy[0], brick_xy[1], 0.0096),
				rot=(0.0, 0.0, math.sin(math.radians(BRICK_YAW_DEG) / 2.0), math.cos(math.radians(BRICK_YAW_DEG) / 2.0)),
			),
		)
		front_cam = CameraCfg(
			prim_path="{ENV_REGEX_NS}/FrontCamera",
			update_period=0.0,
			height=FULL_RES[1],
			width=FULL_RES[0],
			data_types=["rgb"],
			spawn=sim_utils.PinholeCameraCfg(
				focal_length=CELL_FOCAL_MM,
				horizontal_aperture=CELL_H_APERTURE,
				clipping_range=(0.05, 10.0),
			),
			offset=CameraCfg.OffsetCfg(
				pos=tuple(float(v) for v in CELL_EYE),
				rot=_isaac_quat_xyzw(CELL_EYE, CELL_TARGET),
				convention="opengl",
			),
		)
		bowl_cam = CameraCfg(
			prim_path="{ENV_REGEX_NS}/BowlCamera",
			update_period=0.0,
			height=BOWL_RES[1],
			width=BOWL_RES[0],
			data_types=["rgb"],
			spawn=sim_utils.PinholeCameraCfg(
				focal_length=bowl_focal_mm,
				horizontal_aperture=bowl_h_ap,
				vertical_aperture=bowl_v_ap,
				clipping_range=(0.02, 10.0),
			),
			offset=CameraCfg.OffsetCfg(
				pos=tuple(float(v) for v in bowl_eye),
				rot=_isaac_quat_xyzw(bowl_eye, bowl_target),
				convention="opengl",
			),
		)

	sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cuda:0")
	with launch_simulation(sim_cfg, args_cli):
		import omni.physx
		import omni.usd
		from isaaclab.scene import InteractiveScene
		from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

		sim = sim_utils.SimulationContext(sim_cfg)
		scene = InteractiveScene(ShowcaseSceneCfg(num_envs=1, env_spacing=2.0))
		sim.reset()

		robot = scene["robot"]
		joint_names = list(robot.joint_names)
		name_to_q = dict(zip(JOINTS, q_rad, strict=True))
		q_ordered = torch.tensor([[name_to_q[n] for n in joint_names]], device=robot.device, dtype=torch.float32)
		q_vel = torch.zeros_like(q_ordered)

		for _ in range(15):
			robot.write_joint_position_to_sim_index(position=q_ordered)
			robot.write_joint_velocity_to_sim_index(velocity=q_vel)
			robot.set_joint_position_target_index(target=q_ordered)
			scene.write_data_to_sim()
			sim.step()
			scene.update(sim.get_physics_dt())

		for _ in range(6):
			sim.render()
			scene.update(sim.get_physics_dt())

		# 3. sim_isaac_visual.png (1280x720)
		if group in ("all", "cell"):
			front_rgb = scene["front_cam"].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
			_save_rgb(OUT_DIR / "sim_isaac_visual.png", front_rgb)

		# Convert stage to PhysX collision mesh visualization
		stage = omni.usd.get_context().get_stage()
		cache = UsdUtils.StageCache.Get()
		if not cache.Contains(stage):
			cache.Insert(stage)
		stage_id = cache.GetId(stage).ToLongInt()
		cooking = omni.physx.get_physx_cooking_interface()

		UsdGeom.Scope.Define(stage, "/World/CollisionMats")
		mat_cyan = _create_flat_material(stage, "/World/CollisionMats/Cyan", (0.14, 0.74, 0.88))
		mat_coral = _create_flat_material(stage, "/World/CollisionMats/Coral", (0.95, 0.35, 0.32))
		mat_jaw_box = _create_flat_material(stage, "/World/CollisionMats/JawBox", (0.95, 0.48, 0.28))
		mat_orange = _create_flat_material(stage, "/World/CollisionMats/Orange", (0.98, 0.40, 0.05))
		mat_wire = _create_flat_material(stage, "/World/CollisionMats/Wire", (0.04, 0.05, 0.08), roughness=0.95)
		bowl_palette = [
			_create_flat_material(stage, "/World/CollisionMats/BowlEmerald", (0.10, 0.72, 0.45)),
			_create_flat_material(stage, "/World/CollisionMats/BowlTeal", (0.06, 0.52, 0.60)),
			_create_flat_material(stage, "/World/CollisionMats/BowlMint", (0.20, 0.78, 0.56)),
			_create_flat_material(stage, "/World/CollisionMats/BowlAmber", (0.94, 0.66, 0.14)),
		]

		# Unit cube edges for box collider wireframes (Cube size=2 -> [-1, 1]^3)
		cube_corners_unit = [
			(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
			(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
		]
		cube_edge_idx = [
			(0, 1), (1, 2), (2, 3), (3, 0),
			(4, 5), (5, 6), (6, 7), (7, 4),
			(0, 4), (1, 5), (2, 6), (3, 7),
		]

		def _query_cooked_hulls(prim) -> list:
			out = []
			pid = PhysicsSchemaTools.sdfPathToInt(prim.GetPath())
			def _cb(res, convexes):
				if res == omni.physx.bindings._physx.PhysxCollisionRepresentationResult.RESULT_VALID:
					out.extend(convexes)
			cooking.request_convex_collision_representation(
				stage_id=stage_id,
				collision_prim_id=pid,
				run_asynchronously=False,
				on_result=_cb,
			)
			return out

		env_root = stage.GetPrimAtPath("/World/envs/env_0")
		UsdGeom.Scope.Define(stage, "/World/CollisionViz")

		# First hide all visual-only Geometry prims on Robot (those without CollisionAPI)
		robot_geom_root = stage.GetPrimAtPath("/World/envs/env_0/Robot/Geometry")
		for prim in list(Usd.PrimRange(robot_geom_root)) if robot_geom_root else []:
			pstr = str(prim.GetPath())
			if prim.IsA(UsdGeom.Xform) or prim.IsA(UsdGeom.Scope) or prim.IsA(UsdGeom.Camera):
				continue
			if not prim.HasAPI(UsdPhysics.CollisionAPI):
				UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

		# Now inspect every CollisionAPI prim under env_0 and build collision meshes + wireframes
		# Also darken table slightly for mesh mode so light hulls + dark wireframes pop cleanly
		table_mesh = stage.GetPrimAtPath("/World/Table/geometry/mesh")
		if table_mesh:
			mat_table_mesh = _create_flat_material(stage, "/World/CollisionMats/Table", (0.44, 0.45, 0.49), roughness=0.90)
			UsdShade.MaterialBindingAPI.Apply(table_mesh).Bind(mat_table_mesh)

		cube_tris = [
			0, 1, 2, 0, 2, 3,  # bottom (-Z)
			4, 6, 5, 4, 7, 6,  # top (+Z)
			0, 4, 5, 0, 5, 1,  # -Y
			1, 5, 6, 1, 6, 2,  # +X
			2, 6, 7, 2, 7, 3,  # +Y
			3, 7, 4, 3, 4, 0,  # -X
		]

		col_prims = [p for p in Usd.PrimRange(env_root) if p.HasAPI(UsdPhysics.CollisionAPI)]
		print(f"Found {len(col_prims)} active CollisionAPI prims under {env_root.GetPath()}")
		for prim in col_prims:
			pstr = str(prim.GetPath())
			if prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Sphere) or prim.IsA(UsdGeom.Capsule):
				# Spawn a brand-new UsdGeom.Mesh sibling so Hydra/Fabric picks up the current link Xform pose
				parent = prim.GetParent()
				is_jaw = "jaw" in pstr.lower() or "camera_box" in pstr.lower()
				col_mat = mat_jaw_box if is_jaw else mat_cyan
				local_xf = UsdGeom.Xformable(prim).GetLocalTransformation()
				cmesh_path = f"{parent.GetPath()}/{prim.GetName()}_colmesh"
				cmesh = UsdGeom.Mesh.Define(stage, cmesh_path)
				cmesh.CreateSubdivisionSchemeAttr("none")
				cmesh.CreateDoubleSidedAttr(True)

				if prim.IsA(UsdGeom.Cube):
					cube = UsdGeom.Cube(prim)
					half = float(cube.GetSizeAttr().Get() or 2.0) * 0.5
					pts_local = [local_xf.Transform(Gf.Vec3d(c[0] * half, c[1] * half, c[2] * half)) for c in cube_corners_unit]
					cmesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts_local]))
					cmesh.CreateFaceVertexCountsAttr([3] * 12)
					cmesh.CreateFaceVertexIndicesAttr(cube_tris)
					wire_path = f"{parent.GetPath()}/{prim.GetName()}_wire"
					_build_wireframe_curves(stage, wire_path, pts_local, cube_edge_idx, width=0.0005, mat=mat_wire)
				else:
					import trimesh

					if prim.IsA(UsdGeom.Sphere):
						rad = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 0.005)
						tm = trimesh.creation.icosphere(subdivisions=2, radius=rad)
					else:
						cap = UsdGeom.Capsule(prim)
						rad = float(cap.GetRadiusAttr().Get() or 0.005)
						ht = float(cap.GetHeightAttr().Get() or 0.01)
						tm = trimesh.creation.capsule(height=ht, radius=rad, count=[8, 8])
					pts_local = [local_xf.Transform(Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]))) for v in tm.vertices]
					cmesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts_local]))
					cmesh.CreateFaceVertexCountsAttr([3] * len(tm.faces))
					cmesh.CreateFaceVertexIndicesAttr([int(i) for f in tm.faces for i in f])
				UsdShade.MaterialBindingAPI.Apply(cmesh.GetPrim()).Bind(col_mat)

			elif prim.IsA(UsdGeom.Mesh):
				hulls = _query_cooked_hulls(prim)
				print(f"  {pstr}: cooked convex hulls = {len(hulls)}")
				is_plate = "GreenPlate" in pstr or "PinkPlate" in pstr
				is_brick = "Brick" in pstr
				if hulls:
					# Hide original visual mesh and spawn cooked convex hulls as siblings under parent
					UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
					parent_path = str(prim.GetParent().GetPath())
					for h_idx, cvx in enumerate(hulls):
						verts = [Gf.Vec3f(float(v.x), float(v.y), float(v.z)) for v in cvx.vertices]
						indices = list(cvx.indices)
						tri_indices: list[int] = []
						edge_set: set[tuple[int, int]] = set()
						for poly in cvx.polygons:
							base = int(poly.index_base)
							nv = int(poly.num_vertices)
							if nv < 3:
								continue
							p_idx = [int(indices[base + i]) for i in range(nv)]
							for i in range(1, nv - 1):
								tri_indices.extend([p_idx[0], p_idx[i], p_idx[i + 1]])
							for i in range(nv):
								a, b = p_idx[i], p_idx[(i + 1) % nv]
								edge_set.add((min(a, b), max(a, b)))

						hull_path = f"{parent_path}/{prim.GetName()}_hull_{h_idx}"
						h_mesh = UsdGeom.Mesh.Define(stage, hull_path)
						h_mesh.CreatePointsAttr(Vt.Vec3fArray(verts))
						h_mesh.CreateFaceVertexCountsAttr([3] * (len(tri_indices) // 3))
						h_mesh.CreateFaceVertexIndicesAttr(tri_indices)
						h_mesh.CreateSubdivisionSchemeAttr("none")
						h_mesh.CreateDoubleSidedAttr(True)
						# Copy local transform of original Mesh prim if any
						xf_ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
						if xf_ops:
							h_xf = UsdGeom.Xformable(h_mesh.GetPrim())
							h_xf.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
						if is_plate:
							mat = bowl_palette[h_idx % len(bowl_palette)]
						elif is_brick:
							mat = mat_orange
						else:
							mat = mat_coral
						UsdShade.MaterialBindingAPI.Apply(h_mesh.GetPrim()).Bind(mat)
						_build_wireframe_curves(
							stage,
							f"{hull_path}_wire",
							verts,
							sorted(edge_set),
							width=0.00038 if is_plate else 0.00045,
							mat=mat_wire,
						)
						if xf_ops:
							w_prim = stage.GetPrimAtPath(f"{hull_path}_wire")
							UsdGeom.Xformable(w_prim).AddTransformOp().Set(
								UsdGeom.Xformable(prim).GetLocalTransformation()
							)
				else:
					# Fallback: shade original collider mesh + triangle edges
					img = UsdGeom.Imageable(prim)
					img.CreatePurposeAttr(UsdGeom.Tokens.default_)
					img.CreateVisibilityAttr(UsdGeom.Tokens.inherited)
					mat = bowl_palette[0] if is_plate else (mat_orange if is_brick else mat_coral)
					UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
					pts, edges = _extract_mesh_edges_from_usd(prim)
					_build_wireframe_curves(stage, f"{pstr}_wire", pts, edges, width=0.0004, mat=mat_wire)

		# Flush RTX frames for collision mesh visualization
		for _ in range(8):
			sim.render()
			scene.update(sim.get_physics_dt())

		# 4. sim_isaac_mesh.png (1280x720)
		if group in ("all", "cell"):
			front_mesh_rgb = scene["front_cam"].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
			_save_rgb(OUT_DIR / "sim_isaac_mesh.png", front_mesh_rgb)

		if group not in ("all", "bowl"):
			return

		# 8. bowl_isaac_mesh.png (960x640): isolate GreenPlate cleanly
		for hide_path in ("/World/envs/env_0/Robot", "/World/envs/env_0/Brick", "/World/envs/env_0/PinkPlate"):
			p = stage.GetPrimAtPath(hide_path)
			if p:
				UsdGeom.Imageable(p).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

		for _ in range(8):
			sim.render()
			scene.update(sim.get_physics_dt())

		bowl_mesh_rgb = scene["bowl_cam"].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
		_save_rgb(OUT_DIR / "bowl_isaac_mesh.png", bowl_mesh_rgb)


def main() -> None:
	parser = argparse.ArgumentParser(description="Render 8 Armigo Digital Twin showcase images.")
	parser.add_argument("--engine", choices=("mujoco", "isaac", "all"), default="all")
	parser.add_argument("--group", choices=("cell", "bowl", "all"), default="all")
	args, remaining = parser.parse_known_args()

	if args.engine in ("mujoco", "all"):
		render_mujoco(group=args.group)
	if args.engine in ("isaac", "all"):
		render_isaac(remaining, group=args.group)


if __name__ == "__main__":
	main()
