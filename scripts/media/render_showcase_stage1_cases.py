"""Reproduce Stage 1 Teacher baseline & recovered Case #32, extract 7-phase counts, and render MP4 + poster.

Outputs under ``showcase/media/``:
  1. stage1_idx32_recovered.mp4 (960x720, H.264 avc1 via CAP_MSMF)
  2. stage1_idx32_recovered.png (960x720 keyframe poster)
"""

from __future__ import annotations

import json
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

from digital_twin_armigo.core.benchmarks import SENSITIVITY_MATRIX
from digital_twin_armigo.core.constants import CELL_MARKERS, PHASES, SO101_MJCF_DIR
from digital_twin_armigo.mujoco_cell import physics_expert as pe
from digital_twin_armigo.mujoco_cell.scene import scene_xml, write_marker_textures
from digital_twin_armigo.core.physics import load_physics_spec

OUT_DIR = ROOT / "showcase" / "media"

PHASE_LABELS_ASCII = {
	"rest": "Rest",
	"approach": "Approach",
	"grasp": "Grasp",
	"lift": "Lift",
	"show_move": "Show & Present",
	"show_hold": "Show & Inspect",
	"handoff": "Handoff",
	"place": "Place in Bowl",
	"return": "Return Home",
}


def compute_phase_summary(phases_arr: np.ndarray) -> dict:
	"""Compute exact 9-subphase counts and merged 7-phase timeline (show = lift + show_move + show_hold)."""
	n = int(len(phases_arr))
	sub = {PHASES[i]: int(np.sum(phases_arr == i)) for i in range(len(PHASES))}
	ordered = [
		("rest", sub["rest"]),
		("approach", sub["approach"]),
		("grasp", sub["grasp"]),
		("show", sub["lift"] + sub["show_move"] + sub["show_hold"]),
		("handoff", sub["handoff"]),
		("place", sub["place"]),
		("return", sub["return"]),
	]
	assert sum(c for _, c in ordered) == n
	timeline = []
	cursor = 0
	for name, cnt in ordered:
		timeline.append(
			{
				"phase": name,
				"start_frame": cursor,
				"end_frame": cursor + cnt - 1,
				"frames": cnt,
				"seconds": round(cnt / 30.0, 2),
				"pct": round(100.0 * cnt / n, 1),
			}
		)
		cursor += cnt
	return {"total_frames": n, "hz": 30, "subphases": sub, "phases_7": timeline}


class _TrajectoryRecorder:
	"""Hook ClosedLoopExpert.act and PhysicsEpisode.step to record exact qpos & physical telemetry."""

	def __init__(self) -> None:
		self.phase = "rest"
		self.records: list[tuple[np.ndarray, float, float, str]] = []
		self._orig_act = pe.ClosedLoopExpert.act
		self._orig_step = pe.PhysicsEpisode.step

	def __enter__(self) -> _TrajectoryRecorder:
		rec = self

		def act(expert, obs):
			target, phase = rec._orig_act(expert, obs)
			rec.phase = phase
			return target, phase

		def step(episode, target):
			rec._orig_step(episode, target)
			jaw_env_n = float(episode.jaw_env_force[-1]) if episode.jaw_env_force else 0.0
			brick_z_mm = float(episode.last("brick_pos")[2]) * 1000.0
			rec.records.append((episode.cell.data.qpos.copy(), jaw_env_n, brick_z_mm, rec.phase))

		pe.ClosedLoopExpert.act = act
		pe.PhysicsEpisode.step = step
		return self

	def __exit__(self, *exc) -> None:
		pe.ClosedLoopExpert.act = self._orig_act
		pe.PhysicsEpisode.step = self._orig_step


def _load_clean_render_model(layout, spec) -> mujoco.MjModel:
	"""Build a moire-free finite-table MuJoCo model matching the exact layout for crisp rendering."""
	xml = scene_xml(layout, use_visual_meshes=True, physics=spec, dynamic_clutter=True, face_probes=False)
	xml = xml.replace('<global offwidth="640" offheight="480"/>', '<global offwidth="1280" offheight="720"/>')
	xml = xml.replace('<quality shadowsize="1024"/>', '<quality shadowsize="4096"/>')
	xml = xml.replace(
		'<geom name="table" type="plane" size="3 3 0.05" material="table"/>',
		'<geom name="table" type="box" size="1.2 1.2 0.02" pos="0.25 0 -0.02" rgba="0.80 0.82 0.85 1"/>',
	)
	tmp = SO101_MJCF_DIR / f"_showcase_s1_tmp_{os.getpid()}.xml"
	tmp.write_text(xml, encoding="utf-8")
	try:
		return mujoco.MjModel.from_xml_path(str(tmp))
	finally:
		tmp.unlink(missing_ok=True)


def _render_frame_with_hud(
	renderer: mujoco.Renderer,
	model: mujoco.MjModel,
	data: mujoco.MjData,
	cam: mujoco.MjvCamera,
	opt: mujoco.MjvOption,
	qpos: np.ndarray,
	jaw_env_n: float,
	brick_z_mm: float,
	phase: str,
	idx: int,
	total: int,
) -> np.ndarray:
	data.qpos[:] = qpos
	mujoco.mj_forward(model, data)
	renderer.disable_depth_rendering()
	renderer.update_scene(data, cam, scene_option=opt)
	rgb = np.ascontiguousarray(renderer.render())

	ph_txt = PHASE_LABELS_ASCII.get(phase, phase)
	overlay = rgb.copy()
	cv2.rectangle(overlay, (0, 0), (960, 44), (18, 20, 26), -1)
	rgb = cv2.addWeighted(overlay, 0.86, rgb, 0.14, 0.0)
	cv2.line(rgb, (0, 44), (960, 44), (52, 58, 70), 1)
	hud_left = f"Seed 1000 Case 32  |  Pre-Aperture 0.40 rad  |  Env Contact {jaw_env_n:.1f} N"
	hud_right = f"Phase: {ph_txt}  |  Brick Z {brick_z_mm:.0f} mm  |  Frame {idx + 1}/{total}"
	cv2.putText(rgb, hud_left, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (70, 212, 130), 1, cv2.LINE_AA)
	rw = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
	cv2.putText(rgb, hud_right, (960 - rw - 16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 239, 242), 1, cv2.LINE_AA)
	return rgb


def _verify_mp4(path: Path) -> tuple[int, int, int, float]:
	cap = cv2.VideoCapture(str(path))
	if not cap.isOpened():
		raise RuntimeError(f"VideoCapture failed to open {path}")
	n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
	fps = float(cap.get(cv2.CAP_PROP_FPS))
	ok, _ = cap.read()
	cap.release()
	if not ok or n <= 0:
		raise RuntimeError(f"VideoCapture read failed for {path}")
	return w, h, n, fps


def main() -> int:
	OUT_DIR.mkdir(parents=True, exist_ok=True)
	write_marker_textures(SO101_MJCF_DIR, set(CELL_MARKERS))
	spec = load_physics_spec()
	top = bp.load_top_camera()
	conds = {c.name: c for c in SENSITIVITY_MATRIX}

	# 1. Baseline normal episode (baseline_2x2, seed 0)
	base_row = bp.run_episode(conds["baseline_2x2"], spec, top, 0)
	assert base_row["verdict"] == "SUCCESS", f"Unexpected baseline verdict: {base_row['verdict']}"
	base_phases = compute_phase_summary(base_row["_phases"])

	# 2. Recovered Stage 3 gripper-blocked case (layouts_seed1000_idx32)
	layouts = bp.sample_layouts(60, 1000, top)
	with _TrajectoryRecorder() as rec:
		idx32_row = bp.run_layout_episode(layouts[32], spec, 32)

	info32 = idx32_row["info"]
	verdict32 = idx32_row["verdict"]
	open_g32 = float(info32["grasp_geometry"]["open_g"])
	jaw_env32 = float(info32["jaw_env_contact_max_N"])
	n_frames32 = int(info32["n_frames"])

	assert verdict32 == "SUCCESS", f"Expected SUCCESS, got {verdict32}"
	assert abs(open_g32 - 0.4) < 1e-6, f"Expected open_g_used==0.4, got {open_g32}"
	assert jaw_env32 == 0.0, f"Expected jaw_env_contact_max_N==0.0, got {jaw_env32}"
	assert len(rec.records) == n_frames32 == 900

	idx32_phases = compute_phase_summary(idx32_row["_phases"])

	# 3. Render moire-free 960x720 MP4 (stride 5 @ 30fps = 180 frames = 6.0s -> compact < ~3.5MB) + poster PNG
	rmodel = _load_clean_render_model(layouts[32], spec)
	rdata = mujoco.MjData(rmodel)
	renderer = mujoco.Renderer(rmodel, 720, 960)
	cam = mujoco.MjvCamera()
	cam.type = mujoco.mjtCamera.mjCAMERA_FREE
	cam.lookat[:] = (0.20, -0.02, 0.055)
	cam.distance = 0.78
	cam.azimuth = 152.0
	cam.elevation = -33.0
	opt = mujoco.MjvOption()
	opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

	out_mp4 = OUT_DIR / "stage1_idx32_recovered.mp4"
	out_poster = OUT_DIR / "stage1_idx32_recovered.png"
	stride = 5
	fps = 24.0
	fourcc = cv2.VideoWriter_fourcc(*"avc1")
	writer = cv2.VideoWriter(str(out_mp4), cv2.CAP_MSMF, fourcc, fps, (960, 720))
	if not writer.isOpened():
		raise RuntimeError(f"Failed to open cv2.VideoWriter(CAP_MSMF, avc1) for {out_mp4}")
	try:
		for idx in range(0, n_frames32, stride):
			qpos, jaw_env_n, brick_z_mm, ph = rec.records[idx]
			rgb = _render_frame_with_hud(renderer, rmodel, rdata, cam, opt, qpos, jaw_env_n, brick_z_mm, ph, idx, n_frames32)
			writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
	finally:
		writer.release()

	# Render crisp poster frame at frame 725 (arm extending over Green Pass Bowl placing red 2x4 brick)
	p_idx = 725
	qpos, jaw_env_n, brick_z_mm, ph = rec.records[p_idx]
	poster_rgb = _render_frame_with_hud(renderer, rmodel, rdata, cam, opt, qpos, jaw_env_n, brick_z_mm, ph, p_idx, n_frames32)
	if not cv2.imwrite(str(out_poster), cv2.cvtColor(poster_rgb, cv2.COLOR_RGB2BGR)):
		raise OSError(f"Failed to write {out_poster}")

	w, h, n_vid, fps_out = _verify_mp4(out_mp4)
	summary = {
		"baseline_2x2_seed0": {
			"verdict": base_row["verdict"],
			"open_g_used": float(base_row["info"]["grasp_geometry"]["open_g"]),
			"jaw_env_contact_max_N": float(base_row["info"]["jaw_env_contact_max_N"]),
			**base_phases,
		},
		"layouts_seed1000_idx32": {
			"verdict": verdict32,
			"open_g_used": open_g32,
			"jaw_env_contact_max_N": jaw_env32,
			"n_frames": n_frames32,
			**idx32_phases,
		},
		"video": {
			"path": str(out_mp4),
			"width": w,
			"height": h,
			"frames": n_vid,
			"fps": fps_out,
			"bytes": out_mp4.stat().st_size,
		},
		"poster": {
			"path": str(out_poster),
			"width": poster_rgb.shape[1],
			"height": poster_rgb.shape[0],
			"bytes": out_poster.stat().st_size,
		},
	}
	print(json.dumps(summary, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
