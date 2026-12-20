"""Render ``motion_relocate.mp4``: a brick too far away to scan is brought closer, then scanned with the wrist camera.

One physics episode of :class:`RelocateExpert` (contact grasp, nothing attached) from a position the scan-zone test
(``results/scan-zone``) marks ``relocate``: 0.36 m from the shoulder axis at -30 deg, brick yaw 30 deg. The best scan in
place shows the brick's -y face with 283 px, short of the 800 px a face needs, so the black cross is put on that face.
The episode is recorded first and rendered afterwards, at ``SPEED`` x real time. No text is drawn, so the Chinese and
the English page share the clip.

	python scripts/media/render_showcase_relocate.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "bench")]

import bench_physics_expert as bpe
from render_showcase_defect import OUT_DIR, _add_scene_capsule, _build_showcase_cell, _camera_mjcf

from digital_twin_armigo.core.benchmarks import SENSITIVITY_MATRIX
from digital_twin_armigo.core.constants import DUPLO_2X2, FPS
from digital_twin_armigo.core.physics import load_physics_spec
from digital_twin_armigo.mujoco_cell.episode import PhysicsEpisode, observe
from digital_twin_armigo.mujoco_cell.inspection_views import capture_view
from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams
from digital_twin_armigo.mujoco_cell.table_relocation import (
	RelocateExpert,
	RelocateParams,
	relocation_target,
	shoulder_anchor,
)

START_XY = (0.3506, -0.18)
YAW_DEG = 30.0
CROSS_FACE = 3  # -y
ZONE_OUTER_M = 0.26  # outer radius of the straight-down scan zone
SPEED = 2
SCAN_HOLD_S = 1.8  # long enough to read the wrist picture at SPEED
EYE, LOOK, FOVY = np.array([0.66, 0.30, 0.42]), np.array([0.185, -0.05, 0.075]), 43.0
INSET_W, INSET_H, INSET_GAP = 320, 240, 18  # wrist camera picture, bottom right


def soften_light(model) -> None:
	"""More ambient light, so the shaded side faces (and the cross) stay readable, and a tighter shadow map."""
	model.vis.headlight.ambient[:] = 0.42
	model.vis.headlight.diffuse[:] = 0.30
	model.light_diffuse[:] *= 0.55
	model.vis.quality.shadowsize = 8192
	model.vis.map.shadowclip = 0.35


def add_inset(rgb: np.ndarray, wrist: np.ndarray) -> None:
	y, x = rgb.shape[0] - INSET_H - INSET_GAP, rgb.shape[1] - INSET_W - INSET_GAP
	rgb[y - 3 : y + INSET_H + 3, x - 3 : x + INSET_W + 3] = (20, 22, 27)
	rgb[y : y + INSET_H, x : x + INSET_W] = cv2.resize(wrist, (INSET_W, INSET_H), interpolation=cv2.INTER_AREA)


def write_mp4(path: Path, frames: list[np.ndarray]) -> None:
	with av.open(str(path), "w", options={"movflags": "+faststart"}) as box:
		stream = box.add_stream("libx264", rate=FPS, options={"crf": "21", "preset": "slow"})
		stream.height, stream.width = frames[0].shape[:2]
		stream.pix_fmt = "yuv420p"
		for rgb in frames:
			box.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
		box.mux(stream.encode())


def record(cell, target_xy) -> tuple[list[np.ndarray], list[tuple[int, str, tuple[int, ...]]], dict]:
	"""Run the episode; returns the state per control frame, the inspection views as (frame, stage, face pixels), and
	the expert's result."""
	base = {c.name: c for c in SENSITIVITY_MATRIX}["baseline_2x2"]
	params = ExpertParams(max_frames=2400)
	states: list[np.ndarray] = []
	views: list[tuple[int, str, tuple[int, ...]]] = []

	def on_view(stage: str, ex) -> None:
		view = capture_view(cell, "wrist_cam" if stage == "scan" else "top")
		views.append((len(states), stage, view.faces_px))

	ep = PhysicsEpisode(
		cell, bpe._q_start(), brick_xy=START_XY, brick_yaw_deg=YAW_DEG,
		non_ideal=bpe.bench._mj_non_ideal(base, load_physics_spec()),
	)  # fmt: skip
	ex = RelocateExpert(
		cell, bpe._q_start(), target_xy, params, RelocateParams(do_bottom=False, scan_hold_s=SCAN_HOLD_S), on_view
	)
	while ep.n_frames < params.max_frames:
		action, _ = ex.act(observe(cell, ep))
		if ex.done:
			break
		ep.step(action)
		states.append(cell.data.qpos.copy())
	return states, views, dict(ex.result, lost=bool(ex.lost))


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, default=OUT_DIR)
	out = ap.parse_args().out

	rmodel, rdata, cell = _build_showcase_cell(
		brick_xy=START_XY,
		brick_size=DUPLO_2X2,
		brick_yaw_deg=YAW_DEG,
		defective=True,
		defect_face=CROSS_FACE,
		defect_seed=14,
		extra_cams_xml=_camera_mjcf("overview", EYE, LOOK, FOVY),
	)
	try:
		mujoco.mj_forward(cell.model, cell.data)
		anchor = shoulder_anchor(cell)
		target, carry = relocation_target(START_XY, anchor, ZONE_OUTER_M)
		states, views, result = record(cell, target)
		print(f"carry {carry * 100:.0f} cm, {len(states)} frames ({len(states) / FPS:.1f} s), {result}")
		for v in views:
			print("view", v)
		seen = np.max([v[2] for v in views if v[1] == "scan"], axis=0)
		if result["stages"] != ["grasped", "placed", "scanned"] or min(seen[:5]) < RelocateParams().min_scan_px:
			raise RuntimeError("the episode did not show the top and all four sides")

		soften_light(rmodel)
		opt = mujoco.MjvOption()
		opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
		r_ov, r_wc = mujoco.Renderer(rmodel, 640, 960), mujoco.Renderer(rmodel, 480, 640)
		arc = [
			np.array([anchor[0] + ZONE_OUTER_M * math.cos(a), anchor[1] + ZONE_OUTER_M * math.sin(a), 0.001])
			for a in np.radians(np.linspace(-90, 90, 73))
		]
		scans = [v for v in views if v[1] == "scan"]
		frames = []
		for qpos in states[: scans[-1][0] + FPS // 2 : SPEED]:  # stop after the last view
			rdata.qpos[:] = qpos
			mujoco.mj_forward(rmodel, rdata)
			r_wc.update_scene(rdata, camera="wrist_cam", scene_option=opt)
			wrist = r_wc.render().copy()
			r_ov.update_scene(rdata, camera="overview", scene_option=opt)
			for a, b in zip(arc[::2], arc[1::2], strict=False):
				_add_scene_capsule(r_ov.scene, a, b, 0.0016, (0.10, 0.62, 0.86, 1.0))
			rgb = r_ov.render().copy()
			add_inset(rgb, wrist)
			frames.append(rgb)
		path = out / "motion_relocate.mp4"
		write_mp4(path, frames)
		# poster: the view that shows the cross
		best = max(scans, key=lambda v: v[2][CROSS_FACE])
		poster = frames[best[0] // SPEED - 1]
		if not cv2.imwrite(str(path.with_suffix(".png")), cv2.cvtColor(poster, cv2.COLOR_RGB2BGR)):
			raise OSError("poster")
		print(f"{path} {len(frames) / FPS:.1f} s, {path.stat().st_size / 1e6:.2f} MB")
	finally:
		cell.close()


if __name__ == "__main__":
	main()
