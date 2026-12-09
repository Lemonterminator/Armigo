"""Wrist checkpoint gates: oracle_camera inputs, success over frames where the true brick is fully in view."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from digital_twin_armigo.agent.wrist_localize import wrist_k

_SPEC = importlib.util.spec_from_file_location(
	"eval_wrist_checkpoints", Path(__file__).resolve().parents[2] / "scripts/perception/eval_wrist_checkpoints.py"
)
ev = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ev)

SIZE = (0.0636, 0.0318, 0.0192)


def _meta(offset_x):
	t = math.radians(33.0)
	tilt = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
	w2c = np.eye(4)
	w2c[:3, :3] = np.diag([1.0, -1.0, -1.0]) @ tilt
	w2c[:3, 3] = (0.30, -0.10, 0.20)
	o, d = w2c[:3, 3], w2c[:3, 2]
	centre = (o + (SIZE[2] - o[2]) / d[2] * d)[:2]
	return {
		"k": wrist_k(60.0, (240, 320)).tolist(),
		"world_from_cam_actual": w2c.tolist(),
		"brick_pos": [float(centre[0] + offset_x), float(centre[1]), SIZE[2] / 2],
		"brick_rot": np.eye(3).tolist(),
		"brick_size": list(SIZE),
		"true_top_z": SIZE[2],
	}


def test_brick_fully_visible_only_when_all_corners_are_in_the_image():
	assert ev.brick_fully_visible(_meta(0.0), (240, 320))
	assert not ev.brick_fully_visible(_meta(0.15), (240, 320))  # far off to the side: cut by the image border


def _row(mode, visible, found, split="val", stress=False):
	r = {"mode": mode, "visible": visible, "found": found, "split": split, "stress": stress, "method": "silhouette"}
	r |= {"reason": None if found else "CLIPPED", "ms": 1.0, "prior_xy_mm": 10.0}
	if found:
		r |= {"xy_mm": 0.4, "yaw_deg": 0.6}
	return r


def test_gate_uses_oracle_camera_and_visible_frames_only():
	rows = [_row("oracle_camera", True, True) for _ in range(99)] + [_row("oracle_camera", True, False)]
	rows += [_row("oracle_camera", False, False) for _ in range(20)]  # clipped bricks: declined, not counted
	rows += [_row("closed_loop", True, False) for _ in range(50)]  # belief error: reported, not gated
	rows += [_row("oracle_camera", True, False, stress=True) for _ in range(50)]  # stress: reported only
	g = ev.gates(rows, ["lab", "silhouette"])
	assert list(g) == ["checkpoint-val:oracle_camera:visible:silhouette"]
	v = g["checkpoint-val:oracle_camera:visible:silhouette"]
	assert v["n"] == 100 and v["success"] == 0.99 and v["passed"]
	s = ev.summarise([r for r in rows if r["mode"] == "oracle_camera" and not r["stress"]])
	assert s["n"] == 120 and s["visible_n"] == 100 and s["visible_success"] == 0.99
