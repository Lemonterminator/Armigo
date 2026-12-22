"""Audit assist: physical brick events from the recorded time series, and a draft verdict for a human to confirm.

``extract(path)`` reads one episode directory (``replay/motion.npz``, ``replay/scene.json``, ``branch-0/actions.npz``,
``events.jsonl``, ``episode.json``) and returns the grasp attempts, unheld disturbances of the brick (nudged, popped
up, knocked over), drops while held, the final resting face, the agent's own failure events and the physical outcome.
Every event carries a frame, so a reviewer can jump straight to it in the 3D replay instead of watching the episode.

``draft(ev)`` turns those events into a draft review (``root_cause``, ``mechanism``, ``confidence``, ``look_at``
frames, note). It is a draft only: the human verdict stays the ground truth of the diagnosis benchmark, and this module
deliberately does not import the automatic attribution (``triage``, ``attribution``, ``precursors``), so the draft is
not the same rule set marking its own homework.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.constants import BOWL_R
from .scoring import _brick_index, _layout_geometry, physical_outcome

FPS = 30
UNHELD_PHASES = ("rest", "approach", "grasp")
HELD_PHASES = ("lift", "carry", "show_move", "show_hold", "place")
MOVE_SPEED = 0.05  # m/s: the brick is moving
POP_DZ = 0.004  # m above its resting height while unheld: popped up
NUDGE_XY = 0.005  # m of unheld travel worth reporting
TOPPLE_DEG = 45.0  # change of the brick's up axis across one disturbance
LIFT_DZ = 0.015  # m above rest during a held phase: lifted
POSE_ERR_MM = 10.0  # perceived-vs-true brick xy error worth naming as the upstream cause
LOOK_PAD = 15  # frames before an event where the replay is worth starting
SETTLE = 30  # frames after a disturbance at which the resting face is read
MAX_LOOK = 3


def _json(path: Path):
	try:
		return json.loads(Path(path).read_text(encoding="utf-8-sig"))
	except (OSError, ValueError):
		return None


def _events(path: Path) -> list[dict]:
	out = []
	try:
		with Path(path).open(encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if not line:
					continue
				try:
					out.append(json.loads(line))
				except ValueError:
					break
	except OSError:
		pass
	return out


def _rot(q_xyzw: np.ndarray) -> np.ndarray:
	"""Rotation matrices (N, 3, 3) of unit quaternions in xyzw order (the replay convention)."""
	q = q_xyzw / np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
	x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
	return np.stack(
		[
			np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
			np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
			np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
		],
		-2,
	)


def up_tilt_deg(quat_xyzw: np.ndarray) -> np.ndarray:
	"""Per frame, the angle between the brick's frame-0 up axis and world up (0 = as placed, ~90 = on its side)."""
	r = _rot(np.asarray(quat_xyzw, dtype=np.float64))
	up_body = r[0].T @ np.array([0.0, 0.0, 1.0])
	up_world = r @ up_body
	return np.degrees(np.arccos(np.clip(up_world[:, 2], -1.0, 1.0)))


def resting_face(tilt_deg: float) -> str:
	if tilt_deg < 20:
		return "upright"
	if 70 <= tilt_deg <= 110:
		return "on_side"
	if tilt_deg > 160:
		return "upside_down"
	return "tilted"


def _runs(mask: np.ndarray, gap: int = 5) -> list[tuple[int, int]]:
	idx = np.flatnonzero(mask)
	if not len(idx):
		return []
	out, start, prev = [], int(idx[0]), int(idx[0])
	for k in idx[1:]:
		k = int(k)
		if k > prev + gap:
			out.append((start, prev))
			start = k
		prev = k
	out.append((start, prev))
	return out


def _phase_spans(phase: np.ndarray) -> list[tuple[str, int, int]]:
	ch = np.flatnonzero(np.r_[True, phase[1:] != phase[:-1]])
	ends = list(ch[1:] - 1) + [len(phase) - 1]
	return [(str(phase[s]), int(s), int(e)) for s, e in zip(ch, ends)]


def extract(path) -> dict:
	"""Physical events of one episode. Raises FileNotFoundError when the replay or actions are missing."""
	path = Path(path)
	scene = _json(path / "replay" / "scene.json")
	motion = path / "replay" / "motion.npz"
	actions = path / "branch-0" / "actions.npz"
	if scene is None or not motion.is_file() or not actions.is_file():
		raise FileNotFoundError(f"{path}: replay/scene.json, replay/motion.npz and branch-0/actions.npz are required")
	with np.load(motion) as z:
		poses = np.asarray(z["poses"], dtype=np.float64)
	with np.load(actions, allow_pickle=False) as a:
		phase = np.asarray(a["phase"]).astype(str)
		gripper = np.asarray(a["gripper_cmd"], dtype=np.float64)
	n = min(len(poses), len(phase))
	poses, phase, gripper = poses[:n], phase[:n], gripper[:n]
	layout = _layout_geometry(scene, None)
	track = poses[:, _brick_index(scene, poses, layout)]
	xyz, quat = track[:, :3], track[:, 3:7]
	tilt = up_tilt_deg(quat)
	rest_z = float(xyz[0, 2])
	speed = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1) * FPS]
	unheld = np.isin(phase, UNHELD_PHASES)

	disturbances = []
	for s, e in _runs((speed > MOVE_SPEED) & unheld):
		before, after = max(s - 1, 0), min(e + SETTLE, n - 1)
		dz = float(xyz[s : e + 1, 2].max() - xyz[before, 2])
		d_tilt = float(abs(tilt[after] - tilt[before]))
		d_xy = float(np.linalg.norm(xyz[after, :2] - xyz[before, :2]))
		if d_tilt >= TOPPLE_DEG:
			kind = "knocked_over"
		elif dz >= POP_DZ:
			kind = "popped"
		elif d_xy >= NUDGE_XY:
			kind = "nudged"
		else:
			continue
		disturbances.append(
			{
				"kind": kind,
				"frame": s,
				"end_frame": e,
				"phase": str(phase[s]),
				"peak_dz_mm": round(1000 * dz, 1),
				"tilt_change_deg": round(d_tilt, 1),
				"shift_mm": round(1000 * d_xy, 1),
				"face_after": resting_face(float(tilt[after])),
			}
		)

	spans = _phase_spans(phase)
	attempts = []
	for i, (name, s, e) in enumerate(spans):
		if name != "grasp":
			continue
		nxt = spans[i + 1][0] if i + 1 < len(spans) else None
		lifted_span = (
			next(((ss, ee) for nm, ss, ee in spans[i + 1 :] if nm in HELD_PHASES), None) if nxt in HELD_PHASES else None
		)
		lifted = bool(lifted_span and xyz[lifted_span[0] : lifted_span[1] + 1, 2].max() - rest_z >= LIFT_DZ)
		hits = [d for d in disturbances if s <= d["frame"] <= e]
		attempts.append(
			{
				"index": len(attempts) + 1,
				"frame": s,
				"end_frame": e,
				"lifted": lifted,
				"disturbed": [d["kind"] for d in hits],
				"face_before": resting_face(float(tilt[s])),
			}
		)

	# a drop: after a lifted attempt the brick comes back down to the table outside a bowl, in any phase
	drops = []
	bowls = [c for c in (layout.get("green"), layout.get("pink")) if c is not None]
	high = xyz[:, 2] - rest_z >= LIFT_DZ
	for att in (a for a in attempts if a["lifted"]):
		up = np.flatnonzero(high[att["frame"] :])
		if not len(up):
			continue
		k0 = att["frame"] + int(up[0])
		low = np.flatnonzero(xyz[k0:, 2] - rest_z < LIFT_DZ / 2)  # a brick on its side rests ~5.6 mm higher
		if not len(low):
			continue
		k = k0 + int(low[0])
		if any(np.hypot(*(xyz[k, :2] - np.asarray(c[:2]))) < BOWL_R for c in bowls):
			continue  # set down in a bowl: a placement, not a drop
		drops.append({"frame": k, "phase": str(phase[k])})

	events = _events(path / "events.jsonl")
	episode = _json(path / "episode.json") or {}
	result = episode.get("result") or {}
	task = _json(path / "task.json") or {}
	case = task.get("case")
	expected = None
	if isinstance(case, list) and len(case) >= 2:
		expected = "defective" if case[1] else "normal"
	elif "defective" in (scene.get("layout") or {}):
		expected = "defective" if scene["layout"]["defective"] else "normal"
	phys = physical_outcome(path, result, case, expected)
	perceived = [e for e in events if e.get("kind") == "brick_perceived" and e.get("error_xy_mm") is not None]
	calib = next((e for e in events if e.get("kind") == "camera_calibrated"), {})
	return {
		"path": str(path),
		"n_frames": n,
		"expected_label": expected,
		"agent_label": result.get("label"),
		"agent_verdict": result.get("verdict_final_cycle") or result.get("verdict"),
		"physical_outcome": phys["outcome"],
		"physical_success": phys["success"],
		"final_face": resting_face(float(tilt[-1])),
		"attempts": attempts,
		"disturbances": disturbances,
		"drops": drops,
		"agent_failures": [
			{"frame": e.get("frame"), "code": e.get("code"), "skill": e.get("skill")}
			for e in events
			if e.get("kind") == "failure"
		],
		"brick_error_xy_mm": round(max(e["error_xy_mm"] for e in perceived), 1) if perceived else None,
		"camera_error": {
			"pos_mm": calib.get("actual_cam_pos_err_mm"),
			"axis_deg": calib.get("actual_cam_axis_err_deg"),
		},
	}


def _look(frame: int, why: str) -> dict:
	return {"frame": max(int(frame) - LOOK_PAD, 0), "event_frame": int(frame), "why": why}


def draft(ev: dict) -> dict:
	"""A draft review of the events: root_cause / mechanism / confidence / look_at frames / note (Chinese)."""
	look = [_look(d["frame"], d["kind"]) for d in ev["disturbances"] if d["kind"] in ("knocked_over", "popped")]
	look += [_look(d["frame"], "dropped") for d in ev["drops"]]
	err = ev.get("brick_error_xy_mm")
	pose_err = err is not None and err >= POSE_ERR_MM
	upstream = f"感知积木位置误差 {err} mm" if err is not None else "无感知误差记录"
	knocked = [d for d in ev["disturbances"] if d["kind"] in ("knocked_over", "popped")]
	misses = [a for a in ev["attempts"] if not a["lifted"]]

	expected, label = ev.get("expected_label"), ev.get("agent_label")
	in_bowl = ev["physical_outcome"] in ("green_bowl", "pink_bowl")
	if ev["physical_success"] is False and in_bowl and label in ("normal", "defective") and label != expected:
		wrong = "false_positive_visible" if expected == "normal" else "false_negative_visible"
		return {
			"root_cause": wrong,
			"mechanism": None,
			"recovered": False,
			"confidence": "medium",
			"look_at": [],
			"note": f"物理过程正常，但标签判错：实际 {expected}，agent 判 {label}，积木进了 {ev['physical_outcome']}。要看取景帧判断缺陷面是否可见。",
		}
	if ev["physical_success"]:
		failed = bool(ev["agent_failures"])
		note = "积木进了正确的碗。" + ("中途有故障并恢复成功（recovered），不是失败。" if failed else "")
		return {
			"root_cause": "none",
			"mechanism": None,
			"recovered": failed,
			"confidence": "high" if not knocked else "medium",
			"look_at": look[:1],
			"note": note,
		}
	if knocked:
		first = knocked[0]
		retried = len(ev["attempts"]) > 1
		note = (
			f"第 {first['frame']} 帧附近，抓取时碰到积木，积木{'翻倒' if first['kind'] == 'knocked_over' else '弹起'}"
			f"（倾角变化 {first['tilt_change_deg']}°，抬升 {first['peak_dz_mm']} mm，之后{_face_cn(first['face_after'])}）。"
			+ ("之后重试也没有抓起来。" if retried else "之后没有再次抓取。")
			+ f"上游：{upstream}。"
		)
		return {
			"root_cause": "grasp_or_path_failure",
			"mechanism": "brick_pose_error" if pose_err else None,
			"proposed_mechanism": "brick_toppled",
			"recovered": False,
			"confidence": "high" if first["kind"] == "knocked_over" else "medium",
			"look_at": look[:MAX_LOOK],
			"note": note,
		}
	if ev["drops"]:
		return {
			"root_cause": "grasp_or_path_failure",
			"mechanism": "brick_pose_error" if pose_err else None,
			"recovered": False,
			"confidence": "medium",
			"look_at": look[:MAX_LOOK],
			"note": f"抓起后在第 {ev['drops'][0]['frame']} 帧掉落。上游：{upstream}。",
		}
	if not ev["attempts"]:
		return {
			"root_cause": "target_face_not_in_view" if ev.get("agent_label") == "unknown" else "other",
			"mechanism": None,
			"recovered": False,
			"confidence": "low",
			"look_at": [_look(0, "no_grasp_attempt")],
			"note": f"没有抓取动作，积木没被碰过；agent 标签 {ev.get('agent_label')}。失败在判定或取景，不在物理过程，需要看取景帧。",
		}
	if misses and not any(a["lifted"] for a in ev["attempts"]):
		cam = ev.get("camera_error") or {}
		drift = (cam.get("pos_mm") or 0) >= 10 or (cam.get("axis_deg") or 0) >= 1
		look = [_look(a["frame"], "grasp_attempt") for a in misses[:2]]
		return {
			"root_cause": "calibration_stale" if drift and pose_err else "grasp_or_path_failure",
			"mechanism": "brick_pose_error" if pose_err else None,
			"recovered": False,
			"confidence": "high" if pose_err else "low",
			"look_at": look,
			"note": ("唯一一次抓取" if len(misses) == 1 else f"{len(misses)} 次抓取都")
			+ f"没有夹起积木，积木没有被明显碰动。上游：{upstream}"
			+ (f"，相机实际偏差 {cam.get('pos_mm')} mm / {cam.get('axis_deg')}°。" if drift else "。"),
		}
	return {
		"root_cause": "other",
		"mechanism": None,
		"recovered": False,
		"confidence": "low",
		"look_at": look or [_look(0, "no_physical_event")],
		"note": f"时间序列里没有找到可解释失败的物理事件（落点 {ev['physical_outcome']}），需要人工从头看。",
	}


def _face_cn(face: str) -> str:
	return {"upright": "仍然正放", "on_side": "侧躺", "upside_down": "倒扣", "tilted": "斜靠"}.get(face, face)
