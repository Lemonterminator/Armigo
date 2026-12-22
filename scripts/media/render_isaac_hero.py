"""Homepage hero clip: one uninterrupted sort on Isaac PhysX, filmed with RTX by the front, top and wrist cameras.

The scripted expert picks a far 2x4 brick, puts it down near the arm, sweeps the wrist camera once around it on the
eccentric orbit, lifts it to show the bottom to the top camera, puts it down, picks it up again and drops it into the
pink bowl (the brick has a cross on one long side). It reads the simulator state (no learned policy, no detector).

Both static cameras are framed so that the bowl centres, the brick and the gripper stay inside the central cell of a
3x3 grid for the whole clip; every frame is checked by projection.

	.venv/Scripts/python scripts/media/render_isaac_hero.py motion --out DIR       # MuJoCo, a few seconds; writes the cameras
	.venv/Scripts/python scripts/media/render_isaac_hero.py stills --out DIR       # Isaac, a few looks at the start
	.venv/Scripts/python scripts/media/render_isaac_hero.py film --out DIR         # Isaac, every second frame, 5 min
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.agent.twin_mujoco import ContinuousCarryExpert, sweep
from digital_twin_armigo.core.camera import CameraPose, project
from digital_twin_armigo.core.constants import DUPLO_2X4, SO101_MJCF_DIR
from digital_twin_armigo.core.physics import load_physics_spec
from digital_twin_armigo.mujoco_cell import Cell
from digital_twin_armigo.mujoco_cell import scene as mj_scene
from digital_twin_armigo.mujoco_cell.episode import PhysicsEpisode, observe
from digital_twin_armigo.mujoco_cell.inspection_planning import ViewCandidate, path_min_z
from digital_twin_armigo.mujoco_cell.inspection_views import HeldBrickPoser, capture_view
from digital_twin_armigo.mujoco_cell.layout import Layout
from digital_twin_armigo.mujoco_cell.orbit_scan import OrbitParams, plan_orbit_scan
from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams
from digital_twin_armigo.mujoco_cell.table_relocation import RelocateParams

GREEN_XY, PINK_XY = (0.21, 0.172), (0.21, -0.172)
FAR_XY, NEAR_XY = (0.38, 0.0), (0.225, 0.0)
CROSS_FACE = 3  # long side facing -y, towards the front camera
HOME_Q = (0.0, -0.9, 0.75, 1.35, 0.0)  # arm pose at the start and the end (rad)
SIZE = (640, 480)
CELL_MARGIN = 0.94  # fraction of the central cell the tracked points may use


def hero_cross(layout):
	"""A bold X filling the height of the long side, off centre so the closed jaws do not hide it."""
	assert layout.defect_face == CROSS_FACE  # in-plane axes there: u = +z, v = -x
	a = math.radians(60.0)
	strokes = [((0.0, -0.0155), s * a, 0.0141, 0.0026) for s in (1, -1)]
	return strokes, (0.012, 0.012, 0.015), False


mj_scene._cross_var_sample = hero_cross


def low_bottom_view(cell, q_from, gripper, samples=15000, seed=0):
	"""Like ``plan_bottom_view``, but low over the middle of the scene (the clip stays tightly framed) and ranked by
	how squarely the bottom faces the top camera, so only the best few poses need a rendered visibility check."""
	rng = np.random.default_rng(seed)
	poser = HeldBrickPoser(cell)
	eye = cell.layout.top.position
	lo, hi = cell.jnt_range[:, 0].copy(), cell.jnt_range[:, 1].copy()
	lo[0], hi[0] = -0.5, 0.5
	found = []
	for _ in range(samples):
		q = rng.uniform(lo, hi)
		q[5] = gripper
		d = poser.at(q)
		b, r = d.xpos[cell.brick_body], d.xmat[cell.brick_body].reshape(3, 3)
		if not (0.17 < b[0] < 0.34 and abs(b[1]) < 0.10 and 0.10 < b[2] < BOTTOM_MAX_Z):
			continue
		ray = (eye - b) / np.linalg.norm(eye - b)
		facing = float(-r[:, 2] @ ray)
		if facing < 0.75 or min(cell.robot_min_z(d), poser.brick_min_z()) < 0.04:
			continue
		found.append((facing - 0.05 * float(np.abs(q[:5] - q_from[:5]).max()), q.copy()))
	found.sort(key=lambda f: -f[0])
	for _, q in found[:40]:
		v = capture_view(cell, "top", data=poser.at(q))
		if v.visible_fraction >= 0.6 and path_min_z(cell, q_from, q, carried=True) >= 0.02:
			return ViewCandidate(q, "top", v.faces_px, v.brick_px, v.visible_fraction)
	return None


BOTTOM_MAX_Z = 0.21


class HeroExpert(ContinuousCarryExpert):
	"""far pick -> near put-down -> eccentric orbit -> bottom view -> put-down -> pick -> bowl."""

	def __init__(self, *a, bowl, bottom_ok=None, **kw):
		super().__init__(*a, **kw)
		self.bowl_target = np.asarray(bowl, dtype=np.float64)
		self.bottom_ok = bottom_ok
		self.stage = "rest"
		self.marks: list[tuple[int, str]] = []

	def _enter(self, name):
		self.stage = name
		self.marks.append((self._frame_idx, name))

	def _pick(self):
		self.grasp_retries = self.block_replans = 0
		self._active_open_g = float(self.p.open_g)
		grasp = yield from self._grasp()
		if grasp is None:
			raise RuntimeError(f"{self.stage}: {self.aborted}")
		return grasp, (yield from self._lift(grasp))

	def _down(self, grasp, q_lift):
		if not (yield from self._put_down(self.target_xy, grasp.roll, q_lift)):
			raise RuntimeError(f"{self.stage}: {self.result['failed']}")

	def _script(self):
		p = self.p
		self._enter("rest")
		yield from self._hold(p.rest_s, "rest")
		self._enter("far_pick")
		grasp, q_lift = yield from self._pick()
		self._enter("near_place")
		yield from self._down(grasp, q_lift)
		self._enter("orbit")
		self.kin.data.qpos[:] = self.cell.data.qpos
		plan = plan_orbit_scan(self.cell, self.kin, self.last, gripper=p.open_g, params=OrbitParams(), max_views=5)
		if not plan.views:
			raise RuntimeError("no orbit")
		ring = [v.q for v in plan.ring]
		if abs(ring[-1][4] - self.last[4]) < abs(ring[0][4] - self.last[4]):
			ring = ring[::-1]
		self.result["orbit"] = {
			"poses": len(ring),
			"roll_deg": [round(math.degrees(q[4]), 1) for q in (ring[0], ring[-1])],
			"tip_m": plan.tip_height_m,
			"standoff_m": plan.standoff_m,
			"faces": sorted({f for v in plan.views for f in range(5) if v.faces_px[f] >= 800}),
		}
		up = self._ik(self.obs["tcp"] + np.array([0, 0, 0.03]), self.last, float(self.last[4]))
		up[5] = p.open_g
		first = ring[0].copy()
		first[1:4] = up[1:4]
		yield from sweep(self, [up, first, ring[0]], 1.2, 1.2)
		yield from sweep(self, ring[1:], 1.2, 5.0, pause_s=0.0)
		end = self._ik(self.obs["tcp"] + np.array([0, 0, 0.04]), self.last, float(self.last[4]))
		end[5] = p.open_g
		yield from self._move(end, 0.6, "approach")
		self._enter("bottom_pick")
		grasp, q_lift = yield from self._pick()
		best = low_bottom_view(self.cell, self.last, p.hold_g)
		if best is None:
			raise RuntimeError("no bottom view")
		self.result["bottom_px"] = int(best.faces_px[5])
		self._enter("bottom_show")
		q = best.q.copy()
		q[5] = p.hold_g
		yield from self._carry(self._move(q, self._carry_secs(q, p.show_move_s), "show_move"))
		yield from self._carry(self._hold_servo(q, 0.8, "show_hold"))
		self._enter("bottom_back")
		yield from self._carry(self._move(q_lift, self._carry_secs(q_lift, p.show_move_s), "show_move"))
		yield from self._down(grasp, q_lift)
		self._enter("sort_pick")
		grasp, q_lift = yield from self._pick()
		self._enter("sort_place")
		self.bowl_xy = self.bowl_target
		yield from self._place(q_lift)
		if self.lost:
			raise RuntimeError("lost on the way to the bowl")
		self._enter("home")
		yield from self._go_home()


def make_layout(top: CameraPose, front: CameraPose, look: dict) -> Layout:
	return Layout(
		green=GREEN_XY,
		pink=PINK_XY,
		brick_xy=FAR_XY,
		brick_yaw_deg=0.0,
		defective=True,
		brick_rgb=look["brick"],
		table_rgb=look["table"],
		light_level=0.7,
		brick_size=DUPLO_2X4,
		defect_face=CROSS_FACE,
		defect_kind="cross_var",
		bowl_rgb={"green": (0.16, 0.56, 0.36), "pink": (0.93, 0.52, 0.64)},
		top=top,
		front=front,
	)


LOOK = {"brick": (0.10, 0.42, 0.85), "table": (0.30, 0.30, 0.31), "dome": 650.0, "sun": 1400.0}


def aim(yaw_deg: float, tilt_deg: float, pts: np.ndarray, focal: float) -> CameraPose:
	"""The closest camera with this viewing direction that keeps every point inside the central third."""
	w, h = SIZE
	fwd = CameraPose(0, 0, 1, yaw_deg, tilt_deg, 0.0, focal).frame()[2]
	c = pts.mean(0)
	lo, hi = 0.3, 6.0
	best = None
	for _ in range(24):
		d = (lo + hi) / 2
		t = c.copy()
		for _ in range(12):  # centre the image box of the points
			o = t - d * fwd
			pose = CameraPose(o[0], o[1], o[2], yaw_deg, tilt_deg, 0.0, focal)
			uv, front = project(pose, pts, SIZE)
			mid = (uv.min(0) + uv.max(0)) / 2 - np.array([w / 2, h / 2])
			r, u, _ = pose.frame()
			t = t + (mid[0] * r - mid[1] * u) * d / focal
		o = t - d * fwd
		pose = CameraPose(float(o[0]), float(o[1]), float(o[2]), yaw_deg, tilt_deg, 0.0, focal)
		if front.all() and cell_use(pose, pts).max() <= CELL_MARGIN:
			best, hi = pose, d
		else:
			lo = d
	return best


def cell_use(pose: CameraPose, pts: np.ndarray) -> np.ndarray:
	"""Per point: largest offset from the image centre as a fraction of half the central cell (<= 1 is inside)."""
	w, h = SIZE
	uv, _ = project(pose, np.atleast_2d(pts), SIZE)
	return np.maximum(np.abs(uv[:, 0] - w / 2) / (w / 6), np.abs(uv[:, 1] - h / 2) / (h / 6))


def px_per_m(pose):
	return pose.focal_px / float(np.linalg.norm(pose.position - np.array([*NEAR_XY, 0.01])))


def run(cell, *, top, on_frame=None, bottom_ok=None, max_frames=3600):
	q0 = np.array([*HOME_Q, 0.85])
	ep = PhysicsEpisode(cell, q0, brick_xy=FAR_XY, brick_yaw_deg=0.0)
	ex = HeroExpert(
		cell,
		q0,
		NEAR_XY,
		ExpertParams(
			max_frames=max_frames,
			ready_q=HOME_Q,
			carry_peak_speed_rad_s=0.7,
			clamp_force_n=CLAMP_N,
			hold_g=HOLD_G,
			clamp_still_speed_mps=0.02,
		),
		RelocateParams(carry_speed_mps=0.06),
		bowl=PINK_XY,
		bottom_ok=bottom_ok,
	)
	track = {k: [] for k in ("tcp", "jaw", "brick", "quat", "q", "force", "speed", "stage")}
	error = None
	try:
		while ep.n_frames < max_frames:
			target, _ = ex.act(observe(cell, ep))
			if ex.done:
				break
			ep.step(target)
			track["tcp"].append(cell.tcp_pos().copy())
			track["jaw"].append(cell.data.xpos[cell.jaw_body].copy())
			track["brick"].append(cell.brick_pos().copy())
			track["quat"].append(cell.brick_quat_xyzw().copy())
			track["q"].append(cell.joints().copy())
			track["force"].append(np.array(ep.last("pinch_normal"), dtype=float))
			track["speed"].append(float(np.linalg.norm(cell.brick_vel()[0])))
			track["stage"].append(ex.stage)
			if on_frame is not None:
				on_frame(ep.n_frames - 1, ex)
	except RuntimeError as e:
		error = str(e)
	return {k: np.array(v) for k, v in track.items()}, ex, error


def points(track) -> np.ndarray:
	bowls = np.array([[*GREEN_XY, 0.003], [*PINK_XY, 0.003]])
	return np.concatenate([bowls, track["tcp"], track["jaw"], track["brick"]])


def report(track, ex, error, top, front) -> dict:
	out = {"error": error, "frames": len(track["tcp"]), "marks": ex.marks, **{k: v for k, v in ex.result.items()}}
	b = track["brick"][-1]
	out["brick_end"] = [round(float(v), 4) for v in b]
	out["in_pink_bowl"] = bool(np.hypot(*(b[:2] - np.array(PINK_XY))) < 0.08 and b[2] < 0.03)
	bowls = np.array([[*GREEN_XY, 0.003], [*PINK_XY, 0.003]])
	for name, cam in (("top", top), ("front", front)):
		out[f"cell_use_{name}"] = {
			"bowls": round(float(cell_use(cam, bowls).max()), 3),
			**{k: round(float(cell_use(cam, track[k]).max()), 3) for k in ("tcp", "jaw", "brick")},
		}
	return out


def mujoco_cell(layout):
	return Cell(layout, SO101_MJCF_DIR, physics=load_physics_spec(), assisted_grasp=False, face_probes=True)


FRONT_DIR = (122.0, 66.0)  # yaw, tilt from vertical (deg)
TOP_DIR = (180.0, 22.0)
FOCAL = {"front": 1100.0, "top": 900.0}
START = {
	"top": CameraPose(0.55, 0.0, 1.0, 180.0, 22.0, 0.0, 900.0),
	"front": CameraPose(0.7, -0.6, 0.6, 125.0, 62.0, 0.0, 1100.0),
}


def contact_sheet(track, ex, top, front, path):
	"""MuJoCo look at the stages from both cameras, with the 3x3 grid."""
	import cv2

	cell = mujoco_cell(make_layout(top, front, LOOK))
	rows = {"front": [], "top": []}
	try:
		picks = [m[0] for m in ex.marks[1:]] + [len(track["q"]) - 1]
		picks = sorted({min(p, len(track["q"]) - 1) for p in picks} | {int(np.argmax(track["brick"][:, 2]))})
		for i in picks:
			cell.set_joints(track["q"][i])
			cell.set_brick_pose(track["brick"][i], track["quat"][i])
			for cam in rows:
				im = cv2.cvtColor(cell.rgb(cam), cv2.COLOR_RGB2BGR).copy()
				h, w = im.shape[:2]
				for k in (1, 2):
					cv2.line(im, (w * k // 3, 0), (w * k // 3, h), (255, 255, 255), 1)
					cv2.line(im, (0, h * k // 3), (w, h * k // 3), (255, 255, 255), 1)
				rows[cam].append(cv2.resize(im, (400, 300), interpolation=cv2.INTER_AREA))
	finally:
		cell.close()
	half = (len(picks) + 1) // 2
	blank = np.zeros_like(rows["front"][0])
	lines = []
	for cam in rows:
		r = rows[cam] + [blank] * (2 * half - len(picks))
		lines += [np.hstack(r[:half]), np.hstack(r[half:])]
	cv2.imwrite(str(path), np.vstack(lines))


def set_layout(a):
	global FAR_XY, NEAR_XY, GREEN_XY, PINK_XY, BOTTOM_MAX_Z, CLAMP_N, HOLD_G
	FAR_XY, NEAR_XY = (a.far, 0.0), (a.near, 0.0)
	GREEN_XY, PINK_XY = (a.bowl_x, a.bowl_y), (a.bowl_x, -a.bowl_y)
	BOTTOM_MAX_Z = a.bottom_z
	CLAMP_N, HOLD_G = a.clamp, a.hold_g


def cmd_motion(a):
	top, front = START["top"], START["front"]
	for _ in range(1):
		cell = mujoco_cell(make_layout(top, front, LOOK))
		t0 = time.perf_counter()
		try:
			track, ex, error = run(cell, top=top)
		finally:
			cell.close()
		print(json.dumps(report(track, ex, error, top, front)), f"{time.perf_counter() - t0:.0f}s")
		if error:
			break
		top = aim(*TOP_DIR, points(track), FOCAL["top"])
		front = aim(*FRONT_DIR, points(track), FOCAL["front"])
		print("top", top, "\nfront", front)
	a.out.mkdir(parents=True, exist_ok=True)
	np.savez(a.out / "track.npz", **track)
	(a.out / "cameras.json").write_text(json.dumps({"top": asdict(top), "front": asdict(front)}, indent=1))
	print({n: round(px_per_m(c), 0) for n, c in (("top", top), ("front", front))}, "px/m at the near spot, 640 wide")
	contact_sheet(track, ex, top, front, a.out / "sheet.jpg")
	for k in ("tcp", "jaw", "brick"):
		print(k, track[k].min(0).round(3), track[k].max(0).round(3))


LOOKS = {
	"slate": {"brick": (0.05, 0.50, 0.80), "table": (0.085, 0.09, 0.10), "dome": 470.0, "sun": 380.0},
	"slate-dim": {"brick": (0.05, 0.50, 0.80), "table": (0.085, 0.09, 0.10), "dome": 340.0, "sun": 300.0},
	"mid": {"brick": (0.04, 0.45, 0.80), "table": (0.13, 0.135, 0.145), "dome": 380.0, "sun": 330.0},
}
CLAMP_N, HOLD_G = 1.5, 0.06
SUN_ANGLE_DEG = 14.0
TILE = (1280, 960)


def isaac_cell(layout, look, tile, log_dir):
	"""The hero layout on the Isaac bridge: high-resolution cameras, soft light, a table that fills the picture."""
	from digital_twin_armigo.isaac_bridge import mirror

	# the project's nominal Isaac setting (docs/vla): CPU PhysX with compliant contact
	os.environ.setdefault("ARMIGO_ISAAC_PHYSICS_DEVICE", "cpu")
	os.environ.setdefault("ARMIGO_ISAAC_ALIGN", '{"contact":{"stiffness":30000,"damping":300}}')
	base = mirror.scene_payload if not hasattr(mirror, "_plain_payload") else mirror._plain_payload
	mirror._plain_payload = base

	def payload(lay, cell):
		p = base(lay, cell)
		for c in p["cameras"].values():
			k = tile[0] / c["width"]
			c.update(width=tile[0], height=tile[1], fx=c["fx"] * k, fy=c["fy"] * k, cx=tile[0] / 2, cy=tile[1] / 2)
		p["lights"] = {"dome": look["dome"], "sun": look["sun"], "sun_angle_deg": SUN_ANGLE_DEG, "sky_visible": False}
		p["table"] = {"rgb": list(look["table"]), "texture": "plain", "size_m": [12.0, 12.0]}
		p["q_init"] = np.array([*HOME_Q, 0.85])
		return p

	mirror.scene_payload = payload
	factory = mirror.mirror_cell_factory(log_dir=log_dir)
	return factory(layout, SO101_MJCF_DIR, physics=load_physics_spec(), assisted_grasp=False, face_probes=True)


def load_cams(a):
	raw = json.loads((a.out / "cameras.json").read_text())
	return CameraPose(**raw["top"]), CameraPose(**raw["front"])


def close_isaac():
	from digital_twin_armigo.isaac_bridge.mirror import shared_bridge

	shared_bridge().close()


def cmd_stills(a):
	import cv2

	top, front = load_cams(a)
	try:
		for name in a.looks or LOOKS:
			t0 = time.perf_counter()
			cell = isaac_cell(make_layout(top, front, LOOKS[name]), LOOKS[name], TILE, a.out / "isaac_logs" / a.tag)
			try:
				for cam in ("front", "top", "wrist_cam"):
					cv2.imwrite(str(a.out / f"still_{name}_{cam}.png"), cv2.cvtColor(cell.rgb(cam), cv2.COLOR_RGB2BGR))
			finally:
				cell.close()
			print(name, f"{time.perf_counter() - t0:.0f}s", flush=True)
	finally:
		close_isaac()


def writer(path, size, fps=30):
	import subprocess

	return subprocess.Popen(
		["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}"]
		+ [
			"-r",
			str(fps),
			"-i",
			"-",
			"-c:v",
			"libx264",
			"-crf",
			"8",
			"-preset",
			"fast",
			"-pix_fmt",
			"yuv444p",
			str(path),
		],
		stdin=subprocess.PIPE,
	)


def cmd_film(a):
	"""One Isaac run; ``--every 0`` runs the physics only. Saves the cameras' masters and the full motion."""
	top, front = load_cams(a)
	look = LOOKS[a.looks[0]] if a.looks else LOOKS["slate"]
	t0 = time.perf_counter()
	cell = isaac_cell(make_layout(top, front, look), look, TILE, a.out / "isaac_logs" / a.tag)
	pipes, kept, depth = {}, [], []

	def frame(i, ex):
		if i % 150 == 0:
			print(f"frame {i} {ex.stage} {time.perf_counter() - t0:.0f}s", flush=True)
		if not a.every or i % a.every:
			return
		for cam in ("front", "top", "wrist_cam"):
			got = cell.bridge.render(cam, depth=cam == "top")
			if cam not in pipes:
				pipes[cam] = writer(a.out / f"{a.tag}_{cam}.mkv", TILE)
			pipes[cam].stdin.write(np.ascontiguousarray(got["rgb"], dtype=np.uint8).tobytes())
			if cam == "top":
				d = np.nan_to_num(np.asarray(got["depth"]), posinf=0.0)
				depth.append(np.clip(d[::2, ::2] * 10000, 0, 65535).astype(np.uint16))
		kept.append(i)

	try:
		track, ex, error = run(cell, top=top, on_frame=frame)
	finally:
		for p in pipes.values():
			p.stdin.close()
			p.wait()
		cell.close()
		close_isaac()
	rep = report(track, ex, error, top, front)
	rep["rendered_every"] = a.every
	(a.out / f"{a.tag}_report.json").write_text(json.dumps(rep, indent=1))
	np.savez(a.out / f"{a.tag}_track.npz", kept=np.array(kept), **track)
	if depth:
		np.savez_compressed(a.out / f"{a.tag}_depth.npz", depth=np.stack(depth))
	print(json.dumps(rep), f"{time.perf_counter() - t0:.0f}s")


def main():
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("cmd", choices=("motion", "stills", "film"))
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--far", type=float, default=FAR_XY[0])
	ap.add_argument("--near", type=float, default=NEAR_XY[0])
	ap.add_argument("--bowl-x", type=float, default=GREEN_XY[0])
	ap.add_argument("--bowl-y", type=float, default=GREEN_XY[1])
	ap.add_argument("--bottom-z", type=float, default=BOTTOM_MAX_Z)
	ap.add_argument("--clamp", type=float, default=CLAMP_N)
	ap.add_argument("--hold-g", type=float, default=HOLD_G)
	ap.add_argument("--looks", nargs="*")
	ap.add_argument("--tag", default="hero")
	ap.add_argument("--every", type=int, default=2)
	a = ap.parse_args()
	set_layout(a)
	{"motion": cmd_motion, "stills": cmd_stills, "film": cmd_film}[a.cmd](a)


if __name__ == "__main__":
	main()
