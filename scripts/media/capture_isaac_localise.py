"""Run a real Isaac Lab / PhysX + RTX perception run and capture all intermediate data for Step 3 visualisations.

Captures two genuine stages on a single v3 camera-drift layout in Isaac RTX:
  1. Top-view depth localisation (hand-eye calibrated extrinsics -> back-projection -> table plane fit ->
     6-50 mm height filter -> 1 mm grid connected components -> top-band minAreaRect).
  2. Wrist-camera 8-view ring localisation (real PhysX arm sweep around the brick -> RTX wrist frames ->
     joint-reading + nominal-mount camera pose -> 3D cuboid silhouette fit -> multi-view median / least-squares fusion).

Saves ``manifest.json``, ``top_data.npz``, ``views.npz`` and rendered RGB frames under ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.agent import brick_silhouette as bsil
from digital_twin_armigo.agent import perception as perc
from digital_twin_armigo.agent.student_rollout import ExpertTracer
from digital_twin_armigo.agent.twin_mujoco import TwinMujoco, sample_case, sweep
from digital_twin_armigo.agent.twin_record import EpisodeTrace
from digital_twin_armigo.agent.wrist_localize import believed_wrist_from_cam, localize_from_wrist, wrist_k
from digital_twin_armigo.agent.wrist_ring import (
	RING_ENTRY_DZ_M,
	RING_GATE_M,
	RING_MIN_FIXES,
	fuse_ring,
	ring_poses,
	view_heading,
)
from digital_twin_armigo.core.constants import BOWL_R, DUPLO_2X2, DUPLO_2X4
from digital_twin_armigo.isaac_bridge.mirror import mirror_cell_factory, shared_bridge
from digital_twin_armigo.mujoco_cell._mj import mujoco


def _save_rgb(path: Path, rgb: np.ndarray) -> str:
	path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
	return path.name


def _project_cuboid_uv(xy, yaw: float, size, top_z: float, k: np.ndarray, cam_from_world: np.ndarray, grow: float = 0.0):
	corners = bsil.cuboid_corners(xy, yaw, size, top_z, grow=grow)
	p = corners @ cam_from_world[:3, :3].T + cam_from_world[:3, 3]
	uv = (p[:, :2] / p[:, 2:3]) @ k[:2, :2].T + k[:2, 2]
	return uv.astype(np.float32), corners.astype(np.float32)


def _trace_silhouette_fit(rgb, k, w2c, prior_xy, prior_yaw, size, top_z, gate_m=0.04, max_tilt_deg=50.0):
	"""Run exact ``fit_silhouette`` plus extract intermediate masks and winning optimisation trace."""
	fix, reason = bsil.fit_silhouette(
		rgb, k, w2c, prior_xy, prior_yaw, size, top_z, gate_m=gate_m, max_tilt_deg=max_tilt_deg
	)
	centre, depth = bsil._project(k, w2c, np.array([prior_xy[0], prior_xy[1], top_z]))
	gate_px = gate_m * k[0, 0] / depth
	region_px = (gate_m + 0.5 * math.hypot(size[0], size[1]) + bsil._BAND_M) * k[0, 0] / depth
	fg = bsil.foreground_mask(rgb, centre, gate_px, region_px=region_px)
	h, w = rgb.shape[:2]
	yy, xx = np.mgrid[0:h, 0:w]
	valid = np.hypot(xx - centre[0], yy - centre[1]) < region_px
	cam_from_world = np.linalg.inv(w2c)
	diag = {
		"centre_uv": centre.tolist(),
		"depth_m": float(depth),
		"gate_px": float(gate_px),
		"region_px": float(region_px),
		"fg_mask": np.zeros((h, w), np.uint8) if fg is None else fg.astype(np.uint8),
		"valid_mask": valid.astype(np.uint8),
		"win_mask": np.zeros((h, w), np.uint8),
		"mask_kind": "none",
		"init_xy": [float(prior_xy[0]), float(prior_xy[1])],
		"init_yaw": float(prior_yaw),
		"init_top_z": float(top_z),
		"trace": [],
		"inner_cov": 0.0,
		"outer_leak": 0.0,
	}
	if fg is None or not fg.any():
		return fix, reason, diag

	min_area = 0.25 * size[0] * size[1] * (k[0, 0] / depth) ** 2
	score_fg = bsil._Scorer(fg.astype(bool), valid, k, cam_from_world, size, top_z)
	tops = [float(top_z)]
	if abs(size[2] - top_z) > 0.001:
		tops.append(float(size[2]))

	best_val = -2.0
	best_meta = None
	cmasks = bsil._colour_masks(rgb, fg * valid, min_px=min_area)
	all_masks = [("fg", fg)] + [(f"colour_{i}", m) for i, m in enumerate(cmasks)]
	for mk, mask in all_masks:
		sc = score_fg if mk == "fg" else bsil._Scorer(mask.astype(bool), valid, k, cam_from_world, size, top_z)
		for xy0, yaw0 in bsil._starts(mask, k, w2c, size, top_z, prior_xy, prior_yaw, min_area):
			for top0 in tops:
				val, xy_f, yaw_f, top_f = bsil._descend(sc, (float(xy0[0]), float(xy0[1])), float(yaw0), top0, top0, top0)
				if val > best_val:
					best_val = val
					best_meta = (mk, mask, sc, (float(xy0[0]), float(xy0[1])), float(yaw0), float(top0), xy_f, yaw_f, top_f)

	if best_meta is not None:
		mk, mask, sc, xy0, yaw0, top0, xy_f, yaw_f, top_f = best_meta
		diag["mask_kind"] = mk
		diag["win_mask"] = mask.astype(np.uint8)
		diag["init_xy"] = list(xy0)
		diag["init_yaw"] = float(yaw0)
		diag["init_top_z"] = float(top0)
		# Re-trace the winning coordinate ascent step-by-step for animation
		trace = []
		xy_t, yaw_t, top_t = xy0, yaw0, top0
		c0, cov0, _ = sc(xy_t, yaw_t, top_t)
		trace.append({"xy": [xy_t[0], xy_t[1]], "yaw": yaw_t, "top_z": top_t, "contrast": float(c0), "cov": float(cov0), "leak": float(cov0 - c0)})
		best_t = c0
		for d_m, d_deg in bsil._STEPS:
			d_rad = math.radians(d_deg)
			moves = [(d_m, 0, 0), (-d_m, 0, 0), (0, d_m, 0), (0, -d_m, 0), (0, 0, d_rad), (0, 0, -d_rad)]
			improved = True
			while improved:
				improved = False
				for dx, dy, dt in moves:
					cand = (xy_t[0] + dx, xy_t[1] + dy)
					val, cov, _ = sc(cand, yaw_t + dt, top_t)
					if val > best_t + 1e-6:
						best_t, xy_t, yaw_t, improved = val, cand, yaw_t + dt, True
						trace.append({"xy": [xy_t[0], xy_t[1]], "yaw": yaw_t, "top_z": top_t, "contrast": float(val), "cov": float(cov), "leak": float(cov - val)})
		diag["trace"] = trace
		if fix is not None:
			c_fin, cov_fin, _ = sc((float(fix.pos_xy[0]), float(fix.pos_xy[1])), float(fix.yaw), float(top_t))
			diag["inner_cov"] = float(cov_fin)
			diag["outer_leak"] = float(cov_fin - c_fin)
			diag["chosen_top_z"] = float(fix.z + size[2] / 2)
		else:
			diag["chosen_top_z"] = float(top_t)
	return fix, reason, diag


def _capture_top_diagnostics(depth: np.ndarray, k: np.ndarray, w2c: np.ndarray, bowls: list[tuple[float, float]]):
	"""Compute all intermediate arrays for top-view depth localisation exactly matching ``perception.py``."""
	pts = perc.depth_points(depth, k, w2c)  # (H, W, 3)
	h, w = depth.shape
	flat = pts.reshape(-1, 3)
	finite = np.isfinite(flat).all(axis=1)
	r = np.hypot(flat[:, 0], flat[:, 1])
	reach_all = (r > perc.REACH_M[0]) & (r < 0.45)
	reach_inner = (r > perc.REACH_M[0]) & (r < perc.REACH_M[1])
	bowl_mask = np.zeros(flat.shape[0], bool)
	for bx, by in bowls:
		bowl_mask |= np.hypot(flat[:, 0] - bx, flat[:, 1] - by) <= BOWL_R + perc.BOWL_MARGIN_M
	area_fit = finite & reach_all & ~bowl_mask & (np.abs(flat[:, 2]) < perc.TABLE_BAND_M)
	plane = perc.table_plane(flat[area_fit])
	if plane is None:
		raise RuntimeError("table_plane failed on Isaac RTX depth")

	# Height above fitted plane (for every pixel)
	z_plane = flat[:, :2] @ plane[:2] + plane[2]
	h_raw = flat[:, 2]
	h_fit = h_raw - z_plane

	seg = perc._raised_blobs(depth, k, w2c, bowls)
	if seg is None:
		raise RuntimeError("_raised_blobs returned None on Isaac RTX depth")
	_, p, idx, lab, stats = seg
	best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
	blob_px = idx[lab == best]
	blob = p[lab == best]
	z_top = float(np.percentile(blob[:, 2], 90))
	top_mask_in_blob = blob[:, 2] > z_top - perc.TOP_BAND_M
	top_pts = blob[top_mask_in_blob]
	top_px = blob_px[top_mask_in_blob]

	(cx, cy), (bw, bh), angle = cv2.minAreaRect(top_pts[:, :2].astype(np.float32))
	box_2d = cv2.boxPoints(((cx, cy), (bw, bh), angle)).astype(np.float64)
	yaw = math.radians(angle) if bw >= bh else math.radians(angle + 90)
	long_side, short_side = max(bw, bh), min(bw, bh)
	size = DUPLO_2X4 if long_side > 0.048 else DUPLO_2X2
	period = math.pi if size is DUPLO_2X4 else math.pi / 2
	yaw = (yaw + period / 2) % period - period / 2

	# Project 3D top-face rectangle corners back into image pixels
	cam_from_world = np.linalg.inv(w2c)
	z_top_world = box_2d @ plane[:2] + plane[2] + z_top
	rect_3d = np.column_stack([box_2d, z_top_world])
	c_rect = rect_3d @ cam_from_world[:3, :3].T + cam_from_world[:3, 3]
	rect_uv = (c_rect[:, :2] / c_rect[:, 2:3]) @ k[:2, :2].T + k[:2, 2]

	raised_mask = np.zeros(h * w, np.uint8)
	raised_mask[idx] = 1
	best_mask = np.zeros(h * w, np.uint8)
	best_mask[blob_px] = 1
	top_mask = np.zeros(h * w, np.uint8)
	top_mask[top_px] = 1

	# Subsampled 3D point cloud near brick for clean mini-3D rendering
	near = finite & (np.hypot(flat[:, 0] - cx, flat[:, 1] - cy) < 0.085) & (h_fit > -0.01) & (h_fit < 0.06)
	pc_near = flat[near]
	pc_h_near = h_fit[near]
	if len(pc_near) > 3000:
		sel = np.linspace(0, len(pc_near) - 1, 3000, dtype=int)
		pc_near = pc_near[sel]
		pc_h_near = pc_h_near[sel]

	# Sample table residuals (raw z vs plane-corrected height) for residual comparison chart
	tb = finite & reach_all & ~bowl_mask & (np.abs(h_fit) < 0.008)
	tb_raw = h_raw[tb]
	tb_fit = h_fit[tb]
	if len(tb_raw) > 2000:
		sel = np.linspace(0, len(tb_raw) - 1, 2000, dtype=int)
		tb_raw, tb_fit = tb_raw[sel], tb_fit[sel]

	return {
		"plane": plane.astype(np.float64),
		"h_raw_map": h_raw.reshape(h, w).astype(np.float32),
		"h_fit_map": h_fit.reshape(h, w).astype(np.float32),
		"reach_mask": (reach_inner & finite).reshape(h, w).astype(np.uint8),
		"bowl_mask": (bowl_mask & finite).reshape(h, w).astype(np.uint8),
		"raised_mask": raised_mask.reshape(h, w),
		"best_mask": best_mask.reshape(h, w),
		"top_mask": top_mask.reshape(h, w),
		"rect_xy": box_2d.astype(np.float64),
		"rect_uv": rect_uv.astype(np.float32),
		"top_pts_xy": top_pts[:, :2].astype(np.float32),
		"blob_pts_xy": blob[:, :2].astype(np.float32),
		"z_top": np.float64(z_top),
		"n_components": np.int32(len(stats) - 1),
		"n_top_pts": np.int32(len(top_pts)),
		"n_raised_pts": np.int32(len(p)),
		"pc_near": pc_near.astype(np.float32),
		"pc_h_near": pc_h_near.astype(np.float32),
		"tb_raw_mm": (tb_raw * 1000.0).astype(np.float32),
		"tb_fit_mm": (tb_fit * 1000.0).astype(np.float32),
	}


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--seed", type=int, default=3001201)
	ap.add_argument("--out", type=Path, default=ROOT / "results" / "media_isaac_localise")
	ap.add_argument("--motion-stride", type=int, default=4, help="Capture RTX front/top frame every N PhysX control frames.")
	args = ap.parse_args()

	out = Path(args.out)
	frames_dir = out / "frames"
	frames_dir.mkdir(parents=True, exist_ok=True)
	t0 = time.monotonic()

	case = sample_case(
		args.seed,
		bool(args.seed % 2),
		args.seed % 6,
		{"scene": "v3", "split": "train", "cameras": "drift", "oracle": "bowls"},
	)
	print(f"[capture] launching Isaac RTX for seed={args.seed} ...", flush=True)
	twin = ExpertTracer(
		case,
		None,
		EpisodeTrace(out / f"trace-{args.seed}", video=False),
		sensing="realistic",
		cell_factory=mirror_cell_factory(log_dir=out / "isaac_logs"),
	)
	try:
		assert twin.cell.engine == "isaac", f"Expected isaac engine, got {twin.cell.engine}"
		print(f"[capture] Isaac ready in {time.monotonic() - t0:.1f}s. Running prepare() ...", flush=True)
		if err := twin.prepare():
			raise RuntimeError(f"prepare() failed: {err}")

		cell, ex = twin.cell, twin.expert
		bowls = list(twin.bowls.values())

		# Capture Stage 1: top-view RTX RGB + depth + localisation
		print("[capture] Stage 1: capturing Isaac RTX top RGB & depth ...", flush=True)
		top_rgb = cell.rgb("top").copy()
		front_rgb_init = cell.rgb("front").copy()
		raw_depth = cell.depth("top").copy()
		noisy_depth = twin._top_depth()
		# Check whether arm occludes at ready pose; prefer rest image if twin._perceive does
		est_ready, _ = twin._locate_top(noisy_depth, bowls)
		used_source = "ready"
		used_depth = noisy_depth
		if twin._arm_occludes(noisy_depth, bowls, est_ready) if est_ready is not None else True:
			clear_d, how = twin._clear_top_depth()
			if clear_d is not None:
				used_depth = clear_d
				used_source = f"clear_{how}"
				top_rgb = cell.rgb("top").copy()

		if err := twin._perceive(est=twin._locate_top(used_depth, bowls)[0]):
			raise RuntimeError(f"_perceive() failed: {err}")
		est = twin.brick_est
		size = twin._believed_brick_size()
		top_z = float(est.pos[2] + size[2] / 2)

		top_diag = _capture_top_diagnostics(used_depth, twin._cam_k, twin._cam_est, bowls)
		# Camera truth (for scoring & visualising calibration tilt only)
		cam_truth_render = cell.bridge.render("top")["cam_pose"]
		# Convert OpenGL camera pose (x right, y up, z back) to OpenCV (x right, y down, z forward)
		cam_truth_cv = cam_truth_render.copy()
		cam_truth_cv[:3, :3] = cam_truth_render[:3, :3] @ np.diag([1.0, -1.0, -1.0])

		true_pos = cell.brick_pos().copy()
		rot_b = cell.data.xmat[cell.brick_body].reshape(3, 3)
		true_yaw = float(math.atan2(rot_b[1, 0], rot_b[0, 0]))
		true_size = tuple(float(v) for v in twin.layout.brick_size)
		top_err_mm = float(np.linalg.norm(est.pos[:2] - true_pos[:2]) * 1000.0)
		top_yaw_err_deg = float(perc.yaw_error_deg(est.yaw, true_yaw, true_size))
		size_correct = bool(np.allclose(size, true_size))
		print(
			f"[capture] Top est: err={top_err_mm:.2f} mm, yaw_err={top_yaw_err_deg:.2f} deg, "
			f"size_ok={size_correct}, used={used_source}, brick_pos={np.round(true_pos, 4)}",
			flush=True,
		)

		_save_rgb(frames_dir / "top_rgb.png", top_rgb)
		_save_rgb(frames_dir / "front_init.png", front_rgb_init)
		# Also capture rest-pose top RGB explicitly if used_source == clear_prepare
		np.savez_compressed(
			out / "top_data.npz",
			raw_depth=raw_depth.astype(np.float32),
			noisy_depth=used_depth.astype(np.float32),
			cam_k=twin._cam_k.astype(np.float64),
			cam_est=twin._cam_est.astype(np.float64),
			cam_truth_cv=cam_truth_cv.astype(np.float64),
			bowls=np.asarray(bowls, dtype=np.float64),
			**top_diag,
		)

		# Capture Stage 2: real PhysX 8-view wrist ring sweep with RTX frames
		print("[capture] Stage 2: running real Isaac PhysX wrist ring sweep ...", flush=True)
		ex.kin.data.qpos[:] = cell.data.qpos
		poses = ring_poses(ex, cell, est.pos[:2], top_z)
		print(f"[capture] Planned {len(poses)} collision-free ring poses.", flush=True)

		cid = mujoco.mj_name2id(cell.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
		motion_frames = []
		views_meta = []
		view_arrays = {}
		fixes = []
		headings = []

		motion_idx = 0

		def _exec_and_record(gen, active_view: int):
			nonlocal motion_idx
			step_i = 0

			def _on_frame(_twin):
				nonlocal motion_idx, step_i
				if step_i % args.motion_stride == 0:
					f_rgb = cell.rgb("front")
					w_rgb = cell.rgb("wrist_cam")
					fn_f = _save_rgb(frames_dir / f"motion_{motion_idx:04d}_front.png", f_rgb)
					fn_w = _save_rgb(frames_dir / f"motion_{motion_idx:04d}_wrist.png", w_rgb)
					motion_frames.append({"idx": motion_idx, "view_target": active_view, "front": fn_f, "wrist": fn_w})
					motion_idx += 1
				step_i += 1

			old_cb = twin.on_frame
			twin.on_frame = _on_frame
			try:
				if err := TwinMujoco._execute(twin, gen):
					raise RuntimeError(f"ring move failed at view {active_view}: {err}")
			finally:
				twin.on_frame = old_cb

		for k_i, q in enumerate(poses):
			q = q.copy()
			q[5] = ex.last[5]
			path = [q]
			if k_i == 0:
				ex.kin.data.qpos[ex.kin.qadr] = q
				above = ex._ik(np.array([*est.pos[:2], top_z + RING_ENTRY_DZ_M + 0.04]), q, float(q[4]))
				above[5] = q[5]
				path = [above, q]

			def ring_locate(path=path):
				yield from sweep(ex, path, twin.scan_peak_speed, ex.rp.scan_move_s, pause_s=None)
				yield from ex._hold_servo(path[-1], ex.rp.scan_hold_s, "approach")

			_exec_and_record(ring_locate(), k_i)
			# Capture sharp RTX frames at the settled view pose
			w_rgb = cell.rgb("wrist_cam").copy()
			f_rgb = cell.rgb("front").copy()
			t_rgb = cell.rgb("top").copy()
			fn_w = _save_rgb(frames_dir / f"view_{k_i:02d}_wrist.png", w_rgb)
			fn_f = _save_rgb(frames_dir / f"view_{k_i:02d}_front.png", f_rgb)
			fn_t = _save_rgb(frames_dir / f"view_{k_i:02d}_top.png", t_rgb)

			ex.kin.data.qpos[:] = cell.data.qpos
			w2c = believed_wrist_from_cam(cell, ex.kin.data)
			w2c_gl_truth = cell.bridge.render("wrist_cam")["cam_pose"]
			w2c_truth = w2c_gl_truth.copy()
			w2c_truth[:3, :3] = w2c_gl_truth[:3, :3] @ np.diag([1.0, -1.0, -1.0])
			k_w = wrist_k(float(cell.model.cam_fovy[cid]), w_rgb.shape)
			heading = view_heading(cell, ex.kin.data)

			fix, reason, diag = _trace_silhouette_fit(w_rgb, k_w, w2c, est.pos[:2], est.yaw, size, top_z)
			cam_from_world = np.linalg.inv(w2c)
			prior_uv, _ = _project_cuboid_uv(est.pos[:2], est.yaw, size, top_z, k_w, cam_from_world)
			truth_uv, _ = _project_cuboid_uv(true_pos[:2], true_yaw, true_size, float(true_pos[2] + true_size[2] / 2), k_w, cam_from_world)

			v_entry = {
				"view_index": k_i,
				"wrist_file": fn_w,
				"front_file": fn_f,
				"top_file": fn_t,
				"motion_end_idx": motion_idx - 1,
				"heading_rad": float(heading),
				"roll_rad": float(cell.joints()[4]),
				"accepted": fix is not None,
				"reject_reason": reason,
				"mask_kind": diag["mask_kind"],
				"centre_uv": diag["centre_uv"],
				"region_px": diag["region_px"],
				"inner_cov": diag["inner_cov"],
				"outer_leak": diag["outer_leak"],
				"init_xy": diag["init_xy"],
				"init_yaw": diag["init_yaw"],
				"init_top_z": diag["init_top_z"],
				"chosen_top_z": diag.get("chosen_top_z", float(top_z)),
				"trace": diag["trace"],
				"w2c_believed": w2c.tolist(),
				"w2c_truth": w2c_truth.tolist(),
				"k_wrist": k_w.tolist(),
				"prior_uv": prior_uv.tolist(),
				"truth_uv": truth_uv.tolist(),
			}
			if fix is not None:
				err_mm = float(np.linalg.norm(fix.pos_xy - true_pos[:2]) * 1000.0)
				v_entry.update(
					{
						"fix_xy": fix.pos_xy.tolist(),
						"fix_yaw": float(fix.yaw),
						"contrast": float(fix.fill),
						"tilt_deg": float(fix.tilt_deg),
						"fix_err_mm": err_mm,
					}
				)
				fin_uv, _ = _project_cuboid_uv(fix.pos_xy, fix.yaw, size, v_entry["chosen_top_z"], k_w, cam_from_world)
				band_uv, _ = _project_cuboid_uv(
					fix.pos_xy, fix.yaw, size, v_entry["chosen_top_z"], k_w, cam_from_world, grow=bsil._BAND_M
				)
				v_entry["final_uv"] = fin_uv.tolist()
				v_entry["band_uv"] = band_uv.tolist()
				fixes.append(fix)
				headings.append(heading)
				print(
					f"  view {k_i+1}/{len(poses)}: FIX xy_err={err_mm:.2f} mm, contrast={fix.fill:.3f}, "
					f"heading={math.degrees(heading):.0f}°, mask={diag['mask_kind']}, steps={len(diag['trace'])}",
					flush=True,
				)
			else:
				print(f"  view {k_i+1}/{len(poses)}: REJECT ({reason})", flush=True)

			views_meta.append(v_entry)
			view_arrays[f"fg_{k_i:02d}"] = diag["fg_mask"]
			view_arrays[f"win_{k_i:02d}"] = diag["win_mask"]
			view_arrays[f"valid_{k_i:02d}"] = diag["valid_mask"]

		fused_xy = None
		ring_err_mm = None
		innovation_mm = None
		spread_mm = None
		ring_accepted = False
		if len(fixes) >= RING_MIN_FIXES:
			fused_xy = fuse_ring(fixes, headings, len(poses))
			innovation_mm = float(np.linalg.norm(fused_xy - est.pos[:2]) * 1000.0)
			spread_mm = float(np.linalg.norm(np.array([f.pos_xy for f in fixes]).std(0)) * 1000.0)
			ring_err_mm = float(np.linalg.norm(fused_xy - true_pos[:2]) * 1000.0)
			ring_accepted = bool(innovation_mm <= RING_GATE_M * 1000.0)

		# Save masks & manifest
		np.savez_compressed(out / "views.npz", **view_arrays)
		manifest = {
			"engine": "Isaac Lab / PhysX + RTX",
			"seed": args.seed,
			"used_top_source": used_source,
			"brick_size_m": list(true_size),
			"est_size_m": list(size),
			"size_correct": size_correct,
			"true_pos_m": true_pos.tolist(),
			"true_yaw_rad": true_yaw,
			"top_est_pos_m": est.pos.tolist(),
			"top_est_yaw_rad": float(est.yaw),
			"top_est_footprint_m": list(est.footprint_m),
			"top_est_points": int(est.top_points),
			"top_est_extended_mm": list(est.extended_mm),
			"top_err_mm": top_err_mm,
			"top_yaw_err_deg": top_yaw_err_deg,
			"n_poses": len(poses),
			"n_fixes": len(fixes),
			"ring_accepted": ring_accepted,
			"fused_xy_m": None if fused_xy is None else fused_xy.tolist(),
			"ring_err_mm": ring_err_mm,
			"innovation_mm": innovation_mm,
			"spread_mm": spread_mm,
			"fusion_method": "median" if len(poses) >= 8 else "least_squares_arc",
			"motion_frames": motion_frames,
			"views": views_meta,
		}
		(out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
		print(
			f"[capture] DONE in {time.monotonic() - t0:.1f}s! "
			f"top_err={top_err_mm:.2f} mm -> ring_err={ring_err_mm:.2f} mm "
			f"({len(fixes)}/{len(poses)} fixes, {len(motion_frames)} motion frames).",
			flush=True,
		)
	finally:
		try:
			twin.cell.close()
		finally:
			try:
				shared_bridge().close()
			except Exception:
				pass
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
