#!/usr/bin/env python
"""Diagnostic audit on train128:

1. Replay collected teacher episodes on starts/train128 (legacy 20 mm window, do_release=False) to obtain
   exact READY ground-truth clearance & trajectory kinematics (zero impact on existing files).
2. Roll out student checkpoint (e.g. bc_base_10k) on all far-plate branches of starts/train128 to compare:
   - READY ground-truth clearance distribution (paired student vs teacher, near vs far, green vs pink)
   - Far-plate peak accelerations (|d2 cmd|, |d2 q|, |d2 tcp|, |d2 brick|) and chunk-boundary jumps
     vs chunk-interior null control + drop-frame / slip-onset alignment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.core.constants import FPS
from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	GRIP_FORCE_MIN_N,
	SORT_PLATES,
	close_twin,
	make_sort_remote_predictor,
	managed_sort_policy_server,
	restore_held_start,
	run_policy_carry_and_hold,
	run_teacher_carry_and_hold,
)

_SCORER = None


def _init_worker(detector_path: str) -> None:
	global _SCORER
	if str(ROOT / "src") not in sys.path:
		sys.path.insert(0, str(ROOT / "src"))
	from digital_twin_armigo.inspection.scorer import default_sup_scorer

	_SCORER = default_sup_scorer(Path(detector_path))


def _dist_stats(vals: list[float] | np.ndarray) -> dict[str, Any]:
	arr = np.asarray(vals, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if len(arr) == 0:
		return {"n": 0}
	return {
		"n": int(len(arr)),
		"mean": round(float(np.mean(arr)), 4),
		"std": round(float(np.std(arr)), 4),
		"min": round(float(np.min(arr)), 4),
		"p10": round(float(np.percentile(arr, 10)), 4),
		"p25": round(float(np.percentile(arr, 25)), 4),
		"p50": round(float(np.percentile(arr, 50)), 4),
		"p75": round(float(np.percentile(arr, 75)), 4),
		"p90": round(float(np.percentile(arr, 90)), 4),
		"max": round(float(np.max(arr)), 4),
	}


def _compute_trace_kinematics(trace: list[dict[str, Any]], *, replan_interval: int = 10) -> dict[str, Any]:
	"""Extract command/state velocities, accelerations, boundary vs interior breakdowns, and slip onset."""
	t_len = len(trace)
	if t_len < 3:
		return {"n_frames": t_len}

	cmd = np.asarray([r["cmd"] for r in trace], dtype=np.float64)
	q = np.asarray([r["q_t"] for r in trace], dtype=np.float64)
	tcp = np.asarray([r["tcp_pos"] for r in trace], dtype=np.float64)
	brick = np.asarray([r["brick_pos"] for r in trace], dtype=np.float64)
	jaw = np.asarray([r["jaw_min_n"] for r in trace], dtype=np.float64)

	d1_cmd = np.linalg.norm(np.diff(cmd, axis=0), axis=1)  # index t -> step t+1
	d2_cmd_vec = (cmd[2:] - 2.0 * cmd[1:-1] + cmd[:-2]) * (FPS * FPS)  # backward 2nd diff at t = 2..T-1
	d2_cmd_l2 = np.linalg.norm(d2_cmd_vec, axis=1)
	d2_cmd_linf = np.max(np.abs(d2_cmd_vec), axis=1)

	d2_q_l2 = np.linalg.norm((q[2:] - 2.0 * q[1:-1] + q[:-2]) * (FPS * FPS), axis=1)
	d2_tcp_l2 = np.linalg.norm((tcp[2:] - 2.0 * tcp[1:-1] + tcp[:-2]) * (FPS * FPS), axis=1)
	d2_brick_l2 = np.linalg.norm((brick[2:] - 2.0 * brick[1:-1] + brick[:-2]) * (FPS * FPS), axis=1)

	steps_d2 = np.arange(2, t_len, dtype=np.int64)
	mod = steps_d2 % replan_interval
	m_bdy0 = mod == 0
	m_bdy01 = (mod == 0) | (mod == 1)
	m_int = (mod >= 2) & (mod <= (replan_interval - 1))

	steps_d1 = np.arange(1, t_len, dtype=np.int64)
	d1_mod = steps_d1 % replan_interval
	d1_bdy0 = d1_mod == 0
	d1_int = d1_mod != 0

	stitch_l2 = [float(r["stitch_diff_arm_l2"]) for r in trace if r.get("stitch_diff_arm_l2") is not None]
	stitch_linf = [float(r["stitch_diff_arm_linf"]) for r in trace if r.get("stitch_diff_arm_linf") is not None]

	peak_cmd_idx = int(steps_d2[int(np.argmax(d2_cmd_l2))])
	peak_tcp_idx = int(steps_d2[int(np.argmax(d2_tcp_l2))])
	peak_brick_idx = int(steps_d2[int(np.argmax(d2_brick_l2))])

	low_grip_frames = np.where(jaw < GRIP_FORCE_MIN_N)[0]
	first_low_grip = int(low_grip_frames[0]) if len(low_grip_frames) else None
	zero_grip_frames = np.where(jaw < 0.02)[0]
	first_zero_grip = int(zero_grip_frames[0]) if len(zero_grip_frames) else None

	vz_brick_end = float((brick[-1, 2] - brick[-2, 2]) * FPS)

	return {
		"n_frames": t_len,
		"d1_cmd_bdy0": d1_cmd[d1_bdy0].tolist(),
		"d1_cmd_int": d1_cmd[d1_int].tolist(),
		"d2_cmd_bdy0": d2_cmd_l2[m_bdy0].tolist(),
		"d2_cmd_bdy01": d2_cmd_l2[m_bdy01].tolist(),
		"d2_cmd_int": d2_cmd_l2[m_int].tolist(),
		"d2_tcp_bdy0": d2_tcp_l2[m_bdy0].tolist(),
		"d2_tcp_bdy01": d2_tcp_l2[m_bdy01].tolist(),
		"d2_tcp_int": d2_tcp_l2[m_int].tolist(),
		"d2_q_bdy01": d2_q_l2[m_bdy01].tolist(),
		"d2_q_int": d2_q_l2[m_int].tolist(),
		"d2_brick_bdy01": d2_brick_l2[m_bdy01].tolist(),
		"d2_brick_int": d2_brick_l2[m_int].tolist(),
		"ep_peak_d2_cmd_l2": float(np.max(d2_cmd_l2)),
		"ep_peak_d2_cmd_linf": float(np.max(d2_cmd_linf)),
		"ep_peak_d2_cmd_step": peak_cmd_idx,
		"ep_peak_d2_cmd_mod10": int(peak_cmd_idx % replan_interval),
		"ep_peak_d2_q_l2": float(np.max(d2_q_l2)),
		"ep_peak_d2_tcp_l2": float(np.max(d2_tcp_l2)),
		"ep_peak_d2_tcp_step": peak_tcp_idx,
		"ep_peak_d2_tcp_mod10": int(peak_tcp_idx % replan_interval),
		"ep_peak_d2_brick_l2": float(np.max(d2_brick_l2)),
		"ep_peak_d2_brick_step": peak_brick_idx,
		"stitch_l2": stitch_l2,
		"stitch_linf": stitch_linf,
		"first_low_grip_frame": first_low_grip,
		"first_zero_grip_frame": first_zero_grip,
		"vz_brick_end_mps": vz_brick_end,
	}


def _worker_teacher_layout(task: tuple[int, str]) -> dict[str, Any]:
	idx, sdir_str = task
	sdir = Path(sdir_str)
	row: dict[str, Any] = {"index": idx, "start_dir": sdir_str}
	with tempfile.TemporaryDirectory(prefix="armigo-diag-t-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		for plate in SORT_PLATES:
			twin, meta = restore_held_start(sdir, _SCORER, tmp_path / plate, video=False)
			is_far = plate != meta["actual_near_plate"]
			try:
				tr = run_teacher_carry_and_hold(
					twin,
					meta,
					plate,
					0.020,
					max_frames=420,
					record_frames=False,
					do_release=False,
					clearance_bias_m=0.0,
					tol_down_m=0.003,
					tol_up_m=0.003,
					monitor_target_height_m=0.020,
					post_ready_hold_frames=0,
					record_trace=is_far,
				)
			finally:
				close_twin(twin)
			re = tr.get("ready_eval") or {}
			rt = tr.get("ready_truth") or {}
			est_m = re.get("clearance_est_m")
			row[plate] = {
				"outcome": tr["outcome"],
				"ready_frame": tr["ready_frame"],
				"near_plate": meta["actual_near_plate"],
				"is_far": is_far,
				"clearance_true_mm": float(rt["clearance_true_m"]) * 1000.0 if rt.get("clearance_true_m") is not None else None,
				"clearance_est_mm": float(est_m) * 1000.0 if est_m is not None else None,
				"clearance_corr_v2_mm": (float(est_m) - 0.0038) * 1000.0 if est_m is not None else None,
				"kin": _compute_trace_kinematics(tr["trace"]) if is_far and tr.get("trace") else None,
			}
		row["seed"] = int(meta["case"][0])
		row["near_plate"] = meta["actual_near_plate"]
	return row


def _worker_student_far_shard(task: dict[str, Any]) -> list[dict[str, Any]]:
	url = task["url"]
	items = task["items"]
	height_m = float(task["height_m"])
	max_frames = int(task["max_frames"])
	replan = int(task["replan"])
	bias_m = float(task["clearance_bias_m"])
	tol_down_m = float(task["tol_down_m"])
	tol_up_m = float(task["tol_up_m"])
	blend = int(task["chunk_blend_frames"])
	shard_id = int(task["shard_id"])

	out: list[dict[str, Any]] = []
	with (
		make_sort_remote_predictor(url) as pred,
		tempfile.TemporaryDirectory(prefix=f"armigo-diag-s{shard_id}-", ignore_cleanup_errors=True) as tmp,
	):
		tmp_path = Path(tmp)
		for idx, sdir_str in items:
			sdir = Path(sdir_str)
			meta0 = json.loads((sdir / "start_meta.json").read_text(encoding="utf-8"))
			near_p = meta0["actual_near_plate"]
			far_p = "pink" if near_p == "green" else "green"
			p_idx = SORT_PLATES.index(far_p)
			twin, meta = restore_held_start(sdir, _SCORER, tmp_path / f"{idx}_{far_p}", video=False)
			seed = int(meta["case"][0])
			try:
				pr = run_policy_carry_and_hold(
					twin,
					meta,
					pred,
					far_p,
					height_m,
					replan_interval=replan,
					max_frames=max_frames,
					ood=False,
					noise_seed_base=seed * 10000 + p_idx * 500,
					do_release=False,
					clearance_bias_m=bias_m,
					tol_down_m=tol_down_m,
					tol_up_m=tol_up_m,
					post_ready_hold_frames=0,
					chunk_blend_frames=blend,
					record_trace=True,
				)
			finally:
				close_twin(twin)
			kin = _compute_trace_kinematics(pr.get("trace") or [], replan_interval=replan)
			re = pr.get("ready_eval") or {}
			rt = re.get("truth_audit") or {}
			out.append(
				{
					"index": idx,
					"seed": seed,
					"near_plate": near_p,
					"far_plate": far_p,
					"outcome": pr["outcome"],
					"brick_lost": pr["brick_lost"],
					"carry_frames": pr["carry_frames"],
					"ready_frame": pr["ready_frame"],
					"clearance_true_mm": float(rt["clearance_true_m"]) * 1000.0
					if rt.get("clearance_true_m") is not None
					else None,
					"clearance_corr_mm": float(re["clearance_corr_m"]) * 1000.0
					if re.get("clearance_corr_m") is not None
					else None,
					"kin": kin,
				}
			)
	return out


def _summarize_kinematics(kin_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
	d1_bdy0, d1_int = [], []
	d2c_b0, d2c_b01, d2c_int = [], [], []
	d2t_b0, d2t_b01, d2t_int = [], [], []
	d2q_b01, d2q_int = [], []
	d2b_b01, d2b_int = [], []
	st_l2, st_linf = [], []
	ep_c, ep_c_linf, ep_t, ep_q, ep_b = [], [], [], [], []
	peak_c_in_bdy01 = 0
	peak_t_in_bdy01 = 0
	for r in kin_rows:
		k = r["kin"]
		if not k or k.get("n_frames", 0) < 3:
			continue
		d1_bdy0.extend(k["d1_cmd_bdy0"])
		d1_int.extend(k["d1_cmd_int"])
		d2c_b0.extend(k["d2_cmd_bdy0"])
		d2c_b01.extend(k["d2_cmd_bdy01"])
		d2c_int.extend(k["d2_cmd_int"])
		d2t_b0.extend(k["d2_tcp_bdy0"])
		d2t_b01.extend(k["d2_tcp_bdy01"])
		d2t_int.extend(k["d2_tcp_int"])
		d2q_b01.extend(k["d2_q_bdy01"])
		d2q_int.extend(k["d2_q_int"])
		d2b_b01.extend(k["d2_brick_bdy01"])
		d2b_int.extend(k["d2_brick_int"])
		st_l2.extend(k["stitch_l2"])
		st_linf.extend(k["stitch_linf"])
		ep_c.append(k["ep_peak_d2_cmd_l2"])
		ep_c_linf.append(k["ep_peak_d2_cmd_linf"])
		ep_t.append(k["ep_peak_d2_tcp_l2"])
		ep_q.append(k["ep_peak_d2_q_l2"])
		ep_b.append(k["ep_peak_d2_brick_l2"])
		if k["ep_peak_d2_cmd_mod10"] in (0, 1):
			peak_c_in_bdy01 += 1
		if k["ep_peak_d2_tcp_mod10"] in (0, 1):
			peak_t_in_bdy01 += 1

	def _ratio(a: dict[str, Any], b: dict[str, Any], key: str) -> float | None:
		if a.get(key) is None or not b.get(key):
			return None
		return round(float(a[key]) / float(b[key]), 3)

	s_c0 = _dist_stats(d2c_b0)
	s_c01 = _dist_stats(d2c_b01)
	s_ci = _dist_stats(d2c_int)
	s_t0 = _dist_stats(d2t_b0)
	s_t01 = _dist_stats(d2t_b01)
	s_ti = _dist_stats(d2t_int)
	s_d1_0 = _dist_stats(d1_bdy0)
	s_d1_i = _dist_stats(d1_int)

	n_ep = len(ep_c)
	return {
		"label": label,
		"n_episodes": n_ep,
		"d1_cmd_rad_per_frame": {
			"bdy_mod0": s_d1_0,
			"interior": s_d1_i,
			"p50_ratio_bdy0_to_int": _ratio(s_d1_0, s_d1_i, "p50"),
			"p90_ratio_bdy0_to_int": _ratio(s_d1_0, s_d1_i, "p90"),
		},
		"d2_cmd_rad_s2": {
			"bdy_mod0": s_c0,
			"bdy_mod01": s_c01,
			"interior": s_ci,
			"p50_ratio_bdy01_to_int": _ratio(s_c01, s_ci, "p50"),
			"p90_ratio_bdy01_to_int": _ratio(s_c01, s_ci, "p90"),
			"p50_ratio_bdy0_to_int": _ratio(s_c0, s_ci, "p50"),
			"p90_ratio_bdy0_to_int": _ratio(s_c0, s_ci, "p90"),
		},
		"d2_tcp_m_s2": {
			"bdy_mod0": s_t0,
			"bdy_mod01": s_t01,
			"interior": s_ti,
			"p50_ratio_bdy01_to_int": _ratio(s_t01, s_ti, "p50"),
			"p90_ratio_bdy01_to_int": _ratio(s_t01, s_ti, "p90"),
		},
		"d2_q_rad_s2": {"bdy_mod01": _dist_stats(d2q_b01), "interior": _dist_stats(d2q_int)},
		"d2_brick_m_s2": {"bdy_mod01": _dist_stats(d2b_b01), "interior": _dist_stats(d2b_int)},
		"chunk_stitch_jump": {"l2_rad": _dist_stats(st_l2), "linf_rad": _dist_stats(st_linf)},
		"episode_peaks": {
			"peak_d2_cmd_l2_rad_s2": _dist_stats(ep_c),
			"peak_d2_cmd_linf_rad_s2": _dist_stats(ep_c_linf),
			"peak_d2_tcp_m_s2": _dist_stats(ep_t),
			"peak_d2_q_rad_s2": _dist_stats(ep_q),
			"peak_d2_brick_m_s2": _dist_stats(ep_b),
			"frac_peak_cmd_at_mod01": round(peak_c_in_bdy01 / n_ep, 4) if n_ep else None,
			"frac_peak_tcp_at_mod01": round(peak_t_in_bdy01 / n_ep, 4) if n_ep else None,
		},
	}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument(
		"--ckpt",
		type=Path,
		default=DEFAULT_SCRATCH_ROOT / "bc_v2/bc_base_10k/last",
	)
	p.add_argument(
		"--student-eval-json",
		type=Path,
		default=DEFAULT_SCRATCH_ROOT / "eval_bc_v2/bc_base_10k_train128/eval_summary.json",
	)
	p.add_argument("--out", type=Path, default=DEFAULT_SCRATCH_ROOT / "diag_v3/train128_diag.json")
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--replicas", type=int, default=4)
	p.add_argument("--chunk-blend-frames", type=int, default=0)
	p.add_argument("--max-layouts", type=int, default=None)
	p.add_argument("--skip-teacher", action="store_true")
	args = p.parse_args(argv)

	t0 = time.perf_counter()
	starts_root = args.scratch_root / "starts/train128"
	sum_file = starts_root / "starts_summary.json"
	if sum_file.is_file():
		starts_sum = json.loads(sum_file.read_text(encoding="utf-8"))
		start_dirs = [Path(d) for d in starts_sum["accepted_dirs"]]
	else:
		start_dirs = sorted(p for p in starts_root.iterdir() if p.is_dir() and (p / "start_meta.json").is_file())
		if not start_dirs:
			raise FileNotFoundError(f"no start_meta.json dirs found in {starts_root}")
	if args.max_layouts is not None and args.max_layouts < len(start_dirs):
		step = len(start_dirs) // args.max_layouts
		chosen_indices = [i * step for i in range(args.max_layouts)]
	else:
		chosen_indices = list(range(len(start_dirs)))

	teacher_rows: list[dict[str, Any]] = []
	if not args.skip_teacher:
		print(f"[diag] Replaying teacher on {len(chosen_indices)} train128 layouts...", flush=True)
		tasks = [(idx, str(start_dirs[idx])) for idx in chosen_indices]
		with ProcessPoolExecutor(
			max_workers=args.workers,
			mp_context=get_context("spawn"),
			initializer=_init_worker,
			initargs=(str(args.detector),),
		) as pool:
			teacher_rows = list(pool.map(_worker_teacher_layout, tasks))
		teacher_rows.sort(key=lambda r: r["index"])

		# Verify replay ready_frame fidelity against train128 meta.json
		ds_dir = args.scratch_root / "datasets/train128"
		rf_exact = 0
		rf_diffs = []
		if (ds_dir / "ep_0000/meta.json").is_file() and len(teacher_rows) == 128:
			for k, row in enumerate(teacher_rows):
				for p_idx, pl in enumerate(SORT_PLATES):
					m = json.loads((ds_dir / f"ep_{2 * k + p_idx:04d}/meta.json").read_text(encoding="utf-8"))
					rf_t = row[pl]["ready_frame"]
					diff = 0 if rf_t is None else abs(int(rf_t) - int(m["ready_frame"]))
					rf_diffs.append(diff)
					if diff == 0:
						rf_exact += 1
		teacher_replay_check = {"n_branches": len(rf_diffs), "exact_ready_frame_matches": rf_exact, "max_diff": max(rf_diffs) if rf_diffs else None}
	else:
		teacher_replay_check = None

	proto2 = json.loads((args.scratch_root / "protocol_v2.json").read_text(encoding="utf-8"))
	print(
		f"[diag] Rolling out student far-plate branches (n={len(chosen_indices)}, blend={args.chunk_blend_frames})...",
		flush=True,
	)
	n_rep = min(max(1, int(args.replicas)), len(chosen_indices))
	student_far_rows: list[dict[str, Any]] = []
	with contextlib.ExitStack() as stack:
		urls = [
			stack.enter_context(
				managed_sort_policy_server(
					ckpt=args.ckpt,
					log_dir=args.out.parent / f"server_diag_r{r}",
				)
			)
			for r in range(n_rep)
		]
		splits = [[int(x) for x in arr] for arr in np.array_split(chosen_indices, n_rep)]
		shard_tasks = [
			{
				"url": urls[r],
				"items": [(idx, str(start_dirs[idx])) for idx in splits[r]],
				"height_m": float(proto2["handoff_height_m"]),
				"max_frames": int(proto2["max_carry_frames"]),
				"replan": int(proto2["replan_interval"]),
				"clearance_bias_m": float(proto2["clearance_bias_m"]),
				"tol_down_m": float(proto2["handoff_tol_down_m"]),
				"tol_up_m": float(proto2["handoff_tol_up_m"]),
				"chunk_blend_frames": int(args.chunk_blend_frames),
				"shard_id": r,
			}
			for r in range(n_rep)
		]
		with ProcessPoolExecutor(
			max_workers=n_rep,
			mp_context=get_context("spawn"),
			initializer=_init_worker,
			initargs=(str(args.detector),),
		) as pool:
			for res_list in pool.map(_worker_student_far_shard, shard_tasks):
				student_far_rows.extend(res_list)
	student_far_rows.sort(key=lambda r: r["index"])

	# Build READY true height comparison (pairing eval_bc_v2/bc_base_10k_train128 against teacher_rows)
	height_comparison: dict[str, Any] | None = None
	if teacher_rows and args.student_eval_json.is_file() and len(teacher_rows) == 128:
		stu_eval = json.loads(args.student_eval_json.read_text(encoding="utf-8"))
		stu_by_idx = {int(r["index"]): r for r in stu_eval["layout_rows"]}
		paired_rows = []
		for trow in teacher_rows:
			idx = int(trow["index"])
			srow = stu_by_idx[idx]
			for pl in SORT_PLATES:
				tb = trow[pl]
				sb = srow[pl]
				re = sb.get("ready_eval") or {}
				rt = re.get("truth_audit") or {}
				s_true = float(rt["clearance_true_m"]) * 1000.0 if rt.get("clearance_true_m") is not None else None
				s_est = float(re["clearance_est_m"]) * 1000.0 if re.get("clearance_est_m") is not None else None
				t_true = tb.get("clearance_true_mm")
				if s_true is not None and t_true is not None:
					paired_rows.append(
						{
							"index": idx,
							"plate": pl,
							"dist": "far" if tb["is_far"] else "near",
							"reason": sb.get("ready_reject_reason") or sb.get("outcome"),
							"s_true_mm": s_true,
							"t_true_mm": t_true,
							"diff_mm": s_true - t_true,
							"s_est_minus_true_mm": (s_est - s_true) if s_est is not None else None,
						}
					)

		def _h_block(sub: list[dict[str, Any]]) -> dict[str, Any]:
			sv = np.array([x["s_true_mm"] for x in sub], dtype=np.float64)
			tv = np.array([x["t_true_mm"] for x in sub], dtype=np.float64)
			dv = sv - tv
			return {
				"n_paired": len(sub),
				"student_true_mm": _dist_stats(sv),
				"teacher_true_mm": _dist_stats(tv),
				"paired_diff_student_minus_teacher_mm": _dist_stats(dv),
				"student_pct_lt_14mm": round(float(np.mean(sv < 14.0)), 4) if len(sv) else None,
				"student_pct_lt_10mm": round(float(np.mean(sv < 10.0)), 4) if len(sv) else None,
				"student_pct_lt_0mm": round(float(np.mean(sv < 0.0)), 4) if len(sv) else None,
				"teacher_pct_lt_14mm": round(float(np.mean(tv < 14.0)), 4) if len(tv) else None,
				"student_est_minus_true_mm": _dist_stats([x["s_est_minus_true_mm"] for x in sub if x["s_est_minus_true_mm"] is not None]),
			}

		all_t_true = [trow[pl]["clearance_true_mm"] for trow in teacher_rows for pl in SORT_PLATES if trow[pl]["clearance_true_mm"] is not None]
		all_t_corr = [trow[pl]["clearance_corr_v2_mm"] for trow in teacher_rows for pl in SORT_PLATES if trow[pl]["clearance_corr_v2_mm"] is not None]
		vz_nonlost = [r["kin"]["vz_brick_end_mps"] * 1000.0 for r in student_far_rows if not r["brick_lost"] and "vz_brick_end_mps" in r["kin"]]
		height_comparison = {
			"teacher_all_256_true_mm": _dist_stats(all_t_true),
			"teacher_all_256_corr_v2_mm": _dist_stats(all_t_corr),
			"paired_all_nonlost": _h_block(paired_rows),
			"paired_near": _h_block([x for x in paired_rows if x["dist"] == "near"]),
			"paired_far": _h_block([x for x in paired_rows if x["dist"] == "far"]),
			"paired_green": _h_block([x for x in paired_rows if x["plate"] == "green"]),
			"paired_pink": _h_block([x for x in paired_rows if x["plate"] == "pink"]),
			"paired_by_reason": {
				"moving": _h_block([x for x in paired_rows if x["reason"] == "moving"]),
				"height_out_of_range": _h_block([x for x in paired_rows if x["reason"] == "height_out_of_range"]),
				"unsettled_lt_5_frames": _h_block([x for x in paired_rows if x["reason"] == "unsettled_lt_5_frames"]),
			},
			"student_far_ready_vz_mm_s": _dist_stats(vz_nonlost),
		}

	teacher_far_kin = (
		_summarize_kinematics(
			[{"kin": r[r_pl]["kin"]} for r in teacher_rows for r_pl in SORT_PLATES if r[r_pl]["is_far"] and r[r_pl]["kin"]],
			"teacher_far",
		)
		if teacher_rows
		else None
	)
	student_far_all_kin = _summarize_kinematics(student_far_rows, f"student_far_blend{args.chunk_blend_frames}")
	student_far_lost = [r for r in student_far_rows if r["brick_lost"]]
	student_far_kept = [r for r in student_far_rows if not r["brick_lost"]]
	lost_mod10 = {str(m): 0 for m in range(10)}
	slip0_mod10 = {str(m): 0 for m in range(10)}
	for r in student_far_lost:
		cf = int(r["carry_frames"])
		lost_mod10[str(cf % 10)] += 1
		z0 = r["kin"].get("first_zero_grip_frame")
		if z0 is not None:
			slip0_mod10[str(int(z0) % 10)] += 1

	# Check smoothing trigger criterion
	c_r50 = student_far_all_kin["d2_cmd_rad_s2"]["p50_ratio_bdy01_to_int"] or 0.0
	c_r90 = student_far_all_kin["d2_cmd_rad_s2"]["p90_ratio_bdy01_to_int"] or 0.0
	t_r50 = student_far_all_kin["d2_tcp_m_s2"]["p50_ratio_bdy01_to_int"] or 0.0
	t_r90 = student_far_all_kin["d2_tcp_m_s2"]["p90_ratio_bdy01_to_int"] or 0.0
	st_med = (student_far_all_kin["chunk_stitch_jump"]["l2_rad"] or {}).get("p50") or 0.0
	trigger_smoothing = bool(max(c_r50, c_r90, t_r50, t_r90) >= 2.0 or st_med > 0.02)

	report = {
		"name": f"train128_diag_blend{args.chunk_blend_frames}",
		"ckpt": str(args.ckpt),
		"n_layouts": len(chosen_indices),
		"chunk_blend_frames": int(args.chunk_blend_frames),
		"wall_s": round(time.perf_counter() - t0, 1),
		"teacher_replay_check": teacher_replay_check,
		"ready_height_comparison": height_comparison,
		"far_kinematics": {
			"teacher_far": teacher_far_kin,
			"student_far_all": student_far_all_kin,
			"student_far_lost": _summarize_kinematics(student_far_lost, "student_far_lost"),
			"student_far_survived": _summarize_kinematics(student_far_kept, "student_far_survived"),
			"drop_alignment": {
				"n_far_total": len(student_far_rows),
				"n_far_lost": len(student_far_lost),
				"drop_rate": round(len(student_far_lost) / len(student_far_rows), 4) if student_far_rows else 0.0,
				"lost_frame_mod10_hist": lost_mod10,
				"slip_onset_zero_grip_mod10_hist": slip0_mod10,
			},
		},
		"trigger_chunk_smoothing": {
			"triggered": trigger_smoothing,
			"d2_cmd_p50_ratio_bdy01_to_int": c_r50,
			"d2_cmd_p90_ratio_bdy01_to_int": c_r90,
			"d2_tcp_p50_ratio_bdy01_to_int": t_r50,
			"d2_tcp_p90_ratio_bdy01_to_int": t_r90,
			"stitch_jump_l2_p50_rad": st_med,
		},
		"student_far_rows_compact": [{k: v for k, v in r.items() if k != "kin"} for r in student_far_rows],
	}
	args.out.parent.mkdir(parents=True, exist_ok=True)
	args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	print(
		json.dumps(
			{
				"out": str(args.out),
				"wall_s": report["wall_s"],
				"trigger_chunk_smoothing": report["trigger_chunk_smoothing"],
				"drop_alignment": report["far_kinematics"]["drop_alignment"],
			},
			indent=2,
		)
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
