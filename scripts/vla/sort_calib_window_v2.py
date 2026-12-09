#!/usr/bin/env python
"""Validate calibrated v2 handoff window on calib64 (bias=3.8 mm, tol=[-6, +15] mm around 20 mm).

Tests realistic teacher carry-and-hold + open-jaw release against the v2 observable-only monitor
(target_height=20 mm, clearance_bias=3.8 mm, tol_down=6 mm, tol_up=15 mm -> corrected [14, 35] mm,
raw estimated [17.8, 38.8] mm) across three teacher heights spanning the full window:
  - 18.5 mm (lower edge: corrected ~14.7 mm, truth ~14.7 mm)
  - 23.8 mm (nominal center: corrected 20.0 mm, truth ~20.0 mm)
  - 37.0 mm (upper edge stress test: corrected ~33.2 mm, truth ~33 mm)
Also generates protocol_v2.json once the gate (>= 63/64 both-plates drop settle, 0 coll, truth_min > 0) passes.
"""

from __future__ import annotations

import argparse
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

from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	SORT_PLATES,
	close_twin,
	restore_held_start,
	run_teacher_carry_and_hold,
	wilson_ci,
)

V2_MONITOR_TARGET_M = 0.020
V2_CLEARANCE_BIAS_M = 0.0038
V2_TOL_DOWN_M = 0.006
V2_TOL_UP_M = 0.015
_SCORER = None


def _init_worker(detector_path: str) -> None:
	global _SCORER
	if str(ROOT / "src") not in sys.path:
		sys.path.insert(0, str(ROOT / "src"))
	from digital_twin_armigo.inspection.scorer import default_sup_scorer

	_SCORER = default_sup_scorer(Path(detector_path))


def _worker_calib_v2(task: tuple[int, str, float, float, float, float]) -> dict[str, Any]:
	idx, start_dir_str, teacher_h_m, bias_m, tol_down_m, tol_up_m = task
	start_dir = Path(start_dir_str)
	out: dict[str, Any] = {"index": idx, "start_dir": start_dir_str, "teacher_height_m": teacher_h_m}
	with tempfile.TemporaryDirectory(prefix="armigo-calibv2-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		for plate in SORT_PLATES:
			twin, meta = restore_held_start(start_dir, _SCORER, tmp_path / plate, video=False)
			try:
				tr = run_teacher_carry_and_hold(
					twin,
					meta,
					plate,
					float(teacher_h_m),
					record_frames=False,
					do_release=True,
					clearance_bias_m=float(bias_m),
					tol_down_m=float(tol_down_m),
					tol_up_m=float(tol_up_m),
					monitor_target_height_m=V2_MONITOR_TARGET_M,
				)
			finally:
				close_twin(twin)
			out[plate] = tr
		out["case"] = meta["case"]
	return out


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--bias-mm", type=float, default=3.8)
	p.add_argument("--tol-down-mm", type=float, default=6.0)
	p.add_argument("--tol-up-mm", type=float, default=15.0)
	args = p.parse_args(argv)

	bias_m = args.bias_mm / 1000.0
	tol_down_m = args.tol_down_mm / 1000.0
	tol_up_m = args.tol_up_mm / 1000.0

	starts_sum = json.loads((args.scratch_root / "starts/calib64/starts_summary.json").read_text(encoding="utf-8"))
	start_dirs = [Path(d) for d in starts_sum["accepted_dirs"]]

	# Teacher raw-estimate setpoints spanning lower edge, nominal center, and upper edge of [17.8, 38.8] mm
	teacher_heights_m = (0.0185, 0.0238, 0.0370)
	out_dir = args.scratch_root / "calib64_v2"
	out_dir.mkdir(parents=True, exist_ok=True)

	results: list[dict[str, Any]] = []
	with ProcessPoolExecutor(
		max_workers=args.workers,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(args.detector),),
	) as pool:
		for h_m in teacher_heights_m:
			h_mm = round(h_m * 1000.0, 1)
			t0 = time.perf_counter()
			tasks = [(i, str(d), float(h_m), bias_m, tol_down_m, tol_up_m) for i, d in enumerate(start_dirs)]
			rows = list(pool.map(_worker_calib_v2, tasks))
			wall_s = round(time.perf_counter() - t0, 1)

			n_layouts = len(rows)
			both_ready = sum(1 for r in rows if r["green"]["ready_accepted"] and r["pink"]["ready_accepted"])
			both_drop_ok = sum(
				1
				for r in rows
				if (r["green"]["ready_accepted"] and (r["green"].get("release") or {}).get("settled_in_target", False))
				and (r["pink"]["ready_accepted"] and (r["pink"].get("release") or {}).get("settled_in_target", False))
			)
			all_branches = [r[pl] for r in rows for pl in SORT_PLATES]
			coll = sum(1 for b in all_branches if b["collision_any"])
			wrong_trig = sum(int(b["wrong_plate_triggers"]) for b in all_branches)
			mot_trig = sum(int(b["motion_triggers"]) for b in all_branches)
			rejects = sum(1 for b in all_branches if not b["ready_accepted"])
			true_cl = [float(b["ready_truth"]["clearance_true_m"]) * 1000.0 for b in all_branches if b.get("ready_truth")]
			corr_cl = [
				float(b["ready_eval"]["clearance_corr_m"]) * 1000.0
				for b in all_branches
				if (b.get("ready_eval") or {}).get("clearance_corr_m") is not None
			]
			est_cl = [
				float(b["ready_eval"]["clearance_est_m"]) * 1000.0
				for b in all_branches
				if (b.get("ready_eval") or {}).get("clearance_est_m") is not None
			]
			c_frames = [int(b["carry_frames"]) for b in all_branches if b["ready_frame"] is not None]
			lo, hi = wilson_ci(both_drop_ok, n_layouts)
			truth_min = float(min(true_cl)) if true_cl else -999.0
			gate_pass = (both_ready == n_layouts) and (coll == 0) and (both_drop_ok >= n_layouts - 1) and (truth_min > 0.0)
			summary = {
				"teacher_height_mm": h_mm,
				"n_layouts": n_layouts,
				"both_plates_ready": both_ready,
				"both_plates_drop_ok": both_drop_ok,
				"layout_drop_wilson_95": [round(lo, 4), round(hi, 4)],
				"collision_branches": coll,
				"ready_rejections": rejects,
				"motion_triggers": mot_trig,
				"wrong_plate_triggers": wrong_trig,
				"carry_frames_p50": round(float(np.percentile(c_frames, 50)), 1) if c_frames else None,
				"carry_frames_p90": round(float(np.percentile(c_frames, 90)), 1) if c_frames else None,
				"clearance_est_mm_med": round(float(np.median(est_cl)), 2) if est_cl else None,
				"clearance_corr_mm_med": round(float(np.median(corr_cl)), 2) if corr_cl else None,
				"truth_clearance_mm_min": round(truth_min, 2),
				"truth_clearance_mm_med": round(float(np.median(true_cl)), 2) if true_cl else None,
				"truth_clearance_mm_max": round(float(max(true_cl)), 2) if true_cl else None,
				"gate_pass": gate_pass,
				"wall_s": wall_s,
			}
			results.append(summary)
			(out_dir / f"calib_v2_{str(h_mm).replace('.', '_')}mm.json").write_text(
				json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8"
			)
			print(json.dumps(summary), flush=True)

	all_pass = all(r["gate_pass"] for r in results)
	full = {
		"monitor_target_mm": 20.0,
		"clearance_bias_mm": args.bias_mm,
		"tol_down_mm": args.tol_down_mm,
		"tol_up_mm": args.tol_up_mm,
		"corrected_window_mm": [round(20.0 - args.tol_down_mm, 2), round(20.0 + args.tol_up_mm, 2)],
		"raw_est_window_mm": [
			round(20.0 - args.tol_down_mm + args.bias_mm, 2),
			round(20.0 + args.tol_up_mm + args.bias_mm, 2),
		],
		"all_gates_pass": all_pass,
		"heights": results,
	}
	(out_dir / "window_v2_summary.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")

	if all_pass:
		base_proto = json.loads((args.scratch_root / "protocol_frozen.json").read_text(encoding="utf-8"))
		v2_proto = {
			**base_proto,
			"protocol_version": "v2_window",
			"clearance_bias_m": bias_m,
			"clearance_bias_mm": args.bias_mm,
			"handoff_tol_down_m": tol_down_m,
			"handoff_tol_up_m": tol_up_m,
			"handoff_tol_down_mm": args.tol_down_mm,
			"handoff_tol_up_mm": args.tol_up_mm,
		}
		(args.scratch_root / "protocol_v2.json").write_text(json.dumps(v2_proto, indent=2) + "\n", encoding="utf-8")
	print(json.dumps({"all_gates_pass": all_pass, "summary_path": str(out_dir / "window_v2_summary.json")}, indent=2))
	return 0 if all_pass else 2


if __name__ == "__main__":
	raise SystemExit(main())
