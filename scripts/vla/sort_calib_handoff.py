#!/usr/bin/env python
"""Step 1: 64-layout handoff calibration across 5 mm, 10 mm, and 20 mm above plate rim.

Collects 64 balanced held-brick starts (8 per 2x2x2 stratum) under realistic sensing, then tests
each candidate clearance height in ascending order (5 -> 10 -> 20 mm) with observable-only
AbovePlateHandoffMonitor + open-jaw-only release.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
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
	SORT_CALIB_HEIGHTS_M,
	SORT_PLATES,
	SPLIT_SEED_STARTS,
	assert_seeds_disjoint,
	capture_held_start,
	close_twin,
	iter_stratified_candidates,
	restore_held_start,
	run_teacher_carry_and_hold,
	wilson_ci,
)

_SCORER = None


def _init_worker(detector_path: str) -> None:
	global _SCORER
	if str(ROOT / "src") not in sys.path:
		sys.path.insert(0, str(ROOT / "src"))
	from digital_twin_armigo.inspection_scorer import default_sup_scorer

	_SCORER = default_sup_scorer(Path(detector_path))


def _worker_capture_one(task: tuple[int, dict[str, Any], str]) -> dict[str, Any]:
	idx, cand, start_dir = task
	res = capture_held_start(cand["case"], _SCORER, Path(start_dir), stratum=cand)
	res["cand_idx"] = idx
	res["stratum_idx"] = cand["stratum_idx"]
	return res


def _worker_calib_layout(task: tuple[int, str, float]) -> dict[str, Any]:
	idx, start_dir_str, height_m = task
	start_dir = Path(start_dir_str)
	out: dict[str, Any] = {"index": idx, "start_dir": start_dir_str, "height_m": float(height_m)}
	with tempfile.TemporaryDirectory(prefix="armigo-calib-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		for plate in SORT_PLATES:
			twin, meta = restore_held_start(start_dir, _SCORER, tmp_path / plate, video=False)
			try:
				tr = run_teacher_carry_and_hold(
					twin, meta, plate, float(height_m), record_frames=False, do_release=True
				)
			finally:
				close_twin(twin)
			out[plate] = tr
		out["case"] = meta["case"]
		out["stratum"] = meta.get("stratum", {})
	return out


def collect_stratified_starts(
	*,
	split_name: str,
	start_seed: int,
	per_stratum: int,
	starts_root: Path,
	detector: Path,
	workers: int,
	also_forbid: list[int] | tuple[int, ...] = (),
	max_plate_spacing_m: float | None = None,
) -> tuple[list[Path], dict[str, Any]]:
	"""Collect ``8 * per_stratum`` successful held-brick starts balanced across the 8 strata."""
	starts_root = Path(starts_root)
	starts_root.mkdir(parents=True, exist_ok=True)
	summary_file = starts_root / "starts_summary.json"
	if summary_file.exists():
		existing = json.loads(summary_file.read_text(encoding="utf-8"))
		if existing.get("complete") and len(existing.get("accepted_dirs", [])) == 8 * per_stratum:
			dirs = [Path(d) for d in existing["accepted_dirs"]]
			if all((d / "start_meta.json").is_file() for d in dirs):
				print(f"[{split_name}] reusing {len(dirs)} existing held starts from {starts_root}", flush=True)
				return dirs, existing

	t0 = time.perf_counter()
	gen = iter_stratified_candidates(start_seed, also_forbid=also_forbid, max_plate_spacing_m=max_plate_spacing_m)
	accepted_by_stratum: list[list[dict[str, Any]]] = [[] for _ in range(8)]
	attempts = 0
	fail_reasons: Counter[str] = Counter()
	seen_seeds: list[int] = []
	tmp_root = starts_root / "_staging"
	tmp_root.mkdir(parents=True, exist_ok=True)

	def _still_needed() -> int:
		return sum(max(0, per_stratum - len(b)) for b in accepted_by_stratum)

	with ProcessPoolExecutor(
		max_workers=workers,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(detector),),
	) as pool:
		while _still_needed() > 0:
			batch_tasks = []
			need_counts = [max(0, per_stratum - len(b)) for b in accepted_by_stratum]
			# Draw a batch covering needed strata (oversampling slightly only per-stratum cap)
			target_batch = min(_still_needed(), workers * 3)
			drawn = 0
			local_queued = [0] * 8
			while drawn < target_batch:
				s_idx, stratum, case = next(gen)
				if len(accepted_by_stratum[s_idx]) + local_queued[s_idx] >= per_stratum:
					continue
				local_queued[s_idx] += 1
				cand = {
					"stratum_idx": s_idx,
					"defective": stratum[0],
					"green_on_left": stratum[1],
					"near_plate": stratum[2],
					"case": case,
				}
				seen_seeds.append(int(case[0]))
				sdir = tmp_root / f"cand-{attempts:05d}"
				batch_tasks.append((attempts, cand, str(sdir)))
				attempts += 1
				drawn += 1

			for res in pool.map(_worker_capture_one, batch_tasks):
				if res["ok"]:
					s_idx = int(res["stratum_idx"])
					if len(accepted_by_stratum[s_idx]) < per_stratum:
						accepted_by_stratum[s_idx].append(res)
					else:
						shutil_rm(Path(res["dir"]))
				else:
					fail_reasons[str(res.get("reason", "unknown"))] += 1
			print(
				f"[{split_name}] attempts={attempts} held={sum(len(b) for b in accepted_by_stratum)}/{8 * per_stratum} "
				f"strata={[len(b) for b in accepted_by_stratum]}",
				flush=True,
			)

	assert_seeds_disjoint(seen_seeds, also_forbid=also_forbid)
	# Order interleaved across strata (0..7) into canonical case-0000 .. case-NNNN
	accepted_dirs: list[Path] = []
	accepted_seeds: list[int] = []
	idx = 0
	for k in range(per_stratum):
		for s_idx in range(8):
			rec = accepted_by_stratum[s_idx][k]
			src = Path(rec["dir"])
			dst = starts_root / f"case-{idx:04d}"
			if dst.exists():
				shutil_rm(dst)
			src.rename(dst)
			accepted_dirs.append(dst)
			accepted_seeds.append(int(rec["case"][0]))
			idx += 1
	shutil_rm(tmp_root)

	total_held = len(accepted_dirs)
	summary = {
		"split": split_name,
		"complete": True,
		"start_seed": int(start_seed),
		"per_stratum": int(per_stratum),
		"max_plate_spacing_m": max_plate_spacing_m,
		"n_layouts": total_held,
		"upstream_attempts": attempts,
		"upstream_held_successes": total_held,
		"upstream_held_rate": round(total_held / attempts, 4) if attempts else 0.0,
		"upstream_failure_reasons": dict(fail_reasons),
		"accepted_seeds": accepted_seeds,
		"accepted_dirs": [str(d) for d in accepted_dirs],
		"wall_s": round(time.perf_counter() - t0, 1),
	}
	summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
	return accepted_dirs, summary


def shutil_rm(path: Path) -> None:
	import shutil

	shutil.rmtree(path, ignore_errors=True)


def run_calibration(
	start_dirs: list[Path],
	*,
	out_dir: Path,
	detector: Path,
	workers: int,
	heights_m: tuple[float, ...] = SORT_CALIB_HEIGHTS_M,
) -> dict[str, Any]:
	out_dir.mkdir(parents=True, exist_ok=True)
	height_summaries: list[dict[str, Any]] = []
	selected_height_m: float | None = None

	with ProcessPoolExecutor(
		max_workers=workers,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(detector),),
	) as pool:
		for h_m in heights_m:
			h_mm = round(h_m * 1000.0)
			t0 = time.perf_counter()
			tasks = [(idx, str(d), float(h_m)) for idx, d in enumerate(start_dirs)]
			rows = list(pool.map(_worker_calib_layout, tasks))
			wall_s = round(time.perf_counter() - t0, 1)

			n_layouts = len(rows)
			both_ready = 0
			both_drop_ok = 0
			layout_drop_fail = 0
			branch_drop_fail = 0
			collision_eps = 0
			motion_trigs = 0
			wrong_plate_trigs = 0
			ready_rejects = 0
			carry_frames: list[int] = []
			true_clearances_mm: list[float] = []
			true_margins_mm: list[float] = []
			est_err_mm: list[float] = []

			for r in rows:
				g, p = r["green"], r["pink"]
				g_ready = bool(g["ready_accepted"])
				p_ready = bool(p["ready_accepted"])
				if g_ready and p_ready:
					both_ready += 1
				g_drop_ok = g_ready and bool((g.get("release") or {}).get("settled_in_target", False))
				p_drop_ok = p_ready and bool((p.get("release") or {}).get("settled_in_target", False))
				if g_drop_ok and p_drop_ok:
					both_drop_ok += 1
				else:
					layout_drop_fail += 1
				for br in (g, p):
					if not (br["ready_accepted"] and (br.get("release") or {}).get("settled_in_target", False)):
						branch_drop_fail += 1
					if br["collision_any"]:
						collision_eps += 1
					motion_trigs += int(br["motion_triggers"])
					wrong_plate_trigs += int(br["wrong_plate_triggers"])
					if not br["ready_accepted"]:
						ready_rejects += 1
					if br["ready_frame"] is not None:
						carry_frames.append(int(br["carry_frames"]))
					rt = br.get("ready_truth") or {}
					re = br.get("ready_eval") or {}
					if "clearance_true_m" in rt and np.isfinite(rt["clearance_true_m"]):
						c_true = float(rt["clearance_true_m"]) * 1000.0
						true_clearances_mm.append(c_true)
						if "clearance_est_m" in re and np.isfinite(re["clearance_est_m"]):
							est_err_mm.append(abs(float(re["clearance_est_m"]) * 1000.0 - c_true))
					mt = (rt.get("margins_true_m") or {}).get(br["target_plate"])
					if mt is not None and np.isfinite(mt):
						true_margins_mm.append(float(mt) * 1000.0)

			wilson_lo, wilson_hi = wilson_ci(both_drop_ok, n_layouts)
			truth_min_mm = float(min(true_clearances_mm)) if true_clearances_mm else -999.0
			passed = (
				(both_ready == n_layouts)
				and (collision_eps == 0)
				and (layout_drop_fail <= 1)
				and (truth_min_mm >= 0.0)
			)
			if selected_height_m is None and passed:
				selected_height_m = float(h_m)

			hs = {
				"height_m": float(h_m),
				"height_mm": h_mm,
				"n_layouts": n_layouts,
				"n_branches": 2 * n_layouts,
				"both_plates_ready": both_ready,
				"both_plates_drop_ok": both_drop_ok,
				"layout_drop_failures": layout_drop_fail,
				"branch_drop_failures": branch_drop_fail,
				"layout_drop_wilson_95": [round(wilson_lo, 4), round(wilson_hi, 4)],
				"collision_branches": collision_eps,
				"motion_triggers": motion_trigs,
				"wrong_plate_triggers": wrong_plate_trigs,
				"ready_rejections": ready_rejects,
				"carry_frames_p50": round(float(np.percentile(carry_frames, 50)), 1) if carry_frames else None,
				"carry_frames_p90": round(float(np.percentile(carry_frames, 90)), 1) if carry_frames else None,
				"carry_frames_max": int(max(carry_frames)) if carry_frames else None,
				"truth_clearance_mm_min": round(float(min(true_clearances_mm)), 2) if true_clearances_mm else None,
				"truth_clearance_mm_median": round(float(np.median(true_clearances_mm)), 2)
				if true_clearances_mm
				else None,
				"truth_clearance_mm_max": round(float(max(true_clearances_mm)), 2) if true_clearances_mm else None,
				"truth_margin_mm_min": round(float(min(true_margins_mm)), 2) if true_margins_mm else None,
				"truth_margin_mm_median": round(float(np.median(true_margins_mm)), 2) if true_margins_mm else None,
				"clearance_est_abs_err_mm_median": round(float(np.median(est_err_mm)), 2) if est_err_mm else None,
				"clearance_est_abs_err_mm_max": round(float(max(est_err_mm)), 2) if est_err_mm else None,
				"gate_pass": passed,
				"wall_s": wall_s,
			}
			height_summaries.append(hs)
			(out_dir / f"calib_{h_mm}mm.json").write_text(
				json.dumps({"summary": hs, "rows": rows}, indent=2) + "\n", encoding="utf-8"
			)
			print(
				f"[calib {h_mm}mm] ready={both_ready}/{n_layouts} drop_ok={both_drop_ok}/{n_layouts} "
				f"coll={collision_eps} wilson_lb={wilson_lo:.4f} pass={passed} ({wall_s}s)",
				flush=True,
			)

	result = {
		"selected_height_m": selected_height_m,
		"selected_height_mm": None if selected_height_m is None else round(selected_height_m * 1000.0),
		"heights": height_summaries,
	}
	(out_dir / "calib_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
	return result


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--per-stratum", type=int, default=8)
	p.add_argument("--workers", type=int, default=6)
	args = p.parse_args(argv)

	starts_root = args.scratch_root / "starts/calib64"
	out_dir = args.scratch_root / "calib64"
	start_dirs, starts_summary = collect_stratified_starts(
		split_name="calib64",
		start_seed=SPLIT_SEED_STARTS["calib64"],
		per_stratum=args.per_stratum,
		starts_root=starts_root,
		detector=args.detector,
		workers=args.workers,
	)
	calib_summary = run_calibration(
		start_dirs,
		out_dir=out_dir,
		detector=args.detector,
		workers=args.workers,
	)
	print(json.dumps({"starts": starts_summary, "calibration": calib_summary}, indent=2))
	return 0 if calib_summary["selected_height_m"] is not None else 2


if __name__ == "__main__":
	raise SystemExit(main())
