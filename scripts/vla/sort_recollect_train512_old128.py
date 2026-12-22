#!/usr/bin/env python
"""Re-collect the 128 reused old layouts (ep_0000..ep_0255) in datasets/train512 at 23.8 mm + terminal zero frame.

Leaves datasets/train128 and starts/train128 completely untouched. Verifies full train512 uniformity
(1,024 episodes all height_m=0.0238, has_terminal_zero_frame=True, 64x8 balanced strata, zero seed overlap).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	SORT_PLATES,
	assert_seeds_disjoint,
	capture_held_start,
	close_twin,
	iter_stratified_candidates,
	make_sort_task,
	restore_held_start,
	run_teacher_carry_and_hold,
	write_sort_episode,
)

LEROBOT_CUDA_PYTHON = local_path("lerobot_python")
_SCORER = None


def _init_worker(detector_path: str) -> None:
	global _SCORER
	if str(ROOT / "src") not in sys.path:
		sys.path.insert(0, str(ROOT / "src"))
	from digital_twin_armigo.inspection.scorer import default_sup_scorer

	_SCORER = default_sup_scorer(Path(detector_path))


def _worker_recollect_existing(task: tuple[Any, ...]) -> dict[str, Any]:
	(
		k_idx,
		start_dir_str,
		staging_dir_str,
		teacher_h_m,
		monitor_h_m,
		max_frames,
		bias_m,
		tol_down_m,
		tol_up_m,
	) = task
	start_dir = Path(start_dir_str)
	staging_dir = Path(staging_dir_str)
	start_meta = json.loads((start_dir / "start_meta.json").read_text(encoding="utf-8"))

	branches: dict[str, Any] = {}
	with tempfile.TemporaryDirectory(prefix=f"armigo-recol-{k_idx}-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		for plate in SORT_PLATES:
			twin, meta = restore_held_start(start_dir, _SCORER, tmp_path / plate, video=False)
			try:
				tr = run_teacher_carry_and_hold(
					twin,
					meta,
					plate,
					teacher_h_m,
					max_frames=max_frames,
					record_frames=True,
					do_release=True,
					clearance_bias_m=bias_m,
					tol_down_m=tol_down_m,
					tol_up_m=tol_up_m,
					monitor_target_height_m=monitor_h_m,
					record_terminal_zero_frame=True,
					post_ready_hold_frames=0,
				)
			finally:
				close_twin(twin)
			branches[plate] = tr

	reject_reasons: dict[str, str] = {}
	for plate in SORT_PLATES:
		tr = branches[plate]
		if tr["brick_lost"]:
			reject_reasons[plate] = "brick_lost"
		elif tr["collision_any"]:
			reject_reasons[plate] = "collision"
		elif not tr["ready_accepted"]:
			reject_reasons[plate] = str(tr["outcome"])
		elif not (tr.get("release") or {}).get("settled_in_target", False):
			reject_reasons[plate] = f"drop_miss:{(tr.get('release') or {}).get('settled_plate')}"

	if reject_reasons:
		return {
			"k_idx": k_idx,
			"case": start_meta["case"],
			"stratum": start_meta.get("stratum", {}),
			"accepted": False,
			"reject_reasons": reject_reasons,
		}

	for p_idx, plate in enumerate(SORT_PLATES):
		tr = branches[plate]
		ep_dir = staging_dir / f"ep_{2 * k_idx + p_idx:04d}"
		write_sort_episode(
			ep_dir,
			meta={
				"case": start_meta["case"],
				"stratum_idx": int(start_meta["stratum"]["stratum_idx"]),
				"near_plate": start_meta["actual_near_plate"],
				"green_on_left": bool(start_meta["green_on_left"]),
				"target_plate": plate,
				"instruction": make_sort_task(plate)["instruction"],
				"height_m": float(teacher_h_m),
				"monitor_target_height_m": float(monitor_h_m),
				"ready_frame": int(tr["ready_frame"]),
				"has_terminal_zero_frame": bool(tr.get("has_terminal_zero_frame", False)),
			},
			rows=tr["recorded_rows"],
			images=tr["recorded_images"],
		)
		tr.pop("recorded_rows", None)
		tr.pop("recorded_images", None)

	return {
		"k_idx": k_idx,
		"case": start_meta["case"],
		"stratum_idx": int(start_meta["stratum"]["stratum_idx"]),
		"accepted": True,
		"n_frames_green": branches["green"]["carry_frames"],
		"n_frames_pink": branches["pink"]["carry_frames"],
		"ready_frame_green": branches["green"]["ready_frame"],
		"ready_frame_pink": branches["pink"]["ready_frame"],
	}


def _recollect_replacement_candidate(
	cand: dict[str, Any],
	start_out_dir: Path,
	staging_dir: Path,
	k_idx: int,
	teacher_h_m: float,
	monitor_h_m: float,
	max_frames: int,
	bias_m: float,
	tol_down_m: float,
	tol_up_m: float,
) -> dict[str, Any]:
	global _SCORER
	if _SCORER is None:
		from digital_twin_armigo.inspection.scorer import default_sup_scorer

		_SCORER = default_sup_scorer(DEFAULT_DETECTOR)

	tmp_start = staging_dir / f"_rep_start_{k_idx:04d}"
	cap = capture_held_start(cand["case"], _SCORER, tmp_start, stratum=cand)
	if not cap["ok"]:
		shutil.rmtree(tmp_start, ignore_errors=True)
		return {"accepted": False, "stage": "upstream", "reason": cap.get("reason")}

	branches: dict[str, Any] = {}
	with tempfile.TemporaryDirectory(prefix="armigo-rep-roll-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		for plate in SORT_PLATES:
			twin, meta = restore_held_start(tmp_start, _SCORER, tmp_path / plate, video=False)
			try:
				tr = run_teacher_carry_and_hold(
					twin,
					meta,
					plate,
					teacher_h_m,
					max_frames=max_frames,
					record_frames=True,
					do_release=True,
					clearance_bias_m=bias_m,
					tol_down_m=tol_down_m,
					tol_up_m=tol_up_m,
					monitor_target_height_m=monitor_h_m,
					record_terminal_zero_frame=True,
					post_ready_hold_frames=0,
				)
			finally:
				close_twin(twin)
			branches[plate] = tr

	for plate in SORT_PLATES:
		tr = branches[plate]
		if tr["brick_lost"] or tr["collision_any"] or not tr["ready_accepted"] or not (tr.get("release") or {}).get("settled_in_target", False):
			shutil.rmtree(tmp_start, ignore_errors=True)
			return {"accepted": False, "stage": "carry", "reason": tr["outcome"]}

	if start_out_dir.exists():
		shutil.rmtree(start_out_dir)
	tmp_start.rename(start_out_dir)
	for p_idx, plate in enumerate(SORT_PLATES):
		tr = branches[plate]
		ep_dir = staging_dir / f"ep_{2 * k_idx + p_idx:04d}"
		write_sort_episode(
			ep_dir,
			meta={
				"case": cand["case"],
				"stratum_idx": int(cand["stratum_idx"]),
				"near_plate": cap["actual_near_plate"],
				"green_on_left": bool(cap["green_on_left"]),
				"target_plate": plate,
				"instruction": make_sort_task(plate)["instruction"],
				"height_m": float(teacher_h_m),
				"monitor_target_height_m": float(monitor_h_m),
				"ready_frame": int(tr["ready_frame"]),
				"has_terminal_zero_frame": bool(tr.get("has_terminal_zero_frame", False)),
			},
			rows=tr["recorded_rows"],
			images=tr["recorded_images"],
		)
	return {"accepted": True, "case": cand["case"], "stratum_idx": int(cand["stratum_idx"])}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--max-replacements", type=int, default=5)
	args = p.parse_args(argv)

	t0 = time.perf_counter()
	ds_dir = args.scratch_root / "datasets/train512"
	starts_dir = args.scratch_root / "starts/train512"
	proto = json.loads((args.scratch_root / "protocol_v2.json").read_text(encoding="utf-8"))
	monitor_h_m = float(proto["handoff_height_m"])
	bias_m = float(proto["clearance_bias_m"])
	tol_down_m = float(proto["handoff_tol_down_m"])
	tol_up_m = float(proto["handoff_tol_up_m"])
	teacher_h_m = monitor_h_m + bias_m
	max_frames = int(proto["max_carry_frames"])

	sum_path = ds_dir / "collection_summary.json"
	bak_path = ds_dir / "collection_summary_pre_recollect.json"
	orig_sum = json.loads(sum_path.read_text(encoding="utf-8"))
	if not bak_path.exists():
		shutil.copy2(sum_path, bak_path)

	# Verify ep_0000..ep_0255 match starts/train512/case-0000..case-0127
	old_start_dirs = [starts_dir / f"case-{k:04d}" for k in range(128)]
	for k, sdir in enumerate(old_start_dirs):
		sm = json.loads((sdir / "start_meta.json").read_text(encoding="utf-8"))
		mg = json.loads((ds_dir / f"ep_{2 * k:04d}/meta.json").read_text(encoding="utf-8"))
		mp = json.loads((ds_dir / f"ep_{2 * k + 1:04d}/meta.json").read_text(encoding="utf-8"))
		if sm["case"] != mg["case"] or sm["case"] != mp["case"]:
			raise AssertionError(f"Mismatch at layout {k}: {sm['case']} vs {mg['case']} / {mp['case']}")

	staging = args.scratch_root / "datasets/_staging_train512_recollect"
	if staging.exists():
		shutil.rmtree(staging)
	staging.mkdir(parents=True, exist_ok=True)

	tasks = [
		(
			k,
			str(old_start_dirs[k]),
			str(staging),
			teacher_h_m,
			monitor_h_m,
			max_frames,
			bias_m,
			tol_down_m,
			tol_up_m,
		)
		for k in range(128)
	]
	print(f"[recollect] Running 128 reused train512 layouts at teacher_h={teacher_h_m*1000:.1f}mm...", flush=True)
	with ProcessPoolExecutor(
		max_workers=args.workers,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(args.detector),),
	) as pool:
		results = list(pool.map(_worker_recollect_existing, tasks))

	failed = [r for r in results if not r["accepted"]]
	print(f"[recollect] Initial pass: {128 - len(failed)}/128 accepted, {len(failed)} failed.", flush=True)
	if len(failed) > int(args.max_replacements):
		print(f"[recollect] Too many failures ({len(failed)} > {args.max_replacements}); aborting before mutating train512!")
		for r in failed:
			print("  FAIL:", r)
		return 3

	replacements: list[dict[str, Any]] = []
	if failed:
		calib_seeds = json.loads((args.scratch_root / "starts/calib64/starts_summary.json").read_text(encoding="utf-8"))["accepted_seeds"]
		dev_seeds = json.loads((args.scratch_root / "starts/dev128/starts_summary.json").read_text(encoding="utf-8"))["accepted_seeds"]
		all_512_seeds = list(orig_sum["accepted_seeds"])
		forbid = set(calib_seeds) | set(dev_seeds) | set(all_512_seeds)
		next_seed = max(all_512_seeds) + 1
		gen = iter_stratified_candidates(next_seed, also_forbid=sorted(forbid))
		for fail_r in failed:
			k_idx = int(fail_r["k_idx"])
			old_sdir = old_start_dirs[k_idx]
			old_sm = json.loads((old_sdir / "start_meta.json").read_text(encoding="utf-8"))
			need_stratum = int(old_sm["stratum"]["stratum_idx"])
			while True:
				s_idx, stratum, case = next(gen)
				forbid.add(int(case[0]))
				if s_idx != need_stratum:
					continue
				cand = {
					"stratum_idx": s_idx,
					"defective": stratum[0],
					"green_on_left": stratum[1],
					"near_plate": stratum[2],
					"case": case,
				}
				rep = _recollect_replacement_candidate(
					cand, old_sdir, staging, k_idx, teacher_h_m, monitor_h_m, max_frames, bias_m, tol_down_m, tol_up_m
				)
				if rep["accepted"]:
					replacements.append({"k_idx": k_idx, "old_case": old_sm["case"], "new_case": case, "old_reject": fail_r["reject_reasons"]})
					break

	# Atomically swap ep_0000..ep_0255 from staging into ds_dir
	for ep_i in range(256):
		src_ep = staging / f"ep_{ep_i:04d}"
		if not (src_ep / "meta.json").is_file():
			raise RuntimeError(f"missing staged episode {src_ep}")
		dst_ep = ds_dir / f"ep_{ep_i:04d}"
		if dst_ep.exists():
			shutil.rmtree(dst_ep)
		src_ep.rename(dst_ep)
	shutil.rmtree(staging, ignore_errors=True)

	# Full audit across all 1,024 episodes and 512 starts
	all_seeds: list[int] = []
	strata_counts = [0] * 8
	heights_seen: set[float] = set()
	mon_heights_seen: set[float] = set()
	zero_flag_ok = 0
	len_match_ok = 0
	for k in range(512):
		sm = json.loads((starts_dir / f"case-{k:04d}/start_meta.json").read_text(encoding="utf-8"))
		all_seeds.append(int(sm["case"][0]))
		mg = json.loads((ds_dir / f"ep_{2 * k:04d}/meta.json").read_text(encoding="utf-8"))
		mp = json.loads((ds_dir / f"ep_{2 * k + 1:04d}/meta.json").read_text(encoding="utf-8"))
		assert mg["case"] == sm["case"] and mp["case"] == sm["case"]
		strata_counts[int(mg["stratum_idx"])] += 1
		for m in (mg, mp):
			heights_seen.add(round(float(m["height_m"]), 6))
			mon_heights_seen.add(round(float(m.get("monitor_target_height_m", -1)), 6))
			if m.get("has_terminal_zero_frame") is True:
				zero_flag_ok += 1
			if int(m["n_frames"]) == int(m["ready_frame"]) + 1:
				len_match_ok += 1

	calib_seeds = json.loads((args.scratch_root / "starts/calib64/starts_summary.json").read_text(encoding="utf-8"))["accepted_seeds"]
	dev_seeds = json.loads((args.scratch_root / "starts/dev128/starts_summary.json").read_text(encoding="utf-8"))["accepted_seeds"]
	assert_seeds_disjoint(all_seeds, also_forbid=list(calib_seeds) + list(dev_seeds))
	assert zero_flag_ok == 1024 and len_match_ok == 1024
	assert heights_seen == {0.0238} and mon_heights_seen == {0.02}
	assert strata_counts == [64] * 8

	# Re-verify masks and empirical stats in lerobot-cuda
	norm_path = Path(proto["frozen_normalizer_path"])
	verify_code = (
		"import json; "
		"from digital_twin_armigo.vla.sort_dataset import SortCarryDataset; "
		"from digital_twin_armigo.vla.contract import ActionNormalizer; "
		f"ds = SortCarryDataset(r'{ds_dir}'); "
		"vm = ds.verify_masks(); "
		"es = ds.empirical_stats(); "
		f"fn = ActionNormalizer.load(r'{norm_path}'); "
		"shift = {"
		"'frozen_state_mean_31_34': fn.state_mean[31:34].tolist(), "
		"'empirical_state_mean_31_34': es['state_mean'][31:34], "
		"'frozen_action_mean_5': float(fn.action_mean[5]), "
		"'empirical_action_mean_5': float(es['action_mean'][5]), "
		"'frozen_action_mean_0_5': fn.action_mean[:5].tolist(), "
		"'empirical_action_mean_0_5': es['action_mean'][:5], "
		"'frozen_action_std_0_5': fn.action_std[:5].tolist(), "
		"'empirical_action_std_0_5': es['action_std'][:5]"
		"}; "
		"print(json.dumps({'verify': vm, 'empirical_stats': es, 'normalizer_shift': shift}))"
	)
	proc = subprocess.run(
		[str(LEROBOT_CUDA_PYTHON), "-c", verify_code],
		cwd=ROOT,
		env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
		capture_output=True,
		text=True,
		check=True,
	)
	ds_info = json.loads(proc.stdout.strip().splitlines()[-1])

	new_sum = {
		**orig_sum,
		"reused_layouts": 0,
		"reused_old128_recollected": True,
		"recollected_old128_summary": {
			"initial_accepted": 128 - len(failed),
			"failed_at_23_8mm": len(failed),
			"replacements": replacements,
			"heights_seen_m": sorted(heights_seen),
			"monitor_heights_seen_m": sorted(mon_heights_seen),
			"has_terminal_zero_frame_count": zero_flag_ok,
			"ready_plus_one_len_count": len_match_ok,
			"strata_counts": strata_counts,
			"wall_s": round(time.perf_counter() - t0, 1),
		},
		"accepted_seeds": all_seeds,
		"dataset_verify": ds_info["verify"],
		"empirical_stats": ds_info["empirical_stats"],
		"normalizer_shift": ds_info["normalizer_shift"],
	}
	sum_path.write_text(json.dumps(new_sum, indent=2) + "\n", encoding="utf-8")
	print(
		json.dumps(
			{
				"recollected_old128_summary": new_sum["recollected_old128_summary"],
				"dataset_verify": new_sum["dataset_verify"],
			},
			indent=2,
		)
	)
	return 0 if ds_info["verify"]["pass"] else 2


if __name__ == "__main__":
	raise SystemExit(main())
