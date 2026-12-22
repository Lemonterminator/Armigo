#!/usr/bin/env python
"""Step 6.1: Collect 128 paired layouts (256 positive carry-and-hold demos) for BC screening.

Strictly disjoint from calib64, dev128, and all historical/sealed suites. Balanced 16 per 2x2x2
stratum. Both green and pink branches must pass AbovePlateHandoffMonitor, 0 collisions, no drop,
and fixed open-jaw drop landing in the target plate; rejected attempts are logged/archived separately.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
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

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	SORT_PLATES,
	SPLIT_SEED_STARTS,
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


def _worker_collect_pair(task: tuple[int, dict[str, Any], str, float, float, int, float, float | None, float | None, bool]) -> dict[str, Any]:
	(
		idx,
		cand,
		work_dir_str,
		teacher_h_m,
		monitor_h_m,
		max_frames,
		bias_m,
		tol_down_m,
		tol_up_m,
		rec_zero,
	) = task
	work_dir = Path(work_dir_str)
	if work_dir.exists():
		shutil.rmtree(work_dir)
	work_dir.mkdir(parents=True, exist_ok=True)
	start_dir = work_dir / "start"

	cap = capture_held_start(cand["case"], _SCORER, start_dir, stratum=cand)
	if not cap["ok"]:
		shutil.rmtree(work_dir, ignore_errors=True)
		return {
			"cand_idx": idx,
			"stratum_idx": cand["stratum_idx"],
			"case": cand["case"],
			"accepted": False,
			"stage": "upstream",
			"reason": cap.get("reason", "unknown"),
		}

	branches: dict[str, Any] = {}
	with tempfile.TemporaryDirectory(prefix="armigo-bc-roll-", ignore_cleanup_errors=True) as tmp:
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
					record_terminal_zero_frame=rec_zero,
				)
			finally:
				close_twin(twin)
			branches[plate] = tr

	# Check acceptance criteria on both branches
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
		# Strip large images before returning
		summary_br = {
			p: {k: v for k, v in branches[p].items() if k not in ("recorded_rows", "recorded_images")}
			for p in SORT_PLATES
		}
		shutil.rmtree(work_dir, ignore_errors=True)
		return {
			"cand_idx": idx,
			"stratum_idx": cand["stratum_idx"],
			"case": cand["case"],
			"accepted": False,
			"stage": "carry",
			"reject_reasons": reject_reasons,
			"branches": summary_br,
		}

	# Write both positive episodes inside work_dir/ep_{plate}
	for plate in SORT_PLATES:
		tr = branches[plate]
		write_sort_episode(
			work_dir / f"ep_{plate}",
			meta={
				"case": cand["case"],
				"stratum_idx": cand["stratum_idx"],
				"near_plate": cap["actual_near_plate"],
				"green_on_left": cap["green_on_left"],
				"target_plate": plate,
				"instruction": make_sort_task(plate)["instruction"],
				"height_m": float(teacher_h_m),
				"monitor_target_height_m": float(monitor_h_m),
				"ready_frame": tr["ready_frame"],
				"has_terminal_zero_frame": bool(tr.get("has_terminal_zero_frame", False)),
			},
			rows=tr["recorded_rows"],
			images=tr["recorded_images"],
		)
		tr.pop("recorded_rows", None)
		tr.pop("recorded_images", None)

	return {
		"cand_idx": idx,
		"stratum_idx": cand["stratum_idx"],
		"case": cand["case"],
		"accepted": True,
		"work_dir": str(work_dir),
		"near_plate": cap["actual_near_plate"],
		"green_on_left": cap["green_on_left"],
		"n_frames_green": branches["green"]["carry_frames"],
		"n_frames_pink": branches["pink"]["carry_frames"],
	}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--split-name", type=str, default="train128")
	p.add_argument("--per-stratum", type=int, default=16)
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--protocol", type=Path, default=None)
	p.add_argument("--seed-from-existing", type=Path, default=None)
	p.add_argument("--record-terminal-zero-frame", action="store_true")
	p.add_argument("--teacher-height-m", type=float, default=None)
	p.add_argument("--max-plate-spacing-m", type=float, default=None, help="keep only layouts with plate centres at most this far apart")
	p.add_argument("--forbid-summary", type=Path, action="append", default=[], help="extra starts_summary/collection_summary files whose accepted_seeds are forbidden")
	args = p.parse_args(argv)

	proto_path = args.protocol if args.protocol is not None else (args.scratch_root / "protocol_frozen.json")
	proto = json.loads(proto_path.read_text(encoding="utf-8"))
	monitor_h_m = float(proto["handoff_height_m"])
	bias_m = float(proto.get("clearance_bias_m", 0.0))
	tol_down_m = proto.get("handoff_tol_down_m")
	tol_up_m = proto.get("handoff_tol_up_m")
	if tol_down_m is not None:
		tol_down_m = float(tol_down_m)
	if tol_up_m is not None:
		tol_up_m = float(tol_up_m)
	teacher_h_m = float(args.teacher_height_m) if args.teacher_height_m is not None else (monitor_h_m + bias_m)
	max_frames = int(proto["max_carry_frames"])

	calib_seeds = json.loads((args.scratch_root / "starts/calib64/starts_summary.json").read_text(encoding="utf-8"))[
		"accepted_seeds"
	]
	dev_seeds = json.loads((args.scratch_root / "starts/dev128/starts_summary.json").read_text(encoding="utf-8"))[
		"accepted_seeds"
	]
	forbid = list(calib_seeds) + list(dev_seeds)
	for fs in args.forbid_summary:
		forbid.extend(int(x) for x in json.loads(Path(fs).read_text(encoding="utf-8"))["accepted_seeds"])

	ds_dir = args.scratch_root / f"datasets/{args.split_name}"
	starts_dir = args.scratch_root / f"starts/{args.split_name}"
	rej_dir = args.scratch_root / f"datasets/{args.split_name}_rejected"
	staging = args.scratch_root / f"datasets/_staging_{args.split_name}"
	for d in (ds_dir, starts_dir, rej_dir, staging):
		d.mkdir(parents=True, exist_ok=True)

	summary_path = ds_dir / "collection_summary.json"
	if summary_path.exists():
		existing = json.loads(summary_path.read_text(encoding="utf-8"))
		if existing.get("complete") and existing.get("accepted_layouts") == 8 * args.per_stratum:
			print(f"[{args.split_name}] reusing existing dataset at {ds_dir}", flush=True)
			print(json.dumps(existing, indent=2))
			return 0

	t0 = time.perf_counter()
	accepted_by_stratum: list[list[dict[str, Any]]] = [[] for _ in range(8)]
	reused_layouts = 0
	if args.seed_from_existing is not None:
		ex_dir = Path(args.seed_from_existing)
		ex_sum = json.loads((ex_dir / "collection_summary.json").read_text(encoding="utf-8"))
		ex_seeds = list(ex_sum["accepted_seeds"])
		ex_starts = list(ex_sum["accepted_start_dirs"])
		forbid.extend(ex_seeds)
		for k_idx, (seed_val, sdir_str) in enumerate(zip(ex_seeds, ex_starts, strict=True)):
			ep_g = ex_dir / f"ep_{2 * k_idx:04d}"
			ep_p = ex_dir / f"ep_{2 * k_idx + 1:04d}"
			mg = json.loads((ep_g / "meta.json").read_text(encoding="utf-8"))
			s_idx = int(mg["stratum_idx"])
			if len(accepted_by_stratum[s_idx]) >= args.per_stratum:
				continue
			wdir = staging / f"seed-{k_idx:05d}"
			if wdir.exists():
				shutil.rmtree(wdir)
			wdir.mkdir(parents=True, exist_ok=True)
			shutil.copytree(Path(sdir_str), wdir / "start")
			shutil.copytree(ep_g, wdir / "ep_green")
			shutil.copytree(ep_p, wdir / "ep_pink")
			accepted_by_stratum[s_idx].append(
				{
					"cand_idx": -1 - k_idx,
					"stratum_idx": s_idx,
					"case": mg["case"],
					"accepted": True,
					"work_dir": str(wdir),
					"reused": True,
				}
			)
			reused_layouts += 1
		print(
			f"[{args.split_name}] seeded {reused_layouts} layouts from {ex_dir}, strata={[len(b) for b in accepted_by_stratum]}",
			flush=True,
		)

	start_seed = SPLIT_SEED_STARTS[args.split_name]
	gen = iter_stratified_candidates(start_seed, also_forbid=forbid, max_plate_spacing_m=args.max_plate_spacing_m)
	attempts = 0
	upstream_fails: Counter[str] = Counter()
	carry_rejects: Counter[str] = Counter()
	plate_reach = {"green": 0, "pink": 0, "total_carry_attempted": 0}
	seen_seeds: list[int] = []
	rejected_logs: list[dict[str, Any]] = []

	def _needed() -> int:
		return sum(max(0, args.per_stratum - len(b)) for b in accepted_by_stratum)

	with ProcessPoolExecutor(
		max_workers=args.workers,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(args.detector),),
	) as pool:
		while _needed() > 0:
			batch_tasks = []
			target_batch = min(_needed(), args.workers * 2)
			local_q = [0] * 8
			drawn = 0
			while drawn < target_batch:
				s_idx, stratum, case = next(gen)
				if len(accepted_by_stratum[s_idx]) + local_q[s_idx] >= args.per_stratum:
					continue
				local_q[s_idx] += 1
				cand = {
					"stratum_idx": s_idx,
					"defective": stratum[0],
					"green_on_left": stratum[1],
					"near_plate": stratum[2],
					"case": case,
				}
				seen_seeds.append(int(case[0]))
				batch_tasks.append(
					(
						attempts,
						cand,
						str(staging / f"cand-{attempts:05d}"),
						teacher_h_m,
						monitor_h_m,
						max_frames,
						bias_m,
						tol_down_m,
						tol_up_m,
						bool(args.record_terminal_zero_frame),
					)
				)
				attempts += 1
				drawn += 1

			for res in pool.map(_worker_collect_pair, batch_tasks):
				if not res["accepted"]:
					if res["stage"] == "upstream":
						upstream_fails[res["reason"]] += 1
					else:
						plate_reach["total_carry_attempted"] += 1
						for pl, rr in res["reject_reasons"].items():
							carry_rejects[f"{pl}:{rr}"] += 1
						for pl in SORT_PLATES:
							if pl not in res["reject_reasons"]:
								plate_reach[pl] += 1
					rejected_logs.append(res)
					continue

				plate_reach["total_carry_attempted"] += 1
				plate_reach["green"] += 1
				plate_reach["pink"] += 1
				s_idx = int(res["stratum_idx"])
				if len(accepted_by_stratum[s_idx]) < args.per_stratum:
					accepted_by_stratum[s_idx].append(res)
				else:
					shutil.rmtree(Path(res["work_dir"]), ignore_errors=True)
			print(
				f"[{args.split_name}] attempts={attempts} reused={reused_layouts} accepted={sum(len(b) for b in accepted_by_stratum)}/{8 * args.per_stratum} "
				f"strata={[len(b) for b in accepted_by_stratum]}",
				flush=True,
			)

	assert_seeds_disjoint(seen_seeds, also_forbid=forbid)

	# Move accepted episodes and starts into canonical interleaved order
	accepted_seeds: list[int] = []
	accepted_start_dirs: list[str] = []
	ep_idx = 0
	layout_idx = 0
	for k in range(args.per_stratum):
		for s_idx in range(8):
			rec = accepted_by_stratum[s_idx][k]
			wdir = Path(rec["work_dir"])
			dst_start = starts_dir / f"case-{layout_idx:04d}"
			if dst_start.exists():
				shutil.rmtree(dst_start)
			(wdir / "start").rename(dst_start)
			accepted_start_dirs.append(str(dst_start))
			accepted_seeds.append(int(rec["case"][0]))
			for plate in SORT_PLATES:
				dst_ep = ds_dir / f"ep_{ep_idx:04d}"
				if dst_ep.exists():
					shutil.rmtree(dst_ep)
				(wdir / f"ep_{plate}").rename(dst_ep)
				ep_idx += 1
			shutil.rmtree(wdir, ignore_errors=True)
			layout_idx += 1
	shutil.rmtree(staging, ignore_errors=True)

	(rej_dir / "rejected_log.json").write_text(json.dumps(rejected_logs, indent=2) + "\n", encoding="utf-8")

	# Verify masks and compute empirical dataset statistics vs frozen normalizer in lerobot-cuda
	norm_path = Path(proto["frozen_normalizer_path"])
	verify_code = (
		"import json; import numpy as np; "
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
		env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
		capture_output=True,
		text=True,
		check=True,
	)
	ds_info = json.loads(proc.stdout.strip().splitlines()[-1])

	summary = {
		"complete": True,
		"split_name": args.split_name,
		"start_seed": start_seed,
		"per_stratum": args.per_stratum,
		"max_plate_spacing_m": args.max_plate_spacing_m,
		"reused_layouts": reused_layouts,
		"accepted_layouts": layout_idx,
		"accepted_episodes": ep_idx,
		"applications": attempts,
		"teacher_height_m": teacher_h_m,
		"monitor_target_height_m": monitor_h_m,
		"clearance_bias_m": bias_m,
		"record_terminal_zero_frame": bool(args.record_terminal_zero_frame),
		"upstream_held_successes": plate_reach["total_carry_attempted"],
		"upstream_failure_reasons": dict(upstream_fails),
		"plate_reachability": plate_reach,
		"carry_rejection_reasons": dict(carry_rejects),
		"accepted_seeds": accepted_seeds,
		"accepted_start_dirs": accepted_start_dirs,
		"dataset_verify": ds_info["verify"],
		"empirical_stats": ds_info["empirical_stats"],
		"normalizer_shift": ds_info["normalizer_shift"],
		"wall_s": round(time.perf_counter() - t0, 1),
	}
	summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
	print(
		json.dumps(
			{k: v for k, v in summary.items() if k not in ("accepted_seeds", "accepted_start_dirs")},
			indent=2,
		)
	)
	return 0 if ds_info["verify"]["pass"] else 2


if __name__ == "__main__":
	raise SystemExit(main())
