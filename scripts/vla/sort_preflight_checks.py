#!/usr/bin/env python
"""Step 2 & Step 3: Freeze protocol, collect dev128 starts, and run 12-pair preflight checks.

Checks:
  - Step 2: Freeze protocol_frozen.json from calib64 result + checkpoint SHA-256 + git HEAD.
  - Step 3.0: Collect 128 balanced dev held-brick starts (dev128, disjoint from calib64).
  - Check 3A: Restore & swap-instruction input differential (images SHA-256 + 38-dim state exact match,
    state[31:34]==0, only instruction differs).
  - Check 3B: 12-pair A/A repeatability on armigo20k (replan_interval=10) with fixed flow noise and
    independent flow noise.
  - Check 3C: Mini positive teacher dataset -> SortCarryDataset out-of-bounds action mask, end-step
    alignment, gripper hold, and offline/online state parity check in lerobot-cuda.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/vla") not in sys.path:
	sys.path.insert(0, str(ROOT / "scripts/vla"))

from sort_calib_handoff import collect_stratified_starts

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.inspection.scorer import default_sup_scorer
from digital_twin_armigo.vla.client_policy import extract_student_images
from digital_twin_armigo.vla.contract import STUDENT_CAMERA_NAMES
from digital_twin_armigo.vla.server import validate_predict_payload
from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	SORT_EDGE_MARGIN_M,
	SORT_HEIGHT_TOL_M,
	SORT_HOLD_FRAMES,
	SORT_INSTRUCTION_TEMPLATE,
	SORT_MAX_CARRY_FRAMES,
	SORT_MAX_HORIZ_SPEED_MPS,
	SORT_OOD_INSTRUCTION_TEMPLATE,
	SORT_PLATES,
	SORT_REPLAN_INTERVAL,
	SPLIT_SEED_STARTS,
	close_twin,
	encode_sort_state,
	make_sort_remote_predictor,
	make_sort_task,
	managed_sort_policy_server,
	restore_held_start,
	run_policy_carry_and_hold,
	run_teacher_carry_and_hold,
	sha256_array,
	sha256_file,
	write_sort_episode,
)

LEROBOT_CUDA_PYTHON = local_path("lerobot_python")
_HF_HUB = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
BASE_SAFETENSORS = (
	_HF_HUB / "models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/model.safetensors"
)
JUNCTION_DIR = local_path("scratch", "smolvla-probe/init-hackjunction-sortdepth-best")
ARMIGO20K_DIR = local_path("scratch", "smolvla-probe/train-20k-warm/last")


def _git_info() -> dict[str, Any]:
	head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
	status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines()
	return {"head": head, "dirty_files": status}


def freeze_protocol(scratch_root: Path) -> dict[str, Any]:
	calib = json.loads((scratch_root / "calib64/calib_summary.json").read_text(encoding="utf-8"))
	sel_h_m = calib["selected_height_m"]
	if sel_h_m is None:
		raise RuntimeError("calib64 did not select any passing height; cannot freeze protocol")
	sel_entry = next(h for h in calib["heights"] if abs(h["height_m"] - sel_h_m) < 1e-9)
	max_teacher_frames = sel_entry.get("carry_frames_max") or 0
	max_carry_frames = max(SORT_MAX_CARRY_FRAMES, int(max_teacher_frames) + 60)

	norm_path = scratch_root / "frozen_normalizer.json"
	if not norm_path.exists():
		raise FileNotFoundError(f"missing frozen normalizer at {norm_path}")

	proto = {
		"replan_interval": SORT_REPLAN_INTERVAL,
		"mode": "sync",
		"stop_policy": "latest",
		"handoff_height_m": float(sel_h_m),
		"handoff_height_mm": round(float(sel_h_m) * 1000.0),
		"handoff_tol_mm": round(SORT_HEIGHT_TOL_M * 1000.0, 1),
		"hold_frames": SORT_HOLD_FRAMES,
		"edge_margin_mm": round(SORT_EDGE_MARGIN_M * 1000.0, 1),
		"max_horiz_speed_mm_s": round(SORT_MAX_HORIZ_SPEED_MPS * 1000.0, 1),
		"max_carry_frames": int(max_carry_frames),
		"calib_teacher_frames_max": int(max_teacher_frames),
		"input_contract": "v3",
		"zero_bowl": True,
		"instruction_template": SORT_INSTRUCTION_TEMPLATE,
		"ood_instruction_template": SORT_OOD_INSTRUCTION_TEMPLATE,
		"frozen_normalizer_path": str(norm_path),
		"frozen_normalizer_sha256": sha256_file(norm_path),
		"checkpoints_sha256": {
			"base": sha256_file(BASE_SAFETENSORS),
			"junction": sha256_file(JUNCTION_DIR / "model.safetensors"),
			"armigo20k": sha256_file(ARMIGO20K_DIR / "model.safetensors"),
		},
		"git": _git_info(),
	}
	(scratch_root / "protocol_frozen.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
	return proto


def check_3a_input_diff(start_dirs: list[Path], scorer: Any) -> dict[str, Any]:
	rows = []
	with tempfile.TemporaryDirectory(prefix="armigo-chk3a-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		for idx, sdir in enumerate(start_dirs):
			per_plate = {}
			for plate in SORT_PLATES:
				twin, meta = restore_held_start(sdir, scorer, tmp_path / f"{idx}_{plate}", video=False)
				try:
					obs = twin._observe()
					imgs = extract_student_images(twin.record._render(twin.cell))
					img_hashes = {cam: sha256_array(imgs[cam]) for cam in STUDENT_CAMERA_NAMES}
					state_vec = encode_sort_state(
						q_t=obs["q"],
						q_prev=meta["q_prev"],
						prev_action=meta["prev_action"],
						gripper_cmd=float(obs["gripper_cmd"]),
						plate=plate,
						segment_frame=0,
					)
					per_plate[plate] = {
						"imgs": imgs,
						"img_hashes": img_hashes,
						"state": state_vec,
						"instruction": make_sort_task(plate)["instruction"],
					}
				finally:
					close_twin(twin)

			g, p = per_plate["green"], per_plate["pink"]
			per_cam: dict[str, dict[str, Any]] = {}
			for cam in STUDENT_CAMERA_NAMES:
				ga = g["imgs"][cam]
				pa = p["imgs"][cam]
				diff_mask = ga != pa
				max_px = int(np.max(np.abs(ga.astype(np.int16) - pa.astype(np.int16))))
				diff_cnt = int(np.sum(diff_mask))
				diff_frac = float(diff_cnt / ga.size) if ga.size else 0.0
				per_cam[cam] = {
					"sha256_match": g["img_hashes"][cam] == p["img_hashes"][cam],
					"max_px_diff": max_px,
					"diff_px_count": diff_cnt,
					"diff_px_frac": round(diff_frac, 8),
				}
			imgs_exact_match = g["img_hashes"] == p["img_hashes"]
			imgs_within_tol = (
				per_cam["top_depth_v2"]["max_px_diff"] == 0
				and all(
					per_cam[c]["max_px_diff"] <= 1 and per_cam[c]["diff_px_frac"] < 1e-4
					for c in ("top_rgb_v2", "wrist")
				)
			)
			state_diff = float(np.max(np.abs(g["state"] - p["state"])))
			bowl_zeros = bool(np.all(g["state"][31:34] == 0.0) and np.all(p["state"][31:34] == 0.0))
			carry_onehot_ok = bool(g["state"][28] == 1.0 and p["state"][28] == 1.0)
			view_roll_zero = bool(
				g["state"][34] == 0.0 and np.all(g["state"][36:38] == 0.0)
			)
			instr_differs = g["instruction"] != p["instruction"]
			ok = imgs_within_tol and (state_diff == 0.0) and bowl_zeros and carry_onehot_ok and view_roll_zero and instr_differs
			rows.append(
				{
					"index": idx,
					"seed": int(meta["case"][0]),
					"imgs_exact_sha256_match": imgs_exact_match,
					"imgs_within_gl_tol": imgs_within_tol,
					"per_cam": per_cam,
					"state_max_abs_diff": state_diff,
					"bowl_slots_zero": bowl_zeros,
					"carry_onehot_ok": carry_onehot_ok,
					"view_roll_zero": view_roll_zero,
					"instruction_differs": instr_differs,
					"pass": ok,
				}
			)
	return {
		"n": len(rows),
		"passed": sum(1 for r in rows if r["pass"]),
		"exact_sha256_match_count": sum(1 for r in rows if r["imgs_exact_sha256_match"]),
		"all_pass": all(r["pass"] for r in rows),
		"rows": rows,
	}


def check_3b_aa_repeatability(
	start_dirs: list[Path],
	scorer: Any,
	height_m: float,
	max_frames: int,
	normalizer_path: Path,
	log_dir: Path,
) -> dict[str, Any]:
	fixed_rows = []
	indep_rows = []
	with (
		managed_sort_policy_server(
			init_from=str(ARMIGO20K_DIR),
			normalizer=normalizer_path,
			log_dir=log_dir,
		) as url,
		make_sort_remote_predictor(url) as pred,
		tempfile.TemporaryDirectory(prefix="armigo-chk3b-", ignore_cleanup_errors=True) as tmp,
	):
		tmp_path = Path(tmp)
		for idx, sdir in enumerate(start_dirs):
			# 1a. Fixed flow noise open-loop determinism on identical frame-0 observation
			twin0, meta0 = restore_held_start(sdir, scorer, tmp_path / f"fixol_{idx}", video=False)
			try:
				obs0 = twin0._observe()
				imgs0 = extract_student_images(twin0.record._render(twin0.cell))
				payload0 = {
					**imgs0,
					"q_t": obs0["q"],
					"q_prev": meta0["q_prev"],
					"prev_action": meta0["prev_action"],
					"gripper_cmd": float(obs0["gripper_cmd"]),
					"task": make_sort_task("green"),
					"segment_frame": 0,
					"noise_seed": int(meta0["case"][0]) * 1000,
				}
				ol_0 = np.asarray(pred.predict(payload0)["actions"], dtype=np.float64)
				ol_1 = np.asarray(pred.predict(payload0)["actions"], dtype=np.float64)
			finally:
				close_twin(twin0)
			ol_same_obs_diff = float(np.max(np.abs(ol_0 - ol_1)))

			# 1b. Fixed flow noise full closed-loop A/A from two fresh restores
			arms_fixed = []
			for arm_i in range(2):
				twin_cl, meta_cl = restore_held_start(sdir, scorer, tmp_path / f"fixcl_{idx}_{arm_i}", video=False)
				try:
					res_cl = run_policy_carry_and_hold(
						twin_cl,
						meta_cl,
						pred,
						"green",
						height_m,
						replan_interval=SORT_REPLAN_INTERVAL,
						max_frames=max_frames,
						noise_seed_base=int(meta_cl["case"][0]) * 1000,
						do_release=False,
					)
					arms_fixed.append(res_cl)
				finally:
					close_twin(twin_cl)

			tcp_diff_mm = float(
				np.linalg.norm(np.array(arms_fixed[0]["tcp_end"]) - np.array(arms_fixed[1]["tcp_end"])) * 1000.0
			)
			outcome_agree = arms_fixed[0]["outcome"] == arms_fixed[1]["outcome"]
			row_pass = (ol_same_obs_diff <= 1e-4) and outcome_agree
			fixed_rows.append(
				{
					"index": idx,
					"seed": int(meta0["case"][0]),
					"openloop_same_obs_max_abs_diff_rad": ol_same_obs_diff,
					"outcome_0": arms_fixed[0]["outcome"],
					"outcome_1": arms_fixed[1]["outcome"],
					"outcome_agree": outcome_agree,
					"carry_frames_0": arms_fixed[0]["carry_frames"],
					"carry_frames_1": arms_fixed[1]["carry_frames"],
					"tcp_end_diff_mm": round(tcp_diff_mm, 4),
					"pass": row_pass,
				}
			)

			# 2. Independent flow noise A/A
			arms_ind = []
			for arm_i in range(2):
				twin_i, meta_i = restore_held_start(sdir, scorer, tmp_path / f"ind_{idx}_{arm_i}", video=False)
				try:
					res_i = run_policy_carry_and_hold(
						twin_i,
						meta_i,
						pred,
						"green",
						height_m,
						replan_interval=SORT_REPLAN_INTERVAL,
						max_frames=max_frames,
						noise_seed_base=int(meta_i["case"][0]) * 10000 + arm_i * 100,
						do_release=False,
					)
					arms_ind.append(res_i)
				finally:
					close_twin(twin_i)
			tcp_spread_mm = float(
				np.linalg.norm(np.array(arms_ind[0]["tcp_end"]) - np.array(arms_ind[1]["tcp_end"])) * 1000.0
			)
			indep_rows.append(
				{
					"index": idx,
					"seed": int(meta0["case"][0]),
					"outcome_0": arms_ind[0]["outcome"],
					"outcome_1": arms_ind[1]["outcome"],
					"outcome_agree": arms_ind[0]["outcome"] == arms_ind[1]["outcome"],
					"tcp_end_spread_mm": round(tcp_spread_mm, 2),
				}
			)
			print(
				f"[3b] {idx + 1}/{len(start_dirs)} fixed_pass={fixed_rows[-1]['pass']} "
				f"ol_diff={ol_same_obs_diff:.2e} tcp_diff={tcp_diff_mm:.2f}mm "
				f"indep_agree={indep_rows[-1]['outcome_agree']} spread={tcp_spread_mm:.1f}mm",
				flush=True,
			)

	tcp_diff_med = float(np.median([r["tcp_end_diff_mm"] for r in fixed_rows]))
	outcome_agree_cnt = sum(1 for r in fixed_rows if r["outcome_agree"])
	ol_all_ok = all(r["openloop_same_obs_max_abs_diff_rad"] <= 1e-4 for r in fixed_rows)
	fixed_all_pass = bool(ol_all_ok and outcome_agree_cnt == len(fixed_rows) and tcp_diff_med <= 10.0)
	return {
		"fixed_noise": {
			"n": len(fixed_rows),
			"passed": sum(1 for r in fixed_rows if r["pass"]),
			"outcome_agree_count": outcome_agree_cnt,
			"tcp_end_diff_mm_median": round(tcp_diff_med, 4),
			"tcp_end_diff_mm_max": round(float(max(r["tcp_end_diff_mm"] for r in fixed_rows)), 4),
			"all_pass": fixed_all_pass,
			"max_openloop_diff_rad": max(r["openloop_same_obs_max_abs_diff_rad"] for r in fixed_rows),
			"rows": fixed_rows,
		},
		"independent_noise": {
			"n": len(indep_rows),
			"outcome_agree_count": sum(1 for r in indep_rows if r["outcome_agree"]),
			"tcp_spread_mm_median": round(float(np.median([r["tcp_end_spread_mm"] for r in indep_rows])), 2),
			"tcp_spread_mm_max": round(float(max(r["tcp_end_spread_mm"] for r in indep_rows)), 2),
			"rows": indep_rows,
		},
	}


def check_3c_mask_and_parity(
	start_dirs: list[Path],
	scorer: Any,
	height_m: float,
	max_frames: int,
	mini_ds_dir: Path,
) -> dict[str, Any]:
	import shutil

	if mini_ds_dir.exists():
		shutil.rmtree(mini_ds_dir)
	mini_ds_dir.mkdir(parents=True, exist_ok=True)

	parity_diffs: list[float] = []
	with tempfile.TemporaryDirectory(prefix="armigo-chk3c-", ignore_cleanup_errors=True) as tmp:
		tmp_path = Path(tmp)
		ep_counter = 0
		for idx, sdir in enumerate(start_dirs):
			for plate in SORT_PLATES:
				twin, meta = restore_held_start(sdir, scorer, tmp_path / f"{idx}_{plate}", video=False)
				try:
					tr = run_teacher_carry_and_hold(
						twin, meta, plate, height_m, max_frames=max_frames, record_frames=True, do_release=True
					)
				finally:
					close_twin(twin)
				if not tr["ready_accepted"] or not (tr.get("release") or {}).get("settled_in_target"):
					raise RuntimeError(f"mini dataset case {idx} plate {plate} failed: {tr['outcome']}")

				rows = tr["recorded_rows"]
				imgs = tr["recorded_images"]
				# Online validate_predict_payload parity check on frame 0
				payload0 = {
					"top_rgb_v2": imgs["top_rgb_v2"][0],
					"top_depth_v2": imgs["top_depth_v2"][0],
					"wrist": imgs["wrist"][0],
					"q_t": rows[0]["q_t"],
					"q_prev": rows[0]["q_prev"],
					"prev_action": rows[0]["prev_action"],
					"gripper_cmd": rows[0]["gripper_cmd"],
					"task": make_sort_task(plate),
					"segment_frame": 0,
				}
				prepared0 = validate_predict_payload(payload0, zero_bowl=True)
				offline0 = encode_sort_state(
					q_t=rows[0]["q_t"],
					q_prev=rows[0]["q_prev"],
					prev_action=rows[0]["prev_action"],
					gripper_cmd=rows[0]["gripper_cmd"],
					plate=plate,
					segment_frame=0,
				)
				parity_diffs.append(float(np.max(np.abs(prepared0["state"] - offline0))))

				ep_dir = mini_ds_dir / f"ep_{ep_counter:04d}"
				write_sort_episode(
					ep_dir,
					meta={
						"case": meta["case"],
						"target_plate": plate,
						"instruction": make_sort_task(plate)["instruction"],
						"height_m": height_m,
					},
					rows=rows,
					images=imgs,
				)
				ep_counter += 1

	# Verify SortCarryDataset in lerobot-cuda
	check_code = (
		"import json; from digital_twin_armigo.vla.sort_dataset import SortCarryDataset; "
		f"ds = SortCarryDataset(r'{mini_ds_dir}'); "
		"res = ds.verify_masks(); "
		"s0 = ds[0]; "
		"res['sample0_state_shape'] = list(s0['observation.state'].shape); "
		"res['sample0_img_dtype'] = str(s0['observation.images.top_depth_v2'].dtype); "
		"print(json.dumps(res))"
	)
	import os
	proc = subprocess.run(
		[str(LEROBOT_CUDA_PYTHON), "-c", check_code],
		cwd=ROOT,
		env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
		capture_output=True,
		text=True,
		check=True,
	)
	ds_res = json.loads(proc.stdout.strip().splitlines()[-1])
	max_parity_diff = max(parity_diffs) if parity_diffs else float("inf")
	return {
		"episodes_written": ep_counter,
		"online_offline_state_max_diff": max_parity_diff,
		"dataset_verify": ds_res,
		"pass": bool(ds_res["pass"] and max_parity_diff == 0.0),
	}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--dev-per-stratum", type=int, default=16)
	args = p.parse_args(argv)

	proto = freeze_protocol(args.scratch_root)
	calib_sum = json.loads((args.scratch_root / "starts/calib64/starts_summary.json").read_text(encoding="utf-8"))
	calib_seeds = calib_sum["accepted_seeds"]

	dev_dirs, dev_starts_summary = collect_stratified_starts(
		split_name="dev128",
		start_seed=SPLIT_SEED_STARTS["dev128"],
		per_stratum=args.dev_per_stratum,
		starts_root=args.scratch_root / "starts/dev128",
		detector=args.detector,
		workers=args.workers,
		also_forbid=calib_seeds,
	)

	preflight_dirs = dev_dirs[:12]
	scorer = default_sup_scorer(args.detector)
	try:
		c3a = check_3a_input_diff(preflight_dirs, scorer)
		c3b = check_3b_aa_repeatability(
			preflight_dirs,
			scorer,
			proto["handoff_height_m"],
			proto["max_carry_frames"],
			Path(proto["frozen_normalizer_path"]),
			args.scratch_root / "preflight/server_log",
		)
		c3c = check_3c_mask_and_parity(
			preflight_dirs,
			scorer,
			proto["handoff_height_m"],
			proto["max_carry_frames"],
			args.scratch_root / "preflight/mini_ds",
		)
	finally:
		if hasattr(scorer, "close"):
			scorer.close()

	report = {
		"protocol_frozen": proto,
		"dev128_starts": dev_starts_summary,
		"check_3a_input_diff": c3a,
		"check_3b_aa_repeatability": c3b,
		"check_3c_mask_and_parity": c3c,
		"all_gates_pass": bool(c3a["all_pass"] and c3b["fixed_noise"]["all_pass"] and c3c["pass"]),
	}
	out_file = args.scratch_root / "preflight/preflight_report.json"
	out_file.parent.mkdir(parents=True, exist_ok=True)
	out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	print(
		json.dumps(
			{
				"handoff_height_mm": proto["handoff_height_mm"],
				"dev128_held": dev_starts_summary["upstream_held_successes"],
				"dev128_attempts": dev_starts_summary["upstream_attempts"],
				"check_3a_pass": c3a["all_pass"],
				"check_3b_fixed_pass": c3b["fixed_noise"]["all_pass"],
				"check_3b_indep_agree": f"{c3b['independent_noise']['outcome_agree_count']}/{c3b['independent_noise']['n']}",
				"check_3c_pass": c3c["pass"],
				"all_gates_pass": report["all_gates_pass"],
			},
			indent=2,
		)
	)
	return 0 if report["all_gates_pass"] else 2


if __name__ == "__main__":
	raise SystemExit(main())
