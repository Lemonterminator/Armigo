#!/usr/bin/env python
"""Step 4 & Step 6.3: Closed-loop evaluation on dev128 (scripted control or SmolVLA policy).

Evaluates all 128 dev held-brick starts x 2 opposite instructions (green, pink) under the frozen
protocol (replan_interval=10, AbovePlateHandoffMonitor, open-jaw-only release), plus an optional
32-layout independent-noise A/A repeatability arm and 32-layout unseen-phrasing OOD check.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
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

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.inspection.scorer import default_sup_scorer
from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	SORT_PLATES,
	SORT_REPLAN_INTERVAL,
	close_twin,
	enter_contexts_parallel,
	load_frozen_inference_policy,
	make_sort_remote_predictor,
	make_sort_task,
	managed_sort_policy_server,
	restore_held_start,
	run_policy_carry_and_hold,
	run_teacher_carry_and_hold,
	summarize_sort_eval,
	wilson_ci,
	write_sort_episode,
)

_SCORER = None
DEFAULT_CALIB_CACHE = str(local_path("scratch", "calib_cache"))
DEFAULT_REQUIRE_RENDERER = "NVIDIA GeForce RTX 5090"
GPU_BUSY_MEM_MIB = 4000
GPU_BUSY_UTIL_PCT = 30


def _gl_renderer_name() -> str:
	"""GL_RENDERER of this process (MuJoCo renders can land on the AMD iGPU or the RTX 5090; outcomes differ)."""
	from digital_twin_armigo.mujoco_cell.handeye_rig import _gl_renderer

	return _gl_renderer()


def _warn_if_gpu_busy() -> None:
	"""Closed-loop results are bitwise reproducible only on an otherwise idle GPU (MuJoCo GL renders share it)."""
	import subprocess

	try:
		out = subprocess.run(
			["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
			capture_output=True, text=True, timeout=10, check=True,
		).stdout.strip().splitlines()[0]
		util, mem = (float(x) for x in out.split(","))
	except Exception:  # noqa: BLE001 - no nvidia-smi: nothing to check
		return
	if util >= GPU_BUSY_UTIL_PCT or mem >= GPU_BUSY_MEM_MIB:
		print(
			f"WARNING: GPU already busy before the eval (util {util:.0f} %, {mem:.0f} MiB used). Other GPU jobs make "
			"closed-loop outcomes non-reproducible (2/48 identical vs 48/48 idle, 2026-12-10); pass --allow-shared-gpu to silence.",
			flush=True,
		)


def _init_worker(detector_path: str) -> None:
	global _SCORER
	if str(ROOT / "src") not in sys.path:
		sys.path.insert(0, str(ROOT / "src"))
	from digital_twin_armigo.inspection.scorer import default_sup_scorer

	_SCORER = default_sup_scorer(Path(detector_path))
	need = os.environ.get("ARMIGO_REQUIRE_GL_RENDERER", "")
	if need and need not in _gl_renderer_name():
		raise RuntimeError(
			f"MuJoCo renders on {_gl_renderer_name()!r}, not {need!r}: renders differ between GPUs, so this run would not "
			"be comparable with the baseline (pass --require-renderer '' to allow)"
		)


def _worker_scripted_layout(task: tuple[Any, ...]) -> dict[str, Any]:
	(
		idx,
		start_dir_str,
		teacher_h_m,
		monitor_h_m,
		max_frames,
		bias_m,
		tol_down_m,
		tol_up_m,
		post_ready_hold_frames,
	) = task
	start_dir = Path(start_dir_str)
	row: dict[str, Any] = {"index": idx, "start_dir": start_dir_str}
	with tempfile.TemporaryDirectory(prefix="armigo-scripted-", ignore_cleanup_errors=True) as tmp:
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
					record_frames=False,
					do_release=True,
					clearance_bias_m=bias_m,
					tol_down_m=tol_down_m,
					tol_up_m=tol_up_m,
					monitor_target_height_m=monitor_h_m,
					post_ready_hold_frames=post_ready_hold_frames,
				)
			finally:
				close_twin(twin)
			row[plate] = {
				"target_plate": plate,
				"outcome": tr["outcome"],
				"success": bool(tr["ready_accepted"] and not tr["collision_any"]),
				"wrong_plate_ready": bool(
					tr["outcome"].startswith("wrong_plate_ready:")
					or (tr["wrong_plate_triggers"] > 0 and not tr["ready_accepted"])
				),
				"ready_rejected": tr["outcome"].startswith("ready_rejected:"),
				"ready_reject_reason": tr["outcome"].split(":", 1)[1]
				if tr["outcome"].startswith("ready_rejected:")
				else None,
				"brick_lost": tr["brick_lost"],
				"timeout": tr["outcome"] == "timeout",
				"ready_signal_frame": tr["ready_signal_frame"],
				"ready_frame": tr["ready_frame"],
				"post_ready_hold_used": tr["post_ready_hold_used"],
				"carry_frames": tr["carry_frames"],
				"collision_any": tr["collision_any"],
				"robot_collision_frames": tr["robot_collision_frames"],
				"jaw_env_collision_frames": tr["jaw_env_collision_frames"],
				"max_robot_contact_n": tr["max_robot_contact_n"],
				"max_jaw_env_contact_n": tr["max_jaw_env_contact_n"],
				"inference_calls": 0,
				"ready_eval": tr["ready_eval"],
				"ready_eval_at_signal": tr["ready_eval_at_signal"],
				"release": tr["release"],
			}
		row["seed"] = int(meta["case"][0])
		row["case"] = meta["case"]
		row["near_plate"] = meta["actual_near_plate"]
		row["green_on_left"] = bool(meta["green_on_left"])
	return row


def eval_scripted(
	*,
	name: str,
	start_dirs: list[Path],
	starts_summary: dict[str, Any],
	proto: dict[str, Any],
	proto_path: Path,
	detector: Path,
	out_dir: Path,
	workers: int,
) -> dict[str, Any]:
	t0 = time.perf_counter()
	monitor_h_m = float(proto["handoff_height_m"])
	bias_m = float(proto.get("clearance_bias_m", 0.0))
	tol_down_m = float(proto["handoff_tol_down_m"]) if proto.get("handoff_tol_down_m") is not None else None
	tol_up_m = float(proto["handoff_tol_up_m"]) if proto.get("handoff_tol_up_m") is not None else None
	post_ready_hold_frames = int(proto.get("post_ready_hold_frames", 0))
	teacher_h_m = float(proto.get("teacher_height_m", monitor_h_m + bias_m))
	max_frames = int(proto["max_carry_frames"])

	tasks = [
		(
			idx,
			str(d),
			teacher_h_m,
			monitor_h_m,
			max_frames,
			bias_m,
			tol_down_m,
			tol_up_m,
			post_ready_hold_frames,
		)
		for idx, d in enumerate(start_dirs)
	]
	with ProcessPoolExecutor(
		max_workers=workers,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(detector),),
	) as pool:
		layout_rows = list(pool.map(_worker_scripted_layout, tasks))
	wall_s = round(time.perf_counter() - t0, 1)

	summary = summarize_sort_eval(
		layout_rows,
		upstream_attempts=starts_summary["upstream_attempts"],
		upstream_held_successes=starts_summary["upstream_held_successes"],
	)
	report = {
		"name": name,
		"arm_type": "scripted",
		"ood": False,
		"protocol_path": str(proto_path),
		"protocol_version": str(proto.get("protocol_version", "v1_frozen")),
		"post_ready_hold_frames": post_ready_hold_frames,
		"chunk_blend_frames": 0,
		"wall_s": wall_s,
		"summary": summary,
		"aa_repeat": None,
		"layout_rows": layout_rows,
	}
	out_dir.mkdir(parents=True, exist_ok=True)
	(out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	print(json.dumps({"name": name, "wall_s": wall_s, **summary}, indent=2))
	return report


def max_frames_check(proto: dict[str, Any], replan_interval: int | None = None) -> int:
	"""Most replans one branch can make under ``proto`` (or an overriding replan interval)."""
	r = int(replan_interval) if replan_interval is not None else int(proto["replan_interval"])
	return -(-int(proto["max_carry_frames"]) // r)


def _load_starts(starts_root: Path) -> tuple[list[Path], dict[str, Any]]:
	sum_file = starts_root / "starts_summary.json"
	if sum_file.is_file():
		ss = json.loads(sum_file.read_text(encoding="utf-8"))
		return [Path(d) for d in ss["accepted_dirs"]], ss
	dirs = sorted(p for p in starts_root.iterdir() if p.is_dir() and (p / "start_meta.json").is_file())
	if not dirs:
		raise FileNotFoundError(f"no start_meta.json directories found in {starts_root}")
	return dirs, {"upstream_attempts": len(dirs), "upstream_held_successes": len(dirs)}


def _keep_self_episode(pr: dict[str, Any]) -> str | None:
	"""Self-imitation filter: None to keep the branch, else the rejection reason. Kept = the eval's success (monitor
	accepted READY at the instructed plate, no collision) and no drop, and the open-jaw release settles the brick in
	the instructed plate."""
	if pr.get("brick_lost"):
		return "drop"
	if not pr.get("success"):
		return f"fail:{pr.get('outcome')}"
	if not (pr.get("release") or {}).get("settled_in_target", False):
		return f"release_miss:{(pr.get('release') or {}).get('settled_plate')}"
	if pr.get("recorded_ready_frame") is None or not pr.get("recorded_rows"):
		return "no_recording"
	return None


def _save_self_episode(pr: dict[str, Any], *, ep_dir: Path, meta: dict[str, Any], plate: str, height_m: float, start_dir: str) -> None:
	"""Write a kept branch as an ordinary sort episode (or record why not) and drop the frame payload from ``pr``."""
	rows = pr.pop("recorded_rows", None)
	images = pr.pop("recorded_images", None)
	reason = _keep_self_episode({**pr, "recorded_rows": rows})
	pr["self_episode"] = None
	pr["self_reject"] = reason
	if reason is not None:
		return
	write_sort_episode(
		ep_dir,
		meta={
			"case": meta["case"],
			"target_plate": plate,
			"instruction": make_sort_task(plate)["instruction"],
			"near_plate": meta["actual_near_plate"],
			"green_on_left": bool(meta["green_on_left"]),
			"height_m": float(height_m),
			"monitor_target_height_m": float(height_m),
			"ready_frame": int(pr["recorded_ready_frame"]),
			"has_terminal_zero_frame": True,
			"self_imitation": {
				"start_dir": start_dir,
				"ready_signal_frame": pr.get("ready_signal_frame"),
				"post_ready_hold_used": pr.get("post_ready_hold_used"),
			},
		},
		rows=rows,
		images=images,
	)
	pr["self_episode"] = str(ep_dir)


def _worker_policy_shard(task: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
	url = task["url"]
	items = task["items"]  # list of (idx, start_dir_str, do_aa)
	height_m = float(task["height_m"])
	max_frames = int(task["max_frames"])
	replan = int(task["replan"])
	ood = bool(task["ood"])
	name = task["name"]
	shard_id = int(task["shard_id"])
	bias_m = float(task.get("clearance_bias_m", 0.0))
	tol_down_m = task.get("tol_down_m")
	tol_up_m = task.get("tol_up_m")
	post_ready_hold_frames = int(task.get("post_ready_hold_frames", 0))
	chunk_blend_frames = int(task.get("chunk_blend_frames", 0))
	zero_flow_noise = bool(task.get("zero_flow_noise", False))
	temporal_ensemble_decay = task.get("temporal_ensemble_decay")
	ema_alpha = task.get("ema_alpha")
	record_trace = bool(task.get("record_trace", False))
	salt_off = int(task.get("noise_seed_salt", 0)) * 1000
	end_threshold = task.get("end_threshold")
	chunk_len = task.get("chunk_len")
	sticky_stop = bool(task.get("sticky_stop", False))
	stop_commit_max_k = task.get("stop_commit_max_k")
	record_dir = Path(task["record_episodes"]) if task.get("record_episodes") else None
	latent_actor = None
	trans_dir = None
	if task.get("latent_actor"):
		from digital_twin_armigo.vla.dsrl import NumpyLatentActor, branch_reward, save_branch_transitions

		latent_actor = NumpyLatentActor(task["latent_actor"], mode=str(task.get("latent_mode", "sample")))
		trans_dir = Path(task["transitions_dir"]) if task.get("transitions_dir") else None
	latent_seed = int(task.get("latent_seed", 0))

	layout_rows: list[dict[str, Any]] = []
	aa_rows: list[dict[str, Any]] = []
	t0 = time.perf_counter()
	with (
		make_sort_remote_predictor(url) as pred,
		tempfile.TemporaryDirectory(prefix=f"armigo-eval-s{shard_id}-", ignore_cleanup_errors=True) as tmp,
	):
		tmp_path = Path(tmp)
		for count_i, (idx, start_dir_str, do_aa) in enumerate(items):
			sdir = Path(start_dir_str)
			row: dict[str, Any] = {"index": idx, "start_dir": start_dir_str}
			row["gl_renderer"] = _gl_renderer_name()  # renders differ by GPU (iGPU vs 5090); record which one
			for p_idx, plate in enumerate(SORT_PLATES):
				twin, meta = restore_held_start(sdir, _SCORER, tmp_path / f"{idx}_{plate}", video=False)
				seed = int(meta["case"][0])
				if latent_actor is not None:
					latent_actor.reseed(latent_seed * 1_000_003 + seed * 2 + p_idx)
				try:
					pr = run_policy_carry_and_hold(
						twin,
						meta,
						pred,
						plate,
						height_m,
						replan_interval=replan,
						max_frames=max_frames,
						ood=ood,
						noise_seed_base=seed * 10000 + p_idx * 500 + salt_off,
						do_release=True,
						clearance_bias_m=bias_m,
						tol_down_m=tol_down_m,
						tol_up_m=tol_up_m,
						post_ready_hold_frames=post_ready_hold_frames,
						chunk_blend_frames=chunk_blend_frames,
						zero_flow_noise=zero_flow_noise,
						temporal_ensemble_decay=temporal_ensemble_decay,
						ema_alpha=ema_alpha,
						end_threshold=end_threshold,
						chunk_len=chunk_len,
						sticky_stop=sticky_stop,
						stop_commit_max_k=stop_commit_max_k,
						record_trace=record_trace,
						record_frames=record_dir is not None,
						latent_actor=latent_actor,
					)
					if latent_actor is not None:
						trace = pr.pop("latent_trace")
						pr["latent_decisions"] = len(trace["w"])
						pr["dsrl_reward"] = branch_reward(pr, max_frames)
						if trans_dir is not None:
							save_branch_transitions(trans_dir / f"L{idx:04d}_{plate}.npz", trace, pr["dsrl_reward"], pr)
					if record_dir is not None:
						_save_self_episode(
							pr, ep_dir=record_dir / f"ep_{idx:04d}_{plate}", meta=meta, plate=plate, height_m=height_m, start_dir=start_dir_str
						)
				finally:
					close_twin(twin)
				row[plate] = pr
			row["seed"] = int(meta["case"][0])
			row["case"] = meta["case"]
			row["near_plate"] = meta["actual_near_plate"]
			row["green_on_left"] = bool(meta["green_on_left"])
			layout_rows.append(row)

			if do_aa:
				twin_aa, meta_aa = restore_held_start(sdir, _SCORER, tmp_path / f"aa_{idx}", video=False)
				seed_aa = int(meta_aa["case"][0])
				try:
					pr2 = run_policy_carry_and_hold(
						twin_aa,
						meta_aa,
						pred,
						"green",
						height_m,
						replan_interval=replan,
						max_frames=max_frames,
						ood=False,
						noise_seed_base=seed_aa * 10000 + 2000,
						do_release=False,
						clearance_bias_m=bias_m,
						tol_down_m=tol_down_m,
						tol_up_m=tol_up_m,
						post_ready_hold_frames=post_ready_hold_frames,
						chunk_blend_frames=chunk_blend_frames,
						zero_flow_noise=zero_flow_noise,
						temporal_ensemble_decay=temporal_ensemble_decay,
						ema_alpha=ema_alpha,
						end_threshold=end_threshold,
						chunk_len=chunk_len,
						sticky_stop=sticky_stop,
						stop_commit_max_k=stop_commit_max_k,
					)
				finally:
					close_twin(twin_aa)
				g1 = row["green"]
				tcp_spread_mm = float(
					np.linalg.norm(np.array(g1["tcp_end"]) - np.array(pr2["tcp_end"])) * 1000.0
				)
				aa_rows.append(
					{
						"index": idx,
						"seed": seed_aa,
						"success_1": g1["success"],
						"success_2": pr2["success"],
						"outcome_1": g1["outcome"],
						"outcome_2": pr2["outcome"],
						"success_agree": g1["success"] == pr2["success"],
						"outcome_agree": g1["outcome"] == pr2["outcome"],
						"tcp_spread_mm": round(tcp_spread_mm, 2),
					}
				)
			if (count_i + 1) % 8 == 0 or (count_i + 1) == len(items):
				succ_so_far = sum(1 for r in layout_rows if r["green"]["success"] and r["pink"]["success"])
				print(
					f"[{name}|s{shard_id}] {count_i + 1}/{len(items)} dual_succ={succ_so_far} "
					f"({round(time.perf_counter() - t0, 1)}s)",
					flush=True,
				)
	return layout_rows, aa_rows


def eval_policy(
	*,
	name: str,
	start_dirs: list[Path],
	starts_summary: dict[str, Any],
	proto: dict[str, Any],
	proto_path: Path,
	detector: Path,
	out_dir: Path,
	ckpt: Path | None = None,
	init_from: str | None = None,
	normalizer: Path | None = None,
	init_seed: int = 20261202,
	ood: bool = False,
	aa_repeat_n: int = 32,
	max_layouts: int | None = None,
	replicas: int = 4,
	chunk_blend_frames: int = 0,
	zero_flow_noise: bool = False,
	temporal_ensemble_decay: float | None = None,
	ema_alpha: float | None = None,
	ignore_frozen_inference: bool = False,
	record_trace: bool = False,
	server_mode: str = "per-replica",
	serial_server_start: bool = False,
	max_batch: int = 8,
	max_wait_ms: float = 5.0,
	pad_to_max: bool = False,
	server_extra_args: list[str] | None = None,
	server_python: Path | None = None,
	server_startup_timeout_s: float = 120.0,
	noise_seed_salt: int = 0,
	replan_interval: int | None = None,
	end_threshold: float | None = None,
	chunk_len: int | None = None,
	sticky_stop: bool = False,
	stop_commit_max_k: int | None = None,
	record_episodes: Path | None = None,
	latent_actor: Path | None = None,
	latent_mode: str = "sample",
	latent_seed: int = 0,
	transitions_dir: Path | None = None,
) -> dict[str, Any]:
	t0 = time.perf_counter()
	# Salt k shifts every flow-noise seed by k*1000, i.e. an independent noise draw per repeat; 0 is the original.
	# Per-branch seeds use offsets 0-41 and 500-541 (42 replans at most), the A/A pass 2000+, so k must be 1, 3-9 with A/A off.
	if noise_seed_salt and (not 0 < noise_seed_salt < 10 or noise_seed_salt == 2 or aa_repeat_n):
		raise ValueError("noise_seed_salt must be in 1,3..9 and needs --aa-repeat-n 0")
	if noise_seed_salt and max_frames_check(proto, replan_interval) > 499:
		raise ValueError("noise_seed_salt assumes fewer than 500 replans per branch")
	salt_off = int(noise_seed_salt) * 1000
	out_dir.mkdir(parents=True, exist_ok=True)
	server_info: dict[str, Any] = {"mode": server_mode, "extra_args": list(server_extra_args or [])}
	_srv_kw: dict[str, Any] = {"startup_timeout_s": float(server_startup_timeout_s)}
	if server_python is not None:
		_srv_kw["lerobot_python"] = Path(server_python)
		server_info["python"] = str(server_python)
	height_m = float(proto["handoff_height_m"])
	max_frames = int(proto["max_carry_frames"])
	replan = int(replan_interval) if replan_interval is not None else int(proto["replan_interval"])
	bias_m = float(proto.get("clearance_bias_m", 0.0))
	tol_down_m = proto.get("handoff_tol_down_m")
	tol_up_m = proto.get("handoff_tol_up_m")
	if tol_down_m is not None:
		tol_down_m = float(tol_down_m)
	if tol_up_m is not None:
		tol_up_m = float(tol_up_m)
	post_ready_hold_frames = int(proto.get("post_ready_hold_frames", 0))
	eff_blend_frames = int(chunk_blend_frames) if int(chunk_blend_frames) > 0 else int(proto.get("chunk_blend_frames", 0))

	eff_zero_noise = bool(zero_flow_noise)
	eff_te_decay = float(temporal_ensemble_decay) if temporal_ensemble_decay is not None else None
	eff_ema_alpha = float(ema_alpha) if ema_alpha is not None else None
	from_frozen_policy = False
	explicit_override = (
		bool(zero_flow_noise)
		or (temporal_ensemble_decay is not None)
		or (ema_alpha is not None)
		or (int(chunk_blend_frames) > 0)
	)
	if ckpt is not None and not ignore_frozen_inference and not explicit_override:
		frozen = load_frozen_inference_policy(ckpt)
		if frozen is not None:
			eff_zero_noise = bool(frozen.get("zero_flow_noise", False))
			eff_te_decay = float(frozen["temporal_ensemble_decay"]) if frozen.get("temporal_ensemble_decay") is not None else None
			eff_ema_alpha = float(frozen["ema_alpha"]) if frozen.get("ema_alpha") is not None else None
			eff_blend_frames = int(frozen.get("chunk_blend_frames", eff_blend_frames))
			if stop_commit_max_k is None and frozen.get("stop_commit_max_k") is not None:
				stop_commit_max_k = int(frozen["stop_commit_max_k"])
			from_frozen_policy = True

	if max_layouts is not None and max_layouts < len(start_dirs):
		# Evenly spaced across interleaved 8-stratum order
		step = len(start_dirs) // max_layouts
		chosen_indices = [i * step for i in range(max_layouts)]
	else:
		chosen_indices = list(range(len(start_dirs)))

	if aa_repeat_n > 0 and not ood:
		aa_step = max(1, len(chosen_indices) // aa_repeat_n)
		aa_set = set(chosen_indices[::aa_step][:aa_repeat_n])
	else:
		aa_set = set()

	n_rep = min(max(1, int(replicas)), len(chosen_indices))
	if record_trace and n_rep < 2:
		raise ValueError("--record-trace is only wired for --replicas >= 2")
	if latent_actor is not None:
		if n_rep < 2 or aa_set:
			raise ValueError("--latent-actor needs --replicas >= 2 and --aa-repeat-n 0")
		if transitions_dir is not None:
			transitions_dir.mkdir(parents=True, exist_ok=True)
	if record_episodes is not None:
		if n_rep < 2 or aa_set:
			raise ValueError("--record-episodes needs --replicas >= 2 and --aa-repeat-n 0")
		record_episodes.mkdir(parents=True, exist_ok=True)
	layout_rows: list[dict[str, Any]] = []
	aa_rows: list[dict[str, Any]] = []

	if n_rep > 1:
		with contextlib.ExitStack() as stack:
			t_srv = time.perf_counter()
			if server_mode == "batched":
				# One shared model on the GPU; all replicas' requests are batched dynamically.
				url = stack.enter_context(
					managed_sort_policy_server(
						ckpt=ckpt,
						init_from=init_from,
						normalizer=normalizer,
						init_seed=init_seed,
						log_dir=out_dir / "server_log_batched",
						**_srv_kw,
						extra_args=["--max-batch", str(max_batch), "--max-wait-ms", str(max_wait_ms), "--stats-file", str(out_dir / "server_log_batched" / "batch_stats.json")]
						+ (["--pad-to-max"] if pad_to_max else [])
						+ list(server_extra_args or []),
					)
				)
				urls = [url] * n_rep
				server_info.update(max_batch=int(max_batch), max_wait_ms=float(max_wait_ms), pad_to_max=bool(pad_to_max))
			else:
				cms = [
					managed_sort_policy_server(
						ckpt=ckpt,
						init_from=init_from,
						normalizer=normalizer,
						init_seed=init_seed,
						log_dir=out_dir / f"server_log_r{r}",
						**_srv_kw,
						extra_args=list(server_extra_args or []),
					)
					for r in range(n_rep)
				]
				if serial_server_start:
					urls = [stack.enter_context(cm) for cm in cms]
				else:
					urls = enter_contexts_parallel(stack, cms)
				server_info["serial_start"] = bool(serial_server_start)
			server_info["startup_s"] = round(time.perf_counter() - t_srv, 1)
			print(f"[{name}] {len(set(urls))} server(s) ready in {server_info['startup_s']}s", flush=True)
			shard_tasks = []
			index_splits = [[int(x) for x in arr] for arr in np.array_split(chosen_indices, n_rep)]
			for r in range(n_rep):
				shard_idxs = index_splits[r]
				items = [(idx, str(start_dirs[idx]), idx in aa_set) for idx in shard_idxs]
				shard_tasks.append(
					{
						"url": urls[r],
						"items": items,
						"height_m": height_m,
						"max_frames": max_frames,
						"replan": replan,
						"ood": ood,
						"name": name,
						"shard_id": r,
						"clearance_bias_m": bias_m,
						"tol_down_m": tol_down_m,
						"tol_up_m": tol_up_m,
						"post_ready_hold_frames": post_ready_hold_frames,
						"chunk_blend_frames": eff_blend_frames,
						"zero_flow_noise": eff_zero_noise,
						"noise_seed_salt": int(noise_seed_salt),
						"end_threshold": end_threshold,
						"chunk_len": chunk_len,
						"sticky_stop": bool(sticky_stop),
						"stop_commit_max_k": stop_commit_max_k,
						"temporal_ensemble_decay": eff_te_decay,
						"ema_alpha": eff_ema_alpha,
						"record_trace": bool(record_trace),
						"record_episodes": str(record_episodes) if record_episodes is not None else None,
						"latent_actor": str(latent_actor) if latent_actor is not None else None,
						"latent_mode": latent_mode,
						"latent_seed": int(latent_seed),
						"transitions_dir": str(transitions_dir) if transitions_dir is not None else None,
					}
				)
			with ProcessPoolExecutor(
				max_workers=n_rep,
				mp_context=get_context("spawn"),
				initializer=_init_worker,
				initargs=(str(detector),),
			) as pool:
				for s_layouts, s_aa in pool.map(_worker_policy_shard, shard_tasks):
					layout_rows.extend(s_layouts)
					aa_rows.extend(s_aa)
			if server_mode == "batched":
				with make_sort_remote_predictor(urls[0], timeout_s=15.0) as probe:
					h = probe.health()
				server_info["batch_hist"] = h.get("batch_hist")
				server_info["n_requests"] = h.get("n_requests")
		layout_rows.sort(key=lambda r: r["index"])
		aa_rows.sort(key=lambda r: r["index"])
	else:
		scorer = default_sup_scorer(detector)
		try:
			with (
				managed_sort_policy_server(
					ckpt=ckpt,
					init_from=init_from,
					normalizer=normalizer,
					init_seed=init_seed,
					log_dir=out_dir / "server_log",
					**_srv_kw,
					extra_args=list(server_extra_args or []),
				) as url,
				make_sort_remote_predictor(url) as pred,
				tempfile.TemporaryDirectory(prefix="armigo-eval-", ignore_cleanup_errors=True) as tmp,
			):
				tmp_path = Path(tmp)
				for count_i, idx in enumerate(chosen_indices):
					sdir = start_dirs[idx]
					row: dict[str, Any] = {"index": idx, "start_dir": str(sdir)}
					for p_idx, plate in enumerate(SORT_PLATES):
						twin, meta = restore_held_start(sdir, scorer, tmp_path / f"{idx}_{plate}", video=False)
						seed = int(meta["case"][0])
						try:
							pr = run_policy_carry_and_hold(
								twin,
								meta,
								pred,
								plate,
								height_m,
								replan_interval=replan,
								max_frames=max_frames,
								ood=ood,
								noise_seed_base=seed * 10000 + p_idx * 500 + salt_off,
								do_release=True,
								clearance_bias_m=bias_m,
								tol_down_m=tol_down_m,
								tol_up_m=tol_up_m,
								post_ready_hold_frames=post_ready_hold_frames,
								chunk_blend_frames=eff_blend_frames,
								zero_flow_noise=eff_zero_noise,
								temporal_ensemble_decay=eff_te_decay,
								ema_alpha=eff_ema_alpha,
								end_threshold=end_threshold,
								chunk_len=chunk_len,
								sticky_stop=sticky_stop,
								stop_commit_max_k=stop_commit_max_k,
							)
						finally:
							close_twin(twin)
						row[plate] = pr
					row["seed"] = int(meta["case"][0])
					row["case"] = meta["case"]
					row["near_plate"] = meta["actual_near_plate"]
					row["green_on_left"] = bool(meta["green_on_left"])
					layout_rows.append(row)

					if idx in aa_set:
						twin_aa, meta_aa = restore_held_start(sdir, scorer, tmp_path / f"aa_{idx}", video=False)
						seed_aa = int(meta_aa["case"][0])
						try:
							pr2 = run_policy_carry_and_hold(
								twin_aa,
								meta_aa,
								pred,
								"green",
								height_m,
								replan_interval=replan,
								max_frames=max_frames,
								ood=False,
								noise_seed_base=seed_aa * 10000 + 2000,
								do_release=False,
								clearance_bias_m=bias_m,
								tol_down_m=tol_down_m,
								tol_up_m=tol_up_m,
								post_ready_hold_frames=post_ready_hold_frames,
								chunk_blend_frames=eff_blend_frames,
								zero_flow_noise=eff_zero_noise,
								temporal_ensemble_decay=eff_te_decay,
								ema_alpha=eff_ema_alpha,
								end_threshold=end_threshold,
								chunk_len=chunk_len,
								sticky_stop=sticky_stop,
								stop_commit_max_k=stop_commit_max_k,
							)
						finally:
							close_twin(twin_aa)
						g1 = row["green"]
						tcp_spread_mm = float(
							np.linalg.norm(np.array(g1["tcp_end"]) - np.array(pr2["tcp_end"])) * 1000.0
						)
						aa_rows.append(
							{
								"index": idx,
								"seed": seed_aa,
								"success_1": g1["success"],
								"success_2": pr2["success"],
								"outcome_1": g1["outcome"],
								"outcome_2": pr2["outcome"],
								"success_agree": g1["success"] == pr2["success"],
								"outcome_agree": g1["outcome"] == pr2["outcome"],
								"tcp_spread_mm": round(tcp_spread_mm, 2),
							}
						)
					if (count_i + 1) % 16 == 0 or (count_i + 1) == len(chosen_indices):
						succ_so_far = sum(
							1 for r in layout_rows if r["green"]["success"] and r["pink"]["success"]
						)
						print(
							f"[{name}] {count_i + 1}/{len(chosen_indices)} dual_succ={succ_so_far} "
							f"({round(time.perf_counter() - t0, 1)}s)",
							flush=True,
						)
		finally:
			if hasattr(scorer, "close"):
				scorer.close()

	wall_s = round(time.perf_counter() - t0, 1)
	summary = summarize_sort_eval(
		layout_rows,
		upstream_attempts=starts_summary["upstream_attempts"] if max_layouts is None else None,
		upstream_held_successes=starts_summary["upstream_held_successes"] if max_layouts is None else None,
	)

	aa_summary = None
	if aa_rows:
		n_aa = len(aa_rows)
		s_agree = sum(1 for r in aa_rows if r["success_agree"])
		o_agree = sum(1 for r in aa_rows if r["outcome_agree"])
		lo_s, hi_s = wilson_ci(s_agree, n_aa)
		aa_summary = {
			"n": n_aa,
			"success_agree": s_agree,
			"success_agree_rate": round(s_agree / n_aa, 4),
			"success_agree_wilson_95": [round(lo_s, 4), round(hi_s, 4)],
			"outcome_agree": o_agree,
			"outcome_agree_rate": round(o_agree / n_aa, 4),
			"tcp_spread_mm_median": round(float(np.median([r["tcp_spread_mm"] for r in aa_rows])), 2),
			"rows": aa_rows,
		}

	report = {
		"name": name,
		"arm_type": "policy",
		"ood": ood,
		"replan_interval": replan,
		"protocol_path": str(proto_path),
		"protocol_version": str(proto.get("protocol_version", "v1_frozen")),
		"post_ready_hold_frames": post_ready_hold_frames,
		"chunk_blend_frames": eff_blend_frames,
		"latent_actor": {"path": str(latent_actor), "mode": latent_mode, "seed": int(latent_seed)} if latent_actor is not None else None,
		"inference_variant": {
			"zero_flow_noise": eff_zero_noise,
			"temporal_ensemble_decay": eff_te_decay,
			"ema_alpha": eff_ema_alpha,
			"chunk_blend_frames": eff_blend_frames,
			"from_frozen_policy": from_frozen_policy,
			"end_threshold": end_threshold,
			"chunk_len": chunk_len,
			"sticky_stop": bool(sticky_stop),
			"stop_commit_max_k": stop_commit_max_k,
		},
		"wall_s": wall_s,
		"gl_renderers": sorted({str(r.get("gl_renderer")) for r in layout_rows}),
		"noise_seed_salt": int(noise_seed_salt),
		"record_episodes": str(record_episodes) if record_episodes is not None else None,
		"server": server_info,
		"summary": summary,
		"aa_repeat": aa_summary,
		"layout_rows": layout_rows,
	}
	(out_dir / "eval_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	print(
		json.dumps(
			{
				"name": name,
				"wall_s": wall_s,
				**{k: v for k, v in summary.items() if k != "by_distance_x_plate"},
				"aa_repeat_summary": None
				if aa_summary is None
				else {k: v for k, v in aa_summary.items() if k != "rows"},
			},
			indent=2,
		)
	)
	return report


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--name", required=True)
	p.add_argument("--arm-type", choices=("scripted", "policy"), required=True)
	src = p.add_mutually_exclusive_group()
	src.add_argument("--ckpt", type=Path)
	src.add_argument("--init-from", type=str)
	p.add_argument("--normalizer", type=Path, default=None)
	p.add_argument("--init-seed", type=int, default=20261202)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--protocol", type=Path, default=None)
	p.add_argument("--starts-root", type=Path, default=None)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--replicas", type=int, default=12, help="MuJoCo client processes (12: 8 is slower, 16 no faster; 2026-12-10)")
	p.add_argument("--ood", action="store_true")
	p.add_argument("--aa-repeat-n", type=int, default=32)
	p.add_argument("--max-layouts", type=int, default=None)
	p.add_argument("--chunk-blend-frames", type=int, default=0)
	p.add_argument("--zero-flow-noise", action="store_true")
	p.add_argument("--temporal-ensemble-decay", type=float, default=None)
	p.add_argument("--ema-alpha", type=float, default=None)
	p.add_argument("--ignore-frozen-inference", action="store_true")
	p.add_argument("--record-trace", action="store_true", help="keep per-frame traces in layout_rows (DAgger student pass)")
	p.add_argument("--server-mode", choices=("per-replica", "batched"), default="batched", help="batched: one shared server with dynamic batching (the eval contract)")
	p.add_argument("--serial-server-start", action="store_true", help="per-replica mode: start servers one by one (old behaviour)")
	p.add_argument("--max-batch", type=int, default=8)
	p.add_argument("--max-wait-ms", type=float, default=5.0)
	p.add_argument("--replan-interval", type=int, default=None, help="override the protocol's replan interval (executed steps per chunk)")
	p.add_argument("--end-threshold", type=float, default=None, help="stop when in-chunk end probability >= this (default: argmax rule)")
	p.add_argument("--sticky-stop", action="store_true", help="keep the earliest planned stop across replans")
	p.add_argument("--stop-commit-max-k", type=int, default=None, help="keep (commit) planned stops predicted at most K frames ahead across replans")
	p.add_argument("--chunk-len", type=int, default=None, help="use only the first N actions of each chunk")
	p.add_argument("--noise-seed-salt", type=int, default=0, help="repeat k: independent flow noise (seeds +k*1000); 0 = original")
	p.add_argument("--record-episodes", type=Path, default=None, help="self-imitation: render every frame and write kept branches (success, release in target) as sort episodes here; not an eval run")
	p.add_argument("--pad-to-max", action=argparse.BooleanOptionalAction, default=True, help="batched mode: fixed batch shape for run-to-run reproducibility (default on; a fixed shape is bitwise, other shapes change numerics)")
	p.add_argument("--server-python", type=Path, default=None, help="python of the policy-server env (default <lerobot python>)")
	p.add_argument("--server-startup-timeout", type=float, default=120.0)
	p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True, help="serve with --cuda-graph (bitwise equal to eager, ~30%% less wall)")
	p.add_argument("--calib-cache", default=DEFAULT_CALIB_CACHE, help="ARMIGO_CALIB_CACHE dir when the env var is unset (reuses identical hand-eye calibrations; bitwise). Empty string: off")
	p.add_argument("--require-renderer", default=DEFAULT_REQUIRE_RENDERER, help="fail if a worker's GL_RENDERER does not contain this (2026-12-10: eval contract = RTX 5090). Empty string: off")
	p.add_argument("--allow-shared-gpu", action="store_true", help="skip the warning when the GPU is already busy (contention breaks run-to-run reproducibility)")
	p.add_argument("--server-arg", action="append", default=[], help="extra argument for sort_policy_server.py (repeatable, e.g. --server-arg=--cuda-graph --server-arg=--num-steps=5)")
	p.add_argument("--latent-actor", type=Path, default=None, help="DSRL: numpy actor .npz steering the first 6 flow-noise dims")
	p.add_argument("--latent-mode", choices=("sample", "det"), default="sample")
	p.add_argument("--latent-seed", type=int, default=0, help="DSRL: actor exploration seed (per branch derived)")
	p.add_argument("--transitions-dir", type=Path, default=None, help="DSRL: write per-branch latent decisions + terminal reward here")
	args = p.parse_args(argv)

	proto_path = args.protocol if args.protocol is not None else (args.scratch_root / "protocol_frozen.json")
	starts_root = args.starts_root if args.starts_root is not None else (args.scratch_root / "starts/dev128")
	proto = json.loads(proto_path.read_text(encoding="utf-8"))
	start_dirs, starts_summary = _load_starts(starts_root)

	if args.calib_cache and not os.environ.get("ARMIGO_CALIB_CACHE"):
		os.environ["ARMIGO_CALIB_CACHE"] = str(args.calib_cache)  # inherited by the spawned workers
	os.environ["ARMIGO_REQUIRE_GL_RENDERER"] = str(args.require_renderer)  # checked in each spawned worker
	if not args.allow_shared_gpu:
		_warn_if_gpu_busy()
	server_args = list(args.server_arg)
	if args.cuda_graph and "--cuda-graph" not in server_args:
		server_args.insert(0, "--cuda-graph")

	if args.arm_type == "scripted":
		eval_scripted(
			name=args.name,
			start_dirs=start_dirs,
			starts_summary=starts_summary,
			proto=proto,
			proto_path=proto_path,
			detector=args.detector,
			out_dir=args.out,
			workers=args.workers,
		)
	else:
		eval_policy(
			name=args.name,
			start_dirs=start_dirs,
			starts_summary=starts_summary,
			proto=proto,
			proto_path=proto_path,
			detector=args.detector,
			out_dir=args.out,
			ckpt=args.ckpt,
			init_from=args.init_from,
			normalizer=args.normalizer,
			init_seed=args.init_seed,
			ood=args.ood,
			aa_repeat_n=args.aa_repeat_n,
			max_layouts=args.max_layouts,
			replicas=args.replicas,
			chunk_blend_frames=args.chunk_blend_frames,
			zero_flow_noise=args.zero_flow_noise,
			temporal_ensemble_decay=args.temporal_ensemble_decay,
			ema_alpha=args.ema_alpha,
			ignore_frozen_inference=args.ignore_frozen_inference,
			record_trace=args.record_trace,
			server_mode=args.server_mode,
			serial_server_start=args.serial_server_start,
			max_batch=args.max_batch,
			max_wait_ms=args.max_wait_ms,
			pad_to_max=args.pad_to_max,
			server_extra_args=server_args,
			server_python=args.server_python,
			server_startup_timeout_s=args.server_startup_timeout,
			noise_seed_salt=args.noise_seed_salt,
			replan_interval=args.replan_interval,
			end_threshold=args.end_threshold,
			chunk_len=args.chunk_len,
			sticky_stop=args.sticky_stop,
			stop_commit_max_k=args.stop_commit_max_k,
			record_episodes=args.record_episodes,
			latent_actor=args.latent_actor,
			latent_mode=args.latent_mode,
			latent_seed=args.latent_seed,
			transitions_dir=args.transitions_dir,
		)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
