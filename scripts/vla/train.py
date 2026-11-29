"""Train SmolVLA or ACT student policies with masked chunk losses and H+2 End-Step Head (plan S9).

Usage (from repo root in E:\\il\\lerobot-cuda):
	E:\\il\\lerobot-cuda\\Scripts\\python.exe scripts/vla/train.py \\
		--family smolvla --dataset E:/scratch/pilot/lerobot --val-dataset E:/scratch/val/lerobot \\
		--out E:/scratch/runs/smolvla-pilot --init-from lerobot/smolvla_base --steps 20000
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.tracking.hardware import HardwareMonitor
from digital_twin_armigo.tracking.runs import NullRun, tracked_run
from digital_twin_armigo.vla.contract import (
	CONTRACT_VERSION,
	DEFAULT_HORIZON,
	STATE_DIM,
	STUDENT_CAMERAS,
)
from digital_twin_armigo.vla.dataset import SegmentChunkDataset, StudentImageAugmentor, vla_collate_fn
from digital_twin_armigo.vla.grasp_prior import PRIOR_FIELD, xyz_stats
from digital_twin_armigo.vla.metrics import EvalAccumulator
from digital_twin_armigo.vla.models import ACTWithEndHead, SmolVLAWithEndHead, load_act_weights_expanding

S9_END_STEP_F1_GATE = 0.9
DEFAULT_END_HEAD_LR = {"act": 1e-3, "smolvla": 1e-4}
SELECTION_RULE = (
	"min action_mae_rad among evals with end_step_f1 >= 0.9; if none qualifies, max end_step_f1 "
	"(diagnostic only, S9 fail)"
)


def _is_better_selection(cand: dict[str, Any], current: dict[str, Any] | None) -> bool:
	"""A3 rule: gate-passing candidates rank by lowest action MAE; until one passes, rank by highest F1."""
	if current is None:
		return True
	cand_pass = cand["end_step_f1"] >= S9_END_STEP_F1_GATE
	cur_pass = current["end_step_f1"] >= S9_END_STEP_F1_GATE
	if cand_pass != cur_pass:
		return cand_pass
	if cand_pass:
		return cand["action_mae_rad"] < current["action_mae_rad"]
	if abs(cand["end_step_f1"] - current["end_step_f1"]) > 1e-6:
		return cand["end_step_f1"] > current["end_step_f1"]
	return cand["action_mae_rad"] < current["action_mae_rad"]


def _argbest(history: list[dict[str, Any]], key: str, *, maximize: bool) -> int | None:
	if not history:
		return None
	pick = max if maximize else min
	return int(pick(history, key=lambda r: r[key])["step"])


def _seed_everything(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def _resolve_device(requested: str) -> torch.device:
	if requested == "auto":
		return torch.device("cuda" if torch.cuda.is_available() else "cpu")
	return torch.device(requested)


def _cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
	if total_steps <= 1:
		return 1.0
	w = min(warmup_steps, max(total_steps // 4, 1)) if warmup_steps > 0 else 0
	if w > 0 and step < w:
		return float(step + 1) / float(w)
	progress = float(step - w) / float(max(total_steps - w, 1))
	progress = min(max(progress, 0.0), 1.0)
	return 0.025 + 0.975 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _cycle_batches(loader: DataLoader):
	while True:
		yield from loader


def evaluate_model(
	model: SmolVLAWithEndHead | ACTWithEndHead,
	val_loader: DataLoader,
	*,
	max_batches: int | None = None,
) -> dict[str, Any]:
	"""Run closed-form chunk + end-step evaluation on ``val_loader`` and check S9 offline gate."""
	acc = EvalAccumulator(horizon=model.horizon, tolerance=2)
	was_training = model.training
	model.eval()
	try:
		for b_idx, batch in enumerate(val_loader):
			if max_batches is not None and b_idx >= max_batches:
				break
			pred_actions_rad, end_probs = model.predict_chunk(batch)
			end_preds = end_probs.argmax(dim=-1)
			acc.update(
				pred_actions=pred_actions_rad,
				true_actions=batch["action"],
				action_mask=batch["action_mask"],
				end_preds=end_preds,
				end_targets=batch["end_step_target"],
				segment_kinds=batch["segment_kind"],
			)
	finally:
		model.train(was_training)

	metrics = acc.compute()
	f1 = float(metrics["end_step"]["f1"])
	metrics["s9_gate_threshold"] = S9_END_STEP_F1_GATE
	metrics["s9_gate_pass"] = bool(f1 >= S9_END_STEP_F1_GATE)
	return metrics


def build_model(
	*,
	family: str,
	horizon: int,
	init_from: str | None,
	lambda_done: float,
	normalizer,
	class_weights: np.ndarray,
	camera_shapes: dict[str, tuple[int, int, int]] | None = None,
	tiny_for_test: bool = False,
	local_files_only: bool = False,
	bowl_token: bool = False,
	grasp_prior: bool = False,
	prior_xyz_mean=None,
	prior_xyz_std=None,
	init_report: dict[str, Any] | None = None,
) -> SmolVLAWithEndHead | ACTWithEndHead:
	if family == "smolvla":
		if bowl_token or grasp_prior:
			raise ValueError("--bowl-token / --grasp-prior-noise are ACT only")
		resolved_init = init_from if init_from is not None else ("scratch" if tiny_for_test else "lerobot/smolvla_base")
		if resolved_init == "scratch":
			resolved_init = None
		return SmolVLAWithEndHead(
			horizon=horizon,
			init_from=resolved_init,
			lambda_done=lambda_done,
			normalizer=normalizer,
			class_weights=class_weights,
			camera_shapes=camera_shapes,
			tiny_for_test=tiny_for_test,
			local_files_only=local_files_only,
		)
	if family == "act":
		model = ACTWithEndHead(
			horizon=horizon,
			lambda_done=lambda_done,
			normalizer=normalizer,
			class_weights=class_weights,
			camera_shapes=camera_shapes,
			tiny_for_test=tiny_for_test,
			bowl_token=bowl_token,
			grasp_prior=grasp_prior,
			prior_xyz_mean=prior_xyz_mean,
			prior_xyz_std=prior_xyz_std,
		)
		if init_from not in (None, "none", "scratch"):
			loaded = ACTWithEndHead.load_checkpoint(init_from, device="cpu")
			if model.env_dim and not loaded.env_dim:
				fresh = load_act_weights_expanding(model, loaded.state_dict())
				print(f"[init] expanded {init_from} with an env-state token; fresh tensors: {fresh}", flush=True)
				if init_report is not None:
					init_report["expanded_from"] = str(init_from)
					init_report["fresh_tensors"] = fresh
					init_report["source_model"] = loaded  # popped by run_training for the regression check
			else:
				model.load_state_dict(loaded.state_dict(), strict=True)
			model.set_normalizer(normalizer)
			model.set_class_weights(class_weights)
		return model
	raise ValueError(f"unsupported --family {family!r}")


def _training_contract(train_ds: Any, val_ds: Any, init_from: str | None) -> str:
	"""The one input contract version (v2 / v3) of the training and validation data; refuses mixed data and an
	``--init-from`` checkpoint trained under another contract."""
	versions = set(train_ds.input_contract_versions())
	if val_ds is not None:
		versions |= set(val_ds.input_contract_versions())
	if len(versions) != 1:
		raise ValueError(f"training data mixes input contracts {sorted(versions)}")
	(version,) = versions
	cfg = Path(init_from) / "vla_config.json" if init_from not in (None, "none", "scratch") else None
	if cfg is not None and cfg.is_file():
		prev = json.loads(cfg.read_text(encoding="utf-8")).get("input_contract")
		if prev is not None and prev != version:
			raise ValueError(f"--init-from {init_from} was trained under input contract {prev}, the data is {version}")
	return version


class _Phases:
	"""Per-step phase timer for the --profile-steps window: a ``record_function`` range plus a CUDA-synchronized wall
	time per phase (synchronizing serializes the step, so the window's step rate is a little below the normal one)."""

	def __init__(self, active: bool, dev: Any, acc: dict[str, float]) -> None:
		self.active, self.dev, self.acc = active, dev, acc

	@contextlib.contextmanager
	def __call__(self, name: str):
		if not self.active:
			yield
			return
		sync = self.dev.type == "cuda"
		if sync:
			torch.cuda.synchronize()
		t = time.perf_counter()
		with torch.profiler.record_function(f"phase/{name}"):
			yield
		if sync:
			torch.cuda.synchronize()
		self.acc[name] = self.acc.get(name, 0.0) + time.perf_counter() - t


def _write_profile(prof: Any, phase_s: dict[str, float], n_steps: int, batch_size: int, out_dir: Path, tracker) -> None:
	"""``profile/ops_cuda.txt`` / ``ops_cpu.txt`` (top operators), ``trace.json`` (chrome://tracing, Perfetto) and
	``phases.json`` (ms per step by phase); the tables and phases are logged to MLflow under ``profile/``."""
	pdir = out_dir / "profile"
	pdir.mkdir(parents=True, exist_ok=True)
	ka = prof.key_averages()
	(pdir / "ops_cuda.txt").write_text(ka.table(sort_by="self_cuda_time_total", row_limit=40), encoding="utf-8")
	(pdir / "ops_cpu.txt").write_text(ka.table(sort_by="self_cpu_time_total", row_limit=40), encoding="utf-8")
	prof.export_chrome_trace(str(pdir / "trace.json"))
	total = sum(phase_s.values())
	phases = {
		"steps": n_steps,
		"batch_size": batch_size,
		"ms_per_step": {k: round(1000 * v / n_steps, 2) for k, v in phase_s.items()},
		"share": {k: round(v / total, 3) for k, v in phase_s.items()} if total else {},
		"synced_steps_per_s": round(n_steps / total, 3) if total else None,
	}
	(pdir / "phases.json").write_text(json.dumps(phases, indent=2), encoding="utf-8")
	print(f"[profile] {json.dumps(phases)}", flush=True)
	tracker.log_metrics({f"profile.ms_per_step.{k}": v for k, v in phases["ms_per_step"].items()})
	for name in ("ops_cuda.txt", "ops_cpu.txt", "phases.json"):  # the trace (~10 MB per step) stays local
		tracker.log_artifact(pdir / name, "profile")


@torch.no_grad()
def migration_regression(old, new, batch: dict[str, Any], dev: torch.device) -> dict[str, float]:
	"""Plan §4.4: outputs of the source model vs the token-expanded model on a fixed batch, the new token fed
	``valid=0`` (all zeros). The extra token changes the attention sequence, so the difference need not be 0."""
	b = dict(batch)
	if PRIOR_FIELD in b:
		b[PRIOR_FIELD] = torch.zeros_like(b[PRIOR_FIELD])
	old.to(dev)
	a_old, e_old = old.predict_chunk(b)
	a_new, e_new = new.predict_chunk(b)
	old.to("cpu")
	mask = b["action_mask"].to(dev).bool()
	diff = (a_old - a_new).abs()[mask]
	return {
		"action_abs_diff_mean_rad": float(diff.mean()),
		"action_abs_diff_max_rad": float(diff.max()),
		"end_prob_l1_mean": float((e_old - e_new).abs().sum(-1).mean()),
		"end_argmax_agree": float((e_old.argmax(-1) == e_new.argmax(-1)).float().mean()),
		"batch": int(mask.shape[0]),
	}


def _val_digest(val_metrics: dict[str, Any]) -> dict[str, float]:
	"""The handful of validation numbers worth a per-step MLflow curve."""
	end = val_metrics["end_step"]
	out = {
		"val.action_mae_rad": val_metrics["action_mae_rad"],
		"val.action_rmse_rad": val_metrics["action_rmse_rad"],
		"val.end_step_f1": end["f1"],
		"val.end_step_precision": end["precision"],
		"val.end_step_recall": end["recall"],
	}
	for kind, m in (val_metrics.get("per_segment_kind") or {}).items():
		out[f"val.{kind}.mae_rad"] = m.get("mae_rad")
		out[f"val.{kind}.end_f1"] = (m.get("end_step") or {}).get("f1")
	return {k: v for k, v in out.items() if v is not None}


def run_training(
	*,
	family: str,
	train_ds: SegmentChunkDataset,
	val_ds: SegmentChunkDataset | None,
	out_dir: Path,
	init_from: str | None = None,
	lambda_done: float = 0.1,
	steps: int = 20_000,
	batch_size: int = 16,
	lr: float | None = None,
	backbone_lr: float | None = None,
	end_head_lr: float | None = None,
	weight_decay: float | None = None,
	warmup_steps: int = 500,
	grad_clip: float = 10.0,
	eval_every: int = 1000,
	save_every: int = 1000,
	log_every: int = 50,
	num_workers: int = 4,
	val_num_workers: int | None = None,
	seed: int = 42,
	device: str = "auto",
	use_amp: bool = True,
	val_max_batches: int | None = None,
	camera_shapes: dict[str, tuple[int, int, int]] | None = None,
	tiny_for_test: bool = False,
	local_files_only: bool = False,
	bowl_token: bool = False,
	gpu_augmentor: StudentImageAugmentor | None = None,
	normalizer_from: Path | None = None,
	env_token_lr: float | None = None,
	tracker: NullRun | None = None,
	mlflow_checkpoints: bool = False,
	hw_interval_s: float = 10.0,
	start_step: int = 0,
	early_stop_patience: int = 0,
	profile_steps: int = 0,
) -> dict[str, Any]:
	"""Execute the S9 training loop on ``train_ds`` with optional periodic evaluation on ``val_ds``."""
	_seed_everything(seed)
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	dev = _resolve_device(device)
	horizon = train_ds.horizon
	default_lr = 1e-4 if family == "smolvla" else 1e-5
	default_wd = 1e-10 if family == "smolvla" else 1e-4
	lr_val = float(lr if lr is not None else default_lr)
	wd_val = float(weight_decay if weight_decay is not None else default_wd)
	# The End-Step Head starts from scratch: ACT's 1e-5 barely moves it in 20k steps (2026-11-20 probe on frozen
	# step-4000 features: val F1 0.12 at 1e-5 vs 0.32 at 1e-3). SmolVLA already trains at 1e-4.
	head_lr_val = float(end_head_lr if end_head_lr is not None else DEFAULT_END_HEAD_LR[family])

	# Fit stats and end-step class weights EXCLUSIVELY on the training split.
	if normalizer_from is not None:
		# Warm start on a narrower dataset (e.g. grasp-only): keep the initial checkpoint's input / action scaling so
		# its features stay valid, instead of refitting on the new data.
		from digital_twin_armigo.vla.contract import ActionNormalizer

		normalizer = ActionNormalizer.load(Path(normalizer_from) / "normalizer.json")
	else:
		normalizer = train_ds.fit_normalizer()
	class_weights = train_ds.end_step_class_weights()
	normalizer.save_alongside_checkpoint(out_dir)
	tracker = tracker if tracker is not None else NullRun()
	prior_entries = train_ds.grasp_prior_entries
	grasp_prior = prior_entries is not None
	if val_ds is not None and (val_ds.grasp_prior_entries is not None) != grasp_prior:
		raise ValueError("train and val datasets must both carry the grasp prior, or neither")
	prior_mean, prior_std = xyz_stats(prior_entries) if grasp_prior else (None, None)
	if grasp_prior and env_token_lr is None:
		env_token_lr = 1e-4  # plan §4.4: the fresh prior projection trains at 1e-4..3e-4, the trunk at 1e-5
	summary_name = "train_summary.json" if start_step == 0 else f"train_summary.resume-{start_step:06d}.json"
	(out_dir / summary_name).write_text(
		json.dumps(
			{
				"start_step": start_step,
				"schema": CONTRACT_VERSION,
				"family": family,
				"horizon": horizon,
				"state_dim": STATE_DIM,
				"student_cameras": list(STUDENT_CAMERAS),
				"takeover_weight": train_ds.takeover_weight,
				"lambda_done": lambda_done,
				"lr": lr_val,
				"end_head_lr": head_lr_val,
				"weight_decay": wd_val,
				"bowl_token": bool(bowl_token),
				"grasp_prior": bool(grasp_prior),
				"env_token_lr": env_token_lr,
				"prior_xyz_mean": None if prior_mean is None else prior_mean.tolist(),
				"prior_xyz_std": None if prior_std is None else prior_std.tolist(),
				"gpu_augment": gpu_augmentor is not None,
				"init_from": init_from,
				"train": train_ds.summary(),
				"val": val_ds.summary() if val_ds is not None else None,
			},
			indent=2,
		)
		+ "\n",
		encoding="utf-8",
	)

	contract = _training_contract(train_ds, val_ds, init_from)
	model = build_model(
		family=family,
		horizon=horizon,
		init_from=init_from,
		lambda_done=lambda_done,
		normalizer=normalizer,
		class_weights=class_weights,
		camera_shapes=camera_shapes,
		tiny_for_test=tiny_for_test,
		local_files_only=local_files_only,
		bowl_token=bowl_token,
		grasp_prior=grasp_prior,
		prior_xyz_mean=prior_mean,
		prior_xyz_std=prior_std,
		init_report=(init_report := {}),
	)
	model.input_contract = contract  # written into every checkpoint's vla_config.json (the server reads it)
	model.to(dev)
	# Keep frozen VLM in bfloat16 on CUDA when bf16 AMP is active to reduce VRAM while keeping trainable weights fp32.
	if family == "smolvla" and dev.type == "cuda" and use_amp and model.train_expert_only:
		model.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)

	if family == "act":
		param_groups = model.get_optim_param_groups(
			lr_val, weight_decay=wd_val, backbone_lr=backbone_lr, end_head_lr=head_lr_val, env_token_lr=env_token_lr
		)
	else:
		param_groups = model.get_optim_param_groups(lr_val, weight_decay=wd_val, end_head_lr=head_lr_val)
	trainable_params = [p for g in param_groups for p in g["params"]]
	optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95) if family == "smolvla" else (0.9, 0.999))
	scheduler = torch.optim.lr_scheduler.LambdaLR(
		# --start-step: continue the same schedule (no new warm-up). The optimizer moments start fresh: checkpoints
		# hold weights only.
		optimizer,
		lr_lambda=lambda s: _cosine_warmup_lambda(s + start_step, warmup_steps, steps),
	)

	pin_mem = dev.type == "cuda"
	train_loader = DataLoader(
		train_ds,
		batch_size=batch_size,
		shuffle=True,
		num_workers=num_workers,
		pin_memory=pin_mem,
		collate_fn=vla_collate_fn,
		persistent_workers=num_workers > 0,
	)
	val_loader = (
		DataLoader(
			val_ds,
			batch_size=batch_size,
			shuffle=False,
			num_workers=num_workers if val_num_workers is None else val_num_workers,
			pin_memory=pin_mem,
			collate_fn=vla_collate_fn,
			# An explicit --val-num-workers spawns them per evaluation: each worker holds a full dataset copy
			# (~2 GB on Windows spawn), idle between evaluations, and that RAM is better spent on training workers.
			persistent_workers=val_num_workers is None and num_workers > 0,
		)
		if val_ds is not None
		else None
	)

	source_model = init_report.pop("source_model", None)
	if source_model is not None and val_loader is not None:
		reg = migration_regression(source_model, model, next(iter(val_loader)), dev)
		init_report["regression_valid0"] = reg
		print(f"[init] migration regression (new token valid=0 vs source): {reg}", flush=True)
		tracker.log_metrics({f"init.{k}": v for k, v in reg.items()})
	del source_model
	if init_report:
		(out_dir / "init_report.json").write_text(json.dumps(init_report, indent=2) + "\n", encoding="utf-8")
		tracker.log_artifact(out_dir / "init_report.json")
	tracker.log_artifact(out_dir / summary_name)

	def _save(name: str, extra_meta: dict[str, Any]) -> Path:
		path = model.save_checkpoint(out_dir / name, extra_meta=extra_meta)
		if mlflow_checkpoints:
			tracker.log_artifact(out_dir / name, f"checkpoints/{name}")
		return path

	hw = HardwareMonitor(out_dir / "hw.jsonl", interval_s=hw_interval_s, tracker=tracker).start()
	data_wait_s = 0.0
	eval_s = 0.0
	if dev.type == "cuda":
		torch.cuda.reset_peak_memory_stats(dev)

	metrics_path = out_dir / "metrics.jsonl"
	best_f1 = -1.0
	best_mae = float("inf")
	val_history: list[dict[str, Any]] = []
	selected: dict[str, Any] | None = None
	last_val_metrics: dict[str, Any] | None = None
	if start_step > 0:
		# Resume: keep the log up to start_step, and the validation history so best/ is only replaced by a better one.
		kept = [
			ln
			for ln in metrics_path.read_text(encoding="utf-8").splitlines()
			if ln.strip() and json.loads(ln)["step"] <= start_step
		]
		metrics_path.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
		for ln in kept:
			row = json.loads(ln)
			if row["split"] != "val":
				continue
			cand = {
				"step": row["step"],
				"end_step_f1": float(row["end_step"]["f1"]),
				"action_mae_rad": float("inf") if row["action_mae_rad"] is None else float(row["action_mae_rad"]),
			}
			val_history.append(cand)
			best_f1 = max(best_f1, cand["end_step_f1"])
			best_mae = min(best_mae, cand["action_mae_rad"])
			if _is_better_selection(cand, selected):
				selected = {**cand, "s9_gate_pass": cand["end_step_f1"] >= S9_END_STEP_F1_GATE}
			last_val_metrics = {k: v for k, v in row.items() if k not in ("step", "split")}
		print(f"[resume] from step {start_step}; validation history {val_history}; selected {selected}", flush=True)
	metrics_file = metrics_path.open("a" if start_step > 0 else "w", encoding="utf-8")
	batch_iter = _cycle_batches(train_loader)
	amp_enabled = dev.type == "cuda" and use_amp

	try:
		model.train()
		t0 = time.perf_counter()
		final_step = start_step
		stopped_early = False
		evals_without_gain = 0
		# --profile-steps: a torch.profiler window after a warm-up, with synchronized per-phase wall times.
		prof_first = start_step + 30 if profile_steps > 0 else -1
		prof_last = prof_first + profile_steps - 1
		prof = None
		phase_s: dict[str, float] = {}
		for step in range(start_step + 1, steps + 1):
			final_step = step
			hw.step = step
			if step == prof_first:
				prof = torch.profiler.profile(
					activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
					profile_memory=True,
				)
				prof.__enter__()
			phase = _Phases(prof is not None, dev, phase_s)
			t_wait = time.perf_counter()
			with phase("data_wait"):
				batch = next(batch_iter)
			data_wait_s += time.perf_counter() - t_wait
			if gpu_augmentor is not None:  # --gpu-augment: the workers only decode; augment the batch on the device
				with phase("h2d_augment"):
					cams = {k: batch[k].to(dev, non_blocking=True) for k in STUDENT_CAMERAS}
					cams = {k: v.float().div_(255.0) if v.dtype == torch.uint8 else v for k, v in cams.items()}
					batch.update(gpu_augmentor.augment_batch(cams))
			optimizer.zero_grad(set_to_none=True)
			with phase("forward"), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
				loss, loss_dict = model(batch)
			with phase("backward"):
				loss.backward()
			with phase("optimizer"):
				if grad_clip > 0:
					torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
				optimizer.step()
				scheduler.step()
			if prof is not None and step == prof_last:
				if dev.type == "cuda":
					torch.cuda.synchronize()
				prof.__exit__(None, None, None)
				_write_profile(prof, phase_s, profile_steps, batch_size, out_dir, tracker)
				prof = None

			if step == 1 or step % log_every == 0 or step == steps:
				elapsed = time.perf_counter() - t0
				cur_lr = optimizer.param_groups[0]["lr"]
				row = {
					"step": step,
					"split": "train",
					"lr": cur_lr,
					"elapsed_s": round(elapsed, 3),
					"data_wait_s": round(data_wait_s, 3),
					"eval_s": round(eval_s, 3),
					**loss_dict,
				}
				metrics_file.write(json.dumps(row) + "\n")
				metrics_file.flush()
				train_s = max(elapsed - eval_s, 1e-6)
				tracker.log_metrics(
					{
						**{f"train.{k}": v for k, v in loss_dict.items()},
						"train.lr": cur_lr,
						"perf.steps_per_s": (step - start_step) / train_s,
						"perf.samples_per_s": (step - start_step) * batch_size / train_s,
						"perf.data_wait_frac": data_wait_s / train_s,
					},
					step=step,
				)
				print(
					f"[step {step:6d}/{steps}] loss={loss_dict['loss']:.4f} "
					f"l_act={loss_dict['l_act']:.4f} l_done={loss_dict['l_done']:.4f} lr={cur_lr:.2e}",
					flush=True,
				)

			should_eval = val_loader is not None and (step % eval_every == 0 or step == steps)
			if should_eval:
				t_eval = time.perf_counter()
				val_metrics = evaluate_model(model, val_loader, max_batches=val_max_batches)
				eval_s += time.perf_counter() - t_eval
				tracker.log_metrics(_val_digest(val_metrics), step=step)
				last_val_metrics = val_metrics
				end_m = val_metrics["end_step"]
				f1 = float(end_m["f1"])
				mae = val_metrics["action_mae_rad"]
				mae_f = float("inf") if mae is None else float(mae)
				metrics_file.write(json.dumps({"step": step, "split": "val", **val_metrics}) + "\n")
				metrics_file.flush()
				print(
					f"[val  {step:6d}] action_mae={mae if mae is not None else -1:.4f} rad "
					f"action_rmse={val_metrics['action_rmse_rad'] if val_metrics['action_rmse_rad'] is not None else -1:.4f} rad "
					f"end_f1={f1:.4f} (P={end_m['precision']:.3f}, R={end_m['recall']:.3f}) "
					f"s9_gate={'PASS' if val_metrics['s9_gate_pass'] else 'FAIL'}",
					flush=True,
				)
				best_f1 = max(best_f1, f1)
				best_mae = min(best_mae, mae_f)
				cand = {"step": step, "end_step_f1": f1, "action_mae_rad": mae_f}
				val_history.append(cand)
				if _is_better_selection(cand, selected):
					evals_without_gain = 0
					selected = {**cand, "s9_gate_pass": f1 >= S9_END_STEP_F1_GATE}
					_save("best", {"step": step, "val": val_metrics, "selection_rule": SELECTION_RULE})
					tracker.set_tags({"best_step": step})
				else:
					evals_without_gain += 1
				if early_stop_patience > 0 and evals_without_gain >= early_stop_patience:
					print(
						f"[early stop] step {step}: {evals_without_gain} evaluations without a better selection "
						f"(best {selected})",
						flush=True,
					)
					tracker.set_tags({"early_stopped_at": step})
					stopped_early = True
					break

			if save_every > 0 and step % save_every == 0 and step < steps:
				_save(f"step-{step:06d}", {"step": step})
	finally:
		metrics_file.close()
		hw.stop()

	wall_s = time.perf_counter() - t0
	last_ckpt = _save("last", {"step": final_step, "val": last_val_metrics})
	hardware = {
		**hw.summary(),
		"wall_s": round(wall_s, 1),
		"train_s": round(wall_s - eval_s, 1),
		"eval_s": round(eval_s, 1),
		"data_wait_s": round(data_wait_s, 1),
		"data_wait_frac": round(data_wait_s / max(wall_s - eval_s, 1e-6), 4),
		"start_step": start_step,
		"steps_per_s": round((final_step - start_step) / max(wall_s - eval_s, 1e-6), 3),
		"samples_per_s": round((final_step - start_step) * batch_size / max(wall_s - eval_s, 1e-6), 1),
		"batch_size": batch_size,
		"num_workers": num_workers,
		"val_num_workers": val_num_workers,
		"torch_peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
		"torch_peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)
		if dev.type == "cuda"
		else None,
	}
	hw_name = "hardware_summary.json" if start_step == 0 else f"hardware_summary.resume-{start_step:06d}.json"
	(out_dir / hw_name).write_text(json.dumps(hardware, indent=2) + "\n", encoding="utf-8")
	tracker.log_report({k: v for k, v in hardware.items() if k != "static"}, "hw_summary")
	tracker.set_tags({f"hw.{k}": v for k, v in hardware["static"].items()})
	tracker.log_artifact(out_dir / hw_name)
	tracker.log_artifact(out_dir / "hw.jsonl")
	summary = {
		"schema": CONTRACT_VERSION,
		"family": family,
		"steps": steps,
		"start_step": start_step,
		"final_step": final_step,
		"stopped_early": stopped_early,
		"early_stop_patience": early_stop_patience,
		"horizon": horizon,
		"last_checkpoint": str(last_ckpt),
		"best_checkpoint": str(out_dir / "best") if (out_dir / "best").exists() else None,
		"selection_rule": SELECTION_RULE,
		"selected": selected,
		"best_end_step_f1": None if best_f1 < 0 else round(best_f1, 6),
		"best_end_step_f1_step": _argbest(val_history, "end_step_f1", maximize=True),
		"best_action_mae_rad": None if not val_history else best_mae,
		"best_action_mae_step": _argbest(val_history, "action_mae_rad", maximize=False),
		"val_history": val_history,
		# Gate of the SELECTED checkpoint (the one written to best/), not of the last evaluation.
		"s9_gate_pass": None if selected is None else bool(selected["s9_gate_pass"]),
		"last_s9_gate_pass": bool(last_val_metrics["s9_gate_pass"]) if last_val_metrics is not None else None,
		"final_val_metrics": last_val_metrics,
		"hardware": hardware,
	}
	(out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
	return summary


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--family", choices=("smolvla", "act"), required=True)
	p.add_argument("--dataset", type=Path, required=True, help="Training LeRobot v3 dataset directory")
	p.add_argument("--val-dataset", type=Path, default=None, help="Validation LeRobot v3 dataset directory")
	p.add_argument("--repo-id", default="local/armigo-six-face")
	p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints & metrics")
	p.add_argument("--init-from", default=None, help="Pretrained HF id / local checkpoint / 'vlm' / 'scratch'")
	p.add_argument("--horizon", type=int, default=None, help="Chunk horizon H (default: 50 smolvla, 100 act)")
	p.add_argument("--takeover-weight", type=float, default=2.0)
	p.add_argument("--lambda-done", type=float, default=0.1)
	p.add_argument("--steps", type=int, default=20_000)
	p.add_argument("--smoke-steps", type=int, default=None, help="Override --steps for a quick smoke training run")
	p.add_argument("--batch-size", type=int, default=16)
	p.add_argument("--lr", type=float, default=None)
	p.add_argument("--backbone-lr", type=float, default=None)
	p.add_argument("--end-head-lr", type=float, default=None, help="End-Step Head LR (default: 1e-3 act, 1e-4 smolvla)")
	p.add_argument("--weight-decay", type=float, default=None)
	p.add_argument("--warmup-steps", type=int, default=500)
	p.add_argument("--grad-clip", type=float, default=10.0)
	p.add_argument("--eval-every", type=int, default=1000)
	p.add_argument("--save-every", type=int, default=1000)
	p.add_argument("--log-every", type=int, default=50)
	p.add_argument("--num-workers", type=int, default=4)
	p.add_argument(
		"--val-num-workers",
		type=int,
		default=None,
		help="Validation DataLoader workers, spawned per evaluation (default: --num-workers, kept alive)",
	)
	p.add_argument("--seed", type=int, default=42)
	p.add_argument("--device", default="auto")
	p.add_argument("--no-amp", action="store_true", help="Disable CUDA bfloat16 AMP")
	p.add_argument("--no-augment", action="store_true", help="Disable training-time image augmentations")
	p.add_argument(
		"--gpu-augment",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Augment whole batches on the training device (default) instead of per sample in the DataLoader workers; "
		"per-sample CPU augmentation cost ~110 ms of the ~120 ms per sample and starved the GPU (2026-11-27)",
	)
	p.add_argument(
		"--uint8-images",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Workers return uint8 frames, converted to float on the device (default; a quarter of the loader bytes). Needs --gpu-augment or --no-augment",
	)
	p.add_argument(
		"--start-step",
		type=int,
		default=0,
		help="Continue a stopped run in --out from this step: --init-from <out>/step-NNNNNN, same --steps; the LR "
		"schedule resumes, optimizer moments restart",
	)
	p.add_argument("--mlflow-run-id", default=None, help="Append to this existing MLflow run (resume)")
	p.add_argument(
		"--early-stop-patience",
		type=int,
		default=0,
		help="Stop after this many consecutive evaluations without a better selection (0: off)",
	)
	p.add_argument(
		"--profile-steps",
		type=int,
		default=0,
		help="Profile this many steps (torch.profiler + per-phase synchronized timing) after a 30-step warm-up; "
		"writes <out>/profile/ (0: off)",
	)
	p.add_argument("--val-max-batches", type=int, default=None)
	p.add_argument("--local-files-only", action="store_true")
	p.add_argument(
		"--drop-unsupervised",
		action="store_true",
		help="Leave out training samples with no loss (fully masked actions and no end-step label)",
	)
	p.add_argument(
		"--bowl-token",
		action="store_true",
		help="ACT: target-bowl one-hot as its own encoder token (docs/vla/BOWL_CHANNEL_PAIRED_PLAN_2026-11-23.md)",
	)
	p.add_argument(
		"--normalizer-from",
		type=Path,
		default=None,
		help="Checkpoint directory whose normalizer.json to reuse instead of fitting one (warm start on narrower data)",
	)
	p.add_argument(
		"--grasp-prior-noise",
		default=None,
		help="ACT: feed observation.grasp_prior (meta/grasp_prior.json) as its own token, biased by this preset "
		"(vla/grasp_prior.py: plan-v2, none). Validation draws the same mixture deterministically",
	)
	p.add_argument("--val-prior-seed", type=int, default=20261127, help="Seed of the deterministic validation bias")
	p.add_argument(
		"--env-token-lr",
		type=float,
		default=None,
		help="LR of the env-state token projection (default 1e-4 with --grasp-prior-noise, else the base LR)",
	)
	p.add_argument(
		"--mlflow-checkpoints", action="store_true", help="Also log every saved checkpoint directory to MLflow"
	)
	p.add_argument("--hw-interval", type=float, default=10.0, help="Hardware sampling interval in seconds")
	p.add_argument("--tiny-for-test", action="store_true", help="Use tiny in-memory backbone for fast smoke tests")
	p.add_argument("--mlflow", action="store_true", help="Record this run (params, metrics, data digests) in MLflow")
	p.add_argument("--mlflow-experiment", default="vla-train")
	p.add_argument("--run-name", default=None, help="MLflow run name (default: output directory name)")
	p.add_argument("--register-model", default=None, metavar="NAME", help="Register the final checkpoint in MLflow")
	args = p.parse_args(argv)

	horizon = int(args.horizon if args.horizon is not None else DEFAULT_HORIZON[args.family])
	if args.uint8_images and not (args.gpu_augment or args.no_augment):
		p.error("--uint8-images needs --gpu-augment or --no-augment (pass --no-uint8-images for CPU augmentation)")
	total_steps = int(args.smoke_steps if args.smoke_steps is not None else args.steps)

	train_ds = SegmentChunkDataset(
		args.dataset,
		repo_id=args.repo_id,
		horizon=horizon,
		takeover_weight=args.takeover_weight,
		augment=not args.no_augment and not args.gpu_augment,
		drop_unsupervised=args.drop_unsupervised,
		grasp_prior_noise=args.grasp_prior_noise,
		grasp_prior_seed=args.seed,
		uint8_images=args.uint8_images,
	)
	val_ds = (
		SegmentChunkDataset(
			args.val_dataset,
			repo_id=args.repo_id,
			horizon=horizon,
			takeover_weight=1.0,
			augment=False,
			grasp_prior_noise=args.grasp_prior_noise,
			grasp_prior_deterministic=True,
			grasp_prior_seed=args.val_prior_seed,
			uint8_images=args.uint8_images,
		)
		if args.val_dataset is not None
		else None
	)

	datasets = {"train": args.dataset, **({"val": args.val_dataset} if args.val_dataset else {})}
	with tracked_run(
		args.mlflow_experiment,
		args.run_name or args.out.name,
		enabled=args.mlflow,
		params=(
			{k: v for k, v in vars(args).items() if not k.startswith("mlflow")} | {"horizon_resolved": horizon}
			if args.mlflow_run_id is None
			else {f"resume{args.start_step}.{k}": v for k, v in vars(args).items() if not k.startswith("mlflow")}
		),
		run_id=args.mlflow_run_id,
		tags={"task": "vla_train", "family": args.family},
		datasets=datasets,
	) as run:
		summary = run_training(
			family=args.family,
			train_ds=train_ds,
			val_ds=val_ds,
			out_dir=args.out,
			init_from=args.init_from,
			lambda_done=args.lambda_done,
			steps=total_steps,
			batch_size=args.batch_size,
			lr=args.lr,
			backbone_lr=args.backbone_lr,
			end_head_lr=args.end_head_lr,
			weight_decay=args.weight_decay,
			warmup_steps=args.warmup_steps,
			grad_clip=args.grad_clip,
			eval_every=args.eval_every,
			save_every=args.save_every,
			log_every=args.log_every,
			num_workers=args.num_workers,
			val_num_workers=args.val_num_workers,
			seed=args.seed,
			device=args.device,
			use_amp=not args.no_amp,
			val_max_batches=args.val_max_batches,
			tiny_for_test=args.tiny_for_test,
			local_files_only=args.local_files_only,
			bowl_token=args.bowl_token,
			gpu_augmentor=StudentImageAugmentor(seed=args.seed) if args.gpu_augment and not args.no_augment else None,
			normalizer_from=args.normalizer_from,
			env_token_lr=args.env_token_lr,
			tracker=run,
			mlflow_checkpoints=args.mlflow_checkpoints,
			hw_interval_s=args.hw_interval,
			start_step=args.start_step,
			early_stop_patience=args.early_stop_patience,
			profile_steps=args.profile_steps,
		)
		run.log_report(summary["final_val_metrics"] or {}, "val")
		run.log_metrics({"best_end_step_f1": summary["best_end_step_f1"]})
		run.set_tags({"s9_gate_pass": summary["s9_gate_pass"]})
		for f in (*args.out.glob("*summary.json"), *args.out.glob("*.jsonl")):
			run.log_artifact(f)
		if args.mlflow_checkpoints:
			run.log_artifact(args.out / "normalizer.json", "checkpoints")
		if args.register_model:
			run.log_artifact(Path(summary["best_checkpoint"] or summary["last_checkpoint"]), "model")
			run.register_model(args.register_model, "model", "candidate")
	print(json.dumps(summary, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
