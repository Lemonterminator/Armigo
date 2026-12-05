#!/usr/bin/env python
"""Step 6.2: Small-budget BC training (2,000 steps) for SmolVLA 3-start screening.

Runs in ``E:\\il\\lerobot-cuda``. Trains action expert + state_proj + end_head with frozen VLM,
identical frozen normalizer, identical deterministic batch schedule, identical GPU augmentation seed,
and 2x action-loss weighting on the first 2 chunks (segment_frame < 20).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.contract import STUDENT_CAMERAS, ActionNormalizer
from digital_twin_armigo.vla.dataset import StudentImageAugmentor
from digital_twin_armigo.vla.models import SmolVLAWithEndHead
from digital_twin_armigo.vla.sort_dataset import (
	SortCarryDataset,
	compute_end_head_diagnostics,
	compute_ordinal_end_step_loss,
	sort_collate_fn,
)


class ScheduledBatchSampler(Sampler[list[int]]):
	"""Deterministic pre-generated batch schedule shared identically across all 3 starts."""

	def __init__(self, schedule: np.ndarray) -> None:
		self.schedule = np.asarray(schedule, dtype=np.int64)

	def __iter__(self):
		for row in self.schedule:
			yield row.tolist()

	def __len__(self) -> int:
		return len(self.schedule)


def _seed_everything(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def _cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
	if total_steps <= 1:
		return 1.0
	w = min(warmup_steps, max(total_steps // 4, 1)) if warmup_steps > 0 else 0
	if w > 0 and step < w:
		return float(step + 1) / float(w)
	progress = min(max(float(step - w) / float(max(total_steps - w, 1)), 0.0), 1.0)
	return 0.025 + 0.975 * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_weighted_bc_loss(
	model: SmolVLAWithEndHead,
	batch: dict[str, Any],
	*,
	early_frames: int,
	early_weight: float,
	end_label_sigma: float = 1.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
	device = model.action_mean.device
	model_batch = model._prepare_model_batch(batch, include_action=True)
	action_mask = batch["action_mask"].to(device=device, dtype=torch.bool)
	end_target = batch["end_step_target"].to(device=device, dtype=torch.long)
	seg_frame = batch["segment_frame"].to(device=device, dtype=torch.long)

	model._captured_prefix_out = None
	model._captured_prefix_pad_masks = None

	images, img_masks = model.policy.prepare_images(model_batch)
	state = model.policy.prepare_state(model_batch)
	lang_tokens = model_batch["observation.language.tokens"]
	lang_masks = model_batch["observation.language.attention_mask"]
	actions = model.policy.prepare_action(model_batch)

	use_cuda_bf16 = device.type == "cuda"
	with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
		losses = model.policy.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions)
	losses = losses[:, :, : model.action_dim].float()

	early_mask = seg_frame < int(early_frames)
	sample_w = torch.where(early_mask, float(early_weight), 1.0)
	if action_mask.any():
		w_3d = action_mask.unsqueeze(-1).float() * sample_w.view(-1, 1, 1)
		l_act = (losses * w_3d).sum() / w_3d.sum().clamp_min(1.0)
	else:
		l_act = losses.sum() * 0.0

	with torch.no_grad():
		early_3d = (action_mask & early_mask.unsqueeze(-1)).unsqueeze(-1).float()
		late_3d = (action_mask & (~early_mask).unsqueeze(-1)).unsqueeze(-1).float()
		l_act_early = float(((losses * early_3d).sum() / early_3d.sum().clamp_min(1.0)).item()) if early_3d.any() else None
		l_act_late = float(((losses * late_3d).sum() / late_3d.sum().clamp_min(1.0)).item()) if late_3d.any() else None

	pooled_prefix = model._pool_prefix_features()
	end_logits = model.end_head(pooled_prefix)
	l_done = compute_ordinal_end_step_loss(
		end_logits,
		end_target,
		model.end_class_weights,
		horizon=model.horizon,
		sigma=float(end_label_sigma),
	)
	end_diag = compute_end_head_diagnostics(end_logits, end_target, horizon=model.horizon)

	total_loss = l_act + model.lambda_done * l_done
	info = {
		"loss": float(total_loss.detach().item()),
		"l_act": float(l_act.detach().item()),
		"l_done": float(l_done.detach().item()),
		**end_diag,
		"l_act_early": l_act_early,
		"l_act_late": l_act_late,
		"early_frac": float(early_mask.float().mean().item()),
	}
	return total_loss, info


def run_bc_train(args: argparse.Namespace) -> dict[str, Any]:
	steps = int(args.smoke_steps if args.smoke_steps is not None else args.steps)
	out_dir = Path(args.out)
	out_dir.mkdir(parents=True, exist_ok=True)

	_seed_everything(args.seed)
	dev = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
	normalizer = ActionNormalizer.load(args.normalizer)
	ds = SortCarryDataset(args.dataset, horizon=50, uint8_images=True)
	class_weights = ds.end_step_class_weights(max_weight=args.end_max_weight, mode=args.end_weight_mode)

	# Deterministic batch schedule shared across all starts
	sched_rng = np.random.default_rng(args.seed)
	n_base = len(ds)
	extra_info = None
	if args.extra_dataset:
		# DAgger mixing: every batch slot draws from the extra (correction) episodes with probability
		# extra_frac, otherwise from the base split; indices are uniform within the chosen source.
		extra_dirs = [
			d for root in args.extra_dataset for d in sorted(Path(root).iterdir()) if d.is_dir() and (d / "meta.json").is_file()
		]
		ds_extra = SortCarryDataset(
			args.extra_dataset[0], horizon=50, uint8_images=True, episode_dirs=extra_dirs, skip_first_frames=args.extra_skip_first
		)
		from_extra = sched_rng.random(size=(steps, args.batch_size)) < float(args.extra_frac)
		base_idx = sched_rng.integers(0, n_base, size=(steps, args.batch_size), dtype=np.int64)
		if args.extra_end_share is None:
			extra_idx = n_base + sched_rng.integers(0, len(ds_extra), size=(steps, args.batch_size), dtype=np.int64)
		else:
			# Stratify extra draws so that end-labelled samples (READY within the horizon) take the given share,
			# matching the demos instead of the suffix-heavy correction episodes. from_extra/base_idx stay unchanged.
			is_end = np.array([s.end_step_target <= ds_extra.horizon for s in ds_extra._samples], dtype=bool)
			end_pool, carry_pool = np.flatnonzero(is_end), np.flatnonzero(~is_end)
			pick_end = sched_rng.random(size=(steps, args.batch_size)) < float(args.extra_end_share)
			i_end = end_pool[sched_rng.integers(0, len(end_pool), size=(steps, args.batch_size))]
			i_carry = carry_pool[sched_rng.integers(0, len(carry_pool), size=(steps, args.batch_size))]
			extra_idx = n_base + np.where(pick_end, i_end, i_carry).astype(np.int64)
		schedule = np.where(from_extra, extra_idx, base_idx)
		extra_info = {
			"extra_dataset": [str(x) for x in args.extra_dataset],
			"extra_skip_first": int(args.extra_skip_first),
			"extra_episodes": len(extra_dirs),
			"extra_samples": len(ds_extra),
			"extra_frac": float(args.extra_frac),
			"realized_extra_frac": round(float(from_extra.mean()), 4),
			"extra_end_share": args.extra_end_share,
			"extra_end_share_natural": round(
				float(np.mean([s.end_step_target <= ds_extra.horizon for s in ds_extra._samples])), 4
			),
		}
		ds = torch.utils.data.ConcatDataset([ds, ds_extra])
	else:
		schedule = sched_rng.integers(0, n_base, size=(steps, args.batch_size), dtype=np.int64)
	batch_sampler = ScheduledBatchSampler(schedule)

	model = SmolVLAWithEndHead(
		horizon=50,
		init_from=args.init_from,
		freeze_vision_encoder=True,
		train_expert_only=True,
		train_state_proj=True,
		lambda_done=args.lambda_done,
		normalizer=normalizer,
		class_weights=class_weights,
		local_files_only=True,
	)
	model.input_contract = "v3"
	model.to(dev)
	if dev.type == "cuda":
		model.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
		torch.cuda.reset_peak_memory_stats(dev)

	param_groups = model.get_optim_param_groups(
		args.lr, weight_decay=args.weight_decay, end_head_lr=args.end_head_lr
	)
	trainable_params = [p for g in param_groups for p in g["params"]]
	optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
	scheduler = torch.optim.lr_scheduler.LambdaLR(
		optimizer, lr_lambda=lambda s: _cosine_warmup_lambda(s, args.warmup_steps, steps)
	)
	gpu_aug = StudentImageAugmentor(seed=args.seed)

	loader = DataLoader(
		ds,
		batch_sampler=batch_sampler,
		num_workers=args.num_workers,
		pin_memory=(dev.type == "cuda"),
		collate_fn=sort_collate_fn,
		persistent_workers=(args.num_workers > 0),
	)

	metrics_path = out_dir / "metrics.jsonl"
	metrics_file = metrics_path.open("w", encoding="utf-8")
	model.train()
	data_wait_s = 0.0
	t0 = time.perf_counter()
	last_info: dict[str, Any] = {}

	try:
		it = iter(loader)
		for step in range(1, steps + 1):
			tw = time.perf_counter()
			batch = next(it)
			data_wait_s += time.perf_counter() - tw

			cams = {k: batch[k].to(dev, non_blocking=True) for k in STUDENT_CAMERAS}
			cams = {k: v.float().div_(255.0) if v.dtype == torch.uint8 else v for k, v in cams.items()}
			batch.update(gpu_aug.augment_batch(cams))

			optimizer.zero_grad(set_to_none=True)
			loss, info = compute_weighted_bc_loss(
				model,
				batch,
				early_frames=args.early_frames,
				early_weight=args.early_weight,
				end_label_sigma=args.end_label_sigma,
			)
			loss.backward()
			if args.grad_clip > 0:
				torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
			optimizer.step()
			scheduler.step()
			last_info = info

			if step == 1 or step % args.log_every == 0 or step == steps:
				elapsed = time.perf_counter() - t0
				cur_lr = optimizer.param_groups[0]["lr"]
				row = {
					"step": step,
					"lr": cur_lr,
					"elapsed_s": round(elapsed, 3),
					"data_wait_s": round(data_wait_s, 3),
					**info,
				}
				metrics_file.write(json.dumps(row) + "\n")
				metrics_file.flush()
				print(
					f"[step {step:4d}/{steps}] loss={info['loss']:.4f} l_act={info['l_act']:.4f} "
					f"(early={info['l_act_early']} late={info['l_act_late']}) "
					f"l_done={info['l_done']:.4f} (unw={info['l_done_unw']:.4f} acc51={info['end_acc_51']}) "
					f"elapsed={elapsed:.1f}s",
					flush=True,
				)

			if args.save_every > 0 and step % args.save_every == 0 and step < steps:
				model.save_checkpoint(out_dir / f"step-{step:06d}", extra_meta={"step": step, "seed": args.seed})
	finally:
		metrics_file.close()

	if dev.type == "cuda":
		torch.cuda.synchronize()
	wall_s = time.perf_counter() - t0
	if args.smoke_steps is None:
		model.save_checkpoint(out_dir / "last", extra_meta={"step": steps, "seed": args.seed, "final": last_info})

	summary = {
		"init_from": str(args.init_from),
		"dataset": str(args.dataset),
		"normalizer": str(args.normalizer),
		"seed": int(args.seed),
		"steps": steps,
		"batch_size": int(args.batch_size),
		"lr": float(args.lr),
		"end_head_lr": float(args.end_head_lr),
		"early_frames": int(args.early_frames),
		"early_weight": float(args.early_weight),
		"lambda_done": float(args.lambda_done),
		"end_weight_mode": str(args.end_weight_mode),
		"end_max_weight": float(args.end_max_weight),
		"end_label_sigma": float(args.end_label_sigma),
		"wall_s": round(wall_s, 2),
		"sec_per_step": round(wall_s / steps, 4),
		"data_wait_s": round(data_wait_s, 2),
		"data_wait_frac": round(data_wait_s / max(wall_s, 1e-6), 4),
		"projected_2000_steps_min": round((wall_s / steps) * 2000.0 / 60.0, 2),
		"projected_3x2000_min": round((wall_s / steps) * 6000.0 / 60.0, 2),
		"peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
		"peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2) if dev.type == "cuda" else None,
		"final_metrics": last_info,
		"dataset_samples": len(ds),
		"base_samples": n_base,
		"mixing": extra_info,
	}
	(out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
	print(json.dumps(summary, indent=2))
	return summary


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--dataset", type=Path, required=True)
	p.add_argument("--normalizer", type=Path, required=True)
	p.add_argument("--init-from", type=str, required=True)
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--steps", type=int, default=2000)
	p.add_argument("--smoke-steps", type=int, default=None)
	p.add_argument("--batch-size", type=int, default=32)
	p.add_argument("--lr", type=float, default=1e-4)
	p.add_argument("--end-head-lr", type=float, default=1e-4)
	p.add_argument("--weight-decay", type=float, default=1e-10)
	p.add_argument("--warmup-steps", type=int, default=100)
	p.add_argument("--grad-clip", type=float, default=10.0)
	p.add_argument("--lambda-done", type=float, default=0.1)
	p.add_argument("--end-weight-mode", choices=("group_balanced", "inverse_freq"), default="group_balanced")
	p.add_argument("--end-max-weight", type=float, default=3.0)
	p.add_argument("--end-label-sigma", type=float, default=1.5)
	p.add_argument("--early-frames", type=int, default=20)
	p.add_argument("--early-weight", type=float, default=2.0)
	p.add_argument("--save-every", type=int, default=1000)
	p.add_argument("--log-every", type=int, default=50)
	p.add_argument("--num-workers", type=int, default=4)
	p.add_argument("--seed", type=int, default=20261202)
	p.add_argument("--device", default="auto")
	p.add_argument("--extra-dataset", type=Path, action="append", default=[], help="correction episode dirs (DAgger)")
	p.add_argument("--extra-frac", type=float, default=0.5, help="sampling share of --extra-dataset per batch slot")
	p.add_argument(
		"--extra-end-share",
		type=float,
		default=None,
		help="sample end-labelled extra samples (READY within the horizon) with this share instead of their natural share",
	)
	p.add_argument("--extra-skip-first", type=int, default=0, help="drop the first N samples of each extra (correction) episode")
	args = p.parse_args(argv)
	run_bc_train(args)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
