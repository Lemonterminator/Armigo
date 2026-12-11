#!/usr/bin/env python
"""Distil the SmolVLA sort policy's 10-step flow ODE into a 1-2 step student (pointwise trajectory distillation).

Runs in ``E:\\il\\lerobot-cuda``. The student starts from the teacher checkpoint (P1); only the action expert trains
(VLM, vision, state_proj and End-Step Head frozen, so the prefix and the DSRL actor's features are unchanged). Each
step: one frozen prefix pass per observation, ``--noise-per-obs`` flow noises per observation, the teacher's 10-step
Euler states on the student grid (online, no grad, sharing the prefix KV cache), then the student loss
(``vla/step_distill.py``). A held-out set of (observation, noise) pairs with the teacher's x_0 is computed once and
cached (``val_teacher.pt``) to track the student-vs-teacher error; the same file can be reused across runs.

Plan and gates: docs/vla/SMOLVLA_STEP_DISTILL_PLAN_2026-12-10.md. The output ``last`` checkpoint loads directly in
``sort_policy_server.py`` (its default ``num_steps`` is the student's).
"""

from __future__ import annotations

import argparse
import hashlib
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

from digital_twin_armigo.vla.contract import STUDENT_CAMERAS
from digital_twin_armigo.vla.models import SmolVLAWithEndHead
from digital_twin_armigo.vla.step_distill import (
	DistillNoiseSampler,
	ExpertSnapshot,
	compute_prefix_cache,
	distill_loss,
	freeze_all_but_expert,
	gradient_check_prefix_frozen,
	l2_param_drift,
	load_latent_pool,
	save_student_checkpoint,
	student_vs_teacher_errors,
	teacher_targets,
)


class _ScheduledBatchSampler(Sampler[list[int]]):
	def __init__(self, schedule: np.ndarray) -> None:
		self.schedule = np.asarray(schedule, dtype=np.int64)

	def __iter__(self):
		for row in self.schedule:
			yield row.tolist()

	def __len__(self) -> int:
		return len(self.schedule)


def _cosine_warmup(step: int, warmup: int, total: int, floor: float = 0.05) -> float:
	if warmup > 0 and step < warmup:
		return float(step + 1) / float(warmup)
	progress = min(max(float(step - warmup) / float(max(total - warmup, 1)), 0.0), 1.0)
	return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def ema_decay_at(step: int, decay: float, warmup: bool) -> float:
	"""EMA decay at optimizer step ``step`` (1-based); with warm-up, min(decay, (1+t)/(10+t))."""
	return min(float(decay), (1.0 + step) / (10.0 + step)) if warmup else float(decay)


def split_by_episode(ds: Any, val_episodes: int) -> tuple[np.ndarray, np.ndarray]:
	"""Train / held-out sample indices: the last ``val_episodes`` episodes (by dataset order) are held out."""
	ep_of = np.asarray([s.ep_idx for s in ds._samples], dtype=np.int64)
	n_ep = int(ep_of.max()) + 1
	if not 0 <= val_episodes < n_ep:
		raise ValueError(f"val_episodes {val_episodes} must be in [0, {n_ep})")
	is_val = ep_of >= n_ep - val_episodes
	return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def _to_device(batch: dict[str, Any], dev: torch.device) -> dict[str, Any]:
	out = dict(batch)
	for k in STUDENT_CAMERAS:
		v = batch[k].to(dev, non_blocking=True)
		out[k] = v.float().div_(255.0) if v.dtype == torch.uint8 else v.float()
	out["observation.state"] = batch["observation.state"].to(dev, non_blocking=True)
	return out


def load_model(args: argparse.Namespace, dev: torch.device) -> SmolVLAWithEndHead:
	model = SmolVLAWithEndHead.load_checkpoint(args.teacher_ckpt, device=dev, local_files_only=True)
	meta = json.loads((Path(args.teacher_ckpt) / "vla_config.json").read_text(encoding="utf-8"))
	model.input_contract = str(meta.get("input_contract", "v3"))
	model.eval_precision = args.precision
	if dev.type == "cuda" and args.precision == "bf16":
		# Same numerics as the BC trainer and the policy server: VLM in bf16, expert fp32 under bf16 autocast.
		model.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
	return model


def build_val_set(
	model: SmolVLAWithEndHead,
	teacher: ExpertSnapshot,
	ds: Any,
	val_idx: np.ndarray,
	args: argparse.Namespace,
	collate: Any,
	dev: torch.device,
	cache_path: Path,
) -> dict[str, Any]:
	"""Held-out observations (decoded once, kept as uint8 on CPU), fixed noises and the teacher's x_0 (cached)."""
	n_obs = min(int(args.val_obs), len(val_idx))
	obs_idx = val_idx[np.linspace(0, len(val_idx) - 1, n_obs).round().astype(np.int64)] if n_obs else val_idx[:0]
	K = int(args.val_noise_per_obs)
	sampler = DistillNoiseSampler(
		horizon=model.horizon,
		max_action_dim=int(model.policy.config.max_action_dim),
		seed=int(args.seed) + 7919,
		dsrl_frac=0.5,
		latent_pool=getattr(args, "_latent_pool", None),
		latent_sigma=args.latent_sigma,
	)
	noise, is_dsrl = sampler.sample(n_obs * K)
	key = {
		"teacher_ckpt": str(Path(args.teacher_ckpt).resolve()),
		"teacher_steps": int(args.teacher_steps),
		"obs_idx": obs_idx.tolist(),
		"noise_sha1": hashlib.sha1(noise.numpy().tobytes()).hexdigest(),
		"precision": args.precision,
	}
	batches = []
	for s in range(0, n_obs, int(args.val_batch)):
		items = [ds[int(i)] for i in obs_idx[s : s + int(args.val_batch)]]
		batches.append(collate(items))
	if cache_path.is_file():
		cached = torch.load(cache_path, map_location="cpu", weights_only=False)
		if cached.get("key") == key:
			print(f"val teacher cache hit: {cache_path}", flush=True)
			return {"batches": batches, "noise": noise, "is_dsrl": is_dsrl, "teacher_x0": cached["teacher_x0"], "K": K}
		print(f"val teacher cache {cache_path} does not match this run; recomputing", flush=True)
	teacher_x0 = []
	model.eval()
	row = 0
	for b in batches:
		bd = _to_device(b, dev)
		cache = compute_prefix_cache(model, bd).repeat_interleave(K)
		nz = noise[row : row + cache.batch_size].to(dev)
		tg = teacher_targets(model, teacher, cache, nz, teacher_steps=args.teacher_steps, student_steps=1)
		teacher_x0.append(tg[-1].cpu())
		row += cache.batch_size
	teacher_x0_t = torch.cat(teacher_x0) if teacher_x0 else torch.zeros((0, *noise.shape[1:]))
	cache_path.parent.mkdir(parents=True, exist_ok=True)
	torch.save({"key": key, "teacher_x0": teacher_x0_t, "noise": noise, "is_dsrl": is_dsrl}, cache_path)
	return {"batches": batches, "noise": noise, "is_dsrl": is_dsrl, "teacher_x0": teacher_x0_t, "K": K}


def evaluate(
	model: SmolVLAWithEndHead,
	val: dict[str, Any],
	*,
	num_steps: int,
	dev: torch.device,
	snapshot: ExpertSnapshot | None = None,
) -> dict[str, Any]:
	"""Student (or ``snapshot``) ``num_steps`` output vs the cached teacher x_0, split by plain / DSRL-latent noise."""
	was_training = model.training
	model.eval()
	rows: dict[str, list[torch.Tensor]] = {}
	r = 0
	try:
		for b in val["batches"]:
			cache = compute_prefix_cache(model, _to_device(b, dev)).repeat_interleave(val["K"])
			n = cache.batch_size
			errs = student_vs_teacher_errors(
				model,
				cache,
				val["noise"][r : r + n].to(dev),
				val["teacher_x0"][r : r + n].to(dev),
				num_steps=num_steps,
				action_dim=model.action_dim,
				snapshot=snapshot,
			)
			for k, v in errs.items():
				rows.setdefault(k, []).append(v.cpu())
			r += n
	finally:
		model.train(was_training)
	if not rows:
		return {}
	is_dsrl = val["is_dsrl"][:r]
	out: dict[str, Any] = {"n": r}
	for k, parts in rows.items():
		v = torch.cat(parts)
		for tag, m in (("all", torch.ones_like(is_dsrl)), ("plain", ~is_dsrl), ("dsrl", is_dsrl)):
			if m.any():
				out[f"{k}_{tag}_mean"] = round(float(v[m].mean()), 6)
		out[f"{k}_all_p95"] = round(float(v.quantile(0.95)), 6)
	return out


def run_distill(
	args: argparse.Namespace, *, model: SmolVLAWithEndHead | None = None, dataset: Any = None
) -> dict[str, Any]:
	"""Train; ``model`` / ``dataset`` may be injected (tests use a tiny model and an in-memory dataset)."""
	steps = int(args.smoke_steps if args.smoke_steps is not None else args.steps)
	S, T = int(args.student_steps), int(args.teacher_steps)
	if T % S:
		raise ValueError(f"--teacher-steps {T} must be a multiple of --student-steps {S}")
	out_dir = Path(args.out)
	out_dir.mkdir(parents=True, exist_ok=True)
	np.random.seed(args.seed)
	torch.manual_seed(args.seed)
	dev = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)

	if model is None:
		model = load_model(args, dev)
	model.to(dev)
	from digital_twin_armigo.vla.sort_dataset import sort_collate_fn

	if dataset is None:
		from digital_twin_armigo.vla.sort_dataset import SortCarryDataset

		dataset = SortCarryDataset(args.dataset, horizon=model.horizon, uint8_images=True)
	train_idx, val_idx = split_by_episode(dataset, int(args.val_episodes))

	teacher = ExpertSnapshot(model).to(dev)
	ema = ExpertSnapshot(model).to(dev) if args.ema_decay > 0 else None
	params = freeze_all_but_expert(model)
	leaked = gradient_check_prefix_frozen(model)
	if leaked:
		raise AssertionError(f"non-expert parameters left trainable: {leaked[:5]}")
	n_train_params = sum(p.numel() for p in params)

	args._latent_pool = load_latent_pool(args.latent_pool, seed=args.seed) if args.latent_pool else None
	pool_rows = 0 if args._latent_pool is None else int(len(args._latent_pool))
	sampler = DistillNoiseSampler(
		horizon=model.horizon,
		max_action_dim=int(model.policy.config.max_action_dim),
		seed=int(args.seed),
		dsrl_frac=args.dsrl_frac,
		latent_pool=args._latent_pool,
		latent_sigma=args.latent_sigma,
	)

	val_cache_path = Path(args.val_cache) if args.val_cache else out_dir / "val_teacher.pt"
	val = build_val_set(model, teacher, dataset, val_idx, args, sort_collate_fn, dev, val_cache_path)
	history: list[dict[str, Any]] = []
	baseline: dict[str, Any] = {}
	if val["batches"] and not args.skip_baseline:
		# Undistilled reference: the teacher itself at fewer Euler steps (P1 at 5 steps lost 20/400 on dev400c).
		# teacher_{T}step is the cache sanity check (0 up to batch-shape numerics).
		for n in sorted({1, 2, 5, S, T}):
			baseline[f"teacher_{n}step"] = evaluate(model, val, num_steps=n, dev=dev, snapshot=teacher)
		print(json.dumps({"baseline": baseline}), flush=True)

	chunk_weight = None
	if args.chunk_early_steps > 0 and args.chunk_early_weight != 1.0:
		chunk_weight = torch.ones(model.horizon)
		chunk_weight[: args.chunk_early_steps] = float(args.chunk_early_weight)

	optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
	scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _cosine_warmup(s, args.warmup_steps, steps))
	augmentor = None
	if args.augment:
		from digital_twin_armigo.vla.dataset import StudentImageAugmentor

		augmentor = StudentImageAugmentor(seed=args.seed)

	schedule = np.random.default_rng(args.seed).choice(train_idx, size=(steps, int(args.batch_size)), replace=True)
	loader = DataLoader(
		dataset,
		batch_sampler=_ScheduledBatchSampler(schedule),
		num_workers=int(args.num_workers),
		pin_memory=dev.type == "cuda",
		collate_fn=sort_collate_fn,
		persistent_workers=int(args.num_workers) > 0,
	)
	if dev.type == "cuda":
		torch.cuda.reset_peak_memory_stats(dev)

	def _sync() -> None:
		if args.profile and dev.type == "cuda":
			torch.cuda.synchronize(dev)

	metrics_f = (out_dir / "metrics.jsonl").open("w", encoding="utf-8")
	K = int(args.noise_per_obs)
	t0 = time.perf_counter()
	times = {"data": 0.0, "prefix": 0.0, "teacher": 0.0, "student": 0.0}
	last: dict[str, Any] = {}
	model.train()
	try:
		it = iter(loader)
		for step in range(1, steps + 1):
			ta = time.perf_counter()
			batch = _to_device(next(it), dev)
			if augmentor is not None:
				batch.update(augmentor.augment_batch({k: batch[k] for k in STUDENT_CAMERAS}))
			_sync()
			tb = time.perf_counter()
			cache = compute_prefix_cache(model, batch).repeat_interleave(K)
			noise, _ = sampler.sample(cache.batch_size)
			noise = noise.to(dev, non_blocking=True)
			_sync()
			tc = time.perf_counter()
			optimizer.zero_grad(set_to_none=True)
			# Micro-batch the pairs (teacher no-grad + student grad accumulation): same gradient as one big batch.
			n_pairs = cache.batch_size
			mb = int(args.micro_batch) if args.micro_batch > 0 else n_pairs
			info = {}
			t_teacher = 0.0
			for s0 in range(0, n_pairs, mb):
				s1 = min(s0 + mb, n_pairs)
				sub, nz = cache.rows(s0, s1), noise[s0:s1]
				tt = time.perf_counter()
				targets = teacher_targets(model, teacher, sub, nz, teacher_steps=T, student_steps=S)
				_sync()
				t_teacher += time.perf_counter() - tt
				loss, sub_info = distill_loss(
					model,
					sub,
					nz,
					targets,
					student_steps=S,
					action_dim=model.action_dim,
					final_weight=args.final_weight,
					seg_weight=args.seg_weight,
					chunk_weight=chunk_weight,
				)
				(loss * ((s1 - s0) / n_pairs)).backward()
				for k, v in sub_info.items():
					info[k] = info.get(k, 0.0) + v * (s1 - s0) / n_pairs
				del targets, loss
			td = tc + t_teacher
			gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip) if args.grad_clip > 0 else None
			optimizer.step()
			scheduler.step()
			if ema is not None:
				ema.ema_update_from(model, ema_decay_at(step, args.ema_decay, args.ema_warmup))
			_sync()
			te = time.perf_counter()
			times["data"] += tb - ta
			times["prefix"] += tc - tb
			times["teacher"] += td - tc
			times["student"] += te - td
			last = info

			if step == 1 or step % args.log_every == 0 or step == steps:
				row = {
					"step": step,
					"lr": optimizer.param_groups[0]["lr"],
					"elapsed_s": round(time.perf_counter() - t0, 2),
					"grad_norm": None if gnorm is None else round(float(gnorm), 5),
					"peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
					**info,
				}
				if args.val_every > 0 and (step % args.val_every == 0 or step == steps) and val["batches"]:
					row["val"] = evaluate(model, val, num_steps=S, dev=dev)
					if ema is not None:
						row["val_ema"] = evaluate(model, val, num_steps=S, dev=dev, snapshot=ema)
					row["param_drift"] = round(l2_param_drift(model, teacher), 6)
					history.append(row)
				metrics_f.write(json.dumps(row) + "\n")
				metrics_f.flush()
				print(json.dumps(row), flush=True)
			if args.save_every > 0 and step % args.save_every == 0 and step < steps:
				save_student_checkpoint(
					model, out_dir / f"step-{step:06d}", student_steps=S, snapshot=ema, extra_meta=_meta(args, step)
				)
	finally:
		metrics_f.close()

	if dev.type == "cuda":
		torch.cuda.synchronize(dev)
	wall = time.perf_counter() - t0
	saved = []
	if not args.no_save:
		saved.append(
			str(
				save_student_checkpoint(
					model, out_dir / "last", student_steps=S, snapshot=ema, extra_meta=_meta(args, steps)
				)
			)
		)
		if ema is not None:
			saved.append(
				str(
					save_student_checkpoint(model, out_dir / "last-raw", student_steps=S, extra_meta=_meta(args, steps))
				)
			)
	summary = {
		"teacher_ckpt": str(args.teacher_ckpt),
		"dataset": str(args.dataset),
		"student_steps": S,
		"teacher_steps": T,
		"steps": steps,
		"batch_obs": int(args.batch_size),
		"noise_per_obs": K,
		"pairs_per_step": int(args.batch_size) * K,
		"lr": args.lr,
		"ema_decay": args.ema_decay,
		"final_weight": args.final_weight,
		"seg_weight": args.seg_weight,
		"dsrl_frac": args.dsrl_frac,
		"latent_pool_rows": pool_rows,
		"augment": bool(args.augment),
		"train_samples": int(len(train_idx)),
		"val_samples_pool": int(len(val_idx)),
		"trainable_params": int(n_train_params),
		"wall_s": round(wall, 2),
		"sec_per_step": round(wall / max(steps, 1), 4),
		"time_split_s": {k: round(v, 2) for k, v in times.items()},
		"time_split_synced": bool(args.profile),
		"peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
		"baseline": baseline,
		"final_train": last,
		"final_val": history[-1] if history else None,
		"saved": saved,
	}
	(out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
	print(json.dumps({k: summary[k] for k in ("sec_per_step", "time_split_s", "peak_alloc_gib", "saved")}), flush=True)
	return summary


def _meta(args: argparse.Namespace, step: int) -> dict[str, Any]:
	return {
		"step": int(step),
		"step_distill": {
			"teacher_ckpt": str(args.teacher_ckpt),
			"teacher_steps": int(args.teacher_steps),
			"student_steps": int(args.student_steps),
			"method": "pointwise_trajectory_distillation",
			"final_weight": float(args.final_weight),
			"seg_weight": float(args.seg_weight),
			"dsrl_frac": float(args.dsrl_frac),
			"ema_decay": float(args.ema_decay),
			"ema_warmup": bool(args.ema_warmup),
			"seed": int(args.seed),
		},
	}


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--teacher-ckpt", type=Path, required=True, help="P1 checkpoint dir (teacher and student init)")
	p.add_argument("--dataset", type=Path, required=True, help="sort BC episode root (e.g. datasets/train512)")
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--student-steps", type=int, default=2)
	p.add_argument("--teacher-steps", type=int, default=10)
	p.add_argument("--steps", type=int, default=6000)
	p.add_argument("--smoke-steps", type=int, default=None)
	p.add_argument("--batch-size", type=int, default=32, help="observations per step")
	p.add_argument("--noise-per-obs", type=int, default=4, help="flow noises per observation (shared prefix)")
	p.add_argument("--micro-batch", type=int, default=64, help="pairs per teacher/student chunk (grad accumulation)")
	p.add_argument("--lr", type=float, default=5e-5)
	p.add_argument("--weight-decay", type=float, default=0.0)
	p.add_argument("--warmup-steps", type=int, default=200)
	p.add_argument("--grad-clip", type=float, default=1.0)
	p.add_argument("--ema-decay", type=float, default=0.999, help="0 disables; 'last' holds EMA weights when on")
	p.add_argument(
		"--ema-warmup",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="decay_t = min(decay, (1+t)/(10+t)): the EMA forgets the undistilled init quickly",
	)
	p.add_argument("--final-weight", type=float, default=1.0)
	p.add_argument("--seg-weight", type=float, default=1.0)
	p.add_argument("--chunk-early-steps", type=int, default=0, help="up-weight the first N chunk positions")
	p.add_argument("--chunk-early-weight", type=float, default=1.0)
	p.add_argument("--dsrl-frac", type=float, default=0.5, help="share of noises with DSRL-style latents in dims [:6]")
	p.add_argument("--latent-pool", action="append", default=[], help="glob of DSRL transition .npz files (key w)")
	p.add_argument("--latent-sigma", type=float, default=1.0, help="synthetic latents: 1.5*tanh(N(0, sigma^2))")
	p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
	p.add_argument("--val-episodes", type=int, default=16, help="held-out episodes (last ones in dataset order)")
	p.add_argument("--val-obs", type=int, default=128)
	p.add_argument("--val-noise-per-obs", type=int, default=4)
	p.add_argument("--val-batch", type=int, default=16)
	p.add_argument("--val-cache", type=Path, default=None, help="teacher x_0 cache file (default <out>/val_teacher.pt)")
	p.add_argument("--val-every", type=int, default=500)
	p.add_argument("--skip-baseline", action="store_true")
	p.add_argument("--log-every", type=int, default=50)
	p.add_argument("--save-every", type=int, default=2000)
	p.add_argument("--no-save", action="store_true")
	p.add_argument("--num-workers", type=int, default=12)
	p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
	p.add_argument("--profile", action="store_true", help="synchronise CUDA around phases for the time split")
	p.add_argument("--seed", type=int, default=20261210)
	p.add_argument("--device", default="auto")
	return p


def main(argv: list[str] | None = None) -> int:
	run_distill(build_parser().parse_args(argv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
