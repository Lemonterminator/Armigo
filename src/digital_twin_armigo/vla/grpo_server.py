"""GRPO learner: the policy server and the trainer in one process (LeRobot CUDA venv).

Serves ``/predict`` like ``vla/server.py`` (same wire format, so ``ChunkClientPolicy`` and the G0 eval client work
unchanged) but every prediction that carries an ``episode_id`` is *sampled*: the chunk mean from the ACT forward plus
smooth correlated noise (``vla/grpo.py`` has the maths). The model inputs, the noise and the old log-prob stay in RAM
under ``(episode_id, prediction_id)``. A request without ``episode_id`` returns the deterministic mean chunk.

Extra endpoints (POST, JSON), all called by the driver ``scripts/vla/grpo_act_grasp.py``:

``/rollout_done``  ``{episode_id, group_id, reward, valid, lifted, applied: [[prediction_id, first_step, n_steps]]}``
                   The client says which predictions it applied and for how many steps; the rest are freed.
``/update``        ``{iteration, metrics: {...}}``  GRPO update on the finished episodes, returns the stats, logs to MLflow.
``/save``          ``{name}``  checkpoint in the ``train.py`` format (+ ``grpo_noise.json``), loadable by ``server.py``.
``/timers``        ``{reset}``  predict-path time breakdown.
``/log``           ``{step, metrics}``  driver-side metrics into the MLflow run.

One process, two phases: the driver never runs ``/update`` while rollouts are in flight.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import itertools
import json
import queue
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import grpo
from .contract import STUDENT_CAMERAS
from .grasp_prior import PRIOR_FIELD
from .grpo import LearnerConfig
from .models import load_vla_checkpoint
from .server import (
	DEFAULT_HOST,
	_infer_checkpoint_contract,
	_VLARequestHandler,
	_write_ready_file,
	validate_predict_payload,
)

OBS_STATE = "observation.state"


def act_chunk_mean(
	model, batch: Mapping[str, Any], *, bf16: bool, with_end: bool, end_log: bool = False, feats_out: list | None = None
):
	"""``(mu, end_probs)``: the chunk mean in NORMALISED action space ``(B, H, D)`` (grad flows when called outside
	``no_grad``) and, if ``with_end``, the end-step distribution (log-probabilities when ``end_log``; the end head's
	own parameters are frozen but the gradient reaches the encoder through it). The same computation as
	``ACTWithEndHead.predict_chunk`` before ``_unnormalize_action`` (which is deliberately left untouched)."""
	act_batch = model._prepare_act_batch(batch, include_action=False)
	model._captured_encoder_out = None
	with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and model.action_mean.device.type == "cuda"):
		mu, _ = model.policy.model(act_batch)  # eval mode: latent z = 0
	if with_end:
		pooled = model._pool_encoder_features()
		if feats_out is not None:  # the PPO value input (detached)
			feats_out.append(pooled.detach().float())
		logits = model.end_head(pooled).float()
		probs = torch.log_softmax(logits, dim=-1) if end_log else torch.softmax(logits, dim=-1)
	else:
		model._captured_encoder_out = None
		probs = None
	return mu.float(), probs


class Timers:
	"""Thread-safe accumulating wall-clock timers (seconds) and counters."""

	def __init__(self) -> None:
		self._lock = threading.Lock()
		self.t: dict[str, float] = {}
		self.n: dict[str, int] = {}

	def add(self, name: str, dt: float, n: int = 1) -> None:
		with self._lock:
			self.t[name] = self.t.get(name, 0.0) + dt
			self.n[name] = self.n.get(name, 0) + n

	@contextlib.contextmanager
	def span(self, name: str):
		t0 = time.perf_counter()
		try:
			yield
		finally:
			self.add(name, time.perf_counter() - t0)

	def snapshot(self, reset: bool = False) -> dict[str, dict[str, float]]:
		with self._lock:
			out = {
				k: {"total_s": v, "n": self.n[k], "mean_ms": 1000.0 * v / max(1, self.n[k])} for k, v in self.t.items()
			}
			if reset:
				self.t.clear()
				self.n.clear()
		return out


class _Job:
	__slots__ = ("done", "episode_id", "error", "prepared", "result", "t_submit")

	def __init__(self, prepared: dict[str, Any], episode_id: int | None) -> None:
		self.prepared, self.episode_id = prepared, episode_id
		self.done = threading.Event()
		self.result: dict[str, Any] | None = None
		self.error: BaseException | None = None
		self.t_submit = time.perf_counter()


class GRPOLearner:
	"""``ChunkPredictor`` + trainer. See the module docstring."""

	def __init__(self, ckpt: Path, *, device: str, cfg: LearnerConfig, out_dir: Path, run=None, hw=None) -> None:
		self.cfg = cfg
		self.out_dir = Path(out_dir)
		self.run = run
		self.hw = hw
		if device == "auto":
			device = "cuda" if torch.cuda.is_available() else "cpu"
		self.dev = torch.device(device)
		if self.dev.type == "cuda":
			# fp32 means fp32: TF32 / bf16 matmul noise is a visible fraction of sigma and would show up as a
			# log-ratio far from 0 before the first optimiser step.
			torch.backends.cuda.matmul.allow_tf32 = cfg.precision == "tf32"
			torch.backends.cudnn.allow_tf32 = cfg.precision == "tf32"
		if cfg.precision not in ("fp32", "tf32", "bf16"):
			raise ValueError(f"precision must be fp32, tf32 or bf16, got {cfg.precision!r}")
		self.bf16 = cfg.precision == "bf16"
		self.model = load_vla_checkpoint(ckpt, device=self.dev)
		self.start_ckpt = Path(ckpt)
		self.orig_extra: dict[str, Any] = {}  # the start checkpoint's own ``extra`` metadata, carried into saves
		with contextlib.suppress(OSError, ValueError):
			self.orig_extra = dict(
				json.loads((self.start_ckpt / "vla_config.json").read_text("utf-8")).get("extra") or {}
			)
		if getattr(self.model, "family", None) != "act":
			raise ValueError("GRPO supports the ACT family only")
		self.model.eval()
		for p in self.model.end_head.parameters():  # v1: the end/done head stays deterministic and untrained
			p.requires_grad_(False)
		self.ref = copy.deepcopy(self.model).eval()
		for p in self.ref.parameters():
			p.requires_grad_(False)
		self.input_contract = _infer_checkpoint_contract(ckpt, self.model)
		self.horizon, self.action_dim = int(self.model.horizon), int(self.model.action_dim)
		self.grasp_prior = bool(self.model.grasp_prior)
		self.expected_shapes = {
			n: (h, w, c)
			for n, (c, h, w) in zip(
				("top_rgb_v2", "top_depth_v2", "wrist"),
				(self.model.camera_shapes[k] for k in STUDENT_CAMERAS),
				strict=True,
			)
		}
		self.noise_cfg = grpo.NoiseConfig(
			horizon=self.horizon,
			length=cfg.noise_length,
			k=cfg.noise_k,
			sigma_init=cfg.sigma_init,
			sigma_min=cfg.sigma_min,
			sigma_max=cfg.sigma_max,
		)
		self._basis_np: dict[int, np.ndarray] = {}  # planned length -> (H, K) basis
		self._basis_t: dict[int, torch.Tensor] = {}
		shape = (self.action_dim, cfg.noise_k)
		self.log_std = torch.nn.Parameter(torch.full(shape, float(np.log(cfg.sigma_init)), device=self.dev))
		self.log_std_ref = self.log_std.detach().clone()
		self.gen = torch.Generator(device=self.dev).manual_seed(cfg.seed)
		self.opt = torch.optim.AdamW(
			[
				*self.model.get_optim_param_groups(cfg.lr, weight_decay=cfg.weight_decay, backbone_lr=cfg.backbone_lr),
				{"params": [self.log_std], "lr": cfg.logstd_lr, "weight_decay": 0.0},
			]
		)
		self.store = grpo.DecisionStore()
		self.episodes: list[grpo.EpisodeRecord] = []
		self.decisions: dict[int, list[grpo.Decision]] = {}
		self.timers = Timers()
		self.proj_cache: dict[tuple[int, int, int], np.ndarray | None] = {}
		self._pid = itertools.count(1)
		self._pid_lock = threading.Lock()
		self._model_lock = threading.Lock()  # one forward / update on the model at a time
		self._queue: queue.Queue[_Job] = queue.Queue()
		self._batcher = threading.Thread(target=self._batch_loop, name="grpo-batcher", daemon=True)
		self._batcher.start()
		self.iteration = 0
		if cfg.algo not in ("grpo", "ppo"):
			raise ValueError(f"algo must be grpo or ppo, got {cfg.algo!r}")
		self.value: torch.nn.Module | None = None  # PPO: built at the first update (input size from the features)
		self.value_opt: torch.optim.Optimizer | None = None
		self._value_fitted = False
		# KL coefficient in force: adaptive when kl_target > 0 (starts at kl_coef_init), else the fixed kl_coef
		self.kl_beta = float(cfg.kl_coef_init if cfg.kl_target > 0 else cfg.kl_coef)

	# ---- ChunkPredictor interface ---------------------------------------------------------------------------

	def health(self) -> dict[str, Any]:
		return {
			"status": "ok",
			"family": "act",
			"horizon": self.horizon,
			"num_end_classes": self.horizon + 2,
			"device": str(self.dev),
			"input_contract": self.input_contract.to_dict(),
			"grasp_prior": self.grasp_prior,
			"grpo": {
				**asdict(self.cfg),
				"iteration": self.iteration,
				"kl_beta": self.kl_beta,
				"sigma_mean": float(self.log_std.detach().exp().mean()),
			},
		}

	def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
		with self.timers.span("predict/decode"):
			prepared = validate_predict_payload(
				payload,
				expected_shapes=self.expected_shapes,
				input_contract=self.input_contract,
				uint8_images=True,
			)
		if self.grasp_prior and prepared["grasp_prior"] is None:
			raise ValueError("this checkpoint takes observation.grasp_prior: the payload has none")
		eid = payload.get("episode_id")
		job = _Job(prepared, None if eid is None else int(eid))
		self._queue.put(job)
		job.done.wait()
		if job.error is not None:
			raise job.error
		return job.result  # type: ignore[return-value]

	# ---- sampling ---------------------------------------------------------------------------------------------

	def _batch_loop(self) -> None:
		window = self.cfg.batch_window_ms / 1000.0
		while True:
			jobs = [self._queue.get()]
			if window > 0:  # wait for more concurrent requests, at most `window` after the first one
				deadline = time.perf_counter() + window
				while len(jobs) < self.cfg.max_batch and (left := deadline - time.perf_counter()) > 0:
					try:
						jobs.append(self._queue.get(timeout=left))
					except queue.Empty:
						break
			else:  # opportunistic: whatever is already queued
				while len(jobs) < self.cfg.max_batch:
					try:
						jobs.append(self._queue.get_nowait())
					except queue.Empty:
						break
			t0 = time.perf_counter()
			for j in jobs:
				self.timers.add("predict/queue_wait", t0 - j.t_submit)
			try:
				self._serve(jobs)
			except BaseException as exc:  # noqa: BLE001 - delivered to the waiting request threads
				for j in jobs:
					j.error = exc
			for j in jobs:
				j.done.set()

	def _to_device(self, arrays: list[np.ndarray], pin: bool) -> torch.Tensor:
		t = torch.from_numpy(np.stack(arrays))
		if self.dev.type == "cuda":
			return (t.pin_memory() if pin else t).to(self.dev, non_blocking=pin)
		return t

	def _batch_from(self, items: list[Mapping[str, Any]], pin: bool) -> dict[str, Any]:
		batch: dict[str, Any] = {
			cam: self._to_device([it["images"][cam] for it in items], pin) for cam in STUDENT_CAMERAS
		}
		batch[OBS_STATE] = self._to_device([it["state"] for it in items], pin)
		if self.grasp_prior:
			batch[PRIOR_FIELD] = self._to_device([it["grasp_prior"] for it in items], pin)
		return batch

	def _serve(self, jobs: list[_Job]) -> None:
		T = self.timers
		with self._model_lock:
			with T.span("predict/h2d"):
				batch = self._batch_from([j.prepared for j in jobs], self.cfg.pin_memory)
			if self.dev.type == "cuda":
				torch.cuda.synchronize()
			t1 = time.perf_counter()
			cfg_len = self.cfg.noise_length
			with torch.no_grad():
				feats: list = []
				mu, probs = act_chunk_mean(self.model, batch, bf16=self.bf16, with_end=True, feats_out=feats)
				sample = [j.episode_id is not None for j in jobs]
				eps = grpo.sample_eps(self.log_std, len(jobs), self.gen)
				eps = eps * torch.tensor(sample, device=self.dev, dtype=eps.dtype).view(
					-1, 1, 1
				)  # no noise w/o episode
				logp = grpo.gaussian_logp(eps, self.log_std)
				# the chunk's planned length needs the (deterministic) end head
				lengths = [
					grpo.plan_length(k, self.horizon, cfg_len, self.noise_cfg.min_steps)
					for k in probs.argmax(dim=-1).tolist()
				]
				executed = mu + grpo.noise_to_actions(self.basis_batch(lengths), eps)
				actions = self.model._unnormalize_action(executed)
			actions_np, probs_np = actions.double().cpu().numpy(), probs.double().cpu().numpy()  # syncs
			t2 = time.perf_counter()
			T.add("predict/forward_sample", t2 - t1, len(jobs))
			T.add("predict/batch_size", 0.0, len(jobs))
			T.add("predict/batches", 0.0)
		with T.span("predict/bookkeeping"):
			mu_np, eps_np, logp_np = mu.cpu().numpy(), eps.cpu().numpy(), logp.cpu().numpy()
			feat_np = feats[0].cpu().numpy().astype(np.float32) if self.cfg.algo == "ppo" else None
			for i, j in enumerate(jobs):
				pid = None
				if j.episode_id is not None:
					with self._pid_lock:
						pid = next(self._pid)
					p = j.prepared
					self.store.put(
						grpo.Decision(
							episode_id=j.episode_id,
							prediction_id=pid,
							images=tuple(p["images"][c] for c in STUDENT_CAMERAS),
							state=p["state"],
							prior=p["grasp_prior"],
							length=lengths[i],
							eps=eps_np[i],
							mu_old=mu_np[i],
							logp_old=float(logp_np[i]),
							feat=None if feat_np is None else feat_np[i],
						)
					)
				probs_i = probs_np[i]
				j.result = {
					"actions": actions_np[i].tolist(),
					"end_step_probs": probs_i.tolist(),
					"predicted_end_step": int(np.argmax(probs_i)),
					"latency_ms": (time.perf_counter() - j.t_submit) * 1000.0,
					"prediction_id": pid,
				}

	# ---- bookkeeping ------------------------------------------------------------------------------------------

	def rollout_done(self, body: Mapping[str, Any]) -> dict[str, Any]:
		eid = int(body["episode_id"])
		kept = self.store.finish_episode(eid, body.get("applied") or [])
		self.decisions[eid] = kept
		self.episodes.append(
			grpo.EpisodeRecord(
				episode_id=eid,
				group_id=int(body["group_id"]),
				reward=float(body["reward"]),
				valid=bool(body.get("valid", True)),
				lifted=bool(body.get("lifted", False)),
				n_decisions=len(kept),
			)
		)
		return {"decisions": len(kept), "discarded_total": self.store.discarded, "unknown_total": self.store.unknown}

	# ---- update -----------------------------------------------------------------------------------------------

	def basis_np(self, length: int) -> np.ndarray:
		if length not in self._basis_np:
			self._basis_np[length] = grpo.noise_basis(self.horizon, length, self.cfg.noise_k)
			self._basis_t[length] = torch.as_tensor(self._basis_np[length], dtype=torch.float32, device=self.dev)
		return self._basis_np[length]

	def basis_batch(self, lengths: list[int]) -> torch.Tensor:
		"""``(B, H, K)`` bases of the decisions in a batch."""
		for n in lengths:
			self.basis_np(n)
		return torch.stack([self._basis_t[n] for n in lengths])

	def _projection(self, first: int, n: int, length: int) -> np.ndarray | None:
		"""Projection of a decision, or None when it cannot train (too few steps / too ill conditioned)."""
		key = (first, n, length)
		if key not in self.proj_cache:
			p = None if n < self.noise_cfg.min_steps else grpo.executed_projection(self.basis_np(length), first, n)
			if p is not None and grpo.projection_amp(p) > self.noise_cfg.max_amp:
				p = None
			self.proj_cache[key] = p
		return self.proj_cache[key]

	def update(self, iteration: int, extra_metrics: Mapping[str, float] | None = None) -> dict[str, Any]:
		cfg, T = self.cfg, Timers()
		t_start = time.perf_counter()
		by_id = {e.episode_id: e for e in self.episodes}
		rows: list[tuple[grpo.Decision, float, np.ndarray]] = []
		short = 0
		if cfg.algo == "ppo":
			advantage, vstats = self._ppo_advantages()
			stats: dict[str, Any] = {"iteration": iteration, **vstats}
			for d, adv in advantage:
				proj = self._projection(d.first, d.n, d.length)
				if proj is None:
					short += 1
					continue
				rows.append((d, adv, proj))
			if rows:  # batch normalisation over the decisions that train
				a = grpo.normalise_advantages(np.array([r[1] for r in rows]), cfg.adv_std_floor)
				rows = [(d, float(x), pr) for (d, _, pr), x in zip(rows, a, strict=True)]
		else:
			plan = grpo.plan_batch(
				self.episodes,
				min_std=cfg.min_group_std,
				adv_std_floor=cfg.adv_std_floor,
				shaped_min_std=cfg.shaped_min_std,
			)
			stats = {"iteration": iteration, **plan.stats()}
			for eid, adv in plan.advantage.items():
				for d in self.decisions.get(eid, []):
					proj = self._projection(d.first, d.n, d.length)
					if proj is None:
						short += 1
						continue
					rows.append((d, adv, proj))
		stats.update(
			episodes=len(self.episodes),
			success_rate=float(np.mean([e.lifted for e in by_id.values() if e.valid])) if by_id else 0.0,
			mean_reward=float(np.mean([e.reward for e in by_id.values() if e.valid])) if by_id else 0.0,
			decisions_trained=len(rows),
			decisions_too_short=short,
			decisions_discarded_prefetch=self.store.discarded,
			decisions_unknown=self.store.unknown,
		)
		stats["kl_coef"] = self.kl_beta  # the beta this update is optimised with
		if rows:
			stats.update(self._optimise(rows, T))
			if cfg.kl_target > 0 and "kl_ref" in stats:  # adapt for the next update
				self.kl_beta = grpo.adapt_kl_coef(self.kl_beta, stats["kl_ref"], cfg.kl_target)
		stats["kl_coef_next"] = self.kl_beta
		stats["timers_ms"] = {k: 1000.0 * v for k, v in T.t.items()}
		stats["update_s"] = time.perf_counter() - t_start
		stats["sigma_mean"] = float(self.log_std.detach().exp().mean())
		stats["sigma_by_dim"] = self.log_std.detach().exp().mean(dim=1).tolist()
		self.iteration = iteration
		if self.hw is not None:
			self.hw.step = iteration
		if self.run is not None:
			flat = {k: v for k, v in stats.items() if isinstance(v, (int, float))}
			flat |= {f"sigma_dim{i}": s for i, s in enumerate(stats["sigma_by_dim"])}
			flat |= {f"time.{k}_ms": v for k, v in stats["timers_ms"].items()}
			flat |= {k: float(v) for k, v in (extra_metrics or {}).items()}
			self.run.log_metrics(flat, step=iteration)
		# the batch is consumed (also when nothing trained); a straggler prediction of an unfinished episode goes too
		self.episodes.clear()
		self.decisions.clear()
		stats["pending_dropped"] = self.store.drop_all()
		self.store.discarded = self.store.unknown = 0
		return stats

	# ---- PPO value head ---------------------------------------------------------------------------------------

	@staticmethod
	def _value_extra(k: int, elapsed: int) -> list[float]:
		"""Non-image value inputs: the decision's index in the grasp and the policy steps executed before it."""
		return [k / 4.0, elapsed / 300.0]

	def _value_inputs(self, decs: list[grpo.Decision], extra: list[list[float]]) -> torch.Tensor:
		f = torch.as_tensor(np.stack([d.feat for d in decs]), dtype=torch.float32, device=self.dev)
		e = torch.as_tensor(np.asarray(extra, dtype=np.float32), device=self.dev)
		return torch.cat([f, e], dim=-1)

	def _ensure_value(self, in_dim: int) -> None:
		if self.value is not None:
			return
		h = self.cfg.value_hidden
		with torch.random.fork_rng(devices=[], enabled=self.cfg.seed_value_init):
			if self.cfg.seed_value_init:
				torch.random.default_generator.manual_seed(self.cfg.seed)
			self.value = torch.nn.Sequential(
				torch.nn.LayerNorm(in_dim),
				torch.nn.Linear(in_dim, h),
				torch.nn.GELU(),
				torch.nn.Linear(h, h),
				torch.nn.GELU(),
				torch.nn.Linear(h, 1),
			).to(self.dev)
		self.value_opt = torch.optim.AdamW(self.value.parameters(), lr=self.cfg.value_lr, weight_decay=1e-4)

	def _value_predict(self, x: torch.Tensor) -> np.ndarray:
		with torch.no_grad():
			return self.value(x).squeeze(-1).double().cpu().numpy()

	def _value_fit(self, x: torch.Tensor, y: np.ndarray, epochs: int) -> float:
		"""MSE fit of the value head; returns the mean loss of the last epoch."""
		yt = torch.as_tensor(y, dtype=torch.float32, device=self.dev)
		n, mb = len(yt), self.cfg.value_minibatch
		rng = np.random.default_rng(self.cfg.seed + 7919 * self.iteration)
		last: list[float] = []
		for _ in range(epochs):
			order = rng.permutation(n)
			last = []
			for s in range(0, n, mb):
				ix = torch.as_tensor(order[s : s + mb], device=self.dev)
				loss = torch.nn.functional.mse_loss(self.value(x[ix]).squeeze(-1), yt[ix])
				self.value_opt.zero_grad(set_to_none=True)
				loss.backward()
				torch.nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
				self.value_opt.step()
				last.append(float(loss.detach()))
		return float(np.mean(last)) if last else float("nan")

	def _ppo_advantages(self) -> tuple[list[tuple[grpo.Decision, float]], dict[str, Any]]:
		"""GAE (``gamma``, ``gae_lambda``) per valid episode over its applied decisions in execution order, the terminal
		reward on the last one. Values come from the value head (fitted on Monte Carlo returns first, at the first
		update); afterwards the head is fitted on the lambda returns. Returns the raw (unnormalised) advantages of every
		applied decision (the caller keeps those that can train)."""
		cfg = self.cfg
		eps_ = [e for e in self.episodes if e.valid and self.decisions.get(e.episode_id)]
		decs: list[grpo.Decision] = []
		extra: list[list[float]] = []
		spans: list[tuple[grpo.EpisodeRecord, int, int]] = []
		for e in eps_:
			start, elapsed = len(decs), 0
			for k, d in enumerate(self.decisions[e.episode_id]):
				decs.append(d)
				extra.append(self._value_extra(k, elapsed))
				elapsed += d.n
			spans.append((e, start, len(decs)))
		st: dict[str, Any] = {
			"episodes_valid": len(eps_),
			"episodes_invalid": sum(1 for e in self.episodes if not e.valid),
			"decisions_valued": len(decs),
		}
		if not decs or any(d.feat is None for d in decs):
			return [], st
		x = self._value_inputs(decs, extra)
		self._ensure_value(int(x.shape[-1]))
		mc = np.concatenate([np.full(b - a, e.reward) for e, a, b in spans])
		if not self._value_fitted:
			st["value_warmup_loss"] = self._value_fit(x, mc, cfg.value_warmup_epochs)
			self._value_fitted = True
		v = self._value_predict(x)
		adv = np.zeros(len(decs))
		ret = np.zeros(len(decs))
		for e, a, b in spans:
			adv[a:b], ret[a:b] = grpo.gae(v[a:b], e.reward, cfg.gamma, cfg.gae_lambda)
		var = float(np.var(mc))
		st["value_explained_var"] = float(1.0 - np.var(mc - v) / var) if var > 1e-12 else float("nan")
		st["value_mean"] = float(v.mean())
		st["adv_raw_mean"], st["adv_raw_std"] = float(adv.mean()), float(adv.std())
		st["value_loss"] = self._value_fit(x, ret, cfg.value_epochs)
		return [(d, float(a)) for d, a in zip(decs, adv, strict=True)], st

	def _optimise(self, rows: list[tuple[grpo.Decision, float, np.ndarray]], T: Timers) -> dict[str, Any]:
		cfg, dev = self.cfg, self.dev
		n = len(rows)
		decs = [r[0] for r in rows]
		adv = torch.tensor([r[1] for r in rows], dtype=torch.float32, device=dev)
		proj = torch.as_tensor(np.stack([r[2] for r in rows]), dtype=torch.float32, device=dev)
		eps_old = torch.as_tensor(np.stack([d.eps for d in decs]), dtype=torch.float32, device=dev)
		mu_old = torch.as_tensor(np.stack([d.mu_old for d in decs]), dtype=torch.float32, device=dev)
		logp_old = torch.tensor([d.logp_old for d in decs], dtype=torch.float32, device=dev)
		sampler_log_std = self.log_std.detach().clone() if cfg.measure_post_update_kl else None
		basis = self.basis_batch([d.length for d in decs])  # (n, H, K)
		row_mask = torch.zeros((n, self.horizon), dtype=torch.float32, device=dev)
		for i, d in enumerate(decs):
			row_mask[i, d.first : d.first + d.n] = 1.0
		items = [
			{"images": dict(zip(STUDENT_CAMERAS, d.images, strict=True)), "state": d.state, "grasp_prior": d.prior}
			for d in decs
		]

		def minibatch(idx: np.ndarray):
			with T.span("update/stack_h2d"):
				b = self._batch_from([items[i] for i in idx], cfg.pin_memory)
				if dev.type == "cuda":
					torch.cuda.synchronize()
			return b

		def sync():
			if dev.type == "cuda":
				torch.cuda.synchronize()

		# reference chunk means and end-step log-probs once for the whole batch (frozen model: same in every epoch)
		mu_ref = torch.empty_like(mu_old)
		end_ref = None
		with T.span("update/ref_forward"), torch.no_grad():
			for s in range(0, n, 32):
				idx = np.arange(s, min(n, s + 32))
				m, e = act_chunk_mean(self.ref, minibatch(idx), bf16=self.bf16, with_end=True, end_log=True)
				mu_ref[idx] = m
				if end_ref is None:
					end_ref = torch.empty((n, e.shape[-1]), dtype=e.dtype, device=dev)
				end_ref[idx] = e
			sync()
		agg: dict[str, list[float]] = {}
		stopper = grpo.KLEarlyStop(cfg.kl_stop)
		stopped = False
		beta = self.kl_beta
		action_std = self.model.action_std
		dmu = torch.full((n, self.action_dim, cfg.noise_k), float("nan"), device=dev)  # last-seen P(mu_new - mu_ref)
		first_ratio_dev = None
		rng = np.random.default_rng(cfg.seed + self.iteration)
		self.model.eval()  # dropout off: the sampled-from policy and the optimised one are the same function
		for epoch in range(cfg.epochs):
			if stopped:
				break
			order = rng.permutation(n)
			for s in range(0, n, cfg.minibatch):
				idx = order[s : s + cfg.minibatch]
				batch = minibatch(idx)
				ix = torch.as_tensor(idx, device=dev)
				with T.span("update/forward"):
					mu_new, end_new = act_chunk_mean(self.model, batch, bf16=self.bf16, with_end=True, end_log=True)
					sync()
				with T.span("update/loss_backward"):
					loss, st = grpo.grpo_loss(
						eps_old=eps_old[ix], mu_old=mu_old[ix], mu_new=mu_new, mu_ref=mu_ref[ix], proj=proj[ix],
						logp_old=logp_old[ix], adv=adv[ix], log_std=self.log_std, log_std_ref=self.log_std_ref,
						clip=cfg.clip, kl_coef=beta, ent_coef=cfg.ent_coef,
						basis=basis[ix], row_mask=row_mask[ix], resid_coef=cfg.resid_coef,
						end_logp_new=end_new, end_logp_ref=end_ref[ix], end_kl_coef=cfg.end_kl_coef,
					)  # fmt: skip
					self.opt.zero_grad(set_to_none=True)
					loss.backward()
					sync()
				dmu[ix] = grpo.delta_mu_rad(proj[ix], mu_new.detach(), mu_ref[ix], action_std)
				if first_ratio_dev is None:  # before any step: how far numerics alone move the log-ratio
					first_ratio_dev = float(st["abs_log_ratio"])
					agg.setdefault("abs_log_ratio_first_minibatch", []).append(first_ratio_dev)
				with T.span("update/optimizer"):
					# separate clips: log_std (24 scalars, a very different scale) must not share the model's norm budget
					model_params = [p for g in self.opt.param_groups for p in g["params"] if p is not self.log_std]
					gn = torch.nn.utils.clip_grad_norm_(model_params, cfg.grad_clip)
					gn_std = torch.nn.utils.clip_grad_norm_([self.log_std], cfg.grad_clip)
					self.opt.step()
					with torch.no_grad():
						self.log_std.clamp_(float(np.log(cfg.sigma_min)), float(np.log(cfg.sigma_max)))
					sync()
				for k, v in {**st, "loss": loss.detach(), "grad_norm": gn, "grad_norm_logstd": gn_std}.items():
					agg.setdefault(k, []).append(float(v))
				if stopper.update(float(st["approx_kl_old"])):  # the policy moved far enough from the sampler
					stopped = True
					break
		out = {k: float(np.mean(v)) for k, v in agg.items()}
		out["optimizer_steps"] = len(agg["loss"])
		out["minibatches_used"] = stopper.n
		out["minibatches_planned"] = cfg.epochs * -(-n // cfg.minibatch)
		out["kl_early_stopped"] = float(stopped)
		out["approx_kl_old_running"] = stopper.mean
		seen = dmu[~torch.isnan(dmu).flatten(1).any(dim=1)]  # decisions visited at least once
		d = grpo.summarize_abs(seen.cpu().numpy())
		out["dmu_rms_rad"], out["dmu_p95_rad"] = d["rms"], d["p95"]
		if sampler_log_std is not None:
			with T.span("update/post_forward_kl"), torch.no_grad():
				post_kl = []
				for start in range(0, n, cfg.minibatch):
					stop = min(n, start + cfg.minibatch)
					mu_new, _ = act_chunk_mean(
						self.model, minibatch(np.arange(start, stop)), bf16=self.bf16, with_end=False
					)
					delta = torch.einsum("bkh,bhd->bdk", proj[start:stop], mu_new - mu_old[start:stop])
					post_kl.append(grpo.analytic_kl(delta, self.log_std, sampler_log_std))
				values = torch.cat(post_kl)
				out["kl_sampler_post_mean"] = float(values.mean())
				out["kl_sampler_post_p95"] = float(torch.quantile(values, 0.95))
		if dev.type == "cuda":
			out["gpu_peak_mem_mib"] = torch.cuda.max_memory_allocated() / 2**20
		return out

	# ---- checkpoint -------------------------------------------------------------------------------------------

	def save(self, name: str) -> str:
		path = self.out_dir / name
		# lineage: where this run started, how far it got and with which settings; the start checkpoint's own extra
		# metadata is kept (a GRPO parent's record moves to ``grpo.parent``)
		lineage = {
			"start_ckpt": str(self.start_ckpt),
			"iteration": self.iteration,
			"config": asdict(self.cfg),
			"parent": self.orig_extra.get("grpo"),
			"kl_beta": self.kl_beta,
		}
		self.model.save_checkpoint(path, extra_meta={**self.orig_extra, "grpo": lineage})
		if self.value is not None:
			torch.save(self.value.state_dict(), path / "ppo_value_head.pt")
		(path / "grpo_noise.json").write_text(
			json.dumps(
				{
					"log_std": self.log_std.detach().cpu().tolist(),
					"log_std_ref": self.log_std_ref.cpu().tolist(),
					"noise": asdict(self.noise_cfg),
				}
			)
			+ "\n",
			encoding="utf-8",
		)
		return str(path)

	# ---- extra endpoints --------------------------------------------------------------------------------------

	def handle(self, endpoint: str, body: Mapping[str, Any]) -> dict[str, Any]:
		if endpoint == "/rollout_done":
			return self.rollout_done(body)
		if endpoint == "/update":
			with self._model_lock:
				return self.update(int(body["iteration"]), body.get("metrics"))
		if endpoint == "/save":
			with self._model_lock:
				return {"path": self.save(str(body["name"]))}
		if endpoint == "/timers":
			return self.timers.snapshot(reset=bool(body.get("reset")))
		if endpoint == "/log":  # driver-side metrics (e.g. the deterministic held-out check) into the MLflow run
			metrics = {str(k): float(v) for k, v in (body.get("metrics") or {}).items()}
			if self.run is not None and metrics:
				self.run.log_metrics(metrics, step=int(body.get("step", self.iteration)))
			return {"logged": len(metrics)}
		raise KeyError(endpoint)


GRPO_ENDPOINTS = ("/rollout_done", "/update", "/save", "/timers", "/log")


class _GRPOHandler(_VLARequestHandler):
	"""The base handler plus the learner endpoints (the base ``do_POST`` reads ``/predict`` and ``/shutdown``)."""

	def do_POST(self) -> None:
		endpoint = self.path.split("?", 1)[0]
		if endpoint not in GRPO_ENDPOINTS:
			return super().do_POST()
		try:
			length = int(self.headers.get("Content-Length", "0"))
			body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
			self._send_json(HTTPStatus.OK, self.server.predictor.handle(endpoint, body))  # type: ignore[attr-defined]
		except (ValueError, KeyError, TypeError) as exc:
			self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"{type(exc).__name__}: {exc}"})
		except Exception as exc:  # noqa: BLE001
			self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})


class _GRPOHTTPServer(ThreadingHTTPServer):
	allow_reuse_address = True
	daemon_threads = True

	def __init__(self, server_address, predictor, *, verbose: bool = False) -> None:
		self.predictor = predictor
		self.verbose = verbose
		super().__init__(server_address, _GRPOHandler)


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--ckpt", type=Path, required=True, help="starting checkpoint (also the frozen KL reference)")
	p.add_argument("--out", type=Path, required=True, help="run directory (checkpoints, hw.jsonl); not on C:")
	p.add_argument("--host", default=DEFAULT_HOST)
	p.add_argument("--port", type=int, default=0)
	p.add_argument("--device", default="auto")
	p.add_argument("--ready-file", type=Path, default=None)
	p.add_argument("--quiet", action="store_true")
	p.add_argument("--allow-download", action="store_true", help="accepted for managed_policy_server; unused")
	p.add_argument("--mlflow", action="store_true")
	p.add_argument("--mlflow-experiment", default="grasp-grpo")
	p.add_argument("--run-name", default=None, help="MLflow run name (prefix 'grpo-')")
	p.add_argument("--params-json", type=Path, default=None, help="driver parameters to log with the run")
	p.add_argument("--hw-interval", type=float, default=5.0)
	for f in LearnerConfig.__dataclass_fields__.values():
		flag = "--" + f.name.replace("_", "-")
		if f.type in ("bool", bool):
			p.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
		else:
			p.add_argument(flag, type=type(f.default), default=f.default)
	return p


def main(argv: list[str] | None = None) -> int:
	args = build_parser().parse_args(argv)
	cfg = LearnerConfig(**{k: getattr(args, k) for k in LearnerConfig.__dataclass_fields__})
	args.out.mkdir(parents=True, exist_ok=True)
	from digital_twin_armigo.tracking.hardware import HardwareMonitor
	from digital_twin_armigo.tracking.runs import tracked_run

	params = {"ckpt": str(args.ckpt), **asdict(cfg)}
	if args.params_json is not None:
		params |= json.loads(args.params_json.read_text(encoding="utf-8"))
	name = args.run_name or f"grpo-{args.out.name}"
	with tracked_run(
		args.mlflow_experiment,
		name if name.startswith("grpo-") else f"grpo-{name}",
		enabled=args.mlflow,
		params=params,
		tags={"task": "grasp_grpo", "family": "act"},
	) as run:
		hw = HardwareMonitor(args.out / "hw.jsonl", interval_s=args.hw_interval, tracker=run).start()
		learner = GRPOLearner(args.ckpt, device=args.device, cfg=cfg, out_dir=args.out, run=run, hw=hw)
		server = _GRPOHTTPServer((args.host, args.port), learner, verbose=not args.quiet)
		url = f"http://{server.server_address[0]}:{server.server_address[1]}"
		ready = {"ready": True, "url": url, "health": learner.health()}
		if args.ready_file is not None:
			_write_ready_file(args.ready_file, ready)
		print(json.dumps(ready), flush=True)
		try:
			server.serve_forever()
		except KeyboardInterrupt:
			pass
		finally:
			server.server_close()
			hw.stop()
			(args.out / "hw_summary.json").write_text(json.dumps(hw.summary(), indent=2), encoding="utf-8")
	return 0


if __name__ == "__main__":
	sys.exit(main())
