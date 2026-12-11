#!/usr/bin/env python
"""Dedicated HTTP chunk prediction server for Round-1 SmolVLA sorting experiments.

Runs inside ``E:\\il\\lerobot-cuda``. Supports:
  - ``--ckpt <dir>`` (loads a trained ``SmolVLAWithEndHead`` checkpoint)
  - ``--init-from <hf_id_or_dir> --normalizer <normalizer.json>`` (zero-update base / junction / armigo20k)

Always enforces v3 input contract (``zero_bowl=True``), offline HF cache (``local_files_only=True``),
and optional deterministic ``noise_seed`` per ``/predict`` request for A/A and paired open-loop checks.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.contract import (
	ACTION_DIM,
	STATE_DIM,
	STUDENT_CAMERA_NAMES,
	STUDENT_INPUT_CONTRACT_V3,
	ActionNormalizer,
)
from digital_twin_armigo.vla.models import SmolVLAWithEndHead
from digital_twin_armigo.vla.server import (
	DEFAULT_HOST,
	VLAPolicyServer,
	_shapes_from_model,
	_write_ready_file,
	validate_predict_payload,
)


def _seed_torch(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def build_request_noise(payload: Mapping[str, Any], horizon: int, max_action_dim: int) -> torch.Tensor | None:
	"""Initial flow noise of one request: zeros (``zero_flow_noise``), seeded CPU randn (``noise_seed``) or None.

	``noise_latent`` (DSRL, shape horizon x k with k <= max_action_dim) overwrites the first k dims of that noise; the
	remaining dims keep the seeded (or fresh) standard-normal draw.
	"""
	if bool(payload.get("zero_flow_noise", False)):
		return torch.zeros((1, horizon, max_action_dim), dtype=torch.float32)
	raw = payload.get("noise_seed")
	noise = None
	if raw is not None:
		g = torch.Generator(device="cpu").manual_seed(int(raw))
		noise = torch.randn((1, horizon, max_action_dim), generator=g, dtype=torch.float32)
	lat = payload.get("noise_latent")
	if lat is not None:
		lat_t = torch.as_tensor(np.asarray(lat, dtype=np.float32))
		if lat_t.ndim != 2 or lat_t.shape[0] != horizon or lat_t.shape[1] > max_action_dim:
			raise ValueError(f"noise_latent shape {tuple(lat_t.shape)} incompatible with ({horizon}, <= {max_action_dim})")
		if not torch.isfinite(lat_t).all():
			raise ValueError("non-finite noise_latent")
		if noise is None:
			noise = torch.randn((1, horizon, max_action_dim), dtype=torch.float32)
		noise[0, :, : lat_t.shape[1]] = lat_t
	return noise


class SortChunkPredictor:
	"""Thread-safe ChunkPredictor with v3 zero_bowl enforcement and optional per-call ``noise_seed``."""

	def __init__(self, model: SmolVLAWithEndHead, *, device: str, source_label: str, runner: Any = None) -> None:
		self.model = model
		# Optional SmolVLAGraphRunner (``--cuda-graph``): same inputs/outputs as ``model.predict_chunk``, bitwise equal.
		self.runner = runner
		self._predict_chunk = runner.predict_chunk if runner is not None else model.predict_chunk
		self.device = device
		self.source_label = source_label
		self.family = "smolvla"
		self.horizon = int(model.horizon)
		self.input_contract = STUDENT_INPUT_CONTRACT_V3
		self.zero_bowl = True
		self.expected_shapes = _shapes_from_model(model)
		self._lock = threading.Lock()
		self._max_action_dim = int(model.policy.config.max_action_dim)

	def health(self) -> dict[str, Any]:
		return {
			"status": "ok",
			"family": self.family,
			"horizon": self.horizon,
			"num_end_classes": self.horizon + 2,
			"state_dim": STATE_DIM,
			"action_dim": ACTION_DIM,
			"device": self.device,
			"cameras": list(STUDENT_CAMERA_NAMES),
			"zero_bowl": True,
			"input_contract": self.input_contract.to_dict(),
			"precision": getattr(self.model, "eval_precision", "bf16"),
			"cuda_graph": self.runner is not None,
			"num_steps": int(self.model.policy.config.num_steps),
			"compile": getattr(self.runner, "compile_mode", None),
			"fast_expert": list(getattr(self.model, "fast_expert", [])),
			"source": self.source_label,
		}

	def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
		prepared = validate_predict_payload(
			payload,
			expected_shapes=self.expected_shapes,
			zero_bowl=True,
			input_contract=self.input_contract,
			uint8_images=True,
		)
		if not np.all(prepared["state"][31:34] == 0.0):
			raise AssertionError(f"v3 state[31:34] leaked non-zero values: {prepared['state'][31:34]}")

		noise = build_request_noise(payload, self.horizon, self._max_action_dim)

		t0 = time.perf_counter()
		with self._lock, torch.inference_mode():
			batch: dict[str, Any] = {
				cam_key: torch.from_numpy(arr).to(device=self.device, non_blocking=True).float().div_(255.0).unsqueeze(0)
				for cam_key, arr in prepared["images"].items()
			}
			batch["observation.state"] = torch.from_numpy(prepared["state"]).to(device=self.device).unsqueeze(0)
			batch["task"] = [prepared["task"]]
			actions_raw, probs_raw = self._predict_chunk(batch, noise=noise)
			actions = actions_raw[0].detach().cpu().numpy().astype(np.float64)
			probs = probs_raw[0].detach().cpu().numpy().astype(np.float64)
			pooled = self.model.last_pooled_prefix[0].detach().float().cpu().numpy() if payload.get("return_features") else None
		latency_ms = (time.perf_counter() - t0) * 1000.0

		if actions.shape != (self.horizon, ACTION_DIM):
			raise ValueError(f"unexpected actions shape {actions.shape}")
		if probs.shape != (self.horizon + 2,):
			raise ValueError(f"unexpected probs shape {probs.shape}")
		if not np.isfinite(actions).all() or not np.isfinite(probs).all():
			raise ValueError("non-finite model outputs")

		out = {
			"actions": actions.tolist(),
			"end_step_probs": probs.tolist(),
			"predicted_end_step": int(np.argmax(probs)),
			"latency_ms": float(latency_ms),
		}
		if pooled is not None:
			out["pooled_prefix"] = pooled.tolist()
		return out


class BatchedSortChunkPredictor(SortChunkPredictor):
	"""Shared-server variant: concurrent ``/predict`` calls are queued and run as one batched forward.

	A worker thread takes the first queued request, then waits up to ``max_wait_ms`` for more (up to ``max_batch``).
	Every request keeps its own images/state/language/noise: the noise tensor is built per request exactly as in the
	serial path (zeros for ``zero_flow_noise``, CPU ``torch.Generator(seed)`` for ``noise_seed``; otherwise a fresh
	CPU ``randn``), so batching never shares or reorders random draws between replicas.
	"""

	def __init__(self, model: SmolVLAWithEndHead, *, device: str, source_label: str, max_batch: int = 8, max_wait_ms: float = 5.0, pad_to_max: bool = False, runner: Any = None) -> None:
		super().__init__(model, device=device, source_label=source_label, runner=runner)
		self.max_batch = int(max_batch)
		self.max_wait_s = float(max_wait_ms) / 1000.0
		# pad_to_max: always run a fixed batch shape (dummy copies of the first request fill the rest), so cuBLAS/cuDNN
		# kernel choice never depends on how many requests happened to arrive -> run-to-run reproducible outputs.
		self.pad_to_max = bool(pad_to_max)
		self._q: queue.Queue = queue.Queue()
		self.batch_hist: dict[int, int] = {}
		self.n_requests = 0
		self.gpu_s = 0.0
		self._worker = threading.Thread(target=self._loop, name="sort-batcher", daemon=True)
		self._worker.start()

	def health(self) -> dict[str, Any]:
		h = super().health()
		h.update(batched=True, pad_to_max=self.pad_to_max, max_batch=self.max_batch, max_wait_ms=self.max_wait_s * 1000.0, batch_hist=dict(self.batch_hist), n_requests=self.n_requests)
		return h

	def _noise_for(self, payload: Mapping[str, Any]) -> torch.Tensor:
		noise = build_request_noise(payload, self.horizon, self._max_action_dim)
		if noise is None:
			noise = torch.randn((1, self.horizon, self._max_action_dim), dtype=torch.float32)
		return noise

	def run_batch(self, prepared_list: list[Mapping[str, Any]], noises: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
		"""One forward over a list of validated requests; returns (actions[B,H,6], probs[B,H+2]) as float64.

		The pooled prefix features of the real rows are left in ``self.last_batch_pooled`` (float32, [n_real, D])."""
		n_real = len(prepared_list)
		if self.pad_to_max and n_real < self.max_batch:
			prepared_list = list(prepared_list) + [prepared_list[0]] * (self.max_batch - n_real)
			noises = list(noises) + [noises[0]] * (self.max_batch - n_real)
		with torch.inference_mode():
			batch: dict[str, Any] = {
				cam_key: torch.stack([torch.from_numpy(p["images"][cam_key]) for p in prepared_list], 0)
				.to(device=self.device, non_blocking=True)
				.float()
				.div_(255.0)
				for cam_key in prepared_list[0]["images"]
			}
			batch["observation.state"] = torch.stack([torch.from_numpy(p["state"]) for p in prepared_list], 0).to(device=self.device)
			batch["task"] = [p["task"] for p in prepared_list]
			actions_raw, probs_raw = self._predict_chunk(batch, noise=torch.cat(noises, 0))
			self.last_batch_pooled = self.model.last_pooled_prefix[:n_real].detach().float().cpu().numpy()
			return (
				actions_raw[:n_real].detach().float().cpu().numpy().astype(np.float64),
				probs_raw[:n_real].detach().float().cpu().numpy().astype(np.float64),
			)

	def _loop(self) -> None:
		while True:
			items = [self._q.get()]
			deadline = time.perf_counter() + self.max_wait_s
			while len(items) < self.max_batch:
				rem = deadline - time.perf_counter()
				if rem <= 0:
					break
				try:
					items.append(self._q.get(timeout=rem))
				except queue.Empty:
					break
			t0 = time.perf_counter()
			try:
				acts, probs = self.run_batch([it["prepared"] for it in items], [it["noise"] for it in items])
				dt = time.perf_counter() - t0
				pooled = self.last_batch_pooled
				for i, it in enumerate(items):
					it["result"] = (acts[i], probs[i], dt * 1000.0, len(items))
					it["pooled"] = pooled[i]
			except BaseException as e:  # noqa: BLE001
				for it in items:
					it["error"] = e
			self.gpu_s += time.perf_counter() - t0
			self.batch_hist[len(items)] = self.batch_hist.get(len(items), 0) + 1
			self.n_requests += len(items)
			for it in items:
				it["event"].set()

	def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
		prepared = validate_predict_payload(
			payload,
			expected_shapes=self.expected_shapes,
			zero_bowl=True,
			input_contract=self.input_contract,
			uint8_images=True,
		)
		if not np.all(prepared["state"][31:34] == 0.0):
			raise AssertionError(f"v3 state[31:34] leaked non-zero values: {prepared['state'][31:34]}")
		item: dict[str, Any] = {"prepared": prepared, "noise": self._noise_for(payload), "event": threading.Event()}
		self._q.put(item)
		item["event"].wait()
		if "error" in item:
			raise item["error"]
		actions, probs, latency_ms, bsz = item["result"]
		if actions.shape != (self.horizon, ACTION_DIM) or probs.shape != (self.horizon + 2,):
			raise ValueError(f"unexpected shapes {actions.shape} {probs.shape}")
		if not np.isfinite(actions).all() or not np.isfinite(probs).all():
			raise ValueError("non-finite model outputs")
		out = {
			"actions": actions.tolist(),
			"end_step_probs": probs.tolist(),
			"predicted_end_step": int(np.argmax(probs)),
			"latency_ms": float(latency_ms),
			"batch_size": int(bsz),
		}
		if payload.get("return_features"):
			out["pooled_prefix"] = item["pooled"].tolist()
		return out


def load_sort_model(
	*,
	ckpt: Path | None,
	init_from: str | None,
	normalizer_path: Path | None,
	init_seed: int,
	device: str,
	precision: str,
) -> tuple[SmolVLAWithEndHead, str]:
	dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
	_seed_torch(init_seed)
	if ckpt is not None:
		model = SmolVLAWithEndHead.load_checkpoint(ckpt, device=dev, local_files_only=True)
		source = f"ckpt:{ckpt}"
	else:
		if init_from is None or normalizer_path is None:
			raise ValueError("specify either --ckpt or (--init-from and --normalizer)")
		norm = ActionNormalizer.load(normalizer_path)
		model = SmolVLAWithEndHead(
			horizon=50,
			init_from=init_from,
			normalizer=norm,
			local_files_only=True,
		)
		model.input_contract = "v3"
		model.to(dev)
		source = f"init:{init_from}"

	model.eval()
	model.eval_precision = precision
	if dev.startswith("cuda") and precision == "bf16" and getattr(model, "train_expert_only", True):
		model.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
	return model, source


def set_num_steps(model: SmolVLAWithEndHead, num_steps: int) -> None:
	"""Override the flow Euler step count used by ``sample_actions`` (LeRobot reads ``config.num_steps``)."""
	n = int(num_steps)
	if n < 1:
		raise ValueError(f"num_steps must be >= 1, got {n}")
	model.num_steps = n
	model.policy.config.num_steps = n
	model.policy.model.config.num_steps = n


def _warmup_runner(runner: Any, model: SmolVLAWithEndHead, bsz: int) -> None:
	"""Capture (and compile) the graph for ``bsz`` with dummy inputs, so the first real request is not slow."""
	from digital_twin_armigo.vla.sort_carry import SORT_INSTRUCTION_TEMPLATE

	dev = model.action_mean.device
	batch: dict[str, Any] = {cam: torch.zeros((bsz, *shp), device=dev) for cam, shp in model.camera_shapes.items()}
	batch["observation.state"] = torch.zeros((bsz, STATE_DIM), device=dev)
	batch["task"] = [SORT_INSTRUCTION_TEMPLATE.format(plate="green")] * bsz
	with torch.inference_mode():
		runner.predict_chunk(batch, noise=torch.zeros((bsz, model.horizon, int(model.policy.config.max_action_dim))))
	torch.cuda.synchronize()


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description=__doc__)
	src = p.add_mutually_exclusive_group(required=True)
	src.add_argument("--ckpt", type=Path, help="Trained SmolVLAWithEndHead checkpoint directory")
	src.add_argument("--init-from", type=str, help="Zero-update starting point (HF id or local dir)")
	p.add_argument("--normalizer", type=Path, default=None, help="Frozen normalizer.json (required with --init-from)")
	p.add_argument("--init-seed", type=int, default=20261202)
	p.add_argument("--host", default=DEFAULT_HOST)
	p.add_argument("--port", type=int, default=0)
	p.add_argument("--device", default="cuda")
	p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
	p.add_argument("--ready-file", type=Path, default=None)
	p.add_argument("--quiet", action="store_true")
	p.add_argument("--max-batch", type=int, default=1, help=">1: shared batched server (dynamic batching across clients)")
	p.add_argument("--max-wait-ms", type=float, default=5.0, help="batched server: max wait after the first queued request")
	p.add_argument("--pad-to-max", action="store_true", help="batched server: run every batch at max-batch shape (reproducible)")
	p.add_argument("--stats-file", type=Path, default=None, help="batched server: write batch-size histogram here on shutdown")
	p.add_argument("--num-steps", type=int, default=None, help="override the flow-matching Euler steps (checkpoint default 10; changes numerics)")
	p.add_argument("--compile", default=None, help="with --cuda-graph: torch.compile mode for sample_actions (needs Triton, e.g. 'default'); changes numerics")
	p.add_argument("--warmup-batch", type=int, default=None, help="with --cuda-graph: capture this batch size before reporting ready (default: max-batch if --pad-to-max else 1)")
	p.add_argument("--cuda-graph", action="store_true", help="replay predict_chunk as a CUDA graph per batch size (bitwise equal to eager, ~5x lower batch-1 latency)")
	p.add_argument("--hoist-kv", action="store_true", help="compute the flow expert's cross-attention K/V once per prefix instead of per denoise step (bitwise equal)")
	p.add_argument("--fuse-proj", action="store_true", help="one GEMM for the expert's q/k/v and gate/up projections (fewer launches; changes numerics slightly)")
	p.add_argument("--fused-expert", action="store_true", help="Triton layer-fused flow expert for the denoise steps (5 kernels per layer; needs Triton; changes numerics; not with --hoist-kv/--fuse-proj)")
	return p


def main(argv: list[str] | None = None) -> int:
	args = build_parser().parse_args(argv)
	model, source = load_sort_model(
		ckpt=args.ckpt,
		init_from=args.init_from,
		normalizer_path=args.normalizer,
		init_seed=args.init_seed,
		device=args.device,
		precision=args.precision,
	)
	dev = str(model.action_mean.device)
	if args.num_steps is not None:
		set_num_steps(model, args.num_steps)
	if args.hoist_kv or args.fuse_proj:
		from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

		model.fast_expert = apply_fast_expert(model, hoist_kv=args.hoist_kv, fuse_proj=args.fuse_proj)
	if args.fused_expert:
		from digital_twin_armigo.vla.smolvla_fused_expert import apply_fused_expert

		apply_fused_expert(model)
		model.fast_expert = [*getattr(model, "fast_expert", []), "fused_expert"]
	runner = None
	if args.cuda_graph:
		from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner

		runner = SmolVLAGraphRunner(model, compile_mode=args.compile)
		wb = args.warmup_batch if args.warmup_batch is not None else (args.max_batch if args.pad_to_max else 1)
		if wb > 0:
			t_w = time.perf_counter()
			_warmup_runner(runner, model, wb)
			print(f"cuda graph captured for batch {wb} in {time.perf_counter() - t_w:.1f}s", flush=True)
	elif args.compile:
		raise SystemExit("--compile needs --cuda-graph")
	if args.max_batch > 1:
		predictor = BatchedSortChunkPredictor(model, device=dev, source_label=source, max_batch=args.max_batch, max_wait_ms=args.max_wait_ms, pad_to_max=args.pad_to_max, runner=runner)
	else:
		predictor = SortChunkPredictor(model, device=dev, source_label=source, runner=runner)
	server = VLAPolicyServer(predictor, host=args.host, port=args.port, verbose=not args.quiet)
	ready_payload = {
		"ready": True,
		"host": server.host,
		"port": server.port,
		"url": server.url,
		"health": predictor.health(),
	}
	if args.ready_file is not None:
		_write_ready_file(args.ready_file, ready_payload)
	print(json.dumps(ready_payload), flush=True)
	try:
		server.serve_forever()
	except KeyboardInterrupt:
		pass
	finally:
		server.close()
		if args.stats_file is not None and isinstance(predictor, BatchedSortChunkPredictor):
			_write_ready_file(
				args.stats_file,
				{"batch_hist": {str(k): v for k, v in sorted(predictor.batch_hist.items())}, "n_requests": predictor.n_requests, "gpu_s": round(predictor.gpu_s, 2), "max_batch": predictor.max_batch, "max_wait_ms": predictor.max_wait_s * 1000.0},
			)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
