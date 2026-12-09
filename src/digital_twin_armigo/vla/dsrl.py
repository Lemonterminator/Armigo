"""DSRL (noise-space RL) helpers for the SmolVLA sort policy.

The frozen flow policy's initial noise for the used action dims (horizon x 6) becomes the RL action ("latent").
Pure numpy so the MuJoCo ``.venv`` (no torch) can run the actor inside eval workers; the trainer (``lerobot-cuda``)
exports the actor as an ``.npz`` with the layout read here.

Observation of a latent decision at replan k: the pooled VLM prefix returned by the server at replan k-1 (the
actor never sees replan k's prefix, which is computed inside the same forward that consumes the noise) plus the
current low-dim proprio/task vector from :func:`low_dim_obs`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

LATENT_HORIZON = 50
LATENT_DIMS = 6  # the used action dims; dims 6..max_action_dim keep the seeded standard-normal noise
LATENT_BOUND = 1.5
LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0
LOW_DIM = 22
PLATES = ("green", "pink")


def low_dim_obs(
	q_t: Sequence[float],
	q_prev: Sequence[float],
	prev_action: Sequence[float],
	gripper_cmd: float,
	segment_frame: int,
	target_plate: str,
) -> np.ndarray:
	onehot = [1.0 if target_plate == p else 0.0 for p in PLATES]
	return np.concatenate(
		[
			np.asarray(q_t, dtype=np.float32).reshape(6),
			np.asarray(q_prev, dtype=np.float32).reshape(6),
			np.asarray(prev_action, dtype=np.float32).reshape(6),
			np.asarray([float(gripper_cmd), float(segment_frame) / 500.0], dtype=np.float32),
			np.asarray(onehot, dtype=np.float32),
		]
	)


def branch_reward(pr: Mapping[str, Any], max_frames: int, *, time_coef: float = 0.5) -> float:
	"""Terminal reward of one carry branch (see docs/vla/SMOLVLA_SORT_DSRL_PLAN_2026-12-05.md)."""
	outcome = str(pr.get("outcome", ""))
	if pr.get("brick_lost") or pr.get("collision_any") or outcome.startswith("fault:"):
		return -1.0
	if outcome.startswith("wrong_plate_ready:") or pr.get("wrong_plate_ready"):
		return -1.0
	if pr.get("success"):
		rf = pr.get("ready_frame")
		frac = float(rf) / float(max_frames) if rf is not None else 1.0
		return 1.0 - time_coef * min(1.0, frac)
	return 0.0


class NumpyLatentActor:
	"""Tanh-Gaussian MLP actor: x -> (mu, log_std) over LATENT_HORIZON*LATENT_DIMS; w = bound * tanh(u).

	npz keys: in_mean, in_std (feature+low normalisation), W0,b0,...,Wn,bn (relu between layers; last layer outputs
	2*latent), bound.
	"""

	def __init__(self, path: str | Path, *, mode: str = "sample", seed: int = 0) -> None:
		if mode not in ("sample", "det"):
			raise ValueError(f"mode must be sample|det, got {mode!r}")
		z = np.load(Path(path))
		self.in_mean = z["in_mean"].astype(np.float32)
		self.in_std = z["in_std"].astype(np.float32)
		n_layers = sum(1 for k in z.files if k.startswith("W"))
		self.Ws = [z[f"W{i}"].astype(np.float32) for i in range(n_layers)]
		self.bs = [z[f"b{i}"].astype(np.float32) for i in range(n_layers)]
		self.bound = float(z["bound"]) if "bound" in z.files else LATENT_BOUND
		self.mode = mode
		self.rng = np.random.default_rng(seed)
		self.n_latent = LATENT_HORIZON * LATENT_DIMS
		if self.Ws[-1].shape[1] != 2 * self.n_latent:
			raise ValueError(f"actor output {self.Ws[-1].shape[1]} != 2*{self.n_latent}")

	def reseed(self, seed: int) -> None:
		self.rng = np.random.default_rng(seed)

	def act(self, features: np.ndarray, low: np.ndarray) -> np.ndarray:
		x = np.concatenate([np.asarray(features, dtype=np.float32).ravel(), np.asarray(low, dtype=np.float32).ravel()])
		x = (x - self.in_mean) / self.in_std
		h = x
		for i, (W, b) in enumerate(zip(self.Ws, self.bs, strict=True)):
			h = h @ W + b
			if i < len(self.Ws) - 1:
				h = np.maximum(h, 0.0)
		mu = h[: self.n_latent]
		if self.mode == "det":
			u = mu
		else:
			log_std = np.clip(h[self.n_latent :], LOG_STD_MIN, LOG_STD_MAX)
			u = mu + np.exp(log_std) * self.rng.standard_normal(self.n_latent).astype(np.float32)
		return (self.bound * np.tanh(u)).reshape(LATENT_HORIZON, LATENT_DIMS).astype(np.float32)


def write_init_actor(path: str | Path, feat_dim: int, *, hidden: int = 256, seed: int = 0) -> None:
	"""Actor whose output layer is zero: mu = 0, log_std = 0 -> w = 1.5*tanh(N(0,1)) (close to P1's own noise)."""
	rng = np.random.default_rng(seed)
	d_in = feat_dim + LOW_DIM
	n_out = 2 * LATENT_HORIZON * LATENT_DIMS
	dims = [d_in, hidden, hidden, n_out]
	arrs: dict[str, np.ndarray] = {
		"in_mean": np.zeros(d_in, np.float32),
		"in_std": np.ones(d_in, np.float32),
		"bound": np.asarray(LATENT_BOUND, np.float32),
	}
	for i in range(3):
		if i == 2:
			W = np.zeros((dims[i], dims[i + 1]), np.float32)
		else:
			W = (rng.standard_normal((dims[i], dims[i + 1])) * np.sqrt(2.0 / dims[i])).astype(np.float32)
		arrs[f"W{i}"] = W
		arrs[f"b{i}"] = np.zeros(dims[i + 1], np.float32)
	np.savez(Path(path), **arrs)


def save_branch_transitions(path: str | Path, trace: Mapping[str, Any], reward: float, meta: Mapping[str, Any]) -> int:
	"""Write one branch's latent decisions: feat[k] (f16), low[k], w[k], step[k]; terminal reward on the last one."""
	n = len(trace["w"])
	if n == 0:
		return 0
	np.savez_compressed(
		Path(path),
		feat=np.stack(trace["feat"]).astype(np.float16),
		low=np.stack(trace["low"]).astype(np.float32),
		w=np.stack(trace["w"]).astype(np.float32),
		step=np.asarray(trace["step"], dtype=np.int32),
		reward=np.asarray(reward, dtype=np.float32),
		success=np.asarray(bool(meta.get("success")), dtype=bool),
		outcome=np.asarray(str(meta.get("outcome", ""))),
		ready_frame=np.asarray(-1 if meta.get("ready_frame") is None else int(meta["ready_frame"]), dtype=np.int32),
	)
	return n
