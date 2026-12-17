"""Flow-matching step distillation for the SmolVLA sort policy (10 Euler steps -> 1-2).

Method (docs/vla/SMOLVLA_STEP_DISTILL_PLAN_2026-12-10.md): pointwise trajectory distillation. For an observation o and
a full flow noise z (horizon x max_action_dim), the frozen teacher integrates its 10-step Euler ODE from z exactly as
``VLAFlowMatching.sample_actions`` does. The student keeps the same velocity parameterisation and the same LeRobot
sampler, but with ``S`` steps, and is trained so that its S-step Euler output from the *same* z matches the teacher's
10-step output (``final`` loss, back-propagated through the student's own chain), plus optionally each student step
taken from the teacher's state at the student grid time matches the teacher's state one student step later
(``seg`` loss, teacher-forced; for S=1 the two losses coincide).

Only the action expert is trained (``EXPERT_MODULES``): the vision encoder, the VLM, ``state_proj`` and the End-Step
Head stay frozen, so the prefix KV cache, the end-step probabilities and the pooled prefix (the DSRL actor's features)
are bitwise those of the teacher. Teacher and student therefore share one prefix pass per observation, and one
observation is reused for ``K`` noise draws. The prefix KV cache holds only VLM keys/values (the expert's own k/v
projections are applied after the cache is read), so swapping the expert modules is enough to switch teacher/student.

A distilled checkpoint is a plain ``SmolVLAWithEndHead`` checkpoint whose ``num_steps`` is the student step count,
so ``sort_policy_server.py`` (eager, ``--cuda-graph``, ``--compile``) loads and runs it unchanged.
"""

from __future__ import annotations

import contextlib
import copy
import glob
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .models import SmolVLAWithEndHead

# Sub-modules of ``model.policy.model`` (LeRobot ``VLAFlowMatching``) that act on the action suffix only.
EXPERT_MODULES: tuple[str, ...] = (
	"vlm_with_expert.lm_expert",
	"action_in_proj",
	"action_out_proj",
	"action_time_mlp_in",
	"action_time_mlp_out",
)
DSRL_LATENT_DIMS = 6
DSRL_LATENT_BOUND = 1.5


def _get_sub(root: nn.Module, dotted: str) -> nn.Module:
	mod = root
	for part in dotted.split("."):
		mod = getattr(mod, part)
	return mod


def _set_sub(root: nn.Module, dotted: str, value: nn.Module) -> None:
	*parents, leaf = dotted.split(".")
	mod = root
	for part in parents:
		mod = getattr(mod, part)
	setattr(mod, leaf, value)


def set_num_steps(model: SmolVLAWithEndHead, num_steps: int) -> None:
	"""Set the Euler step count everywhere LeRobot and the checkpoint meta read it."""
	n = int(num_steps)
	if n < 1:
		raise ValueError(f"num_steps must be >= 1, got {n}")
	model.num_steps = n
	model.policy.config.num_steps = n
	model.policy.model.config.num_steps = n


def freeze_all_but_expert(model: SmolVLAWithEndHead) -> list[nn.Parameter]:
	"""``requires_grad`` only on the expert modules (never ``lm_head``); return the trainable parameters."""
	for p in model.parameters():
		p.requires_grad_(False)
	flow = model.policy.model
	params: list[nn.Parameter] = []
	for name in EXPERT_MODULES:
		for pname, p in _get_sub(flow, name).named_parameters():
			if "lm_head" in pname:
				continue
			p.requires_grad_(True)
			params.append(p)
	return params


class ExpertSnapshot:
	"""Frozen deep copy of the expert modules (teacher, or an EMA of the student) that can be swapped in."""

	def __init__(self, model: SmolVLAWithEndHead) -> None:
		flow = model.policy.model
		self.modules: dict[str, nn.Module] = {}
		for name in EXPERT_MODULES:
			m = copy.deepcopy(_get_sub(flow, name))
			for p in m.parameters():
				p.requires_grad_(False)
			m.eval()
			self.modules[name] = m

	@contextlib.contextmanager
	def swapped_in(self, model: SmolVLAWithEndHead) -> Iterator[None]:
		flow = model.policy.model
		saved = {name: _get_sub(flow, name) for name in EXPERT_MODULES}
		for name, m in self.modules.items():
			_set_sub(flow, name, m)
		try:
			yield
		finally:
			for name, m in saved.items():
				_set_sub(flow, name, m)

	@torch.no_grad()
	def ema_update_from(self, model: SmolVLAWithEndHead, decay: float) -> None:
		flow = model.policy.model
		for name, snap in self.modules.items():
			live = dict(_get_sub(flow, name).named_parameters())
			for pname, p in snap.named_parameters():
				p.lerp_(live[pname].detach().to(p.dtype), 1.0 - float(decay))

	def to(self, device: torch.device | str) -> ExpertSnapshot:
		for m in self.modules.values():
			m.to(device)
		return self


@dataclass
class PrefixCache:
	"""Frozen prefix pass of one observation batch: what ``sample_actions`` computes before its Euler loop."""

	pad_masks: Tensor
	kv: dict[int, dict[str, Tensor]]
	pooled: Tensor

	@property
	def batch_size(self) -> int:
		return int(self.pad_masks.shape[0])

	def repeat_interleave(self, k: int) -> PrefixCache:
		if k == 1:
			return self
		kv = {li: {n: t.repeat_interleave(k, dim=0) for n, t in d.items()} for li, d in self.kv.items()}
		return PrefixCache(self.pad_masks.repeat_interleave(k, dim=0), kv, self.pooled.repeat_interleave(k, dim=0))

	def rows(self, start: int, stop: int) -> PrefixCache:
		"""Rows ``start:stop`` (views; used to micro-batch the pairs of one step)."""
		kv = {li: {n: t[start:stop] for n, t in d.items()} for li, d in self.kv.items()}
		return PrefixCache(self.pad_masks[start:stop], kv, self.pooled[start:stop])


def _autocast(model: SmolVLAWithEndHead):
	dev = model.action_mean.device
	return torch.amp.autocast(
		"cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda" and model.eval_precision == "bf16"
	)


@torch.no_grad()
def compute_prefix_cache(model: SmolVLAWithEndHead, batch: Mapping[str, Any]) -> PrefixCache:
	"""Embed images/language/state and fill the VLM KV cache exactly as ``sample_actions`` does (no grad)."""
	from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
	from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

	flow = model.policy.model
	model_batch = model._prepare_model_batch(batch, include_action=False)
	model._captured_prefix_out = None
	model._captured_prefix_pad_masks = None
	images, img_masks = model.policy.prepare_images(model_batch)
	state = model.policy.prepare_state(model_batch)
	with _autocast(model):
		prefix_embs, prefix_pad_masks, prefix_att_masks = flow.embed_prefix(
			images,
			img_masks,
			model_batch[OBS_LANGUAGE_TOKENS],
			model_batch[OBS_LANGUAGE_ATTENTION_MASK],
			state=state,
		)
		att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
		pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
		_, kv = flow.vlm_with_expert.forward(
			attention_mask=att_2d,
			position_ids=pos_ids,
			past_key_values=None,
			inputs_embeds=[prefix_embs, None],
			use_cache=True,
			fill_kv_cache=True,
		)
	pooled = model._pool_prefix_features()
	return PrefixCache(pad_masks=prefix_pad_masks, kv=kv, pooled=pooled.detach())


def _velocity(model: SmolVLAWithEndHead, cache: PrefixCache, x: Tensor, t: float) -> Tensor:
	t_tensor = torch.tensor(t, dtype=torch.float32, device=x.device).expand(x.shape[0])
	with _autocast(model):
		return model.policy.model.denoise_step(
			x_t=x, prefix_pad_masks=cache.pad_masks, past_key_values=cache.kv, timestep=t_tensor
		)


def euler_grid(num_steps: int) -> list[float]:
	"""LeRobot's time grid: t_k = 1 + k * (-1/N), k = 0..N (Python float arithmetic, as in ``sample_actions``)."""
	dt = -1.0 / int(num_steps)
	return [1.0 + k * dt for k in range(int(num_steps))] + [0.0]


def euler_trajectory(model: SmolVLAWithEndHead, cache: PrefixCache, noise: Tensor, num_steps: int) -> list[Tensor]:
	"""States ``[x_1 = noise, x_{t_1}, ..., x_0]`` of the Euler ODE with ``num_steps`` steps (same op order as LeRobot).

	Differentiable when called with grad enabled (the student's own chain)."""
	dt = -1.0 / int(num_steps)
	x = noise
	states = [x]
	for step in range(int(num_steps)):
		t = 1.0 + step * dt
		x = x + dt * _velocity(model, cache, x, t)
		states.append(x)
	return states


@torch.no_grad()
def teacher_targets(
	model: SmolVLAWithEndHead,
	teacher: ExpertSnapshot,
	cache: PrefixCache,
	noise: Tensor,
	*,
	teacher_steps: int,
	student_steps: int,
) -> list[Tensor]:
	"""Teacher states at the student's grid: ``student_steps + 1`` tensors from t=1 (the noise) to t=0."""
	if teacher_steps % student_steps != 0:
		raise ValueError(f"teacher_steps {teacher_steps} must be a multiple of student_steps {student_steps}")
	stride = teacher_steps // student_steps
	with teacher.swapped_in(model):
		traj = euler_trajectory(model, cache, noise, teacher_steps)
	return [traj[k * stride].float() for k in range(student_steps + 1)]


def distill_loss(
	model: SmolVLAWithEndHead,
	cache: PrefixCache,
	noise: Tensor,
	targets: Sequence[Tensor],
	*,
	student_steps: int,
	action_dim: int,
	final_weight: float = 1.0,
	seg_weight: float = 1.0,
	chunk_weight: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
	"""Student loss against teacher grid states (normalised action space, MSE).

	``final``: the student's own S-step chain from ``noise`` vs the teacher's x_0 on the used ``action_dim`` dims.
	``seg``: each student step from the teacher state x_{t_k} vs the teacher state x_{t_{k+1}} (all dims for the
	intermediate states, since every dim feeds the next step; ``action_dim`` dims for the last). For S=1 both are the
	same quantity and only ``final`` is computed. ``chunk_weight``: optional (horizon,) weight on chunk positions."""
	S = int(student_steps)
	w = None if chunk_weight is None else chunk_weight.to(noise.device, torch.float32).view(1, -1, 1)

	def _mse(pred: Tensor, tgt: Tensor, dims: int | None) -> Tensor:
		err = (pred.float() - tgt) if dims is None else (pred[..., :dims].float() - tgt[..., :dims])
		err = err.square()
		if w is None:
			return err.mean()
		return (err * w).sum() / (w.sum() * err.shape[0] * err.shape[-1])

	info: dict[str, float] = {}
	total = noise.new_zeros((), dtype=torch.float32)
	if final_weight > 0 or S == 1:
		x0 = euler_trajectory(model, cache, noise, S)[-1]
		l_final = _mse(x0, targets[-1], action_dim)
		total = total + (1.0 if S == 1 else float(final_weight)) * l_final
		info["l_final"] = float(l_final.detach())
	if S > 1 and seg_weight > 0:
		dt = -1.0 / S
		l_seg = noise.new_zeros((), dtype=torch.float32)
		for k in range(S):
			x_next = targets[k] + dt * _velocity(model, cache, targets[k], 1.0 + k * dt)
			l_seg = l_seg + _mse(x_next, targets[k + 1], action_dim if k == S - 1 else None)
		l_seg = l_seg / S
		total = total + float(seg_weight) * l_seg
		info["l_seg"] = float(l_seg.detach())
	info["loss"] = float(total.detach())
	return total, info


class DistillNoiseSampler:
	"""Full flow noise (n, horizon, max_action_dim) for distillation pairs.

	A share ``dsrl_frac`` of the rows gets DSRL-style latents in dims [:6] (what ``build_request_noise`` does with
	``noise_latent``): rows drawn from ``latent_pool`` (recorded actor outputs ``w``, shape (m, horizon, 6)) when one is
	given, else ``bound * tanh(N(0, latent_sigma^2))``. The other dims always stay standard normal, as in the server."""

	def __init__(
		self,
		*,
		horizon: int,
		max_action_dim: int,
		seed: int,
		dsrl_frac: float = 0.5,
		latent_pool: np.ndarray | None = None,
		latent_sigma: float = 1.0,
		latent_bound: float = DSRL_LATENT_BOUND,
	) -> None:
		self.horizon = int(horizon)
		self.max_action_dim = int(max_action_dim)
		self.dsrl_frac = float(dsrl_frac)
		self.latent_sigma = float(latent_sigma)
		self.latent_bound = float(latent_bound)
		self.gen = torch.Generator(device="cpu").manual_seed(int(seed))
		self.pool: Tensor | None = None
		if latent_pool is not None:
			pool = torch.as_tensor(np.asarray(latent_pool, dtype=np.float32))
			if pool.ndim != 3 or pool.shape[1] != self.horizon or pool.shape[2] > self.max_action_dim:
				raise ValueError(f"latent pool shape {tuple(pool.shape)} incompatible with horizon {self.horizon}")
			self.pool = pool

	def sample(self, n: int) -> tuple[Tensor, Tensor]:
		"""Return ``(noise, is_dsrl)``: noise (n, H, D) float32 on CPU and a bool (n,) mask of DSRL-style rows."""
		noise = torch.randn((n, self.horizon, self.max_action_dim), generator=self.gen, dtype=torch.float32)
		is_dsrl = torch.rand((n,), generator=self.gen) < self.dsrl_frac
		m = int(is_dsrl.sum())
		if m:
			if self.pool is not None:
				idx = torch.randint(0, self.pool.shape[0], (m,), generator=self.gen)
				lat = self.pool[idx]
			else:
				u = torch.randn((m, self.horizon, DSRL_LATENT_DIMS), generator=self.gen) * self.latent_sigma
				lat = self.latent_bound * torch.tanh(u)
			noise[is_dsrl, :, : lat.shape[-1]] = lat
		return noise, is_dsrl


def load_latent_pool(patterns: Sequence[str], *, max_rows: int = 200_000, seed: int = 0) -> np.ndarray | None:
	"""Stack the ``w`` arrays of DSRL transition files (``dsrl.save_branch_transitions``) matching the globs."""
	files = sorted({f for pat in patterns for f in glob.glob(pat, recursive=True)})
	if not files:
		return None
	rows = []
	for f in files:
		with np.load(f, allow_pickle=False) as z:
			if "w" in z.files and z["w"].ndim == 3:
				rows.append(z["w"].astype(np.float32))
	if not rows:
		return None
	pool = np.concatenate(rows, axis=0)
	if len(pool) > max_rows:
		pool = pool[np.random.default_rng(seed).choice(len(pool), size=max_rows, replace=False)]
	return pool


@torch.no_grad()
def student_vs_teacher_errors(
	model: SmolVLAWithEndHead,
	cache: PrefixCache,
	noise: Tensor,
	teacher_x0: Tensor,
	*,
	num_steps: int,
	action_dim: int,
	snapshot: ExpertSnapshot | None = None,
) -> dict[str, Tensor]:
	"""Per-row error of the model's ``num_steps`` output vs the teacher's x_0 (normalised and in radians).

	Per row (n,): ``rmse_norm``, ``rmse_rad``, ``meanabs_rad`` and ``maxabs_rad`` over the chunk (the open-loop
	columns of SMOLVLA_LATENCY_RESULT_2026-12-09.md use mean / max |Δa|), ``first_maxabs_rad`` (first action) and
	``first10_maxabs_rad`` (first 10 chunk positions, roughly what runs before the next replan)."""
	ctx = snapshot.swapped_in(model) if snapshot is not None else contextlib.nullcontext()
	with ctx:
		x0 = euler_trajectory(model, cache, noise, num_steps)[-1].float()
	d_norm = x0[..., :action_dim] - teacher_x0[..., :action_dim]
	d_rad = model._unnormalize_action(x0[..., :action_dim]) - model._unnormalize_action(teacher_x0[..., :action_dim])
	a = d_rad.abs()
	return {
		"rmse_norm": d_norm.square().mean(dim=(1, 2)).sqrt(),
		"rmse_rad": d_rad.square().mean(dim=(1, 2)).sqrt(),
		"meanabs_rad": a.mean(dim=(1, 2)),
		"maxabs_rad": a.amax(dim=(1, 2)),
		"first_maxabs_rad": a[:, 0].amax(dim=-1),
		"first10_maxabs_rad": a[:, :10].amax(dim=(1, 2)),
	}


def save_student_checkpoint(
	model: SmolVLAWithEndHead,
	out_dir: str | Path,
	*,
	student_steps: int,
	snapshot: ExpertSnapshot | None = None,
	extra_meta: Mapping[str, Any] | None = None,
) -> Path:
	"""Save a plain SmolVLAWithEndHead checkpoint with ``num_steps = student_steps`` (EMA weights if given)."""
	prev = model.num_steps
	set_num_steps(model, student_steps)
	ctx = snapshot.swapped_in(model) if snapshot is not None else contextlib.nullcontext()
	try:
		with ctx:
			return model.save_checkpoint(out_dir, extra_meta=extra_meta)
	finally:
		set_num_steps(model, prev)


def gradient_check_prefix_frozen(model: SmolVLAWithEndHead) -> list[str]:
	"""Names of trainable parameters outside the expert modules (must be empty)."""
	flow_prefix = "policy.model."
	allowed = tuple(flow_prefix + n + "." for n in EXPERT_MODULES)
	return [n for n, p in model.named_parameters() if p.requires_grad and not n.startswith(allowed)]


def l2_param_drift(model: SmolVLAWithEndHead, reference: ExpertSnapshot) -> float:
	"""Relative L2 distance of the live expert parameters from a snapshot (how far the student moved)."""
	num = 0.0
	den = 0.0
	flow = model.policy.model
	for name, snap in reference.modules.items():
		live = dict(_get_sub(flow, name).named_parameters())
		for pname, p in snap.named_parameters():
			num += float((live[pname].detach().float() - p.float()).square().sum())
			den += float(p.float().square().sum())
	return float(np.sqrt(num / max(den, 1e-12)))


__all__ = [
	"EXPERT_MODULES",
	"DistillNoiseSampler",
	"ExpertSnapshot",
	"PrefixCache",
	"compute_prefix_cache",
	"distill_loss",
	"euler_grid",
	"euler_trajectory",
	"freeze_all_but_expert",
	"gradient_check_prefix_frozen",
	"l2_param_drift",
	"load_latent_pool",
	"save_student_checkpoint",
	"set_num_steps",
	"student_vs_teacher_errors",
	"teacher_targets",
]
