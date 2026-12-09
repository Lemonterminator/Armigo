"""GRPO (group-relative policy optimisation) for the grasp-only ACT policy: the pure logic.

Nothing here talks to a simulator, a socket or a GPU; the learner process (``vla/grpo_server.py``) and the driver
(``scripts/vla/grpo_act_grasp.py``) are thin shells around these functions. The numpy half (noise basis, reward,
advantages, group filtering, the decision store) imports in the simulator venv, which has no torch; the torch half
(log-prob, KL, loss) imports torch inside each function.

The stochastic policy
---------------------
ACT is deterministic at inference (latent z = 0). One *decision* is one chunk query. Its mean chunk ``mu`` (H x D,
normalised action space) is perturbed by smooth, temporally correlated noise::

	executed = mu + B @ eps,        eps ~ N(0, diag(sigma^2)),    B: (H x K) temporal basis, eps: (D x K)

``B`` holds a constant, a linear ramp and one or two sinusoids stretched over the *planned executed length* of that
chunk, so the noise is a slowly varying offset of the joint targets (i.i.d. per-step noise would be filtered out by
the arm controller). The planned length is ``min(replan interval, predicted end step)``, a deterministic function of
the observation (the end head), known when the chunk is sampled; stretching the basis over it keeps the projection
below well conditioned for every length (a basis fixed to 50 steps is nearly rank deficient on a 10-step window).
``sigma`` is a learnable (D x K) log-std. The end/done head is NOT stochastic in v1.

The log-density of a decision
-----------------------------
The ratio PPO needs is ``p_new(a) / p_old(a)`` for the action ``a`` that was *executed*. Only the first ``n`` steps of
a chunk are executed (replan interval < horizon), so ``a = mu[:n] + B[:n] @ eps``. Write ``P = pinv(B[:n])`` (K x n).
The policy is defined on the coefficient vector ``c = P a`` (K per joint)::

	c ~ N(P mu, sigma^2)      and the part of mu outside span(B[:n]) is executed deterministically.

Because ``P B = I`` (``n >= K`` rows, full column rank) the old coefficient noise is ``eps_old = c - P mu_old`` and,
for the same executed action, ``eps_new = c - P mu_new = eps_old + P (mu_old - mu_new)``. So::

	logp(a | params) = log N(eps_new; 0, sigma^2)        with   eps_new = eps_old + P (mu_old - mu_new)

and it covers exactly the executed steps (columns of ``P`` outside ``[first, first + n)`` are zero). The gradient
reaches ``mu`` only through its projection on the basis; the orthogonal remainder is unconstrained by the likelihood
(held by the KL anchor, which uses the same projection, and by ``residual_anchor``, which sees the part of mu
the basis cannot represent). With ``eps`` alone the log-density would not depend on
``mu`` at all, which is why ``mu_old`` is stored with every decision.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

LOG_2PI = math.log(2.0 * math.pi)

# --------------------------------------------------------------------------------------------------------------
# Noise basis
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseConfig:
	"""Shape of the smooth chunk noise. ``length``: cap on the planned executed length (the replan interval). For a
	chunk planned to run ``n`` steps the basis runs over ``u = i / (n - 1)`` in [0, 1] and is held at its end value
	beyond ``n`` (steps past the plan only run if the plan is overridden)."""

	horizon: int = 100
	length: int = 50
	k: int = 4
	sigma_init: float = 0.05  # normalised action units (ACT's action std is 0.4-0.9 rad per joint)
	sigma_min: float = 0.01
	sigma_max: float = 0.5
	min_steps: int = 8  # decisions that executed fewer steps carry no policy-gradient signal (rank / noise)
	max_amp: float = 6.0  # ... nor do those whose projection amplifies mu errors more than this (see projection_amp)


@dataclass
class LearnerConfig:
	"""Every knob of the learner process (``vla/grpo_server.py``); the driver forwards them as CLI flags, so this lives
	in the numpy half (the simulator venv imports it)."""

	precision: str = "fp32"  # forward precision of rollouts and update: fp32 | tf32 | bf16 autocast
	noise_k: int = 4
	noise_length: int = 50  # nominal executed horizon = the replan interval of the rollouts
	sigma_init: float = 0.05
	sigma_min: float = 0.01
	sigma_max: float = 0.5
	clip: float = 0.2
	kl_coef: float = 0.02  # fixed beta, used only when kl_target <= 0
	# Adaptive KL anchor (r2): beta starts at kl_coef_init and, after every update, doubles when the mean KL to the
	# reference exceeds 1.5 x kl_target and halves when it is below kl_target / 1.5 (kl_target 0 = fixed kl_coef).
	kl_target: float = 0.5
	kl_coef_init: float = 0.5
	# Early stop inside an update: stop optimising once the running mean approx_kl_old over the minibatches done so far
	# exceeds this (0 = off).
	kl_stop: float = 0.03
	measure_post_update_kl: bool = False  # recompute projected KL(new || sampler) after the final optimizer step
	ent_coef: float = 0.0
	end_kl_coef: float = (
		20.0  # KL(end_ref || end_new) on trained decisions: the frozen end head reads the trained encoder
	)
	resid_coef: float = 1.0  # L2 anchor on the part of mu the noise basis cannot represent (executed rows)
	epochs: int = 2
	minibatch: int = 16
	lr: float = 5e-6  # transformer, projections
	backbone_lr: float = 1e-6  # ResNet
	logstd_lr: float = 1e-3
	weight_decay: float = 0.0
	grad_clip: float = 1.0
	min_group_std: float = 1e-6  # a group is informative when the std of its `lifted` outcomes exceeds this
	# r3: a group whose `lifted` outcomes do not vary is still informative when its shaped rewards vary by more than
	# this (an all-lifted group with a spread of jaw-centring errors). 0 = off (r1 / r2 behaviour).
	shaped_min_std: float = 0.0
	adv_std_floor: float = 0.1  # advantage = (r - mean) / max(std, floor)
	batch_window_ms: float = 0.0  # micro-batching: how long to wait for more concurrent /predict requests
	max_batch: int = 8
	pin_memory: bool = True
	seed: int = 0
	# RL round 2026-11-30: "grpo" (group-relative advantages, informative groups only) or "ppo" (value head on the
	# detached pooled encoder features + elapsed steps, GAE over a grasp's chunk decisions, batch-normalised advantages)
	algo: str = "grpo"
	gamma: float = 1.0
	gae_lambda: float = 0.95
	seed_value_init: bool = False  # isolate value weights under the configured seed for paired PPO runs
	value_lr: float = 1e-3
	value_hidden: int = 256
	value_epochs: int = 20
	value_warmup_epochs: int = 60  # first update: fit the value head on Monte Carlo returns before computing GAE
	value_minibatch: int = 64


KL_BETA_MIN, KL_BETA_MAX = 1e-3, 100.0
KL_BAND = 1.5


def adapt_kl_coef(
	beta: float,
	kl_ref: float,
	target: float,
	*,
	band: float = KL_BAND,
	lo: float = KL_BETA_MIN,
	hi: float = KL_BETA_MAX,
) -> float:
	"""Adaptive KL coefficient: x2 when ``kl_ref > band * target``, /2 when ``kl_ref < target / band``, else unchanged,
	clamped to ``[lo, hi]``. ``target <= 0`` is the fixed-beta mode (``beta`` is returned unchanged); a non-finite
	``kl_ref`` leaves beta alone too."""
	if target <= 0.0 or not math.isfinite(kl_ref):
		return beta
	if kl_ref > band * target:
		beta *= 2.0
	elif kl_ref < target / band:
		beta *= 0.5
	return float(min(max(beta, lo), hi))


class KLEarlyStop:
	"""Running mean of the per-minibatch ``approx_kl_old`` of one update. :meth:`update` returns True once the mean over
	the minibatches seen so far exceeds ``limit`` (``limit <= 0`` never stops). The caller always runs at least one
	minibatch because the check comes after it."""

	def __init__(self, limit: float) -> None:
		self.limit, self.n, self.total = float(limit), 0, 0.0

	@property
	def mean(self) -> float:
		return self.total / self.n if self.n else 0.0

	def update(self, approx_kl_old: float) -> bool:
		self.n += 1
		self.total += float(approx_kl_old)
		return self.limit > 0.0 and self.mean > self.limit


def summarize_abs(values: np.ndarray) -> dict[str, float]:
	"""RMS and 95th percentile of ``|values|`` (empty -> zeros)."""
	a = np.abs(np.asarray(values, dtype=np.float64)).reshape(-1)
	if a.size == 0:
		return {"rms": 0.0, "p95": 0.0}
	return {"rms": float(np.sqrt(np.mean(a * a))), "p95": float(np.percentile(a, 95.0))}


def noise_basis(horizon: int, length: int, k: int) -> np.ndarray:
	"""``(horizon, k)`` basis: constant, centred linear ramp, cos(2 pi u), sin(2 pi u) (the first ``k`` of them)."""
	if not 1 <= k <= 4:
		raise ValueError(f"k must be in 1..4, got {k}")
	if length < 2:
		raise ValueError("length must be >= 2")
	u = np.minimum(np.arange(horizon), length - 1) / (length - 1)
	cols = [np.ones_like(u), 2.0 * u - 1.0, np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)]
	return np.stack(cols[:k], axis=1).astype(np.float64)


def plan_length(k_hat: int, horizon: int, cap: int, min_length: int = 2) -> int:
	"""Planned executed length of a chunk: it runs to the replan interval ``cap`` or to the predicted end step
	``k_hat`` (0 < k_hat <= horizon) if that comes first; ``k_hat`` 0 / ``horizon + 1`` mean no usable end."""
	n = cap if not 0 < k_hat <= horizon else min(cap, k_hat)
	return max(int(n), min_length)


def projection_amp(proj: np.ndarray) -> float:
	"""Largest absolute row sum of ``P``: how much a unit error of ``mu`` on every executed step can move one
	coefficient (1 for the mean over the executed rows; large when the executed window barely sees the basis)."""
	return float(np.abs(proj).sum(axis=1).max())


def executed_projection(basis: np.ndarray, first: int, n: int) -> np.ndarray | None:
	"""``(K, H)`` projection ``P`` padded with zeros outside the executed rows ``[first, first + n)``: ``P @ x`` is the
	least-squares basis coefficient of the executed part of ``x``. None when the executed rows do not determine all K
	coefficients (``n`` too small / rank deficient)."""
	horizon, k = basis.shape
	if first < 0 or n < 1 or first + n > horizon:
		raise ValueError(f"executed rows [{first}, {first + n}) outside the chunk of {horizon}")
	rows = basis[first : first + n]
	if n < k or np.linalg.matrix_rank(rows) < k:
		return None
	p = np.zeros((k, horizon), dtype=np.float64)
	p[:, first : first + n] = np.linalg.pinv(rows)
	return p


# --------------------------------------------------------------------------------------------------------------
# Reward, advantages, group filtering (numpy)
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardConfig:
	"""Primary reward = lifted (1/0). Shaping weights are penalties subtracted from the reward and default to 0
	(off): in the student path ``grasp_retries`` is always 0 and "collision" never occurs, and a ``BRICK_LOST`` penalty
	would punish the *better* failure (clamped, then dropped) relative to ``no_clamp``."""

	lift: float = 1.0
	retry_penalty: float = 0.0  # per grasp retry (grasp_retries)
	max_retries_counted: int = 2
	lost_penalty: float = 0.0  # the brick dropped (BRICK_LOST)
	collision_penalty: float = 0.0  # a collision abort / error (any code containing "collision")
	# r3 centring shaping: a lifted episode loses ``center_coef * clip((offset - deadband) / (full - deadband), 0, 1)``,
	# ``offset`` = effective horizontal TCP -> brick-centre offset (mm) at the first closing frame (agent/grasp_probe.py).
	# The scripted grasp is within 2 mm; ACT's 3-10 mm is what PhysX's rigid contacts punish. 0 = off.
	center_coef: float = 0.0
	center_deadband_mm: float = 2.0
	center_full_mm: float = 8.0
	# Failures that are not the policy's doing: perception (BRICK_NOT_FOUND) and infrastructure (``infra:`` codes the
	# driver gives learner / HTTP errors). The episode is dropped from its group. Any other crash is a failure (0).
	invalid_errors: tuple[str, ...] = ("BRICK_NOT_FOUND",)
	invalid_prefixes: tuple[str, ...] = ("infra:",)


def center_penalty(result: dict[str, Any], cfg: RewardConfig) -> float:
	"""``cfg.center_coef`` times the normalised centring error of ``result['centering']`` (0 when off, when the
	probe is missing or when the gripper never closed)."""
	cen = result.get("centering") or {}
	if cfg.center_coef <= 0.0 or not cen.get("closed"):
		return 0.0
	span = max(cfg.center_full_mm - cfg.center_deadband_mm, 1e-6)
	# eff_offset_mm: across-axis offset + the along-axis part beyond 6 mm (agent/grasp_probe.py); older results: the total
	x = (float(cen.get("eff_offset_mm", cen["offset_mm"])) - cfg.center_deadband_mm) / span
	return cfg.center_coef * min(max(x, 0.0), 1.0)


@dataclass(frozen=True)
class HandoffRewardConfig:
	"""RL round 2026-11-30 (docs/vla/ACT_GRASP_RL_PPO_PLAN_2026-11-30.md). Success = the handoff-v1 stable hand-off
	(``result['stable']``): ``exp(-k T) - centring`` with ``k = ln(1 / decay_at) / decay_frames`` (0.75 at r1's median
	144 frames), ``T`` = frames from the grasp start to the hand-off. Failures graded by recoverability: clean 0, tipped
	(tilt > ``tip_deg``) or pushed (moved > ``push_mm`` from its pre-grasp place) ``-tipped_penalty``, false hold (no
	error code and no stable hand-off, or a hand-off of a brick that is not held: no retry would be triggered)
	``-false_hold_penalty``. Perception / infrastructure failures are invalid (dropped)."""

	decay_frames: float = 144.0
	decay_at: float = 0.75
	center_coef: float = 0.2
	center_deadband_mm: float = 2.0
	center_full_mm: float = 8.0
	tip_deg: float = 10.0
	push_mm: float = 20.0
	tipped_penalty: float = 0.3
	false_hold_penalty: float = 0.5
	invalid_errors: tuple[str, ...] = ("BRICK_NOT_FOUND",)
	invalid_prefixes: tuple[str, ...] = ("infra:",)

	@property
	def k(self) -> float:
		return math.log(1.0 / self.decay_at) / self.decay_frames


def handoff_reward(result: dict[str, Any], cfg: HandoffRewardConfig) -> tuple[float, dict[str, float], bool]:
	"""``(reward, terms, valid)`` of a hand-off rollout result (``GraspPrefix.rollout_handoff``)."""
	code = str(result.get("aborted") or result.get("error") or "")
	valid = not (code in cfg.invalid_errors or code.startswith(cfg.invalid_prefixes))
	terms = {"time": 0.0, "center": 0.0, "tipped": 0.0, "false_hold": 0.0}
	if result.get("stable"):
		t = float(result.get("handoff_frames") or 0.0)
		terms["time"] = math.exp(-cfg.k * t)
		terms["center"] = -center_penalty(
			result,
			RewardConfig(
				center_coef=cfg.center_coef,
				center_deadband_mm=cfg.center_deadband_mm,
				center_full_mm=cfg.center_full_mm,
			),
		)
	elif result.get("false_held") or not code:
		terms["false_hold"] = -cfg.false_hold_penalty
	elif float(result.get("tilt_deg") or 0.0) > cfg.tip_deg or float(result.get("moved_mm") or 0.0) > cfg.push_mm:
		terms["tipped"] = -cfg.tipped_penalty
	return float(sum(terms.values())), terms, valid


def episode_reward(result: dict[str, Any], cfg: RewardConfig = RewardConfig()) -> tuple[float, dict[str, float], bool]:
	"""``(reward, terms, valid)`` of a ``grasp_trial`` result. ``terms`` are the logged contributions."""
	if isinstance(cfg, HandoffRewardConfig):
		return handoff_reward(result, cfg)
	code = str(result.get("aborted") or result.get("error") or "")
	valid = not (code in cfg.invalid_errors or code.startswith(cfg.invalid_prefixes))
	lifted = bool(result.get("lifted"))
	retries = min(int(result.get("grasp_retries") or 0), cfg.max_retries_counted)
	terms = {
		"lift": cfg.lift if lifted else 0.0,
		"retry": -cfg.retry_penalty * retries,
		"lost": -cfg.lost_penalty if (not lifted and "BRICK_LOST" in code) else 0.0,
		"collision": -cfg.collision_penalty if (not lifted and "collision" in code) else 0.0,
		"center": -center_penalty(result, cfg) if lifted else 0.0,
	}
	return float(sum(terms.values())), terms, valid


_INFRA_MESSAGES = ("HTTP ", "server error HTTP", "invalid JSON from", "RemoteChunkPredictor is closed")


def is_infra_error(exc: BaseException | None) -> bool:
	"""True when ``exc`` (or its cause chain) is a learner / HTTP failure rather than a sim or policy failure: a
	``RuntimeError`` from ``RemoteChunkPredictor`` (its messages), or a connection / HTTP-protocol error."""
	import http.client

	seen: set[int] = set()
	while exc is not None and id(exc) not in seen:
		seen.add(id(exc))
		if isinstance(exc, (ConnectionError, TimeoutError, http.client.HTTPException)):
			return True
		if isinstance(exc, RuntimeError) and str(exc).startswith(_INFRA_MESSAGES):
			return True
		exc = exc.__cause__ or exc.__context__
	return False


def group_advantages(rewards: Sequence[float], std_floor: float = 0.1) -> np.ndarray:
	"""``(r - mean) / max(std, std_floor)`` over one group (population std). The floor keeps a tiny reward gap (a
	shaping term) from being blown up to a unit-variance advantage."""
	r = np.asarray(rewards, dtype=np.float64)
	return (r - r.mean()) / max(float(r.std()), std_floor)


def is_informative(
	outcomes: Sequence[float],
	min_std: float = 1e-6,
	min_size: int = 2,
	rewards: Sequence[float] | None = None,
	shaped_min_std: float = 0.0,
) -> bool:
	"""A group whose ``lifted`` outcomes do not vary has no signal. Callers pass the outcomes (1/0), not the shaped
	reward: a shaping gap alone must not make an all-fail group count as informative. The one exception (r3,
	``shaped_min_std`` > 0 and ``rewards`` given): an all-lifted group is informative when its rewards (lifted minus the
	centring penalty) spread by more than ``shaped_min_std``."""
	r = np.asarray(outcomes, dtype=np.float64)
	if len(r) < min_size:
		return False
	if float(r.std()) > min_std:
		return True
	if shaped_min_std > 0.0 and rewards is not None and bool(np.all(r > 0.5)):
		return float(np.asarray(rewards, dtype=np.float64).std()) > shaped_min_std
	return False


@dataclass
class EpisodeRecord:
	episode_id: int
	group_id: int
	reward: float
	valid: bool = True
	lifted: bool = False
	n_decisions: int = 0


@dataclass
class BatchPlan:
	"""Which episodes train, with which advantage, and why the others do not."""

	advantage: dict[int, float] = field(default_factory=dict)  # episode_id -> advantage (informative groups only)
	groups_total: int = 0
	groups_informative: int = 0
	groups_zero_variance: int = 0
	groups_too_small: int = 0  # fewer than 2 valid episodes
	episodes_invalid: int = 0

	def stats(self) -> dict[str, float]:
		a = np.abs(np.fromiter(self.advantage.values(), dtype=np.float64)) if self.advantage else np.zeros(1)
		return {
			"groups_total": self.groups_total,
			"groups_informative": self.groups_informative,
			"groups_zero_variance": self.groups_zero_variance,
			"groups_too_small": self.groups_too_small,
			"informative_frac": self.groups_informative / max(1, self.groups_total),
			"episodes_invalid": self.episodes_invalid,
			"mean_abs_adv": float(a.mean()),
		}


def plan_batch(
	episodes: Iterable[EpisodeRecord],
	*,
	min_std: float = 1e-6,
	adv_std_floor: float = 0.1,
	shaped_min_std: float = 0.0,
) -> BatchPlan:
	"""Group the finished episodes by ``group_id``, drop invalid episodes and groups whose ``lifted`` outcomes do not
	vary, and give every remaining episode its group-relative advantage (std floored at ``adv_std_floor``)."""
	by_group: dict[int, list[EpisodeRecord]] = defaultdict(list)
	plan = BatchPlan()
	for ep in episodes:
		if not ep.valid:
			plan.episodes_invalid += 1
			by_group.setdefault(ep.group_id, [])
			continue
		by_group[ep.group_id].append(ep)
	plan.groups_total = len(by_group)
	for eps in by_group.values():
		rewards = [e.reward for e in eps]
		if len(eps) < 2:
			plan.groups_too_small += 1
		elif not is_informative(
			[float(e.lifted) for e in eps], min_std, rewards=rewards, shaped_min_std=shaped_min_std
		):
			plan.groups_zero_variance += 1
		else:
			plan.groups_informative += 1
			for e, a in zip(eps, group_advantages(rewards, adv_std_floor), strict=True):
				plan.advantage[e.episode_id] = float(a)
	return plan


def gae(values: Sequence[float], reward: float, gamma: float = 1.0, lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
	"""``(advantages, returns)`` of one episode's decisions in execution order: the terminal ``reward`` arrives after
	the last decision, every earlier step has reward 0, the value after the last decision is 0 (episode over)."""
	v = np.asarray(values, dtype=np.float64)
	n = len(v)
	adv = np.zeros(n)
	last = 0.0
	for t in range(n - 1, -1, -1):
		nxt = 0.0 if t == n - 1 else v[t + 1]
		r = reward if t == n - 1 else 0.0
		delta = r + gamma * nxt - v[t]
		last = delta + gamma * lam * last
		adv[t] = last
	return adv, adv + v


def normalise_advantages(adv: np.ndarray, std_floor: float = 0.1) -> np.ndarray:
	"""Batch normalisation of PPO advantages: ``(a - mean) / max(std, floor)``."""
	a = np.asarray(adv, dtype=np.float64)
	if a.size == 0:
		return a
	return (a - a.mean()) / max(float(a.std()), std_floor)


# --------------------------------------------------------------------------------------------------------------
# Decisions and the store that keeps them between predict and update
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Decision:
	"""One served prediction: the (preprocessed) model inputs and the sample, kept in RAM."""

	episode_id: int
	prediction_id: int
	images: tuple[np.ndarray, ...]  # uint8 CHW per student camera
	state: np.ndarray
	prior: np.ndarray | None
	length: int  # planned executed length the noise basis was stretched over
	eps: np.ndarray  # (D, K) sampled coefficient noise
	mu_old: np.ndarray  # (H, D) mean chunk the sample was drawn around (normalised)
	logp_old: float  # over all K x D coefficients, at the sampling sigma
	first: int = 0  # executed rows [first, first + n); set by finish_episode
	n: int = 0
	feat: np.ndarray | None = None  # pooled encoder features at sampling time (PPO value input)


class DecisionStore:
	"""Thread-safe ``(episode_id, prediction_id) -> Decision`` buffer.

	``put`` is called by every served ``/predict``. The client may have requested predictions it then cancelled or
	discarded (async prefetch, a stop step reached first), so those stay *pending* until the client reports, in
	``finish_episode``, which prediction ids were applied and how many steps of each ran. Only applied predictions
	with executed steps become training decisions; everything else of that episode is freed."""

	def __init__(self) -> None:
		self._lock = threading.Lock()
		self._pending: dict[int, dict[int, Decision]] = defaultdict(dict)
		self.discarded = 0  # predictions served but never applied
		self.unknown = 0  # applied ids the learner has no record of

	def put(self, d: Decision) -> None:
		with self._lock:
			self._pending[d.episode_id][d.prediction_id] = d

	def finish_episode(self, episode_id: int, applied: Iterable[Sequence[int]]) -> list[Decision]:
		"""``applied``: ``(prediction_id, first_step, n_steps)`` per applied prediction, in execution order."""
		with self._lock:
			served = self._pending.pop(episode_id, {})
		out: list[Decision] = []
		used: set[int] = set()
		for pid, first, n in applied:
			d = served.get(int(pid))
			if d is None:
				self.unknown += 1
				continue
			if int(n) <= 0 or int(pid) in used:
				continue
			used.add(int(pid))
			d.first, d.n = int(first), int(n)
			out.append(d)
		self.discarded += len(served) - len(used)
		return out

	def drop_all(self) -> int:
		with self._lock:
			n = sum(len(v) for v in self._pending.values())
			self._pending.clear()
		return n

	def pending(self) -> int:
		with self._lock:
			return sum(len(v) for v in self._pending.values())


# --------------------------------------------------------------------------------------------------------------
# torch half: sampling, log-prob, KL, loss
# --------------------------------------------------------------------------------------------------------------


def gaussian_logp(eps, log_std):
	"""Exact log N(eps; 0, exp(log_std)^2) summed over the trailing ``(D, K)`` dims. ``eps``: (..., D, K)."""
	z = eps / log_std.exp()
	return (-0.5 * z * z - log_std - 0.5 * LOG_2PI).sum(dim=(-2, -1))


def sample_eps(log_std, batch: int, generator=None):
	"""``(batch, D, K)`` draws of eps ~ N(0, sigma^2) (no gradient)."""
	import torch

	sigma = log_std.detach().exp()
	z = torch.randn((batch, *sigma.shape), generator=generator, device=sigma.device, dtype=sigma.dtype)
	return z * sigma


def noise_to_actions(basis, eps):
	"""``(B, H, D)`` noise ``B @ eps``: ``basis`` (H, K) or per decision (B, H, K), ``eps`` (batch, D, K)."""
	import torch

	return torch.einsum("bhk,bdk->bhd" if basis.ndim == 3 else "hk,bdk->bhd", basis, eps)


def reproject_eps(eps_old, mu_old, mu_new, proj):
	"""eps that reproduces the executed action under the new mean: ``eps_old + P (mu_old - mu_new)``.
	``proj`` (batch, K, H) zero outside each decision's executed rows."""
	import torch

	return eps_old + torch.einsum("bkh,bhd->bdk", proj, mu_old - mu_new)


def analytic_kl(delta_coef, log_std, log_std_ref):
	"""KL(N(m + delta, sigma^2) || N(m, sigma_ref^2)) per decision, summed over (D, K), closed form.
	``delta_coef``: (batch, D, K) = P (mu_new - mu_ref); with equal sigma it is ``0.5 * sum(delta^2) / sigma^2``."""
	var_ref = (2.0 * log_std_ref).exp()
	per = log_std_ref - log_std + ((2.0 * log_std).exp() + delta_coef.pow(2)) / (2.0 * var_ref) - 0.5
	return per.sum(dim=(-2, -1))


def delta_mu_rad(proj, mu_new, mu_ref, action_std):
	"""Unnormalised ``P (mu_new - mu_ref)`` in rad, ``(batch, D, K)``: the coefficient-space move of the mean on the
	trained decisions (``action_std`` (D,) turns normalised units into rad). No gradient."""
	import torch

	with torch.no_grad():
		d = torch.einsum("bkh,bhd->bdk", proj, mu_new - mu_ref)
		return d * action_std.to(device=d.device, dtype=d.dtype).view(1, -1, 1)


def end_flip_stats(end_logp_new, end_logp_ref):
	"""Drift of the end head's argmax class vs the reference. Classes are ``0`` (ended immediately) ``1..H`` (end step)
	and ``H + 1`` (no end in this chunk); ``0`` and ``H + 1`` are the "no usable end" classes (``plan_length``).
	Returns the mean ``|argmax_new - argmax_ref|`` and the shares of decisions that flipped into / out of the
	no-end classes (and either)."""
	new, ref = end_logp_new.detach().argmax(-1), end_logp_ref.detach().argmax(-1)
	last = end_logp_new.shape[-1] - 1
	no_new, no_ref = (new == 0) | (new == last), (ref == 0) | (ref == last)
	return {
		"end_abs_dargmax": (new - ref).abs().float().mean(),
		"end_noend_flip": (no_new != no_ref).float().mean(),
		"end_flip_into_noend": (no_new & ~no_ref).float().mean(),
		"end_flip_out_of_noend": (~no_new & no_ref).float().mean(),
	}


def gaussian_entropy(log_std):
	"""Entropy of one decision's coefficient noise (nats), a function of sigma only."""
	return (log_std + 0.5 * (1.0 + LOG_2PI)).sum()


def ppo_clip_loss(logp_new, logp_old, adv, clip: float):
	"""Per-decision PPO surrogate ``-min(r A, clip(r, 1-c, 1+c) A)`` and the diagnostics: ratio, clipped fraction."""
	import torch

	log_ratio = logp_new - logp_old
	ratio = log_ratio.exp()
	surr = torch.minimum(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv)
	clipped = ((ratio > 1.0 + clip) & (adv > 0)) | ((ratio < 1.0 - clip) & (adv < 0))
	return -surr, {
		"ratio_mean": ratio.detach().mean(),
		"clip_frac": clipped.float().mean(),
		"abs_log_ratio": log_ratio.detach().abs().mean(),
		"approx_kl_old": (-(log_ratio.detach())).mean(),  # E_old[log p_old - log p_new]
	}


def end_head_kl(end_logp_ref, end_logp_new):
	"""KL(end_ref || end_new) per decision for the softmax end-step distribution (H + 2 classes); inputs are
	log-probabilities ``(batch, C)``."""
	return (end_logp_ref.exp() * (end_logp_ref - end_logp_new)).sum(dim=-1)


def residual_anchor(mu_new, mu_ref, basis, proj, row_mask, log_std):
	"""Per decision: the part of ``mu_new - mu_ref`` the noise basis cannot represent, ``(I - B P) delta``, over the
	executed rows. The ratio, clip and KL only see ``P delta``; this holds the rest. Normalised by the noise scale of
	each joint (RMS of sigma over K) and averaged over the executed rows::

		anchor = mean_rows sum_d  r[h, d]^2 / (2 sigma_d^2)

	``basis`` (batch, H, K), ``proj`` (batch, K, H), ``row_mask`` (batch, H): 1 on the executed rows."""
	import torch

	delta = mu_new - mu_ref
	rep = torch.einsum("bhk,bkd->bhd", basis, torch.einsum("bkh,bhd->bkd", proj, delta))  # B (P delta)
	r = (delta - rep) * row_mask.unsqueeze(-1)
	var_d = (2.0 * log_std).exp().mean(dim=-1)  # (D,)
	per_row = (r.pow(2) / (2.0 * var_d)).sum(dim=-1)  # (batch, H)
	return per_row.sum(dim=-1) / row_mask.sum(dim=-1).clamp_min(1.0)


def grpo_loss(
	*, eps_old, mu_old, mu_new, mu_ref, proj, logp_old, adv, log_std, log_std_ref, clip, kl_coef, ent_coef=0.0,
	basis=None, row_mask=None, resid_coef=0.0, end_logp_new=None, end_logp_ref=None, end_kl_coef=0.0,
):  # fmt: skip
	"""Mean over decisions of ``PPO-clip + kl_coef * KL(new || ref) + resid_coef * residual anchor
	+ end_kl_coef * KL(end_ref || end_new) - ent_coef * entropy``; returns ``(loss, stats)``.

	All of ``mu_*`` are ``(batch, H, D)`` in normalised action space; ``mu_new`` carries the gradient. The residual
	anchor needs ``basis`` (batch, H, K) and ``row_mask`` (batch, H); the end anchor needs both end log-probs."""
	eps_new = reproject_eps(eps_old, mu_old, mu_new, proj)
	logp_new = gaussian_logp(eps_new, log_std)
	pg, stats = ppo_clip_loss(logp_new, logp_old, adv, clip)
	import torch

	delta = torch.einsum("bkh,bhd->bdk", proj, mu_new - mu_ref)
	kl = analytic_kl(delta, log_std, log_std_ref)
	ent = gaussian_entropy(log_std)
	per = pg + kl_coef * kl
	stats.update(pg_loss=pg.detach().mean(), kl_ref=kl.detach().mean(), entropy=ent.detach())
	if basis is not None and row_mask is not None:
		resid = residual_anchor(mu_new, mu_ref, basis, proj, row_mask, log_std.detach())
		per = per + resid_coef * resid
		stats["resid_anchor"] = resid.detach().mean()
	if end_logp_new is not None and end_logp_ref is not None:
		end_kl = end_head_kl(end_logp_ref, end_logp_new)
		per = per + end_kl_coef * end_kl
		stats["end_kl"] = end_kl.detach().mean()
		stats["end_agree"] = (end_logp_new.argmax(-1) == end_logp_ref.argmax(-1)).float().mean().detach()
		stats.update(end_flip_stats(end_logp_new, end_logp_ref))
	loss = per.mean() - ent_coef * ent
	return loss, stats
