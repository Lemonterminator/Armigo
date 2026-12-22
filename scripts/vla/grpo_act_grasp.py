"""GRPO fine-tuning of the grasp-only ACT policy in MuJoCo (driver; main sim venv).

Orchestrates rollouts; the learner process (LeRobot venv, ``vla/grpo_server.py``) is the policy server and the
trainer. One iteration:

1. Draw case seeds (fresh seeds from ``--seed0`` up, plus an oversampling pool of seeds that were mixed or all-failed
   before). Each seed is a *group* of ``--group-size`` rollouts of the same initial scene. A sim worker takes a whole
   group: it runs the perception prefix (prepare / localise / recalibrate, 60-68 % of an episode) once, snapshots the
   twin (``agent/act_grasp.py::GraspPrefix``) and runs the G grasps from that snapshot against the learner
   (``/predict`` with ``episode_id``: sampled chunks). ``--no-prefix-share`` runs every episode from scratch;
   ``--group-split k`` spreads a group over k workers (k prefixes) to keep all workers busy.
2. Every finished episode is reported to the learner (``/rollout_done``): its reward and which predictions the client
   applied and for how many steps. Dynamic sampling: keep groups in flight (up to the worker count, as many as are
   expected to still be needed) until ``--groups-per-iter`` of them are informative (the ``lifted`` outcomes vary) or
   ``--max-attempts-factor x groups-per-iter`` groups were tried.
3. ``/update``: group-relative advantages, PPO-clip + analytic KL to the starting checkpoint + the end-head and
   residual anchors, a few epochs.
4. ``/save`` every ``--save-every`` iterations (train.py checkpoint format; the G0 eval loads it unchanged).

Infrastructure crashes (learner / HTTP errors) are counted and abort the run when they exceed ``--infra-abort-frac``
of an iteration's episodes; other crashes count as failures (lifted = 0); ``BRICK_NOT_FOUND`` (perception) is dropped.
Rollouts are synchronous (an async prefetch would serve predictions that are never applied and mis-align the basis).

Adaptive KL (``--kl-target``, default 0.5; 0 = fixed ``--kl-coef``): beta doubles after an update whose mean KL to
the reference is above 1.5 x target and halves below target / 1.5. ``--kl-stop`` ends an update early once the running
mean ``approx_kl_old`` exceeds it. Metrics: ``success_rate_fresh`` (the first group of every seed: unbiased) and
``success_rate_pool`` (re-drawn seeds) are logged separately; every ``--det-eval-every`` iterations (and once at the
start) the deterministic mean policy (no ``episode_id``: no noise, nothing stored) runs ``--det-eval-seeds`` held-out
seeds from 7100001 up (``det_success``). ``--check-restore`` (debug) hashes the twin's physics + RNG state after every
``GraspPrefix.restore()`` and compares it with the hash taken right after the snapshot (``restore_check`` per episode).

Sensing is the G0 configuration: ``--localise vote --drift-alarm``, perceived grasp prior, replan interval 50,
temporal ensemble off. Training seeds start at 6100001, disjoint from the G0 eval seeds (5100001-5100200).

	PYTHONPATH=src OMP_NUM_THREADS=1 /e/digital_twin_armigo/.venv/Scripts/python.exe scripts/vla/grpo_act_grasp.py \
		--run-name grasp1 --iterations 50
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(_p) not in sys.path:
		sys.path.insert(0, str(_p))

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.vla import grpo
from digital_twin_armigo.vla.eval_seeds import DET_EVAL_RANGE, FINAL_TEST_RANGE, reserved_range
from digital_twin_armigo.vla.eval_seeds import G0_SEEDS as EVAL_SEEDS

# EVAL_SEEDS (G0, 5100001-5100200), DET_EVAL_RANGE (7100001-7200000) and FINAL_TEST_RANGE (8100001-8200000) are
# reserved in vla/eval_seeds.py: SeedSource never draws them.
MAX_SIM_WORKERS = 16  # NVIDIA GL context limit for MuJoCo renderers, machine-wide
DEFAULT_CKPT = local_path("scratch", "reverse-act/ablate/clean-lr1e-4/best")
SCRATCH = local_path("scratch", "grpo")
ROLLOUT_MODE = "sync"  # the only supported client mode (see the module docstring)


def det_eval_seeds(n: int) -> range:
	"""The first ``n`` seeds of the reserved deterministic-eval range (disjoint from the G0 eval seeds and from every
	training seed, which :class:`SeedSource` never draws from either range)."""
	if not 0 <= n <= len(DET_EVAL_RANGE):
		raise ValueError(f"--det-eval-seeds must be 0..{len(DET_EVAL_RANGE)}, got {n}")
	return range(DET_EVAL_RANGE.start, DET_EVAL_RANGE.start + n)


def _reserved(seed: int) -> bool:
	return reserved_range(seed) is not None


class InfraFailure(RuntimeError):
	"""Too many learner / HTTP errors in one iteration: the run is aborted, not trained on."""


# --------------------------------------------------------------------------------------------------------------
# sim worker
# --------------------------------------------------------------------------------------------------------------


class _TaggedPredictor:
	"""Adds the ``episode_id`` to every request and times the HTTP round trips (encode + wire + learner)."""

	def __init__(self, inner: Any, episode_id: int | None) -> None:
		self.inner, self.episode_id = inner, episode_id
		self.calls, self.http_s = 0, 0.0

	def health(self) -> dict[str, Any]:
		return self.inner.health()

	def predict(self, payload: Any) -> dict[str, Any]:
		t0 = time.perf_counter()
		# episode_id None: the deterministic mean chunk (no noise, nothing stored by the learner)
		body = payload if self.episode_id is None else {**payload, "episode_id": self.episode_id}
		out = self.inner.predict(body)
		self.calls += 1
		self.http_s += time.perf_counter() - t0
		return out


def crash_result(exc: BaseException) -> dict[str, Any]:
	"""The result of an episode that raised: an ``infra:`` failure (learner / HTTP; dropped from its group, counted
	against the abort threshold) or a ``crash:`` failure (counted as lifted = 0)."""
	infra = grpo.is_infra_error(exc)
	return {"lifted": False, "error": f"{'infra' if infra else 'crash'}:{type(exc).__name__}:{exc}", "infra": infra}


def twin_state_hashes(twin: Any) -> dict[str, str]:
	"""Hashes of the twin's full physics state (``mj_getState`` with ``mjSTATE_INTEGRATION``: time, qpos, qvel, act,
	history, warm start, ctrl, applied forces, eq_active, mocap, userdata) and of every ``numpy`` random generator
	attached to the twin (its bit-generator states)."""
	import mujoco
	import numpy as np

	model, data = twin.cell.model, twin.cell.data
	spec = mujoco.mjtState.mjSTATE_INTEGRATION
	state = np.empty(mujoco.mj_stateSize(model, spec))
	mujoco.mj_getState(model, data, state, spec)
	rngs = {name: v.bit_generator.state for name, v in sorted(vars(twin).items()) if isinstance(v, np.random.Generator)}
	return {
		"physics": hashlib.sha1(state.tobytes()).hexdigest(),
		"rng": hashlib.sha1(json.dumps(rngs, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
	}


def install_restore_check(
	prefix: Any, hasher: Callable[[Any], dict[str, str]] = twin_state_hashes
) -> list[dict[str, Any]]:
	"""Debug: hash the twin now (right after the snapshot was taken) and wrap ``prefix.restore`` so that every restore is
	followed by a hash comparison. Returns the list the checks are appended to (one ``{"ok", "mismatch"}`` per restore).
	Driver-side only: ``GraspPrefix`` itself is untouched (``rollout`` calls ``self.restore()``, which finds the
	instance attribute first)."""
	base = hasher(prefix.twin)
	checks: list[dict[str, Any]] = []
	orig = prefix.restore

	def checked() -> None:
		orig()
		now = hasher(prefix.twin)
		bad = sorted(k for k in base if base[k] != now.get(k))
		checks.append({"ok": not bad, "mismatch": bad})

	prefix.restore = checked
	return checks


_SLIM_KEYS = (
	"lifted", "error", "aborted", "grasp_retries", "grasp_frames", "brick_dz_m", "grasp_prior", "infra", "centering",
	"condition", "stable", "lifted_legacy", "handoff_frames", "false_held", "tilt_deg", "moved_mm", "shift_fired",
	"fallback",
)  # fmt: skip

DEFAULT_CONDITION_MIX = "static:0.4,bias:0.3,shift:0.3"


def parse_condition_mix(text: str) -> list[tuple[str, float]]:
	"""``"static:0.4,bias:0.3,shift:0.3"`` -> cumulative-ready ``[(condition, weight)]`` (weights normalised)."""
	from digital_twin_armigo.agent.grasp_perturb import CONDITIONS

	pairs = []
	for part in text.split(","):
		name, w = part.split(":")
		if name not in CONDITIONS:
			raise ValueError(f"unknown condition {name!r} (one of {CONDITIONS})")
		pairs.append((name, float(w)))
	total = sum(w for _, w in pairs)
	if total <= 0:
		raise ValueError("condition weights must sum to > 0")
	return [(n, w / total) for n, w in pairs]


def condition_for(seed: int, mix: list[tuple[str, float]]) -> str:
	"""The layout's grasp condition (RL round 2026-11-30): a fixed function of the seed, so a pool revisit of a seed
	repeats the condition it failed under, and every rollout of a group shares it."""
	u = random.Random(seed * 1_000_003 + 20261130).random()
	acc = 0.0
	for name, w in mix:
		acc += w
		if u < acc:
			return name
	return mix[-1][0]


def _run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
	"""One worker task: a whole group (or a part of one) sharing one perception prefix, or a single episode run from
	scratch (``share`` False). Returns one record per episode: slim result, applied predictions and timings."""
	from eval_act_grasp import make_case

	from digital_twin_armigo.agent.act_grasp import GraspPrefix, grasp_trial
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

	t_task = time.perf_counter()
	seed, eids, share = task["seed"], task["episode_ids"], task["share"]
	case = make_case(seed, "train", "drift")
	kw = {"localise": "vote", "drift_alarm": True, "prior_source": "perceived"}
	handoff = task.get("reward", "lifted") == "handoff"
	if handoff:  # the M3 contract: public executor (event cuts, 300-frame budget, policy-fault fallback)
		kw["executor"] = "public"
		share = True  # rollout_handoff lives on GraspPrefix (one prefix for a single episode is the same trial)
	if (
		task.get("contact_dr", "off") != "off"
	):  # r3: per-seed contact / gripper randomisation (same for the whole group)
		from digital_twin_armigo.mujoco_cell.contact_dr import PRESETS, ContactDRFactory

		kw["cell_factory"] = ContactDRFactory(PRESETS[task["contact_dr"]])
	root = Path(task["scratch"]) / f"grp-{task['group_id']}-{eids[0]}"
	timers = None
	if task.get("worker_timers"):
		from grpo_profile import install_worker_timers

		timers = install_worker_timers()
	prefix, prefix_exc, prefix_s = None, None, 0.0
	restore_checks: list[dict[str, Any]] = []
	records: list[dict[str, Any]] = []
	result: dict[str, Any] | None = None
	with RemoteChunkPredictor(task["url"], timeout_s=300.0) as remote:
		try:
			if share:
				t0 = time.perf_counter()
				try:
					prefix = GraspPrefix(case, root, **kw)
				except Exception as exc:  # noqa: BLE001 - the prefix crashed: every episode of the task fails with it
					prefix_exc = exc
				prefix_s = time.perf_counter() - t0
				if task.get("check_restore") and prefix is not None and prefix._snap is not None:
					try:
						restore_checks = install_restore_check(prefix)
					except Exception as exc:  # noqa: BLE001 - a debug aid must not fail the episode
						restore_checks = [{"ok": False, "mismatch": [f"hash_error:{type(exc).__name__}:{exc}"]}]
			for eid in eids:
				tagged = _TaggedPredictor(remote, None if task.get("deterministic") else eid)
				policy = ChunkClientPolicy(
					tagged, mode=ROLLOUT_MODE, replan_interval=task["replan_interval"], temporal_ensemble=None
				)
				assert policy.mode == "sync" and policy.temporal_ensemble is None  # see the module docstring
				t0 = time.perf_counter()
				n_checks = len(restore_checks)
				try:
					if prefix_exc is not None:
						raise prefix_exc
					if handoff:
						result = prefix.rollout_handoff(policy, task["condition"], seed)
					else:
						result = (
							prefix.rollout(policy)
							if prefix is not None
							else grasp_trial(case, root / f"ep-{eid}", policy=policy, **kw)
						)
				except Exception as exc:  # noqa: BLE001 - a crashed episode is a failure or an infra error, not fatal
					result = crash_result(exc)
				finally:
					applied = policy.applied_predictions()
					policy.close()
				records.append(
					{
						"episode_id": eid,
						"group_id": task["group_id"],
						"seed": seed,
						"result": {k: result.get(k) for k in _SLIM_KEYS},
						"applied": applied,
						"wall_s": time.perf_counter() - t0 + prefix_s / len(eids),
						"rollout_s": time.perf_counter() - t0,
						"prefix_s": prefix_s / len(eids),
						"shared_prefix": prefix is not None,
						"predict_calls": tagged.calls,
						"predict_http_s": tagged.http_s,
						"restore_check": restore_checks[n_checks] if len(restore_checks) > n_checks else None,
					}
				)
		finally:
			if prefix is not None:
				try:
					prefix.close(result)
				except Exception:  # noqa: BLE001, S110 - a training episode's trace is not worth failing for
					pass
				try:  # release the twin's renderer / GL context now: the worker lives on for many groups
					prefix.twin.close()
				except Exception:  # noqa: BLE001, S110
					pass
			if not task.get("keep_dirs"):
				shutil.rmtree(root, ignore_errors=True)
	if timers is not None and records:  # the timers cover the whole task: reported on its first episode
		records[0]["timers"] = timers.snapshot()
		records[0]["timers_scope"] = f"task of {len(eids)} episode(s)"
	for r in records:
		r["task_wall_s"] = time.perf_counter() - t_task
	return records


# --------------------------------------------------------------------------------------------------------------
# learner client
# --------------------------------------------------------------------------------------------------------------


def post(url: str, endpoint: str, body: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
	req = urllib.request.Request(
		url + endpoint, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
	)
	with urllib.request.urlopen(req, timeout=timeout) as resp:
		return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------------------------------------------
# seeds and dynamic sampling
# --------------------------------------------------------------------------------------------------------------


class SeedSource:
	"""Fresh seeds counting up from ``seed0`` and a bounded pool of seeds worth revisiting (a group that was mixed
	or all-failed): with probability ``pool_frac`` the next seed comes from the pool instead.

	``begin_batch()`` starts an iteration: a seed is never drawn twice within one batch. A pool seed whose group
	failed completely is re-queued at most ``fail_cap`` times (a seed the policy cannot solve is not worth endless
	draws); mixed groups, which carry signal, re-enter freely. Eval seeds are never returned."""

	def __init__(
		self,
		seed0: int,
		pool_frac: float,
		rng: random.Random,
		pool_cap: int = 256,
		fail_cap: int = 2,
		*,
		seed_max: int | None = None,
	) -> None:
		if seed_max is not None and seed_max < seed0:
			raise ValueError(f"seed-max ({seed_max}) is below seed0 ({seed0})")
		if seed0 in EVAL_SEEDS:
			raise ValueError(f"seed0={seed0} is one of the G0 eval seeds {EVAL_SEEDS[0]}..{EVAL_SEEDS[-1]}")
		if seed0 in DET_EVAL_RANGE:
			raise ValueError(
				f"seed0={seed0} is in the deterministic-eval range {DET_EVAL_RANGE[0]}..{DET_EVAL_RANGE[-1]}"
			)
		if seed0 in FINAL_TEST_RANGE:
			raise ValueError(f"seed0={seed0} is in the final-test range {FINAL_TEST_RANGE[0]}..{FINAL_TEST_RANGE[-1]}")
		self.last_from_pool = False  # whether the most recent draw() was a pool revisit (not a fresh seed)
		self.next_fresh, self.pool_frac, self.rng, self.fail_cap = seed0, pool_frac, rng, fail_cap
		self.seed_max = seed_max
		self.pool: collections.deque[int] = collections.deque(maxlen=pool_cap)
		self.fail_requeues: collections.Counter[int] = collections.Counter()
		self._batch: set[int] = set()

	def begin_batch(self) -> None:
		self._batch = set()

	def draw(self) -> int:
		eligible = [i for i, s in enumerate(self.pool) if s not in self._batch and not _reserved(s)]
		self.last_from_pool = bool(eligible) and self.rng.random() < self.pool_frac
		if self.last_from_pool:
			i = eligible[self.rng.randrange(len(eligible))]
			seed = self.pool[i]
			del self.pool[i]  # one revisit per entry; a still-informative group re-enters via remember()
		else:
			seed = self.next_fresh
			while _reserved(seed) or seed in self._batch:
				block = reserved_range(seed)
				seed = block.stop if block is not None else seed + 1
			if self.seed_max is not None and seed > self.seed_max:
				raise RuntimeError(f"training seed range exhausted at seed-max={self.seed_max}")
			self.next_fresh = seed + 1
		if _reserved(seed):  # unreachable: guards the logic above against a future edit
			raise RuntimeError(f"training seed {seed} reached the G0 / deterministic eval seeds")
		self._batch.add(seed)
		return seed

	def remember(self, seed: int, outcomes: list[float], valid_n: int) -> None:
		"""Mixed groups (signal) and all-failed groups (still unsolved, at most ``fail_cap`` times) are worth another
		look; all-success groups are not. ``outcomes``: the ``lifted`` values (1/0) of the valid episodes."""
		if valid_n < 2 or seed in self.pool or _reserved(seed) or (self.seed_max is not None and seed > self.seed_max):
			return
		if grpo.is_informative(outcomes):
			self.pool.append(seed)
		elif max(outcomes) <= 0.0 and self.fail_requeues[seed] < self.fail_cap:
			self.fail_requeues[seed] += 1
			self.pool.append(seed)


@dataclasses.dataclass
class GroupState:
	seed: int
	pending: int  # episodes still to report
	rewards: list[float] = dataclasses.field(default_factory=list)  # valid episodes only
	lifted: list[float] = dataclasses.field(default_factory=list)  # their outcomes (1/0)
	informative: bool = False
	fresh: bool = True  # False: a seed re-drawn from the pool (selected for having been informative / unsolved)


def _chunks(items: list[int], parts: int) -> list[list[int]]:
	parts = max(1, min(parts, len(items)))
	size, extra = divmod(len(items), parts)
	out, i = [], 0
	for p in range(parts):
		n = size + (p < extra)
		out.append(items[i : i + n])
		i += n
	return out


def collect_batch(
	pool: Executor,
	url: str,
	args: argparse.Namespace,
	seeds: SeedSource,
	reward_cfg: grpo.RewardConfig,
	counters: dict[str, Any],
	scratch: Path,
	episodes_log,
	*,
	group_limit: int | None = None,
	run_task: Callable[[dict[str, Any]], list[dict[str, Any]]] = _run_task,
	post_fn: Callable[..., dict[str, Any]] = post,
) -> dict[str, Any]:
	"""Run groups until ``--groups-per-iter`` are informative or the attempt cap is hit.

	Groups are started while workers are free and the groups in flight are expected (``counters["p_inf"]``, a running
	estimate of the informative fraction) to still be needed, so with 16 workers and a target of 8 about as many
	groups run as can pay off. Returns the batch statistics; raises :class:`InfraFailure` when more than
	``args.infra_abort_frac`` of the iteration's episodes died of learner / HTTP errors."""
	target, max_groups, G = args.groups_per_iter, args.groups_per_iter * args.max_attempts_factor, args.group_size
	if group_limit is not None:
		max_groups = min(max_groups, group_limit)
	share = bool(args.prefix_share)
	groups: dict[int, GroupState] = {}
	inflight: dict[Future, int] = {}  # task future -> group id
	informative = started = done_groups = 0
	rows: list[dict[str, Any]] = []
	t0 = time.perf_counter()
	p_inf = float(counters.setdefault("p_inf", 0.5))
	seeds.begin_batch()

	def infra_count() -> int:
		return sum(1 for r in rows if r["result"].get("infra"))

	def start_group() -> None:
		nonlocal started
		seed, gid = seeds.draw(), counters["group"]
		counters["group"] += 1
		started += 1
		groups[gid] = GroupState(seed, G, fresh=not seeds.last_from_pool)
		eids = list(range(counters["episode"], counters["episode"] + G))
		counters["episode"] += G
		parts = _chunks(eids, args.group_split) if share else [[e] for e in eids]
		base = {
			"url": url, "group_id": gid, "seed": seed, "scratch": str(scratch), "share": share,
			"replan_interval": args.replan_interval, "keep_dirs": args.keep_episode_dirs,
			"worker_timers": args.worker_timers, "check_restore": bool(getattr(args, "check_restore", False)),
			"contact_dr": getattr(args, "contact_dr", "off"), "reward": getattr(args, "reward", "lifted"),
			"condition": condition_for(seed, args.condition_mix) if getattr(args, "reward", "lifted") == "handoff"
			else "static",
		}  # fmt: skip
		for part in parts:
			inflight[pool.submit(run_task, {**base, "episode_ids": part})] = gid

	def want_more() -> bool:
		# expected informative groups = finished ones + the unfinished ones at the running success estimate
		unfinished = sum(1 for g in groups.values() if g.pending > 0)
		return informative + p_inf * unfinished < target

	try:
		while True:
			while started < max_groups and len(inflight) < args.workers and want_more():
				start_group()
			if not inflight:
				break
			done, _ = wait(inflight, return_when=FIRST_COMPLETED)
			for fut in done:
				inflight.pop(fut)
				for out in fut.result():  # a broken pool / unexpected worker error is fatal here
					reward, terms, valid = grpo.episode_reward(out["result"], reward_cfg)
					info = post_fn(
						url,
						"/rollout_done",
						{
							"episode_id": out["episode_id"], "group_id": out["group_id"], "reward": reward,
							"valid": valid, "lifted": bool(out["result"].get("lifted")), "applied": out["applied"],
						},
					)  # fmt: skip
					g = groups[out["group_id"]]
					g.pending -= 1
					if valid:
						g.rewards.append(reward)
						g.lifted.append(float(bool(out["result"].get("lifted"))))
					row = {
						**out, "reward": reward, "terms": terms, "valid": valid, "decisions": info["decisions"],
						"fresh": g.fresh,
					}  # fmt: skip
					if not args.worker_timers:
						row.pop("timers", None)
					rows.append(row)
					episodes_log.write(json.dumps({k: v for k, v in row.items() if k != "applied"}, default=str) + "\n")
					if g.pending == 0:
						if getattr(args, "algo", "grpo") == "ppo":  # every valid episode trains (value baseline)
							g.informative = len(g.rewards) > 0
						else:
							g.informative = grpo.is_informative(
								g.lifted, rewards=g.rewards, shaped_min_std=getattr(args, "shaped_min_std", 0.0)
							)
						informative += g.informative
						done_groups += 1
						seeds.remember(g.seed, g.lifted, len(g.lifted))
			if infra_count() > args.infra_abort_frac * max(len(rows), target * G):
				first = next(r["result"]["error"] for r in rows if r["result"].get("infra"))
				raise InfraFailure(
					f"{infra_count()} of {len(rows)} episodes died of learner / HTTP errors "
					f"(> {args.infra_abort_frac:.0%}); first: {first}"
				)
	except BaseException:
		for f in inflight:
			f.cancel()
		raise
	finally:
		episodes_log.flush()
	n_infra = infra_count()
	if n_infra > args.infra_abort_frac * max(1, len(rows)):
		raise InfraFailure(
			f"{n_infra} of {len(rows)} episodes died of learner / HTTP errors (> {args.infra_abort_frac:.0%})"
		)
	if done_groups:
		counters["p_inf"] = max(0.15, 0.7 * p_inf + 0.3 * informative / done_groups)
	valid_rows = [r for r in rows if r["valid"]]
	wall = time.perf_counter() - t0
	n = max(1, len(rows))
	checked = [r["restore_check"] for r in rows if r.get("restore_check")]
	return {
		**success_split(rows),
		"restore_checked": len(checked),
		"restore_mismatches": sum(1 for c in checked if not c["ok"]),
		"rows": rows,
		"groups_started": started,
		"groups_informative_driver": informative,
		"collect_s": wall,
		"episodes": len(rows),
		"episodes_per_min": 60.0 * len(rows) / max(wall, 1e-9),
		"success_rate_all": sum(bool(r["result"].get("lifted")) for r in valid_rows) / max(1, len(valid_rows)),
		"episodes_infra": n_infra,
		"episodes_crashed": sum(1 for r in rows if str(r["result"].get("error")).startswith("crash:")),
		"episodes_invalid": len(rows) - len(valid_rows),
		"episode_wall_s_mean": sum(r["wall_s"] for r in rows) / n,
		"prefix_s_mean": sum(r.get("prefix_s", 0.0) for r in rows) / n,
		"rollout_s_mean": sum(r.get("rollout_s", r["wall_s"]) for r in rows) / n,
		"predict_http_s_per_episode": sum(r["predict_http_s"] for r in rows) / n,
		"predict_calls_per_episode": sum(r["predict_calls"] for r in rows) / n,
		"decisions_per_episode": sum(r["decisions"] for r in rows) / n,
		"pool_size": len(seeds.pool),
		"p_inf": counters.get("p_inf"),
	}


def success_split(rows: list[dict[str, Any]]) -> dict[str, float]:
	"""``success_rate_fresh`` (valid episodes of groups on a fresh seed) and ``success_rate_pool`` (pool redraws),
	with their episode counts. Pool seeds were picked *because* they were mixed or unsolved, so only the fresh rate
	estimates the policy; a rate with no episodes is NaN."""
	out: dict[str, float] = {}
	for name, want in (("fresh", True), ("pool", False)):
		valid = [r for r in rows if r["valid"] and bool(r.get("fresh", True)) == want]
		out[f"success_rate_{name}"] = (
			sum(bool(r["result"].get("lifted")) for r in valid) / len(valid) if valid else float("nan")
		)
		out[f"episodes_{name}"] = len(valid)
	return out


def run_det_eval(
	pool: Executor, url: str, args: argparse.Namespace, scratch: Path, *,
	run_task: Callable[[dict[str, Any]], list[dict[str, Any]]] = _run_task,
) -> dict[str, Any]:  # fmt: skip
	"""Deterministic held-out check: the learner's mean policy (requests carry no ``episode_id``: no noise, nothing
	stored, G = 1, no shared prefix) on ``--det-eval-seeds`` seeds of :data:`DET_EVAL_RANGE`. Returns ``det_success``
	(lifted / valid episodes), the counts and the per-seed outcomes."""
	t0 = time.perf_counter()
	futs = {}
	for s in det_eval_seeds(args.det_eval_seeds):
		task = {
			"url": url, "group_id": s, "seed": s, "scratch": str(scratch), "share": False, "episode_ids": [s],
			"replan_interval": args.replan_interval, "keep_dirs": False, "worker_timers": False,
			"deterministic": True, "contact_dr": getattr(args, "det_eval_contact_dr", "off"),
			"reward": getattr(args, "reward", "lifted"),
			"condition": condition_for(s, args.condition_mix) if getattr(args, "reward", "lifted") == "handoff"
			else "static",
		}  # fmt: skip
		futs[pool.submit(run_task, task)] = s
	rows = []
	for fut in as_completed(futs):
		rows += fut.result()
	valid = [r for r in rows if grpo.episode_reward(r["result"])[2]]
	lifted = sum(bool(r["result"].get("lifted")) for r in valid)
	return {
		"det_success": lifted / len(valid) if valid else float("nan"),
		"det_n": len(valid),
		"det_invalid": len(rows) - len(valid),
		"det_infra": sum(1 for r in rows if r["result"].get("infra")),
		"det_eval_s": time.perf_counter() - t0,
		"det_per_seed": {
			int(r["seed"]): bool(r["result"].get("lifted")) for r in sorted(rows, key=lambda r: r["seed"])
		},
	}


# --------------------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="starting checkpoint = KL reference")
	ap.add_argument("--run-name", required=True, help="output dir <scratch>/grpo/<run-name>; MLflow run grpo-<name>")
	ap.add_argument("--out", type=Path, default=None, help=f"default {SCRATCH}/<run-name>")
	ap.add_argument("--iterations", type=int, default=50)
	ap.add_argument(
		"--episode-budget",
		type=int,
		default=0,
		help="stop after the iteration that reaches this many episodes (0 = off)",
	)
	ap.add_argument(
		"--exact-episode-budget", action="store_true", help="cap group dispatch at the episode budget and checkpoints"
	)
	ap.add_argument(
		"--episode-checkpoints", default="", help="comma-separated episode counts for named checkpoints (exact budget)"
	)
	ap.add_argument("--groups-per-iter", type=int, default=8, help="target number of INFORMATIVE groups per iteration")
	ap.add_argument("--group-size", type=int, default=8, help="G rollouts per case seed")
	ap.add_argument("--max-attempts-factor", type=int, default=6, help="give up after this x groups-per-iter groups")
	ap.add_argument("--workers", type=int, default=16, help=f"sim worker processes (<= {MAX_SIM_WORKERS})")
	ap.add_argument("--seed0", type=int, default=6100001)
	ap.add_argument("--seed-max", type=int, help="inclusive upper training seed bound")
	ap.add_argument("--pool-frac", type=float, default=0.25, help="share of groups re-drawn from mixed/failed seeds")
	ap.add_argument("--pool-fail-cap", type=int, default=2, help="re-draws of a seed whose group failed completely")
	ap.add_argument("--replan-interval", type=int, default=50)
	ap.add_argument("--save-every", type=int, default=5)
	ap.add_argument(
		"--prefix-share",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="run the perception prefix once per group and restore it for every rollout (--no-prefix-share: every "
		"episode from scratch, the old behaviour)",
	)
	ap.add_argument(
		"--group-split", type=int, default=1, help="spread each group over this many workers (one prefix each)"
	)
	ap.add_argument(
		"--infra-abort-frac",
		type=float,
		default=0.10,
		help="abort when more than this share of an iteration's episodes died of learner / HTTP errors",
	)
	ap.add_argument(
		"--keep-episode-dirs", action="store_true", help="keep the per-episode trace dirs (default: delete)"
	)
	ap.add_argument(
		"--det-eval-every", type=int, default=10, help="deterministic held-out check every N iterations (0 = off)"
	)
	ap.add_argument(
		"--det-eval-seeds", type=int, default=64, help=f"its size; seeds {DET_EVAL_RANGE[0]}.. (never train / G0 eval)"
	)
	ap.add_argument(
		"--det-eval-at-start",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="also run it once before iteration 1 (the starting checkpoint's baseline); needs --det-eval-every > 0",
	)
	ap.add_argument(
		"--check-restore",
		action="store_true",
		help="debug: hash physics + RNG state after every GraspPrefix.restore() and compare with the snapshot's",
	)
	ap.add_argument("--worker-timers", action="store_true", help="profiling: time physics/render/planner in workers")
	ap.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
	ap.add_argument("--mlflow-experiment", default="grasp-grpo")
	ap.add_argument("--hw-interval", type=float, default=5.0)
	ap.add_argument("--device", default="auto")
	ap.add_argument(
		"--guard-post-update-kl",
		action="store_true",
		help="stop on non-finite updates or excessive post-update sampler KL",
	)
	rw = grpo.RewardConfig()
	ap.add_argument(
		"--retry-penalty", type=float, default=rw.retry_penalty, help="shaping (default 0: reward = lifted)"
	)
	ap.add_argument("--lost-penalty", type=float, default=rw.lost_penalty, help="shaping (default 0)")
	ap.add_argument(
		"--center-coef",
		type=float,
		default=rw.center_coef,
		help="r3: penalty on a lifted episode's close centring error",
	)
	ap.add_argument("--center-deadband-mm", type=float, default=rw.center_deadband_mm)
	ap.add_argument(
		"--center-full-mm", type=float, default=rw.center_full_mm, help="error at which the penalty is full"
	)
	ap.add_argument(
		"--contact-dr", choices=("off", "wide", "hard"), default="off", help="r3: contact / gripper DR of the rollouts"
	)
	ap.add_argument(
		"--det-eval-contact-dr", choices=("off", "wide", "hard"), default="off", help="DR of the deterministic check"
	)
	ap.add_argument("--collision-penalty", type=float, default=rw.collision_penalty, help="shaping (default 0)")
	hw_ = grpo.HandoffRewardConfig()
	ap.add_argument(
		"--reward",
		choices=("lifted", "handoff"),
		default="lifted",
		help="lifted: legacy reward (lifted + shaping); handoff: RL round 2026-11-30 (M3 contract, conditions, "
		"time-decayed success, graded failures; docs/vla/ACT_GRASP_RL_PPO_PLAN_2026-11-30.md)",
	)
	ap.add_argument(
		"--condition-mix",
		type=parse_condition_mix,
		default=parse_condition_mix(DEFAULT_CONDITION_MIX),
		help=f"handoff reward: per-layout condition weights (default {DEFAULT_CONDITION_MIX})",
	)
	ap.add_argument("--handoff-decay-frames", type=float, default=hw_.decay_frames)
	ap.add_argument("--handoff-decay-at", type=float, default=hw_.decay_at)
	ap.add_argument("--handoff-center-coef", type=float, default=hw_.center_coef)
	ap.add_argument("--tipped-penalty", type=float, default=hw_.tipped_penalty)
	ap.add_argument("--false-hold-penalty", type=float, default=hw_.false_hold_penalty)
	for f in dataclasses.fields(grpo.LearnerConfig):  # learner knobs, forwarded as-is
		if f.name == "noise_length":
			continue  # = --replan-interval
		flag = "--" + f.name.replace("_", "-")
		if f.type in ("bool", bool):
			ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
		else:
			ap.add_argument(flag, type=type(f.default), default=f.default)
	return ap


def learner_args(args: argparse.Namespace, out: Path, params_json: Path) -> list[str]:
	extra = [
		"--out", str(out), "--hw-interval", str(args.hw_interval),
		"--run-name", f"grpo-{args.run_name}", "--mlflow-experiment", args.mlflow_experiment,
		"--params-json", str(params_json), "--noise-length", str(args.replan_interval),
	]  # fmt: skip
	if args.mlflow:
		extra.append("--mlflow")
	for f in dataclasses.fields(grpo.LearnerConfig):
		if f.name == "noise_length":
			continue
		v = getattr(args, f.name)
		if isinstance(v, bool):
			extra.append(("--" if v else "--no-") + f.name.replace("_", "-"))
		else:
			extra += ["--" + f.name.replace("_", "-"), str(v)]
	return extra


def _finite_number(v: Any) -> bool:
	return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def episode_checkpoints(args: argparse.Namespace) -> tuple[int, ...]:
	if not args.exact_episode_budget:
		if args.episode_checkpoints:
			raise ValueError("--episode-checkpoints requires --exact-episode-budget")
		return ()
	budget, size = args.episode_budget, args.group_size
	if size <= 0 or budget <= 0 or budget % size:
		raise ValueError("--exact-episode-budget requires a positive --episode-budget divisible by --group-size")
	try:
		counts = [int(value) for value in args.episode_checkpoints.split(",")] if args.episode_checkpoints else []
	except ValueError as exc:
		raise ValueError("--episode-checkpoints must be comma-separated integers") from exc
	if any(count <= 0 or count > budget or count % size for count in counts):
		raise ValueError("episode checkpoints must be positive multiples of --group-size at or below --episode-budget")
	return tuple(sorted({*counts, budget}))


def post_update_guard(stats: dict[str, Any], high_updates: int) -> tuple[str | None, int]:
	if not stats.get("decisions_trained"):
		return "no trainable decisions in update", high_updates
	keys = (
		"loss", "grad_norm", "grad_norm_logstd", "sigma_mean", "clip_frac", "kl_ref", "approx_kl_old",
		"dmu_rms_rad", "kl_sampler_post_mean", "kl_sampler_post_p95",
	)  # fmt: skip
	if "value_loss" in stats:
		keys += ("value_loss", "adv_raw_std")
	invalid = [key for key in keys if not _finite_number(stats.get(key))]
	if invalid:
		return f"non-finite or missing update metrics: {', '.join(invalid)}", high_updates
	kl = stats["kl_sampler_post_mean"]
	high_updates = high_updates + 1 if kl > 0.10 else 0
	if kl > 0.25:
		return "post-update sampler KL mean > 0.25", high_updates
	if high_updates >= 3:
		return "post-update sampler KL mean > 0.10 for three consecutive updates", high_updates
	return None, high_updates


def main(argv: list[str] | None = None) -> int:
	from eval_closed_loop import managed_policy_server

	args = build_parser().parse_args(argv)
	assert ROLLOUT_MODE == "sync"  # async prefetch would serve predictions that are never applied (basis mis-aligned)
	if not 1 <= args.workers <= MAX_SIM_WORKERS:
		raise SystemExit(f"--workers must be 1..{MAX_SIM_WORKERS} (MuJoCo GL context limit)")
	if args.group_split < 1:
		raise SystemExit("--group-split must be >= 1")
	if args.group_size < 1:
		raise SystemExit("--group-size must be >= 1")
	if args.guard_post_update_kl and not args.measure_post_update_kl:
		raise SystemExit("--guard-post-update-kl requires --measure-post-update-kl")
	try:
		checkpoints = episode_checkpoints(args)
		seeds = SeedSource(
			args.seed0, args.pool_frac, random.Random(args.seed0), fail_cap=args.pool_fail_cap, seed_max=args.seed_max
		)
	except ValueError as exc:
		raise SystemExit(str(exc)) from exc
	if args.det_eval_every < 0:
		raise SystemExit("--det-eval-every must be >= 0")
	if args.det_eval_every:
		try:
			det_eval_seeds(args.det_eval_seeds)
		except ValueError as exc:
			raise SystemExit(str(exc)) from exc
	out = args.out or SCRATCH / args.run_name
	if str(out).upper().startswith("C:"):
		raise SystemExit("run output must not be on C: (SSD wear); use F:")
	if (checkpoints or args.guard_post_update_kl) and any(
		(out / name).exists() for name in ("iterations.jsonl", "episodes.jsonl", "stop.json")
	):
		raise SystemExit(f"run output already contains records: {out}")
	out.mkdir(parents=True, exist_ok=True)
	scratch = out / "episodes"
	scratch.mkdir(exist_ok=True)
	params_json = out / "driver_params.json"
	params_json.write_text(
		json.dumps({"driver." + k: str(v) for k, v in vars(args).items()}, indent=2), encoding="utf-8"
	)
	if args.reward == "handoff":
		reward_cfg = grpo.HandoffRewardConfig(
			decay_frames=args.handoff_decay_frames,
			decay_at=args.handoff_decay_at,
			center_coef=args.handoff_center_coef,
			tipped_penalty=args.tipped_penalty,
			false_hold_penalty=args.false_hold_penalty,
		)
	else:
		reward_cfg = grpo.RewardConfig(
			retry_penalty=args.retry_penalty,
			lost_penalty=args.lost_penalty,
			collision_penalty=args.collision_penalty,
			center_coef=args.center_coef,
			center_deadband_mm=args.center_deadband_mm,
			center_full_mm=args.center_full_mm,
		)
	counters: dict[str, Any] = {"group": 0, "episode": 0}
	last_safe_checkpoint = None
	high_kl_updates = 0
	print(
		f"[grpo] out={out} workers={args.workers} G={args.group_size} groups/iter={args.groups_per_iter}"
		f" prefix_share={args.prefix_share} split={args.group_split} kl_target={args.kl_target} kl_stop={args.kl_stop}"
		f" det_eval_every={args.det_eval_every}x{args.det_eval_seeds}",
		flush=True,
	)
	with (
		managed_policy_server(
			ckpt=args.ckpt,
			module="digital_twin_armigo.vla.grpo_server",
			extra_args=learner_args(args, out, params_json),
			device=args.device,
			startup_timeout_s=300.0,
			log_dir=out,  # ready.json + server.log next to the run (not a C: temp dir)
		) as url,
		ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool,
		(out / "episodes.jsonl").open("a", encoding="utf-8") as episodes_log,
		(out / "iterations.jsonl").open("a", encoding="utf-8") as iter_log,
		(out / "det_eval.jsonl").open("a", encoding="utf-8") as det_log,
	):
		print(f"[grpo] learner at {url}: {post(url, '/timers', {})}", flush=True)

		def det_eval(it: int) -> dict[str, Any]:
			res = run_det_eval(pool, url, args, scratch)
			post(url, "/log", {"step": it, "metrics": {k: v for k, v in res.items() if _finite_number(v)}})
			det_log.write(json.dumps({"iteration": it, **res}, default=str) + "\n")
			det_log.flush()
			print(
				f"[grpo] det-eval it={it} det_success={res['det_success']:.3f} (n={res['det_n']},"
				f" invalid={res['det_invalid']}, infra={res['det_infra']}) {res['det_eval_s']:.0f}s",
				flush=True,
			)
			return res

		if args.det_eval_every and args.det_eval_at_start:
			det_eval(0)
		for it in range(1, args.iterations + 1):
			t_iter = time.perf_counter()
			next_checkpoint = next((count for count in checkpoints if count > counters["episode"]), None)
			group_limit = (
				None if next_checkpoint is None else (next_checkpoint - counters["episode"]) // args.group_size
			)
			batch = collect_batch(
				pool, url, args, seeds, reward_cfg, counters, scratch, episodes_log, group_limit=group_limit
			)
			t_up = time.perf_counter()
			metrics = {
				f"rollout.{k}": v
				for k, v in batch.items()
				if _finite_number(v) and k not in ("groups_informative_driver",)
			}
			stats = post(url, "/update", {"iteration": it, "metrics": metrics})
			stats["driver_update_s"] = time.perf_counter() - t_up
			stop_reason = None
			if args.guard_post_update_kl:
				stop_reason, high_kl_updates = post_update_guard(stats, high_kl_updates)
				stats["guard_high_kl_updates"] = high_kl_updates
			last = it == args.iterations or (args.episode_budget > 0 and counters["episode"] >= args.episode_budget)
			det = None
			if stop_reason:
				stats["guard_stop_reason"] = stop_reason
			else:
				if it % args.save_every == 0 or last:
					stats["checkpoint"] = post(url, "/save", {"name": f"iter-{it:04d}"})["path"]
				if counters["episode"] == next_checkpoint:
					last_safe_checkpoint = post(url, "/save", {"name": f"episode-{next_checkpoint:04d}"})["path"]
					stats["episode_checkpoint"] = last_safe_checkpoint
				if args.det_eval_every and it % args.det_eval_every == 0:
					det = det_eval(it)
			line = {
				"iteration": it, "episodes_launched_total": counters["episode"],
				**{k: v for k, v in batch.items() if k != "rows"}, "learner": stats,
			}  # fmt: skip
			if det is not None:
				line["det_success"] = det["det_success"]
				line["det_n"] = det["det_n"]
			iter_log.write(json.dumps(line, default=str) + "\n")
			iter_log.flush()
			nan = float("nan")
			print(
				f"[grpo] it={it} succ_fresh={batch['success_rate_fresh']:.2f}({batch['episodes_fresh']})"
				f" pool={batch['success_rate_pool']:.2f}({batch['episodes_pool']}) groups={stats.get('groups_informative', stats.get('episodes_valid'))}/{stats.get('groups_total', '-')}"
				f" dec={stats['decisions_trained']} |logr|={stats.get('abs_log_ratio', nan):.3f}"
				f" kl={stats.get('kl_ref', nan):.4f} beta={stats.get('kl_coef', nan):.3g}->{stats.get('kl_coef_next', nan):.3g}"
				f" mb={stats.get('minibatches_used', 0):.0f}/{stats.get('minibatches_planned', 0):.0f}"
				f" dmu_rms={stats.get('dmu_rms_rad', nan):.4f}rad p95={stats.get('dmu_p95_rad', nan):.4f}"
				f" clip={stats.get('clip_frac', nan):.3f}"
				f" end_agree={stats.get('end_agree', nan):.3f} end_dargmax={stats.get('end_abs_dargmax', nan):.2f}"
				f" end_noend_flip={stats.get('end_noend_flip', nan):.3f} resid={stats.get('resid_anchor', nan):.4f}"
				f" sigma={stats['sigma_mean']:.4f} infra={batch['episodes_infra']} crash={batch['episodes_crashed']}"
				f" collect={batch['collect_s']:.0f}s ({batch['episodes_per_min']:.1f} ep/min) update={stats['update_s']:.0f}s"
				f" total={time.perf_counter() - t_iter:.0f}s",
				flush=True,
			)
			if stop_reason:
				stop = {
					"status": "guard_stopped", "reason": stop_reason, "iteration": it, "episodes": counters["episode"],
					"last_safe_checkpoint": last_safe_checkpoint, "rejected_checkpoint": None,
				}  # fmt: skip
				try:
					stop["rejected_checkpoint"] = post(url, "/save", {"name": f"rejected-iter-{it:04d}"})["path"]
				finally:
					(out / "stop.json").write_text(json.dumps(stop, indent=2) + "\n", encoding="utf-8")
				print(f"[grpo] guard stopped after {counters['episode']} episodes: {stop_reason}", flush=True)
				return 0
			if last:
				break
		if checkpoints and counters["episode"] != args.episode_budget:
			raise SystemExit(f"iteration cap reached at {counters['episode']}/{args.episode_budget} episodes")
		post(url, "/save", {"name": "last"})
		print(f"[grpo] timers: {json.dumps(post(url, '/timers', {}))}", flush=True)
	return 0


if __name__ == "__main__":
	os.environ.setdefault("OMP_NUM_THREADS", "1")
	raise SystemExit(main())
