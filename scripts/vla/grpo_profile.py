"""Profiling helpers for the GRPO rollout loop.

``install_worker_timers()`` (called inside a sim worker when the driver runs with ``--worker-timers``) wraps the
physics, rendering, perception, planner and payload-encode entry points with inclusive wall-clock timers and returns
the singleton :class:`WorkerTimers`; the episode result then carries its snapshot. Inclusive means nested timers
overlap (``apply_target`` contains ``physics``; ``run_segment`` contains ``observe`` and ``policy_act``): read each row
as "time spent under this call", not as a partition.

As a script it aggregates ``episodes.jsonl`` / ``hw.jsonl`` of a driver run into the numbers of the profiling report:

	python scripts/vla/grpo_profile.py F:/scratch/grpo/<run>   # prints JSON
"""

from __future__ import annotations

import functools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path


class WorkerTimers:
	def __init__(self) -> None:
		self.t: dict[str, float] = defaultdict(float)
		self.n: dict[str, int] = defaultdict(int)

	def reset(self) -> None:
		self.t.clear()
		self.n.clear()

	def snapshot(self) -> dict[str, list[float]]:
		return {k: [round(self.t[k], 6), self.n[k]] for k in self.t}


_TIMERS: WorkerTimers | None = None


def _wrap(owner, attr: str, timers: WorkerTimers, name, *, key_arg: int | None = None) -> None:
	orig = getattr(owner, attr)

	@functools.wraps(orig)
	def timed(*args, **kwargs):
		label = name if key_arg is None else f"{name}/{args[key_arg]}"
		t0 = time.perf_counter()
		try:
			return orig(*args, **kwargs)
		finally:
			timers.t[label] += time.perf_counter() - t0
			timers.n[label] += 1

	setattr(owner, attr, timed)


def install_worker_timers() -> WorkerTimers:
	"""Idempotent: patches once per worker process, resets the counters on every call (one episode each)."""
	global _TIMERS
	if _TIMERS is not None:
		_TIMERS.reset()
		return _TIMERS
	import mujoco

	from digital_twin_armigo.agent import student_rollout, twin_mujoco
	from digital_twin_armigo.mujoco_cell import physics_expert
	from digital_twin_armigo.mujoco_cell.cell import Cell
	from digital_twin_armigo.vla import client_policy

	_TIMERS = t = WorkerTimers()
	_wrap(mujoco, "mj_step", t, "physics/mj_step")
	_wrap(mujoco, "mj_forward", t, "physics/mj_forward")
	_wrap(Cell, "rgb", t, "render/rgb", key_arg=1)  # per camera name
	_wrap(Cell, "height", t, "render/height", key_arg=1)
	_wrap(Cell, "depth", t, "render/depth", key_arg=1)
	_wrap(twin_mujoco.TwinMujoco, "prepare", t, "perception/prepare")
	_wrap(twin_mujoco.TwinMujoco, "localise_brick", t, "perception/localise_brick")
	_wrap(twin_mujoco.TwinMujoco, "recalibrate", t, "perception/recalibrate")
	_wrap(twin_mujoco.TwinMujoco, "_perceive", t, "perception/perceive")
	_wrap(twin_mujoco.TwinMujoco, "_observe", t, "sim/observe")
	_wrap(twin_mujoco.TwinMujoco, "_apply_target", t, "sim/apply_target")
	_wrap(physics_expert.ClosedLoopExpert, "grasp_candidates", t, "planner/grasp_candidates")
	_wrap(physics_expert.ClosedLoopExpert, "_grasp_plan", t, "planner/grasp_plan")
	_wrap(student_rollout.StudentTwin, "run_segment", t, "segment/run_segment")
	_wrap(client_policy.ChunkClientPolicy, "act", t, "policy/act")
	_wrap(client_policy.ChunkClientPolicy, "_build_payload", t, "policy/build_payload")  # render + crop
	_wrap(client_policy.RemoteChunkPredictor, "predict", t, "policy/predict_http")  # encode + wire + learner
	client_policy.encode_image = _timed_fn(client_policy.encode_image, t, "policy/encode_image")
	return t


def _timed_fn(fn, timers: WorkerTimers, name: str):
	@functools.wraps(fn)
	def timed(*args, **kwargs):
		t0 = time.perf_counter()
		try:
			return fn(*args, **kwargs)
		finally:
			timers.t[name] += time.perf_counter() - t0
			timers.n[name] += 1

	return timed


def summarise_run(run: Path) -> dict:
	"""Mean per-episode inclusive seconds of every worker timer, plus episode wall time, from ``episodes.jsonl``."""
	rows = [json.loads(line) for line in (run / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
	acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
	for r in rows:
		for k, (t, n) in (r.get("timers") or {}).items():
			acc[k][0] += t
			acc[k][1] += n
	n_ep = max(1, sum(1 for r in rows if r.get("timers")))
	out = {
		"episodes": len(rows),
		"episode_wall_s_mean": sum(r["wall_s"] for r in rows) / max(1, len(rows)),
		"timers_s_per_episode": {k: round(v[0] / n_ep, 4) for k, v in sorted(acc.items())},
		"calls_per_episode": {k: round(v[1] / n_ep, 2) for k, v in sorted(acc.items())},
	}
	hw = run / "hw.jsonl"
	if hw.exists():
		samples = [json.loads(line) for line in hw.read_text(encoding="utf-8").splitlines() if line.strip()]
		for key in ("gpu_util_pct", "gpu_mem_used_mib", "sys_cpu_pct", "gpu_power_w"):
			vals = [s[key] for s in samples if key in s]
			if vals:
				out[key] = {"mean": round(sum(vals) / len(vals), 1), "max": round(max(vals), 1)}
	return out


if __name__ == "__main__":
	print(json.dumps(summarise_run(Path(sys.argv[1])), indent=2))
