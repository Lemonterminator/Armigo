"""SmolVLA + DSRL as the agent's placer: carry the held brick above the target bowl (docs/vla/SORT_INTEGRATION_RESULT_2026-12-15.md).

The placer only carries. ``TwinMujoco.place`` opens the jaws when the hand-off monitor accepts READY over the target
bowl, and lets the script take over from any other outcome with the brick still held. The settings are those of the
DSRL evaluation (``run_policy_carry_and_hold``): EMA 0.35, stop commit 15, deterministic latent actor.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from . import sort_carry

EMA_ALPHA = 0.35
STOP_COMMIT_MAX_K = 15
# What a dead or broken policy server raises. The episode goes on with the script and is marked for a rerun.
POLICY_FAULTS = (TimeoutError, OSError, ValueError, RuntimeError)
_BULKY = ("latent_trace", "end_log", "trace", "kinematics")


class _Hooked:
	"""The predictor, calling the twin's per-frame hook (job cancel) once per replan."""

	def __init__(self, predictor, twin):
		self._predictor, self._twin = predictor, twin

	def predict(self, payload):
		if self._twin.on_frame is not None:
			self._twin.on_frame(self._twin)
		return self._predictor.predict(payload)


class SmolVLAPlacer:
	def __init__(
		self,
		url: str,
		protocol: Mapping[str, Any] | str | Path,
		actor_path: str | Path | None,
		*,
		predictor_factory: Callable[[str], Any] | None = None,
	):
		self.url = url
		self.protocol = (
			dict(protocol) if isinstance(protocol, Mapping) else json.loads(Path(protocol).read_text(encoding="utf-8"))
		)
		self.actor = None
		if actor_path is not None:
			from .dsrl import NumpyLatentActor

			self.actor = NumpyLatentActor(Path(actor_path), mode="det")
		self._predictor = predictor_factory or (lambda u: sort_carry.make_sort_remote_predictor(u, transport="binary"))

	def skip_reason(self, twin) -> str | None:
		"""Why the policy cannot take this episode, or None. It was trained on one green and one pink bowl and goes
		to the left bowl when the colour word is new (1 of 36 right-hand targets reached)."""
		if any(slot not in twin.bowls for slot in sort_carry.SORT_PLATES):
			return "bowl_not_perceived"
		if any(twin.bowl_colour(slot) != slot for slot in sort_carry.SORT_PLATES):
			return "bowl_colour"
		if twin._grip_from_brick is None:
			return "no_grip_belief"
		return None

	def carry(self, twin, slot: str) -> dict[str, Any]:
		"""Run the policy from the lift pose; never opens the jaws. Returns the carry summary with ``outcome``."""
		from ..agent.twin_mujoco import MAX_TOTAL_FRAMES

		p = self.protocol
		state, action = (np.asarray(x, dtype=np.float64) for x in twin.record.rows[-1][:2])
		meta = {"held_grip_cmd": float(action[5]), "q_prev": state.tolist(), "prev_action": action.tolist()}
		branch = sort_carry.SORT_PLATES.index(slot)
		seed = int(getattr(twin.layout, "defect_seed", 0))
		if self.actor is not None:
			self.actor.reseed(seed * 2 + branch)
		try:
			with self._predictor(self.url) as predictor:
				out = sort_carry.run_policy_carry_and_hold(
					twin,
					meta,
					_Hooked(predictor, twin),
					slot,
					float(p["handoff_height_m"]),
					replan_interval=int(p["replan_interval"]),
					max_frames=max(0, min(int(p["max_carry_frames"]), MAX_TOTAL_FRAMES - twin.total_frames)),
					noise_seed_base=seed * 1000 + branch * 500,
					do_release=False,
					clearance_bias_m=float(p.get("clearance_bias_m", 0.0)),
					tol_down_m=p.get("handoff_tol_down_m"),
					tol_up_m=p.get("handoff_tol_up_m"),
					post_ready_hold_frames=int(p.get("post_ready_hold_frames", 0)),
					chunk_blend_frames=int(p.get("chunk_blend_frames", 0)),
					ema_alpha=EMA_ALPHA,
					stop_commit_max_k=STOP_COMMIT_MAX_K,
					latent_actor=self.actor,
				)
		except POLICY_FAULTS as exc:
			return {"outcome": "policy_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
		return {k: v for k, v in out.items() if k not in _BULKY}
