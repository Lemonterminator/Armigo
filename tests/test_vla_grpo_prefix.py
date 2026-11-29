"""Prefix sharing (agent/act_grasp.py ``GraspPrefix``): grasps restored from a shared perception prefix match a fresh
``grasp_trial``. Simulator test (main venv), one case, a fake deterministic predictor (hold the current joints, end the
segment after a few steps); the full validation on a real checkpoint is ``scripts/vla/grpo_prefix_check.py``."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

HORIZON, END_STEP = 100, 12


class _HoldPredictor:
	"""Chunks that hold ``q_t``, with an end step: deterministic given the observation."""

	def __init__(self) -> None:
		self.calls = 0

	def health(self):
		return {}

	def predict(self, payload):
		self.calls += 1
		q = np.asarray(payload["q_t"], dtype=np.float64)
		probs = np.zeros(HORIZON + 2)
		probs[END_STEP] = 1.0
		return {
			"actions": np.tile(q, (HORIZON, 1)).tolist(),
			"end_step_probs": probs.tolist(),
			"prediction_id": self.calls,
		}


def _policy():
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy

	pred = _HoldPredictor()
	return pred, ChunkClientPolicy(pred, replan_interval=50, temporal_ensemble=None)


KEYS = ("lifted", "error", "aborted", "grasp_frames", "grasp_retries")


def _case(seed: int):
	import sys
	from pathlib import Path

	sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vla"))
	from eval_act_grasp import make_case

	return make_case(seed, "train", "drift")


def test_restored_rollouts_match_a_fresh_trial_and_each_other(tmp_path):
	from digital_twin_armigo.agent.act_grasp import GraspPrefix, grasp_trial

	case = _case(6200003)
	kw = {"localise": "vote", "drift_alarm": True, "prior_source": "perceived"}
	pred, pol = _policy()
	fresh = grasp_trial(case, tmp_path / "fresh", policy=pol, **kw)
	pol.close()
	fresh_calls = pred.calls
	prefix = GraspPrefix(case, tmp_path / "shared", **kw)
	assert prefix.error is None
	out = []
	for _ in range(3):
		pred, pol = _policy()
		out.append((prefix.rollout(pol), pred.calls))
		pol.close()
	prefix.close(out[-1][0])
	for res, calls in out:
		assert {k: res[k] for k in KEYS} == {k: fresh[k] for k in KEYS}
		assert calls == fresh_calls
		assert res["brick_dz_m"] == pytest.approx(fresh["brick_dz_m"], abs=2e-3)
	# restoring twice gives the same twin: the three rollouts agree exactly with each other
	assert (
		out[0][0]["brick_dz_m"]
		== pytest.approx(out[1][0]["brick_dz_m"], abs=1e-9)
		== pytest.approx(out[2][0]["brick_dz_m"], abs=1e-9)
	)


def test_prefix_failure_is_reported_to_every_rollout_without_touching_the_policy(tmp_path, monkeypatch):
	from digital_twin_armigo.agent import act_grasp

	monkeypatch.setattr(act_grasp, "_run_prefix", lambda twin: (0.0, "BRICK_NOT_FOUND"))
	prefix = act_grasp.GraspPrefix(_case(6200004), tmp_path / "p", localise="vote", drift_alarm=True)
	pred, pol = _policy()
	res = prefix.rollout(pol)
	pol.close()
	assert res["error"] == "BRICK_NOT_FOUND" and not res["lifted"] and pred.calls == 0
	prefix.close(res)
