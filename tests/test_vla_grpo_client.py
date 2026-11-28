"""GRPO client bookkeeping (vla/client_policy.py): which predictions the policy executed and for how many steps.
Needs the simulator venv (``act()`` imports the twin); the torch-side logic is in ``test_vla_grpo.py``."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")


class _FakePredictor:
	"""Serves chunks with increasing ``prediction_id``; ``block`` holds the next request until released."""

	def __init__(self, horizon: int = 12, end_step: int | None = None) -> None:
		self.horizon, self.end_step, self.next_id = horizon, end_step, 1
		self.block: threading.Event | None = None
		self.started = threading.Event()

	def health(self):
		return {}

	def predict(self, payload):
		pid, self.next_id = self.next_id, self.next_id + 1
		if self.block is not None and pid > 1:
			self.started.set()
			self.block.wait(5.0)
		probs = np.zeros(self.horizon + 2)
		probs[self.horizon + 1 if self.end_step is None else self.end_step] = 1.0
		return {
			"actions": np.zeros((self.horizon, 6)).tolist(),
			"end_step_probs": probs.tolist(),
			"prediction_id": pid,
		}


def _policy(predictor, **kw):
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy

	policy = ChunkClientPolicy(predictor, **kw)
	policy._build_payload = lambda obs: {}  # the fake predictor ignores the observation
	policy.start({"kind": "grasp", "instruction": "grasp"}, 0)
	return policy


def _obs(frame: int):
	return SimpleNamespace(task={"kind": "grasp", "instruction": "grasp"}, segment_id=0, segment_frame=frame)


def test_client_reports_executed_steps_per_prediction():
	policy = _policy(_FakePredictor(horizon=12), replan_interval=5)
	for f in range(12):
		assert not policy.act(_obs(f)).done
	# chunks anchored at 0, 5, 10 (replan interval 5): 5 + 5 + 2 executed steps; the rest of each chunk never ran
	assert policy.applied_predictions() == [(1, 0, 5), (2, 0, 5), (3, 0, 2)]
	policy.close()


def test_client_excludes_a_predicted_end_and_cancelled_prefetch():
	predictor = _FakePredictor(horizon=12, end_step=3)
	policy = _policy(predictor)
	assert [policy.act(_obs(f)).done for f in range(4)] == [False, False, False, True]
	assert policy.applied_predictions() == [(1, 0, 3)]  # the end step stops the chunk after 3 executed steps
	policy.close()


def test_client_discards_a_prefetch_that_finishes_after_the_segment_changed():
	predictor = _FakePredictor(horizon=12)
	predictor.block = threading.Event()
	policy = _policy(predictor, mode="async", replan_interval=2)
	for f in range(3):  # the prefetch of chunk 2 is launched at frame 2 and blocks in the predictor
		policy.act(_obs(f))
	assert predictor.started.wait(5.0)
	policy.start({"kind": "lift", "instruction": "lift"}, 1)  # next segment: the pending prefetch is dropped
	predictor.block.set()
	policy.act(SimpleNamespace(task={"kind": "lift", "instruction": "lift"}, segment_id=1, segment_frame=0))
	ids = [pid for pid, _, _ in policy.applied_predictions()]
	assert ids == [1, 3]  # prediction 2 was served but never applied
	policy.close()
