"""The grasp prior through the closed-loop path: ChunkClientPolicy -> HTTP wire -> policy server -> model batch."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.agent.act_grasp import CloseBeforeDoneGuard
from digital_twin_armigo.agent.student_rollout import Segment, StudentObservation, policy_inputs
from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor
from digital_twin_armigo.vla.contract import ACTION_DIM, INITIAL_Q
from digital_twin_armigo.vla.grasp_prior import PRIOR_FIELD, encode_prior
from digital_twin_armigo.vla.server import LocalChunkPredictor, VLAPolicyServer


class _PriorModel:
	"""Numpy chunk model that records the grasp prior of each batch."""

	family = "act"
	horizon = 6

	def __init__(self, grasp_prior: bool = True) -> None:
		self.grasp_prior = grasp_prior
		self.priors: list[np.ndarray | None] = []

	def predict_chunk(self, batch: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
		self.priors.append(None if PRIOR_FIELD not in batch else np.asarray(batch[PRIOR_FIELD]).copy())
		probs = np.zeros((1, self.horizon + 2), dtype=np.float32)
		probs[0, self.horizon + 1] = 1.0
		return np.full((1, self.horizon, ACTION_DIM), 0.1, dtype=np.float32), probs


def _obs(segment_frame: int = 0, segment_id: int = 0) -> StudentObservation:
	rng = np.random.default_rng(0)
	imgs = {
		"top_rgb": rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8),
		"top_depth": rng.integers(0, 255, size=(416, 512, 3), dtype=np.uint8),
		"wrist": rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8),
	}
	return StudentObservation(
		frame=segment_frame,
		task=policy_inputs(Segment("grasp", {})),
		segment_id=segment_id,
		segment_frame=segment_frame,
		q=INITIAL_Q.astype(np.float64),
		_images=lambda: imgs,
		gripper_cmd=0.85,
	)


def test_prior_reaches_model_over_http():
	model = _PriorModel()
	prior = encode_prior([0.21, -0.05, 0.012], 0.3, square=False)
	with (
		VLAPolicyServer(LocalChunkPredictor(model), host="127.0.0.1", port=0) as srv,
		RemoteChunkPredictor(srv.url) as remote,
	):
		assert remote.health()["grasp_prior"] is True
		policy = CloseBeforeDoneGuard(ChunkClientPolicy(remote, mode="sync"))
		policy.start(_obs().task, 0)
		policy.set_grasp_prior(prior)
		policy.act(_obs(0))
		assert model.priors[-1].shape == (1, 6)
		assert np.allclose(model.priors[-1][0], prior, atol=1e-6)
		policy.set_grasp_prior(None)
		policy.start(_obs().task, 1)
		with pytest.raises(Exception, match="grasp_prior"):
			policy.act(_obs(0, segment_id=1))
		policy.close()


def test_model_without_prior_ignores_it():
	model = _PriorModel(grasp_prior=False)
	policy = ChunkClientPolicy(LocalChunkPredictor(model), mode="sync")
	policy.start(_obs().task, 0)
	policy.set_grasp_prior(encode_prior([0.2, 0.0, 0.01], 0.0, square=True))
	policy.act(_obs(0))
	assert model.priors == [None]
	policy.close()


def test_bad_prior_rejected():
	model = _PriorModel()
	policy = ChunkClientPolicy(LocalChunkPredictor(model), mode="sync")
	policy.start(_obs().task, 0)
	policy.set_grasp_prior([0.2, 0.0, float("nan"), 0.0, 1.0, 1.0])
	with pytest.raises(ValueError, match="grasp_prior"):
		policy.act(_obs(0))
	policy.close()
