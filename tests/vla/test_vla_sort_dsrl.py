"""DSRL numpy helpers: init actor stays near P1's noise, reward ordering, transition files."""

from __future__ import annotations

import numpy as np

from digital_twin_armigo.vla.dsrl import (
	LATENT_DIMS,
	LATENT_HORIZON,
	LOW_DIM,
	NumpyLatentActor,
	branch_reward,
	low_dim_obs,
	save_branch_transitions,
	write_init_actor,
)


def test_init_actor_is_bounded_unit_noise(tmp_path):
	write_init_actor(tmp_path / "a.npz", 16)
	actor = NumpyLatentActor(tmp_path / "a.npz", seed=1)
	low = low_dim_obs(np.zeros(6), np.zeros(6), np.zeros(6), 0.06, 30, "pink")
	assert low.shape == (LOW_DIM,)
	ws = np.stack([actor.act(np.ones(16), low) for _ in range(50)])
	assert ws.shape == (50, LATENT_HORIZON, LATENT_DIMS)
	assert np.abs(ws).max() <= 1.5
	assert 0.85 < ws.std() < 1.05
	det = NumpyLatentActor(tmp_path / "a.npz", mode="det")
	assert np.all(det.act(np.ones(16), low) == 0.0)


def test_branch_reward_ordering():
	fast = {"outcome": "ready_accepted", "success": True, "ready_frame": 150}
	slow = {"outcome": "ready_accepted", "success": True, "ready_frame": 400}
	assert branch_reward(fast, 500) > branch_reward(slow, 500) > branch_reward({"outcome": "timeout"}, 500) == 0.0
	assert branch_reward({"outcome": "wrong_plate_ready:pink", "wrong_plate_ready": True}, 500) == -1.0
	assert branch_reward({"outcome": "ready_accepted", "success": False, "collision_any": True}, 500) == -1.0
	assert branch_reward({"outcome": "brick_lost", "brick_lost": True}, 500) == -1.0


def test_save_branch_transitions(tmp_path):
	trace = {
		"feat": [np.ones(8, np.float16)] * 3,
		"low": [np.zeros(LOW_DIM, np.float32)] * 3,
		"w": [np.zeros((50, 6), np.float32)] * 3,
		"step": [10, 20, 30],
	}
	n = save_branch_transitions(
		tmp_path / "b.npz", trace, 0.7, {"success": True, "outcome": "ready_accepted", "ready_frame": 33}
	)
	z = np.load(tmp_path / "b.npz")
	assert (
		n == 3 and z["feat"].shape == (3, 8) and float(z["reward"]) == np.float32(0.7) and int(z["ready_frame"]) == 33
	)
