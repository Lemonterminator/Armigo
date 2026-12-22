import sys

import numpy as np
from repo_paths import REPO_ROOT

REPO = REPO_ROOT


def test_real_joint_conversion_round_trip_and_sampling_deterministic():
	sys.path.insert(0, str(REPO / "scripts" / "perception"))
	import realism_compare as rc

	state = np.array([10.0, 45.0, -60.0, 30.0, -20.0, 50.0])  # LeRobot units: -100..100, gripper 0..100
	q_rad = rc.real_state_to_mjcf_rad(state)
	assert q_rad.shape == (6,)
	assert np.all(np.abs(q_rad) < np.pi + 0.1)
	back = rc.mjcf_rad_to_real_state(q_rad)
	assert np.allclose(back, state, atol=1e-3)

	a = rc.sample_frame_indices(37515, 16, seed=7)
	b = rc.sample_frame_indices(37515, 16, seed=7)
	assert a == b and len(a) == 16 and len(set(a)) == 16

	img = np.zeros((480, 640, 3), dtype=np.uint8)
	strip = rc.make_triptych(img, np.zeros((480, 640, 3), dtype=np.uint8), img)
	assert strip.shape == (480, 640 * 3, 3)
