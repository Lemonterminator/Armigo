import numpy as np
import pytest

pytest.importorskip("mujoco")

from digital_twin_armigo.agent.lift_reshape import LIFT_FRAMES, command_peak, reshape_lift
from digital_twin_armigo.agent.twin_mujoco import sample_case
from digital_twin_armigo.core.constants import SO101_MJCF_DIR
from digital_twin_armigo.mujoco_cell.cell import Cell
from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics


@pytest.fixture(scope="module")
def kin():
	with Cell(sample_case(700001, False, 0), SO101_MJCF_DIR, render_enabled=False, assisted_grasp=False) as cell:
		yield Kinematics(cell)


def _commands():
	commands = np.tile([0.3, 0.25, 0.7, -0.8, 0.15, 0.07], (34, 1))
	delta = 0.0007 * np.arange(len(commands))
	delta[8] += 0.012
	commands[:, 1] += delta
	commands[:, 3] -= delta
	commands[:, 5] += np.linspace(0.0, 0.005, len(commands))
	return commands[:2], commands[2:]


def test_reshape_changes_only_the_vertical_shape_in_private_kinematics(kin):
	previous, native = _commands()
	before = native.copy()
	cap = 0.2
	assert command_peak(kin, previous, native) > cap
	new, status = reshape_lift(kin, previous, native, cap)
	assert status == "applied"
	assert command_peak(kin, previous, new) <= cap + 1e-6
	np.testing.assert_array_equal(native, before)
	np.testing.assert_array_equal(new[:, 4:], native[:, 4:])
	np.testing.assert_array_equal(new[LIFT_FRAMES - 2 :], native[LIFT_FRAMES - 2 :])
	assert not np.array_equal(new, native)
	for old_q, new_q in zip(native, new, strict=True):
		old_xyz, old_rotation = kin.site_pose(old_q)
		new_xyz, new_rotation = kin.site_pose(new_q)
		np.testing.assert_allclose(new_xyz[:2], old_xyz[:2], atol=1e-9, rtol=0.0)
		np.testing.assert_allclose(new_rotation, old_rotation, atol=1e-8, rtol=0.0)


@pytest.mark.parametrize(
	("length", "cap", "expected"),
	[(23, 0.2, "short_chunk"), (32, 0.0, "invalid_acceleration_cap"), (32, 1e-9, "endpoints_infeasible")],
)
def test_reshape_bypasses_the_entire_block_on_preflight_failure(kin, length, cap, expected):
	previous, native = _commands()
	native = native[:length]
	new, status = reshape_lift(kin, previous, native, cap)
	assert status == expected
	np.testing.assert_array_equal(new, native)


def test_reshape_preserves_commands_already_within_cap(kin):
	previous, native = _commands()
	new, status = reshape_lift(kin, previous, native, command_peak(kin, previous, native) + 1e-6)
	assert status == "within_cap"
	np.testing.assert_array_equal(new, native)
