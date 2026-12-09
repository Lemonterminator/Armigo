"""Contact / gripper domain randomisation: off by default, deterministic per layout, in range."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from digital_twin_armigo.agent.twin_mujoco import sample_case
from digital_twin_armigo.core.constants import SO101_MJCF_DIR
from digital_twin_armigo.core.physics import load_physics_spec
from digital_twin_armigo.mujoco_cell import Cell
from digital_twin_armigo.mujoco_cell.contact_dr import (
	MIN_TC,
	PRESETS,
	ContactDR,
	ContactDRConfig,
	ContactDRFactory,
	layout_seed,
)


def _cell(layout, **kw):
	return Cell(layout, SO101_MJCF_DIR, physics=load_physics_spec(), render_enabled=False, assisted_grasp=False, **kw)


def _arrays(c):
	m = c.model
	return [
		m.geom_solref.copy(),
		m.geom_solimp.copy(),
		m.geom_friction.copy(),
		m.actuator_gainprm.copy(),
		m.actuator_biasprm.copy(),
		m.actuator_forcerange.copy(),
	]


def test_default_and_identity_leave_the_cell_unchanged():
	lay = sample_case(700001, False, 0)
	base = _cell(lay)
	assert base.contact_dr is None and base.close_rate_rad_per_frame is None
	for other in (
		_cell(lay, contact_dr=ContactDR()),
		ContactDRFactory(PRESETS["off"])(lay, SO101_MJCF_DIR, physics=load_physics_spec(), render_enabled=False),
	):
		for a, b in zip(_arrays(base), _arrays(other), strict=True):
			assert np.array_equal(a, b)


def test_sample_is_deterministic_and_in_range():
	cfg = PRESETS["wide"]
	assert cfg.sample(5) == cfg.sample(5) and cfg.sample(5) != cfg.sample(6)
	for s in range(200):
		dr = cfg.sample(s)
		assert cfg.tc_scale[0] <= dr.contact_tc_scale <= cfg.tc_scale[1]
		assert cfg.gripper_effort[0] <= dr.gripper_effort_scale <= cfg.gripper_effort[1]
		assert (
			dr.close_rate_rad_per_frame is None or cfg.close_rate[0] <= dr.close_rate_rad_per_frame <= cfg.close_rate[1]
		)
	assert ContactDRConfig().sample(1).is_identity


def test_dr_cell_changes_contacts_and_gripper():
	lay = sample_case(700002, True, 1)
	dr = ContactDR(
		contact_tc_scale=0.5,
		solimp_hard=1.0,
		pad_friction_scale=1.2,
		gripper_kp_scale=2.0,
		gripper_effort_scale=2.0,
		close_rate_rad_per_frame=0.1,
	)
	base, c = _cell(lay), _cell(lay, contact_dr=dr)
	jaw = sorted(c.moving_jaw_geoms)[0]
	assert c.model.geom_solref[jaw, 0] == pytest.approx(max(MIN_TC, base.model.geom_solref[jaw, 0] * 0.5))
	assert c.model.geom_solimp[jaw, 1] == pytest.approx(0.999)
	assert c.model.geom_friction[jaw, 0] == pytest.approx(base.model.geom_friction[jaw, 0] * 1.2)
	act = 5
	assert c.model.actuator_gainprm[act, 0] == pytest.approx(base.model.actuator_gainprm[act, 0] * 2)
	assert c.model.actuator_forcerange[act, 1] == pytest.approx(base.model.actuator_forcerange[act, 1] * 2)
	q = np.zeros(6)
	q[5] = 0.8
	c.set_joints(q)
	q2 = q.copy()
	q2[5] = -0.5
	c.step(q2)
	assert c.data.ctrl[5] == pytest.approx(0.8 - 0.1)  # closing capped at 0.1 rad / frame
	c.step(np.concatenate([q2[:5], [1.0]]))
	assert c.data.ctrl[5] == pytest.approx(1.0)  # opening is not capped


def test_factory_samples_per_layout():
	cfg = PRESETS["wide"]
	f = ContactDRFactory(cfg)
	l1, l2 = sample_case(700003, False, 0), sample_case(700004, False, 0)
	a = f(l1, SO101_MJCF_DIR, physics=load_physics_spec(), render_enabled=False)
	b = f(l1, SO101_MJCF_DIR, physics=load_physics_spec(), render_enabled=False)
	c = f(l2, SO101_MJCF_DIR, physics=load_physics_spec(), render_enabled=False)
	assert a.contact_dr == b.contact_dr == cfg.sample(layout_seed(l1))
	assert a.contact_dr != c.contact_dr
