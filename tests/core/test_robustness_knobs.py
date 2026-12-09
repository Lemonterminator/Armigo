"""Robustness-eval knobs: physics perturbation shared by MuJoCo and the Isaac payload, and the grasp-prior offset."""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo.agent.twin_mujoco import sample_case

REPO = REPO_ROOT


def _v3(seed: int = 5100122):
	return dataclasses.replace(sample_case(seed, False, 2, {"scene": "v3", "split": "train"}), clutter=[])


def test_isaac_payload_carries_the_cells_mass_and_friction_perturbation():
	pytest.importorskip("mujoco")
	from digital_twin_armigo.core.constants import SO101_MJCF_DIR
	from digital_twin_armigo.core.physics import load_physics_spec
	from digital_twin_armigo.isaac_bridge.client import scene_payload
	from digital_twin_armigo.mujoco_cell import Cell

	lay, spec = _v3(), load_physics_spec()
	plain = Cell(lay, SO101_MJCF_DIR, physics=spec, render_enabled=False)
	pert = Cell(lay, SO101_MJCF_DIR, physics=spec, render_enabled=False, mass_scale=1.5, friction_scale=0.7)
	try:
		p0, p1 = scene_payload(lay, plain), scene_payload(lay, pert)
		assert "friction_scale" not in p0  # unperturbed payloads (and their scene signature) are unchanged
		assert p1["friction_scale"] == pytest.approx(0.7)
		assert p1["brick"]["mass_kg"] == pytest.approx(1.5 * p0["brick"]["mass_kg"])
		# the MuJoCo cell applies the same perturbation
		assert pert.model.body_mass[pert.brick_body] == pytest.approx(1.5 * plain.model.body_mass[plain.brick_body])
	finally:
		plain.close()
		pert.close()


def test_eval_cell_factory_wraps_the_engine_with_the_perturbation():
	spec = importlib.util.spec_from_file_location("eval_act_grasp_under_test", REPO / "scripts/vla/eval_act_grasp.py")
	mod = importlib.util.module_from_spec(spec)
	sys.modules[spec.name] = mod
	spec.loader.exec_module(mod)
	assert mod._cell_factory("mujoco", Path("x")) is None
	f = mod._cell_factory("mujoco", Path("x"), (1.4, 0.75))
	assert isinstance(f, partial) and f.keywords == {"mass_scale": 1.4, "friction_scale": 0.75}


def test_prior_offset_is_seeded_and_has_the_requested_size():
	from digital_twin_armigo.agent.act_grasp import HybridTwin

	twin = object.__new__(HybridTwin)  # only the offset helper: no simulator
	pos, yaw = np.array([0.2, 0.1, 0.01]), 0.3
	assert twin._offset_prior(pos, yaw) == (pos, yaw)  # default: unchanged
	twin.prior_offset_mm, twin.prior_yaw_offset_deg, twin.prior_offset_seed = 5.0, 10.0, 5100122
	p1, y1 = twin._offset_prior(pos, yaw)
	p2, y2 = twin._offset_prior(pos, yaw)
	assert np.allclose(p1, p2) and y1 == y2  # the same seed: the same direction for every arm
	assert np.linalg.norm((p1 - pos)[:2]) == pytest.approx(0.005) and p1[2] == pos[2]
	assert abs(y1 - yaw) == pytest.approx(math.radians(10.0))
	twin.prior_offset_seed = 5100123
	p3, _ = twin._offset_prior(pos, yaw)
	assert not np.allclose(p3, p1)


def test_isaac_payload_builds_v3_clutter_and_extra_bowls():
	pytest.importorskip("mujoco")
	from digital_twin_armigo.core.constants import SO101_MJCF_DIR
	from digital_twin_armigo.core.physics import load_physics_spec
	from digital_twin_armigo.isaac_bridge.client import scene_payload
	from digital_twin_armigo.mujoco_cell import Cell

	spec = load_physics_spec()
	lay = next(
		lay
		for s in range(5100001, 5100201)
		for lay in (sample_case(s, bool(s % 2), s % 6, {"scene": "v3", "split": "train", "cameras": "drift"}),)
		if lay.clutter and lay.extra_bowls
	)
	cell = Cell(lay, SO101_MJCF_DIR, physics=spec, render_enabled=False, mass_scale=1.2)
	try:
		p = scene_payload(lay, cell)
	finally:
		cell.close()
	assert len(p["clutter"]) == len(lay.clutter) and len(p["extra_bowls"]) == len(lay.extra_bowls)
	c0, (x, y, yaw, r, g, b) = p["clutter"][0], lay.clutter[0]
	assert c0["pos"][:2] == [x, y] and c0["rgb"] == [r, g, b]
	assert c0["mass_kg"] == pytest.approx(1.2 * spec.bricks["2x2"].mass_kg)
	assert c0["quat_xyzw"][2] == pytest.approx(math.sin(yaw / 2))
	_name, ex, ey, ergb = lay.extra_bowls[0]
	assert p["extra_bowls"][0]["xy"] == [ex, ey] and p["extra_bowls"][0]["rgb"] == [float(v) for v in ergb]
	plain = _v3()  # no clutter, no extra bowl: the keys are absent (payload signature unchanged)
	cell = Cell(plain, SO101_MJCF_DIR, physics=spec, render_enabled=False)
	try:
		assert "clutter" not in scene_payload(plain, cell) and "extra_bowls" not in scene_payload(plain, cell)
	finally:
		cell.close()
