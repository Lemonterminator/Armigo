"""Grasp-prior token for the grasp-only ACT (docs/vla/ACT_GRASP_PLAN_FINAL_2026-11-27.md §4.2).

Model tests need torch + lerobot: ``E:\\il\\lerobot-cuda\\Scripts\\python.exe -m pytest tests/vla/test_vla_grasp_prior.py``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from repo_paths import REPO_ROOT, TESTS_DIR

ROOT = REPO_ROOT
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.grasp_prior import (
	PRIOR_DIM,
	PRIOR_NOISE_PRESETS,
	encode_prior,
	noisy_prior,
	sample_bias,
	xyz_stats,
)

ENTRY = {"position_m": [0.2, -0.03, 0.00947], "yaw_deg": 30.0, "square": True, "valid": True}


def test_encode_folds_symmetry():
	a = encode_prior([0.2, 0.0, 0.01], math.radians(10.0), square=True)
	b = encode_prior([0.2, 0.0, 0.01], math.radians(100.0), square=True)  # +90 deg: same square footprint
	np.testing.assert_allclose(a, b, atol=1e-6)
	c = encode_prior([0.2, 0.0, 0.01], math.radians(100.0), square=False)
	d = encode_prior([0.2, 0.0, 0.01], math.radians(280.0), square=False)  # +180 deg: same oblong footprint
	np.testing.assert_allclose(c, d, atol=1e-6)
	assert a.shape == (PRIOR_DIM,) and a[5] == 1.0


def test_invalid_prior_is_all_zero():
	assert not encode_prior([1, 2, 3], 0.5, square=False, valid=False).any()


def test_plan_v2_mixture_matches_its_spec():
	rng = np.random.default_rng(0)
	noise = PRIOR_NOISE_PRESETS["plan-v2"]
	draws = [sample_bias(rng, noise) for _ in range(20000)]
	comp = np.array([d[3] for d in draws])
	frac = np.bincount(comp, minlength=4) / len(comp)
	np.testing.assert_allclose(frac, [0.50, 0.35, 0.10, 0.05], atol=0.015)
	r_mm = np.array([np.linalg.norm(d[0][:2]) * 1000 for d in draws])
	assert 1.4 < np.median(r_mm[comp == 0]) < 1.8  # Rayleigh(1.35) median 1.59
	assert r_mm[comp == 1].min() >= 2.0 and r_mm[comp == 1].max() <= 6.0
	assert r_mm[comp == 2].min() >= 6.0 and r_mm[comp == 2].max() <= 12.0
	assert not any(d[2] for d in draws if d[3] == 3)


def test_noisy_prior_without_rng_is_the_truth():
	v = noisy_prior(ENTRY, None, PRIOR_NOISE_PRESETS["plan-v2"])
	np.testing.assert_allclose(v[:3], ENTRY["position_m"], atol=1e-7)


def test_xyz_stats_floors_the_constant_height():
	mean, std = xyz_stats({0: ENTRY, 1: {**ENTRY, "position_m": [0.25, 0.03, 0.00947]}})
	assert std[2] == pytest.approx(0.005)
	assert mean[0] == pytest.approx(0.225)


_HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("lerobot") is not None
needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="needs torch and lerobot (run under E:/il/lerobot-cuda)")


def _shapes():
	from digital_twin_armigo.vla.contract import STUDENT_CAMERAS

	return {cam: (3, 32, 32) for cam in STUDENT_CAMERAS}


def _model(grasp_prior: bool):
	import torch

	from digital_twin_armigo.vla.models import ACTWithEndHead

	torch.manual_seed(0)
	return ACTWithEndHead(
		horizon=8,
		tiny_for_test=True,
		camera_shapes=_shapes(),
		grasp_prior=grasp_prior,
		prior_xyz_mean=[0.2, 0.0, 0.0095],
		prior_xyz_std=[0.03, 0.04, 0.005],
	)


def _batch(prior: np.ndarray | None):
	import torch

	from digital_twin_armigo.vla.contract import STUDENT_CAMERAS, encode_state

	q = np.zeros(6)
	s = encode_state(q, q, q, 0.5, "grasp", bowl="")
	torch.manual_seed(1)
	b = {cam: torch.rand(1, *_shapes()[cam]) for cam in STUDENT_CAMERAS}
	b["observation.state"] = torch.from_numpy(s)[None]
	if prior is not None:
		b["observation.grasp_prior"] = torch.from_numpy(prior)[None]
	return b


@needs_torch
def test_prior_token_is_standardised_and_masked():
	m = _model(True)
	act = m._prepare_act_batch(_batch(encode_prior([0.23, 0.04, 0.0095], 0.0, True)), include_action=False)
	env = act["observation.environment_state"][0].tolist()
	assert env[0] == pytest.approx(1.0, abs=1e-5) and env[1] == pytest.approx(1.0, abs=1e-5)
	assert env[2] == pytest.approx(0.0, abs=1e-5) and env[5] == 1.0
	act0 = m._prepare_act_batch(
		_batch(encode_prior([0.23, 0.04, 0.0095], 0.0, True, valid=False)), include_action=False
	)
	assert not act0["observation.environment_state"].any()  # valid=0: not -mean/std


@needs_torch
def test_prior_changes_the_prediction_and_gets_gradient():
	import torch

	m = _model(True)
	torch.nn.init.normal_(m.policy.model.encoder_env_state_input_proj.weight, std=1.0)
	a1, _ = m.predict_chunk(_batch(encode_prior([0.20, 0.00, 0.0095], 0.0, True)))
	a2, _ = m.predict_chunk(_batch(encode_prior([0.25, 0.05, 0.0095], 0.3, True)))
	assert not torch.allclose(a1, a2)
	m.train()
	b = _batch(encode_prior([0.2, 0.0, 0.0095], 0.0, True))
	b["action"] = torch.zeros(1, 8, 6)
	b["action_mask"] = torch.ones(1, 8, dtype=torch.bool)
	b["end_step_target"] = torch.tensor([3])
	loss, _ = m(b)
	loss.backward()
	assert m.policy.model.encoder_env_state_input_proj.weight.grad.abs().sum() > 0


@needs_torch
def test_expand_save_load_round_trip_and_param_groups():
	import torch

	from digital_twin_armigo.vla.models import (
		ENV_PROJ_PREFIX,
		POS_EMBED_KEY,
		ACTWithEndHead,
		load_act_weights_expanding,
	)

	src = _model(False)
	dst = _model(True)
	fresh = load_act_weights_expanding(dst, src.state_dict())
	assert any(ENV_PROJ_PREFIX in f for f in fresh) and "_prior_xyz_mean" in fresh
	n_old = src.state_dict()[POS_EMBED_KEY].shape[0]
	assert torch.equal(dst.state_dict()[POS_EMBED_KEY][:n_old], src.state_dict()[POS_EMBED_KEY])
	assert dst._prior_xyz_std.tolist() == pytest.approx([0.03, 0.04, 0.005])

	groups = dst.get_optim_param_groups(1e-5, end_head_lr=1e-3, env_token_lr=2e-4)
	env = [g for g in groups if g["lr"] == 2e-4]
	assert len(env) == 1 and sum(p.numel() for p in env[0]["params"]) == sum(
		p.numel() for n, p in dst.named_parameters() if n.startswith(ENV_PROJ_PREFIX)
	)

	b = _batch(encode_prior([0.22, 0.01, 0.0095], 0.2, True))
	with tempfile.TemporaryDirectory() as td:
		dst.save_checkpoint(Path(td) / "ck")
		back = ACTWithEndHead.load_checkpoint(Path(td) / "ck")
		assert back.grasp_prior and back._prior_xyz_mean.tolist() == pytest.approx([0.2, 0.0, 0.0095])
		torch.testing.assert_close(back.predict_chunk(b)[0], dst.predict_chunk(b)[0])


@needs_torch
def test_dataset_emits_prior_and_validation_is_deterministic():
	import torch

	from digital_twin_armigo.vla.dataset import SegmentChunkDataset

	sys.path.insert(0, str(TESTS_DIR / "vla"))
	from test_vla_s9_losses import _make_synthetic_episode

	eps = [_make_synthetic_episode(i, [("grasp", 0, 6, "done", {}), ("lift", 6, 10, "done", {})]) for i in (0, 1)]
	entries = {0: ENTRY, 1: {**ENTRY, "position_m": [0.25, 0.02, 0.00947], "square": False}}
	kw = {"episodes_data": eps, "horizon": 8, "grasp_prior_entries": entries, "grasp_prior_noise": "plan-v2"}
	val = SegmentChunkDataset(**kw, grasp_prior_deterministic=True, grasp_prior_seed=7)
	again = SegmentChunkDataset(**kw, grasp_prior_deterministic=True, grasp_prior_seed=7)
	x = val[3]["observation.grasp_prior"]
	assert x.shape == (PRIOR_DIM,) and torch.equal(x, again[3]["observation.grasp_prior"])
	train = SegmentChunkDataset(**kw)
	draws = torch.stack([train[3]["observation.grasp_prior"] for _ in range(20)])
	assert draws[:, 0].std() > 0  # a fresh bias per draw
	assert val.summary()["grasp_prior"]["noise"]["name"] == "plan-v2"
	from digital_twin_armigo.vla.dataset import vla_collate_fn

	assert vla_collate_fn([val[0], val[1]])["observation.grasp_prior"].shape == (2, PRIOR_DIM)
	with pytest.raises(KeyError):
		SegmentChunkDataset(episodes_data=eps, horizon=8, grasp_prior_entries={0: ENTRY})


@needs_torch
def test_uint8_images_match_float_path():
	import torch

	from digital_twin_armigo.vla.dataset import SegmentChunkDataset

	sys.path.insert(0, str(TESTS_DIR / "vla"))
	from test_vla_s9_losses import _make_synthetic_episode

	eps = [_make_synthetic_episode(0, [("grasp", 0, 6, "done", {})])]
	f32 = SegmentChunkDataset(episodes_data=eps, horizon=8)
	u8 = SegmentChunkDataset(episodes_data=eps, horizon=8, uint8_images=True)
	m = _model(False)
	for cam in f32[2]:
		if not cam.startswith("observation.images."):
			continue
		assert u8[2][cam].dtype == torch.uint8
		torch.testing.assert_close(u8[2][cam].float() / 255.0, f32[2][cam], atol=1 / 255, rtol=0)
	b8, b32 = _batch(None), _batch(None)
	for cam in [k for k in b8 if k.startswith("observation.images.")]:
		b8[cam] = (b32[cam] * 255).round().to(torch.uint8)
		b32[cam] = b8[cam].float() / 255.0
	torch.testing.assert_close(m.predict_chunk(b8)[0], m.predict_chunk(b32)[0])
	with pytest.raises(ValueError):
		SegmentChunkDataset(episodes_data=eps, horizon=8, uint8_images=True, augment=True)


@needs_torch
def test_checkpoint_records_the_input_contract_and_the_server_serves_it():
	"""A v3-trained ACT must be served under v3: without the contract in vla_config.json the server fell back to v2
	and set the bowl one-hot's empty class (observation.state[31]), shifting every grasp ~2 cm short (G0, 2026-11-27)."""
	from digital_twin_armigo.vla.models import ACTWithEndHead
	from digital_twin_armigo.vla.server import LocalChunkPredictor, _infer_checkpoint_contract

	m = _model(True)
	with tempfile.TemporaryDirectory() as td:
		m.save_checkpoint(Path(td) / "legacy")
		assert _infer_checkpoint_contract(Path(td) / "legacy").version == "v2"  # the legacy default, now warned
		m.input_contract = "v3"
		m.save_checkpoint(Path(td) / "ck")
		assert _infer_checkpoint_contract(Path(td) / "ck").version == "v3"
		back = ACTWithEndHead.load_checkpoint(Path(td) / "ck")
		assert back.input_contract == "v3"
		served = LocalChunkPredictor.from_checkpoint(Path(td) / "ck", device="cpu")
		assert served.zero_bowl is True and served.input_contract.version == "v3"


@needs_torch
def test_training_contract_refuses_mixed_data_and_a_mismatched_init(tmp_path):
	import json as _json

	spec = importlib.util.spec_from_file_location("vla_train", ROOT / "scripts/vla/train.py")
	train = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(train)

	class _DS:
		def __init__(self, v):
			self.v = v

		def input_contract_versions(self):
			return set(self.v)

	assert train._training_contract(_DS({"v3"}), _DS({"v3"}), None) == "v3"
	with pytest.raises(ValueError, match="mixes"):
		train._training_contract(_DS({"v3"}), _DS({"v2"}), None)
	(tmp_path / "vla_config.json").write_text(_json.dumps({"input_contract": "v2"}), encoding="utf-8")
	with pytest.raises(ValueError, match="trained under input contract v2"):
		train._training_contract(_DS({"v3"}), None, str(tmp_path))
