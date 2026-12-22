"""Shared batched sort policy server: per-request independence and batched == serial outputs.

CPU test uses the tiny SmolVLA (no weights). The P0 GPU comparison runs only with ARMIGO_GPU_TESTS=1 and the P0
checkpoint present (it reports the bf16 / fp32 max abs differences used in the HW profile report).
Run with the lerobot env:  PYTHONPATH=src;tests <lerobot python> -m pytest tests/vla/test_vla_sort_batched_server.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading

import numpy as np
import pytest
from repo_paths import REPO_ROOT

ROOT = REPO_ROOT
sys.path.insert(0, str(ROOT / "src"))
from digital_twin_armigo.core.local_paths import local_path

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

P0 = local_path("scratch", "smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last")
CAM_SHAPES_HWC = {"top_rgb_v2": (416, 512, 3), "top_depth_v2": (416, 512, 3), "wrist": (480, 640, 3)}


def _sps():
	spec = importlib.util.spec_from_file_location("sort_policy_server_t", ROOT / "scripts/vla/sort_policy_server.py")
	m = importlib.util.module_from_spec(spec)
	assert spec.loader is not None
	spec.loader.exec_module(m)
	return m


def _payloads(n: int, seed: int = 0) -> list[dict]:
	from digital_twin_armigo.vla.server import encode_image
	from digital_twin_armigo.vla.sort_carry import make_sort_task

	rng = np.random.default_rng(seed)
	out = []
	for i in range(n):
		p = {
			"q_t": rng.normal(0, 0.5, 6).astype(np.float32).tolist(),
			"q_prev": rng.normal(0, 0.5, 6).astype(np.float32).tolist(),
			"prev_action": rng.normal(0, 0.5, 6).astype(np.float32).tolist(),
			"gripper_cmd": 0.06,
			"task": make_sort_task("green" if i % 2 == 0 else "pink"),
			"segment_frame": int(10 * i),
		}
		if i % 5 == 4:
			p["zero_flow_noise"] = True
		else:
			p["noise_seed"] = 1000 + 7 * i
		for cam, shp in CAM_SHAPES_HWC.items():
			p[cam] = encode_image(rng.integers(0, 256, shp, dtype=np.uint8), encoding="raw")
		out.append(p)
	return out


def _concurrent(pred, payloads):
	outs: list = [None] * len(payloads)

	def call(i):
		outs[i] = pred.predict(payloads[i])

	ths = [threading.Thread(target=call, args=(i,)) for i in range(len(payloads))]
	for t in ths:
		t.start()
	for t in ths:
		t.join()
	return outs


def _max_diff(ref, outs):
	da = max(
		float(np.max(np.abs(np.asarray(a["actions"]) - np.asarray(b["actions"]))))
		for a, b in zip(ref, outs, strict=True)
	)
	dp = max(
		float(np.max(np.abs(np.asarray(a["end_step_probs"]) - np.asarray(b["end_step_probs"]))))
		for a, b in zip(ref, outs, strict=True)
	)
	return da, dp


def test_batched_matches_serial_tiny_cpu():
	from digital_twin_armigo.vla.contract import STUDENT_CAMERAS, ActionNormalizer
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead

	sps = _sps()
	torch.manual_seed(0)
	shapes = {k: (3, h, w) for k, (h, w, _) in zip(STUDENT_CAMERAS, CAM_SHAPES_HWC.values(), strict=True)}
	model = SmolVLAWithEndHead(
		horizon=50,
		init_from=None,
		normalizer=ActionNormalizer(np.zeros(6), np.ones(6)),
		camera_shapes=shapes,
		tiny_for_test=True,
	)
	model.input_contract = "v3"
	model.eval()
	model.eval_precision = "fp32"
	serial = sps.SortChunkPredictor(model, device="cpu", source_label="t")
	batched = sps.BatchedSortChunkPredictor(model, device="cpu", source_label="t", max_batch=4, max_wait_ms=200.0)
	payloads = _payloads(8)
	ref = [serial.predict(p) for p in payloads]
	outs = _concurrent(batched, payloads)
	assert max(batched.batch_hist) > 1, batched.batch_hist  # requests really were batched
	assert sum(k * v for k, v in batched.batch_hist.items()) == len(payloads)
	da, dp = _max_diff(ref, outs)
	assert da < 1e-4 and dp < 1e-5, (da, dp)
	# per-request noise: same inputs, different seeds -> different chunks; same seed -> identical
	p0 = dict(payloads[0])
	p1 = {**p0, "noise_seed": p0["noise_seed"] + 1}
	a0, a1 = _concurrent(batched, [p0, p1])
	assert np.max(np.abs(np.asarray(a0["actions"]) - np.asarray(a1["actions"]))) > 1e-6
	assert np.allclose(a0["actions"], ref[0]["actions"], atol=1e-4)


@pytest.mark.skipif(
	os.environ.get("ARMIGO_GPU_TESTS") != "1" or not P0.is_dir(),
	reason="GPU P0 comparison only with ARMIGO_GPU_TESTS=1",
)
@pytest.mark.parametrize("precision,tol_act", [("fp32", 6e-3), ("bf16", 2.5e-2)])
def test_batched_matches_serial_p0_gpu(precision, tol_act):
	if not torch.cuda.is_available():
		pytest.skip("no CUDA")
	sps = _sps()
	model, _ = sps.load_sort_model(
		ckpt=P0, init_from=None, normalizer_path=None, init_seed=20261202, device="cuda", precision=precision
	)
	serial = sps.SortChunkPredictor(model, device="cuda", source_label="t")
	batched = sps.BatchedSortChunkPredictor(model, device="cuda", source_label="t", max_batch=8, max_wait_ms=200.0)
	payloads = _payloads(8, seed=1)
	ref = [serial.predict(p) for p in payloads]
	outs = _concurrent(batched, payloads)
	da, dp = _max_diff(ref, outs)
	print(f"[{precision}] batch_hist={batched.batch_hist} max|d actions|={da:.3e} rad max|d end probs|={dp:.3e}")
	assert max(batched.batch_hist) > 1
	assert da < tol_act, da


def test_pad_to_max_is_batch_composition_invariant_tiny_cpu():
	from digital_twin_armigo.vla.contract import STUDENT_CAMERAS, ActionNormalizer
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead

	sps = _sps()
	torch.manual_seed(0)
	shapes = {k: (3, h, w) for k, (h, w, _) in zip(STUDENT_CAMERAS, CAM_SHAPES_HWC.values(), strict=True)}
	model = SmolVLAWithEndHead(
		horizon=50,
		init_from=None,
		normalizer=ActionNormalizer(np.zeros(6), np.ones(6)),
		camera_shapes=shapes,
		tiny_for_test=True,
	)
	model.input_contract = "v3"
	model.eval()
	model.eval_precision = "fp32"
	b = sps.BatchedSortChunkPredictor(
		model, device="cpu", source_label="t", max_batch=4, max_wait_ms=0.0, pad_to_max=True
	)
	payloads = _payloads(3)
	alone = [b.predict(p) for p in payloads]  # each run padded to 4
	assert b.batch_hist == {1: 3}
	from digital_twin_armigo.vla.server import validate_predict_payload

	prep = [
		validate_predict_payload(
			p, expected_shapes=b.expected_shapes, zero_bowl=True, input_contract=b.input_contract, uint8_images=True
		)
		for p in payloads
	]
	acts, probs = b.run_batch(prep, [b._noise_for(p) for p in payloads])
	assert acts.shape[0] == 3
	for i in range(3):
		assert np.max(np.abs(acts[i] - np.asarray(alone[i]["actions"]))) < 1e-5
