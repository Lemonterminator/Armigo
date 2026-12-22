"""SmolVLAGraphRunner: CUDA-graph replay of SmolVLA predict_chunk is bitwise equal to eager.

Needs CUDA (skipped otherwise). The tiny-model tests use no weights. The P0 server test also needs ARMIGO_GPU_TESTS=1
and the P0 checkpoint.
Run with the lerobot env:  PYTHONPATH=src;tests <lerobot python> -m pytest tests/vla/test_smolvla_cuda_graph.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest
from repo_paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "src"))
from digital_twin_armigo.core.local_paths import local_path

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")

TINY_SHAPES = {
	"observation.images.top_rgb_v2": (3, 52, 64),
	"observation.images.top_depth_v2": (3, 52, 64),
	"observation.images.wrist": (3, 48, 64),
}
P0 = local_path("scratch", "smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last")


def _tiny_model():
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead

	torch.manual_seed(0)
	m = SmolVLAWithEndHead(horizon=8, tiny_for_test=True, init_from=None, camera_shapes=TINY_SHAPES)
	return m.to("cuda").eval()


def _batch(bsz: int, seed: int, tasks: list[str]) -> dict:
	g = torch.Generator().manual_seed(seed)
	b = {k: torch.rand((bsz, *s), generator=g).cuda() for k, s in TINY_SHAPES.items()}
	b["observation.state"] = torch.randn((bsz, 38), generator=g).cuda()
	b["task"] = tasks
	return b


def test_graph_matches_eager_bitwise_across_replays_and_batch_sizes():
	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner

	model = _tiny_model()
	runner = SmolVLAGraphRunner(model)
	max_ad = int(model.policy.config.max_action_dim)
	cases = [
		(1, 1, ["Move the held brick above the green plate and hold it there."]),
		(1, 2, ["Move the held brick above the pink plate and hold it there."]),
		(
			2,
			3,
			[
				"Move the held brick above the green plate and hold it there.",
				"Move the held brick above the pink plate and hold it there.",
			],
		),
		(1, 4, ["Move the held brick above the green plate and hold it there."]),
	]
	for bsz, seed, tasks in cases:
		b = _batch(bsz, seed, tasks)
		noise = torch.randn((bsz, model.horizon, max_ad), generator=torch.Generator().manual_seed(100 + seed))
		with torch.inference_mode():
			a_e, p_e = model.predict_chunk(b, noise=noise)
			pooled_e = model.last_pooled_prefix.clone()
			a_g, p_g = runner.predict_chunk(b, noise=noise)
			pooled_g = model.last_pooled_prefix.clone()
		assert torch.equal(a_e, a_g), (bsz, seed, float((a_e - a_g).abs().max()))
		assert torch.equal(p_e, p_g)
		assert torch.equal(pooled_e, pooled_g)
	assert runner.captured_batch_sizes() == [1, 2]


def test_graph_noise_none_matches_eager_draw():
	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner

	model = _tiny_model()
	runner = SmolVLAGraphRunner(model)
	b = _batch(1, 7, ["Move the held brick above the green plate and hold it there."])
	with torch.inference_mode():
		runner.predict_chunk(b)  # capture first, so the RNG draws below line up
		torch.manual_seed(123)
		a_e, _ = model.predict_chunk(b)
		torch.manual_seed(123)
		a_g, _ = runner.predict_chunk(b)
	assert torch.equal(a_e, a_g)


def test_graph_rejects_shape_change():
	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner

	model = _tiny_model()
	runner = SmolVLAGraphRunner(model)
	b = _batch(1, 1, ["Move the held brick above the green plate and hold it there."])
	with torch.inference_mode():
		runner.predict_chunk(b)
		b["observation.images.wrist"] = torch.rand((1, 3, 52, 64), device="cuda")
		with pytest.raises(ValueError, match="shape"):
			runner.predict_chunk(b)


@pytest.mark.skipif(os.environ.get("ARMIGO_GPU_TESTS") != "1" or not P0.is_dir(), reason="P0 GPU comparison is opt-in")
def test_p0_server_cuda_graph_bitwise():
	spec = importlib.util.spec_from_file_location(
		"sort_policy_server_cg", REPO_ROOT / "scripts/vla/sort_policy_server.py"
	)
	sps = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(sps)
	from test_vla_sort_batched_server import _payloads

	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner

	model, _ = sps.load_sort_model(
		ckpt=P0, init_from=None, normalizer_path=None, init_seed=20261202, device="cuda", precision="bf16"
	)
	eager = sps.SortChunkPredictor(model, device="cuda", source_label="eager")
	graph = sps.SortChunkPredictor(model, device="cuda", source_label="graph", runner=SmolVLAGraphRunner(model))
	for p in _payloads(6, seed=3):
		e, g = eager.predict(p), graph.predict(p)
		assert np.array_equal(np.asarray(e["actions"]), np.asarray(g["actions"]))
		assert np.array_equal(np.asarray(e["end_step_probs"]), np.asarray(g["end_step_probs"]))
