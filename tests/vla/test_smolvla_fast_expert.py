"""Tests for vla/smolvla_fast_expert.py: cross-attention K/V hoisting (bitwise) and fused expert projections.

Needs CUDA, torch and lerobot (skipped otherwise). The tiny model has one self-attention and one cross-attention
expert layer, so both code paths run. The P0 test also needs ARMIGO_GPU_TESTS=1 and the P0 checkpoint.
Run with the lerobot env:  PYTHONPATH=src;tests <lerobot python> -m pytest tests/vla/test_smolvla_fast_expert.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest
from repo_paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "src"))
from digital_twin_armigo.core.local_paths import local_path

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TINY_SHAPES = {
	"observation.images.top_rgb_v2": (3, 52, 64),
	"observation.images.top_depth_v2": (3, 52, 64),
	"observation.images.wrist": (3, 48, 64),
}
P0 = local_path("scratch", "smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last")
TASKS = [
	"Move the held brick above the green plate and hold it there.",
	"Move the held brick above the pink plate and hold it there.",
]


def _tiny_model():
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead

	torch.manual_seed(0)
	m = SmolVLAWithEndHead(horizon=8, tiny_for_test=True, init_from=None, camera_shapes=TINY_SHAPES)
	return m.to("cuda").eval()


def _batch(bsz: int, seed: int) -> dict:
	g = torch.Generator().manual_seed(seed)
	b = {k: torch.rand((bsz, *s), generator=g).cuda() for k, s in TINY_SHAPES.items()}
	b["observation.state"] = torch.randn((bsz, 38), generator=g).cuda()
	b["task"] = [TASKS[i % 2] for i in range(bsz)]
	return b


def _run(model, predict, bsz: int, seed: int):
	b = _batch(bsz, seed)
	max_ad = int(model.policy.config.max_action_dim)
	noise = torch.randn((bsz, model.horizon, max_ad), generator=torch.Generator().manual_seed(100 + seed))
	with torch.inference_mode():
		a, p = predict(b, noise=noise)
		return a.clone(), p.clone(), model.last_pooled_prefix.clone()


def test_tiny_model_has_self_and_cross_expert_layers():
	from digital_twin_armigo.vla.smolvla_fast_expert import _is_cross_layer

	vwe = _tiny_model().policy.model.vlm_with_expert
	kinds = {_is_cross_layer(vwe, i) for i in range(vwe.num_vlm_layers)}
	assert kinds == {True, False}


@pytest.mark.parametrize("graph", [False, True])
def test_hoist_cross_kv_is_bitwise(graph: bool):
	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner
	from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

	ref = _tiny_model()
	fast = _tiny_model()
	assert apply_fast_expert(fast, hoist_kv=True) == ["hoist_cross_kv"]
	predict = SmolVLAGraphRunner(fast).predict_chunk if graph else fast.predict_chunk
	for bsz, seed in ((1, 1), (2, 2), (1, 3)):
		a0, p0, f0 = _run(ref, ref.predict_chunk, bsz, seed)
		a1, p1, f1 = _run(fast, predict, bsz, seed)
		assert torch.equal(a0, a1), (bsz, seed, float((a0 - a1).abs().max()))
		assert torch.equal(p0, p1)
		assert torch.equal(f0, f1)


def test_hoist_cross_kv_skips_the_per_step_projections():
	from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

	def kv_calls(model) -> int:
		vwe = model.policy.model.vlm_with_expert
		cross = [
			vwe.lm_expert.layers[i].self_attn
			for i in range(vwe.num_vlm_layers)
			if i % vwe.self_attn_every_n_layers != 0
		]
		n = [0]
		hooks = [
			m.register_forward_hook(lambda *_: n.__setitem__(0, n[0] + 1)) for a in cross for m in (a.k_proj, a.v_proj)
		]
		_run(model, model.predict_chunk, 1, 5)
		for h in hooks:
			h.remove()
		return n[0]

	ref, fast = _tiny_model(), _tiny_model()
	apply_fast_expert(fast, hoist_kv=True)
	steps = int(ref.policy.config.num_steps)
	n_cross = sum(1 for i in range(ref.policy.model.vlm_with_expert.num_vlm_layers) if i % 2)
	assert kv_calls(ref) == 2 * n_cross * steps
	assert kv_calls(fast) == 2 * n_cross


def test_fused_projections_close_and_graph_consistent():
	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner
	from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

	ref = _tiny_model()
	fast = _tiny_model()
	assert apply_fast_expert(fast, hoist_kv=True, fuse_proj=True) == ["hoist_cross_kv", "fuse_expert_proj"]
	runner = SmolVLAGraphRunner(fast)
	for bsz, seed in ((1, 1), (2, 2)):
		a0, p0, f0 = _run(ref, ref.predict_chunk, bsz, seed)
		a1, p1, f1 = _run(fast, fast.predict_chunk, bsz, seed)
		a2, p2, f2 = _run(fast, runner.predict_chunk, bsz, seed)
		# same function, one wider GEMM: equal up to bf16 GEMM rounding
		assert torch.allclose(a0, a1, atol=2e-2, rtol=0), float((a0 - a1).abs().max())
		assert torch.equal(f0, f1)  # the prefix (pooled features) is untouched
		# the CUDA graph replays exactly the patched eager kernels
		assert torch.equal(a1, a2) and torch.equal(p1, p2) and torch.equal(f1, f2)


def test_fused_mlp_and_qkv_reduce_gemm_launches():
	from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

	def linear_calls(model) -> int:
		n = [0]
		hooks = [
			m.register_forward_hook(lambda *_: n.__setitem__(0, n[0] + 1))
			for m in model.policy.model.vlm_with_expert.lm_expert.modules()
			if isinstance(m, torch.nn.Linear)
		]
		_run(model, model.predict_chunk, 1, 6)
		for h in hooks:
			h.remove()
		return n[0]

	ref, fast = _tiny_model(), _tiny_model()
	apply_fast_expert(fast, hoist_kv=False, fuse_proj=True)
	vwe = ref.policy.model.vlm_with_expert
	n_layers, n_self = vwe.num_vlm_layers, sum(1 for i in range(vwe.num_vlm_layers) if i % 2 == 0)
	steps = int(ref.policy.config.num_steps)
	# per step: gate+up of every layer and q+k+v of every self-attention layer no longer go through nn.Linear
	assert linear_calls(ref) - linear_calls(fast) == steps * (2 * n_layers + 3 * n_self)


def test_patches_are_idempotent_and_refuse_swapped_attention():
	from digital_twin_armigo.vla.smolvla_cuda_graph import use_sdpa_attention
	from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

	m = _tiny_model()
	apply_fast_expert(m, hoist_kv=True, fuse_proj=True)
	fwd = m.policy.model.vlm_with_expert.forward
	apply_fast_expert(m, hoist_kv=True, fuse_proj=True)
	assert m.policy.model.vlm_with_expert.forward is fwd
	s = _tiny_model()
	use_sdpa_attention(s)
	with pytest.raises(ValueError, match="eager attention"):
		apply_fast_expert(s, hoist_kv=True)


@pytest.mark.skipif(os.environ.get("ARMIGO_GPU_TESTS") != "1" or not P0.is_dir(), reason="P0 GPU comparison is opt-in")
def test_p0_server_hoist_bitwise_batch1_and_padded_batch8():
	spec = importlib.util.spec_from_file_location(
		"sort_policy_server_fx", REPO_ROOT / "scripts/vla/sort_policy_server.py"
	)
	sps = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(sps)
	from test_vla_sort_batched_server import _payloads

	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner
	from digital_twin_armigo.vla.smolvla_fast_expert import apply_fast_expert

	def load():
		m, _ = sps.load_sort_model(
			ckpt=P0, init_from=None, normalizer_path=None, init_seed=20261202, device="cuda", precision="bf16"
		)
		return m

	ref_m, fast_m = load(), load()
	apply_fast_expert(fast_m, hoist_kv=True)
	ref = sps.BatchedSortChunkPredictor(
		ref_m, device="cuda", source_label="ref", max_batch=8, pad_to_max=True, runner=SmolVLAGraphRunner(ref_m)
	)
	fast = sps.BatchedSortChunkPredictor(
		fast_m, device="cuda", source_label="fast", max_batch=8, pad_to_max=True, runner=SmolVLAGraphRunner(fast_m)
	)
	import numpy as np

	for p in _payloads(4, seed=5):
		r, f = ref.predict(p), fast.predict(p)
		assert np.array_equal(np.asarray(r["actions"]), np.asarray(f["actions"]))
		assert np.array_equal(np.asarray(r["end_step_probs"]), np.asarray(f["end_step_probs"]))
