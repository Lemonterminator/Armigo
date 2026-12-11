"""Tests for vla/smolvla_fused_expert.py (Triton layer-fused flow expert).

Needs CUDA, torch, lerobot and Triton (skipped otherwise; Triton lives in the overlay env E:/il/lerobot-cuda-triton).
The tiny test model's expert (head_dim 16, fp32 weights) is outside what the kernels support, so the numeric check runs
on the P0 checkpoint and needs ARMIGO_GPU_TESTS=1.
Run:  PYTHONPATH=src;tests;tests/vla E:/il/lerobot-cuda-triton/Scripts/python.exe -m pytest tests/vla/test_smolvla_fused_expert.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest
from repo_paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from test_smolvla_fast_expert import P0, _tiny_model  # noqa: E402


def test_unsupported_expert_is_rejected():
	from digital_twin_armigo.vla.smolvla_fused_expert import FusedExpert

	with pytest.raises(ValueError):
		FusedExpert(_tiny_model())


def test_rejects_combination_with_fast_expert_patches():
	from digital_twin_armigo.vla.smolvla_fast_expert import hoist_cross_kv
	from digital_twin_armigo.vla.smolvla_fused_expert import FusedExpert

	m = _tiny_model()
	hoist_cross_kv(m)
	with pytest.raises(ValueError, match="hoist"):
		FusedExpert(m)


@pytest.mark.skipif(os.environ.get("ARMIGO_GPU_TESTS") != "1" or not P0.exists(), reason="opt-in P0 GPU test")
def test_p0_fused_expert_close_to_eager():
	spec = importlib.util.spec_from_file_location(
		"sort_policy_server_fe", REPO_ROOT / "scripts/vla/sort_policy_server.py"
	)
	sps = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(sps)
	from test_vla_sort_batched_server import _payloads

	from digital_twin_armigo.vla.smolvla_cuda_graph import SmolVLAGraphRunner
	from digital_twin_armigo.vla.smolvla_fused_expert import apply_fused_expert

	def load():
		m, _ = sps.load_sort_model(
			ckpt=P0, init_from=None, normalizer_path=None, init_seed=20261202, device="cuda", precision="bf16"
		)
		return m

	eager = sps.SortChunkPredictor(load(), device="cuda", source_label="eager")
	fused_model = load()
	apply_fused_expert(fused_model)
	runner = SmolVLAGraphRunner(fused_model)
	fused = sps.SortChunkPredictor(fused_model, device="cuda", source_label="fused", runner=runner)
	diffs = []
	for payload in _payloads(6):
		a = eager.predict(payload)
		b = fused.predict(payload)
		# The prefix (vision, VLM, End-Step Head) path is untouched: end probabilities stay bitwise equal.
		assert a["end_step_probs"] == b["end_step_probs"]
		diffs.append(max(abs(x - y) for ra, rb in zip(a["actions"], b["actions"]) for x, y in zip(ra, rb)))
	# Same rounding points as eager bf16, different accumulation order: sub-degree action differences.
	assert max(diffs) < 0.02
