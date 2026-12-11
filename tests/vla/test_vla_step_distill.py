"""SmolVLA flow step distillation (vla/step_distill.py + scripts/vla/sort_step_distill.py) on a tiny model (CPU).

Run with the lerobot env:  PYTHONPATH=src;tests E:/il/lerobot-cuda/Scripts/python.exe -m pytest tests/vla/test_vla_step_distill.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from repo_paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "src"))
torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

TINY_SHAPES = {
	"observation.images.top_rgb_v2": (3, 52, 64),
	"observation.images.top_depth_v2": (3, 52, 64),
	"observation.images.wrist": (3, 48, 64),
}
H = 8
TASKS = (
	"Move the held brick above the green plate and hold it there.",
	"Move the held brick above the pink plate and hold it there.",
)


def _load_script(name: str):
	path = REPO_ROOT / "scripts" / "vla" / f"{name}.py"
	spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod


def _tiny_model(seed: int = 0):
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead

	torch.manual_seed(seed)
	m = SmolVLAWithEndHead(horizon=H, tiny_for_test=True, init_from=None, camera_shapes=TINY_SHAPES)
	m.input_contract = "v3"
	return m.eval()


def _batch(bsz: int, seed: int) -> dict:
	g = torch.Generator().manual_seed(seed)
	b = {k: torch.rand((bsz, *s), generator=g) for k, s in TINY_SHAPES.items()}
	b["observation.state"] = torch.randn((bsz, 38), generator=g)
	b["task"] = [TASKS[i % 2] for i in range(bsz)]
	return b


def _noise(model, n: int, seed: int):
	return torch.randn((n, H, int(model.policy.config.max_action_dim)), generator=torch.Generator().manual_seed(seed))


def test_teacher_trajectory_matches_predict_chunk_bitwise():
	from digital_twin_armigo.vla.step_distill import ExpertSnapshot, compute_prefix_cache, teacher_targets

	model = _tiny_model()
	b = _batch(3, 1)
	z = _noise(model, 3, 2)
	a_ref, p_ref = model.predict_chunk(b, noise=z)
	pooled_ref = model.last_pooled_prefix.clone()
	teacher = ExpertSnapshot(model)
	cache = compute_prefix_cache(model, b)
	tg = teacher_targets(model, teacher, cache, z, teacher_steps=10, student_steps=2)
	assert len(tg) == 3 and torch.equal(tg[0], z)
	assert torch.equal(model._unnormalize_action(tg[-1][..., : model.action_dim]), a_ref)
	assert torch.equal(cache.pooled, pooled_ref)
	# repeat_interleave of the cache gives the same rows per noise copy
	c2 = cache.repeat_interleave(2)
	z2 = z.repeat_interleave(2, dim=0)
	tg2 = teacher_targets(model, teacher, c2, z2, teacher_steps=10, student_steps=1)
	assert torch.allclose(tg2[-1][::2], tg[-1], atol=1e-6)
	with pytest.raises(ValueError):
		teacher_targets(model, teacher, cache, z, teacher_steps=10, student_steps=3)


def test_only_expert_trains_and_prefix_end_head_stay_bitwise():
	from digital_twin_armigo.vla.step_distill import (
		ExpertSnapshot,
		compute_prefix_cache,
		distill_loss,
		freeze_all_but_expert,
		gradient_check_prefix_frozen,
		teacher_targets,
	)

	model = _tiny_model()
	b = _batch(2, 3)
	z = _noise(model, 2, 4)
	a0, p0 = model.predict_chunk(b, noise=z)
	pooled0 = model.last_pooled_prefix.clone()
	teacher = ExpertSnapshot(model)
	params = freeze_all_but_expert(model)
	assert params and gradient_check_prefix_frozen(model) == []
	frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
	opt = torch.optim.SGD(params, lr=0.5)
	model.train()
	cache = compute_prefix_cache(model, b)
	tg = teacher_targets(model, teacher, cache, z, teacher_steps=10, student_steps=2)
	loss, info = distill_loss(model, cache, z, tg, student_steps=2, action_dim=model.action_dim)
	assert set(info) == {"loss", "l_final", "l_seg"}
	loss.backward()
	assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
	opt.step()
	for n, p in model.named_parameters():
		if not p.requires_grad:
			assert torch.equal(p, frozen_before[n]), n
	a1, p1 = model.predict_chunk(b, noise=z)
	assert torch.equal(p1, p0) and torch.equal(model.last_pooled_prefix, pooled0)
	assert not torch.equal(a1, a0)
	# The teacher snapshot is untouched by the student update.
	with teacher.swapped_in(model):
		a_t, _ = model.predict_chunk(b, noise=z)
	assert torch.equal(a_t, a0)


def test_distillation_reduces_one_step_error_on_fixed_batch():
	from digital_twin_armigo.vla.step_distill import (
		ExpertSnapshot,
		compute_prefix_cache,
		distill_loss,
		freeze_all_but_expert,
		student_vs_teacher_errors,
		teacher_targets,
	)

	model = _tiny_model(seed=5)
	b = _batch(4, 7)
	z = _noise(model, 4 * 4, 8)
	teacher = ExpertSnapshot(model)
	params = freeze_all_but_expert(model)
	opt = torch.optim.Adam(params, lr=3e-3)
	cache = compute_prefix_cache(model, b).repeat_interleave(4)
	tg = teacher_targets(model, teacher, cache, z, teacher_steps=10, student_steps=1)
	e0 = student_vs_teacher_errors(model, cache, z, tg[-1], num_steps=1, action_dim=model.action_dim)
	model.train()
	for _ in range(40):
		opt.zero_grad()
		loss, _ = distill_loss(model, cache, z, tg, student_steps=1, action_dim=model.action_dim)
		loss.backward()
		opt.step()
	e1 = student_vs_teacher_errors(model, cache, z, tg[-1], num_steps=1, action_dim=model.action_dim)
	assert float(e1["rmse_norm"].mean()) < 0.5 * float(e0["rmse_norm"].mean())
	# Error of the teacher snapshot vs itself at its own step count is exactly 0.
	e_t = student_vs_teacher_errors(
		model, cache, z, tg[-1], num_steps=10, action_dim=model.action_dim, snapshot=teacher
	)
	assert float(e_t["rmse_norm"].max()) == 0.0


def test_noise_sampler_and_latent_pool(tmp_path: Path):
	from digital_twin_armigo.vla.step_distill import DistillNoiseSampler, load_latent_pool

	s = DistillNoiseSampler(horizon=H, max_action_dim=16, seed=1, dsrl_frac=0.5)
	z, m = s.sample(400)
	assert z.shape == (400, H, 16) and 120 < int(m.sum()) < 280
	assert float(z[m, :, :6].abs().max()) <= 1.5
	assert float(z[~m, :, :6].abs().max()) > 1.5  # plain rows stay Gaussian
	z2, m2 = DistillNoiseSampler(horizon=H, max_action_dim=16, seed=1, dsrl_frac=0.5).sample(400)
	assert torch.equal(z, z2) and torch.equal(m, m2)

	w = np.full((3, H, 6), 0.25, np.float32)
	np.savez(tmp_path / "L0000_green.npz", w=w, reward=np.float32(1.0))
	np.savez(tmp_path / "other.npz", x=np.zeros(3))
	pool = load_latent_pool([str(tmp_path / "*.npz")])
	assert pool.shape == (3, H, 6)
	zp, mp = DistillNoiseSampler(horizon=H, max_action_dim=16, seed=2, dsrl_frac=1.0, latent_pool=pool).sample(5)
	assert bool(mp.all()) and torch.all(zp[:, :, :6] == 0.25)
	assert load_latent_pool([str(tmp_path / "none-*.npz")]) is None


@dataclass
class _Spec:
	ep_idx: int


class _TinySortDataset(torch.utils.data.Dataset):
	"""In-memory stand-in for SortCarryDataset: uint8 images, 38-dim state, 6 episodes x 6 frames."""

	def __init__(self, n_ep: int = 6, per_ep: int = 6) -> None:
		self._samples = [_Spec(e) for e in range(n_ep) for _ in range(per_ep)]

	def __len__(self) -> int:
		return len(self._samples)

	def __getitem__(self, i: int) -> dict:
		g = torch.Generator().manual_seed(1000 + i)
		item = {k: torch.randint(0, 256, s, generator=g, dtype=torch.uint8) for k, s in TINY_SHAPES.items()}
		item.update(
			{
				"observation.state": torch.randn(38, generator=g),
				"action": torch.randn(H, 6, generator=g),
				"action_mask": torch.ones(H, dtype=torch.bool),
				"end_step_target": torch.tensor(H + 1),
				"sample_weight": torch.tensor(1.0),
				"segment_frame": torch.tensor(i % 6),
				"task": TASKS[self._samples[i].ep_idx % 2],
				"segment_kind": "carry_to_bowl",
				"is_synthesized_zero_frame": False,
			}
		)
		return item


def test_script_smoke_trains_saves_and_server_loads(tmp_path: Path):
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead

	mod = _load_script("sort_step_distill")
	model = _tiny_model(seed=11)
	teacher_dir = tmp_path / "teacher"
	model.save_checkpoint(teacher_dir)
	z = _noise(model, 2, 9)
	b = _batch(2, 10)
	args = mod.build_parser().parse_args(
		[
			"--teacher-ckpt",
			str(teacher_dir),
			"--dataset",
			"unused",
			"--out",
			str(tmp_path / "run"),
			"--smoke-steps",
			"6",
			"--batch-size",
			"2",
			"--noise-per-obs",
			"3",
			"--micro-batch",
			"4",
			"--val-episodes",
			"2",
			"--val-obs",
			"4",
			"--val-noise-per-obs",
			"2",
			"--val-batch",
			"3",
			"--val-every",
			"3",
			"--log-every",
			"3",
			"--num-workers",
			"0",
			"--device",
			"cpu",
			"--lr",
			"1e-3",
			"--warmup-steps",
			"1",
			"--ema-decay",
			"0.5",
		]
	)
	summary = mod.run_distill(args, model=model, dataset=_TinySortDataset())
	assert summary["student_steps"] == 2 and summary["pairs_per_step"] == 6
	assert summary["baseline"]["teacher_10step"]["rmse_norm_all_mean"] < 1e-6
	assert "val" in summary["final_val"] and "val_ema" in summary["final_val"]
	assert (tmp_path / "run" / "val_teacher.pt").is_file()
	assert [Path(p).name for p in summary["saved"]] == ["last", "last-raw"]
	meta = json.loads((tmp_path / "run" / "last" / "vla_config.json").read_text(encoding="utf-8"))
	assert meta["model_config"]["num_steps"] == 2 and meta["input_contract"] == "v3"
	assert meta["extra"]["step_distill"]["teacher_steps"] == 10

	# Second run reuses the cached teacher val targets.
	args.out = tmp_path / "run2"
	args.val_cache = tmp_path / "run" / "val_teacher.pt"
	args.smoke_steps = 1
	args.no_save = True
	mod.run_distill(args, model=SmolVLAWithEndHead.load_checkpoint(teacher_dir), dataset=_TinySortDataset())

	# The policy server's loader takes the student as is; default num_steps is the student's.
	server = _load_script("sort_policy_server")
	student, _ = server.load_sort_model(
		ckpt=tmp_path / "run" / "last",
		init_from=None,
		normalizer_path=None,
		init_seed=0,
		device="cpu",
		precision="bf16",
	)
	assert int(student.policy.config.num_steps) == 2
	a_s, p_s = student.predict_chunk(b, noise=z)
	t_model = SmolVLAWithEndHead.load_checkpoint(teacher_dir)
	a_t, p_t = t_model.predict_chunk(b, noise=z)
	assert a_s.shape == a_t.shape and torch.isfinite(a_s).all()
	assert torch.equal(p_s, p_t)  # frozen prefix + End-Step Head
	server.set_num_steps(student, 1)
	a_s1, _ = student.predict_chunk(b, noise=z)
	assert torch.isfinite(a_s1).all()


def test_ema_decay_warmup_schedule():
	mod = _load_script("sort_step_distill")
	assert mod.ema_decay_at(1, 0.999, True) == pytest.approx(2 / 11)
	assert mod.ema_decay_at(100, 0.999, True) == pytest.approx(101 / 110)
	assert mod.ema_decay_at(100000, 0.999, True) == 0.999
	assert mod.ema_decay_at(1, 0.999, False) == 0.999
