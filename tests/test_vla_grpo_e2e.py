"""GRPO learner end to end on CPU with a tiny ACT model (vla/grpo_server.py, LeRobot venv): sample -> rollout_done ->
update -> save -> load through ``server.py``'s loader. No simulator, no GPU."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from digital_twin_armigo.vla import grpo
from digital_twin_armigo.vla import grpo_server as gs
from digital_twin_armigo.vla.contract import STUDENT_CAMERAS
from digital_twin_armigo.vla.models import ACTWithEndHead, load_vla_checkpoint

SHAPES = {k: (3, 32, 40) for k in STUDENT_CAMERAS}
HORIZON, LENGTH = 20, 10


@pytest.fixture(scope="module")
def start_ckpt(tmp_path_factory):
	tmp = tmp_path_factory.mktemp("grpo-e2e")
	torch.manual_seed(0)
	m = ACTWithEndHead(horizon=HORIZON, tiny_for_test=True, camera_shapes=SHAPES, grasp_prior=True, dropout=0.5)
	m.input_contract = "v3"
	return m.save_checkpoint(tmp / "start", extra_meta={"origin": "unit-test", "note": 7})


def _prep(rng):
	return {
		"images": {c: rng.integers(0, 255, SHAPES[c], dtype=np.uint8) for c in STUDENT_CAMERAS},
		"state": rng.normal(size=38).astype(np.float32),
		"grasp_prior": np.array([0.1, 0.2, 0.05, 0.0, 1.0, 1.0], np.float32),
	}


def _learner(ckpt, out, **kw):
	base = dict(noise_length=LENGTH, epochs=2, minibatch=4, lr=1e-3, backbone_lr=1e-3, pin_memory=False)
	return gs.GRPOLearner(ckpt, device="cpu", cfg=grpo.LearnerConfig(**{**base, **kw}), out_dir=out)


def _roll(learner, groups=3, per_group=4, steps=2, lifted=lambda e: e % 2):
	rng = np.random.default_rng(0)
	eid = 0
	for g in range(groups):
		for e in range(per_group):
			jobs = [gs._Job(_prep(rng), eid) for _ in range(steps)]
			learner._serve(jobs)
			applied = [[j.result["prediction_id"], 0, LENGTH] for j in jobs]
			ok = bool(lifted(e))
			learner.rollout_done(
				{"episode_id": eid, "group_id": g, "reward": float(ok), "valid": True, "lifted": ok, "applied": applied}
			)
			eid += 1


def test_sample_rollout_update_save_load(start_ckpt, tmp_path):
	learner = _learner(start_ckpt, tmp_path / "out")
	_roll(learner)
	assert learner.store.pending() == 0 and len(learner.decisions) == 12
	# a decision reproduces the executed action: executed = unnormalize(mu_old + B eps)
	d = learner.decisions[1][0]
	assert d.mu_old.shape == (HORIZON, learner.action_dim) and d.length == LENGTH

	st = learner.update(1)
	assert st["groups_informative"] == 3 and st["decisions_trained"] > 0
	assert "kl_sampler_post_mean" not in st  # extra inference pass is opt-in
	# the sampled-from and the optimised policy are the same function before the first step
	assert st["abs_log_ratio_first_minibatch"] < 1e-3
	for key in ("kl_ref", "clip_frac", "resid_anchor", "end_kl", "end_agree", "grad_norm", "grad_norm_logstd"):
		assert math.isfinite(st[key]), key
	assert 0.0 <= st["end_agree"] <= 1.0
	assert not learner.episodes and not learner.decisions and learner.store.pending() == 0  # the batch is consumed

	path = learner.save("it1")
	# the saved checkpoint loads through the same loader as the policy server (and as train.py checkpoints)
	reloaded = load_vla_checkpoint(path, device="cpu")
	assert reloaded.family == "act" and reloaded.input_contract == "v3"
	cfg = json.loads((tmp_path / "out" / "it1" / "vla_config.json").read_text())
	# lineage recorded; the start checkpoint's own extra metadata is kept
	assert cfg["extra"]["origin"] == "unit-test" and cfg["extra"]["note"] == 7
	g = cfg["extra"]["grpo"]
	assert g["start_ckpt"] == str(start_ckpt) and g["iteration"] == 1 and g["config"]["clip"] == 0.2
	assert (tmp_path / "out" / "it1" / "grpo_noise.json").exists()
	# the trained weights differ from the start's
	start = load_vla_checkpoint(start_ckpt, device="cpu")
	diff = max(
		float((a - b).detach().abs().max()) for a, b in zip(reloaded.parameters(), start.parameters(), strict=True)
	)
	assert diff > 0
	# and the end head itself was never trained (it is anchored through the encoder only)
	for a, b in zip(reloaded.end_head.parameters(), start.end_head.parameters(), strict=True):
		assert torch.equal(a, b)


def test_server_loader_and_precision_option(start_ckpt, tmp_path):
	from digital_twin_armigo.vla.server import LocalChunkPredictor, build_parser

	learner = _learner(start_ckpt, tmp_path / "out")
	_roll(learner, groups=1, per_group=2)
	learner.update(1)
	path = learner.save("it1")
	assert build_parser().parse_args(["--ckpt", str(path)]).precision == "bf16"  # default: unchanged behaviour
	assert build_parser().parse_args(["--ckpt", str(path), "--precision", "fp32"]).precision == "fp32"
	for prec in ("bf16", "fp32"):
		pred = LocalChunkPredictor.from_checkpoint(path, device="cpu", precision=prec)
		assert pred.health()["precision"] == prec and pred.health()["grasp_prior"] is True
		assert pred._target.eval_precision == prec
	with pytest.raises(ValueError):
		LocalChunkPredictor.from_checkpoint(path, device="cpu", precision="fp16")


def test_dropped_groups_do_not_train(start_ckpt, tmp_path):
	"""All-success / all-fail groups have no signal; invalid episodes leave their group; nothing trains."""
	learner = _learner(start_ckpt, tmp_path / "out")
	_roll(learner, groups=2, per_group=3, lifted=lambda e: 0)
	st = learner.update(1)
	assert st["groups_informative"] == 0 and st["decisions_trained"] == 0 and "kl_ref" not in st


def test_log_std_gradient_is_clipped_separately(start_ckpt, tmp_path):
	learner = _learner(start_ckpt, tmp_path / "out", grad_clip=1e-3)
	_roll(learner)
	st = learner.update(1)
	assert st["grad_norm"] > 1e-3 and st["grad_norm_logstd"] > 0  # both pre-clip norms are reported
	assert learner.log_std.detach().exp().mean() != pytest.approx(learner.cfg.sigma_init, rel=1e-9)


# ---- r2: adaptive beta, in-update early stop, flip / delta-mu stats, /log ---------------------------------------


def test_adaptive_beta_follows_the_measured_kl_and_is_reported(start_ckpt, tmp_path):
	learner = _learner(start_ckpt, tmp_path / "out", kl_target=0.5, kl_coef_init=0.5, kl_stop=0.0)
	assert learner.kl_beta == 0.5 and learner.health()["grpo"]["kl_beta"] == 0.5
	_roll(learner)
	st = learner.update(1)
	assert st["kl_coef"] == 0.5  # the beta this update was optimised with
	expected = grpo.adapt_kl_coef(0.5, st["kl_ref"], 0.5)
	assert st["kl_coef_next"] == expected == learner.kl_beta
	# an absurdly small target forces KL > 1.5 x target: beta doubles, again and again
	learner2 = _learner(start_ckpt, tmp_path / "out2", kl_target=1e-9, kl_coef_init=0.5, kl_stop=0.0)
	_roll(learner2)
	st2 = learner2.update(1)
	assert st2["kl_ref"] > 1.5e-9 and st2["kl_coef_next"] == 1.0


def test_fixed_beta_mode_keeps_kl_coef(start_ckpt, tmp_path):
	learner = _learner(start_ckpt, tmp_path / "out", kl_target=0.0, kl_coef=0.07, kl_stop=0.0)
	assert learner.kl_beta == 0.07
	_roll(learner)
	st = learner.update(1)
	assert st["kl_coef"] == st["kl_coef_next"] == 0.07 and learner.kl_beta == 0.07


def test_early_stop_ends_the_update_after_the_first_over_budget_minibatch(start_ckpt, tmp_path):
	# a tiny budget (lr 1e-3 moves the policy far more than 1e-9 nats within a couple of minibatches)
	learner = _learner(start_ckpt, tmp_path / "out", kl_stop=1e-9, epochs=3)
	_roll(learner)
	st = learner.update(1)
	assert st["kl_early_stopped"] == 1.0 and st["optimizer_steps"] == st["minibatches_used"]
	assert 1 <= st["minibatches_used"] < st["minibatches_planned"]
	assert st["minibatches_planned"] == 3 * -(-st["decisions_trained"] // 4)
	# disabled: every planned minibatch runs
	full = _learner(start_ckpt, tmp_path / "out2", kl_stop=0.0, epochs=2)
	_roll(full)
	sf = full.update(1)
	assert (
		sf["minibatches_used"] == sf["minibatches_planned"] == sf["optimizer_steps"] and sf["kl_early_stopped"] == 0.0
	)
	assert math.isfinite(sf["approx_kl_old_running"])


def test_update_reports_dmu_in_rad_and_end_flip_metrics(start_ckpt, tmp_path):
	learner = _learner(start_ckpt, tmp_path / "out", kl_stop=0.0)
	_roll(learner)
	st = learner.update(1)
	for key in ("dmu_rms_rad", "dmu_p95_rad", "end_abs_dargmax", "end_noend_flip", "end_flip_into_noend"):
		assert math.isfinite(st[key]) and st[key] >= 0.0, key
	assert st["dmu_p95_rad"] > 0.0  # lr 1e-3: the mean moved
	assert learner.cfg.end_kl_coef == 20.0  # the r2 default


def test_log_endpoint_forwards_driver_metrics_to_the_run(start_ckpt, tmp_path):
	logged = []

	class Run:
		def log_metrics(self, m, step):
			logged.append((step, m))

	learner = gs.GRPOLearner(
		start_ckpt,
		device="cpu",
		cfg=grpo.LearnerConfig(noise_length=LENGTH, pin_memory=False),
		out_dir=tmp_path,
		run=Run(),
	)
	assert learner.handle("/log", {"step": 10, "metrics": {"det_success": 0.5}}) == {"logged": 1}
	assert logged == [(10, {"det_success": 0.5})] and "/log" in gs.GRPO_ENDPOINTS


def test_deterministic_requests_without_episode_id_return_the_mean_and_store_nothing(start_ckpt, tmp_path):
	learner = _learner(start_ckpt, tmp_path / "out")
	rng = np.random.default_rng(0)
	prep = _prep(rng)
	jobs = [gs._Job(prep, None), gs._Job(prep, None), gs._Job(prep, 3)]
	learner._serve(jobs)
	a, b, c = (j.result["actions"] for j in jobs)
	assert np.allclose(a, b, atol=1e-5) and not np.allclose(
		a, c, atol=1e-4
	)  # no episode_id: the same deterministic chunk; with one: sampled
	assert jobs[0].result["prediction_id"] is None and learner.store.pending() == 1


def test_ppo_value_head_gae_update(start_ckpt, tmp_path):
	"""RL round 2026-11-30: algo ppo stores the pooled features, fits the value head, trains every valid episode
	(also an all-success group) with batch-normalised GAE advantages and saves the value head."""
	learner = _learner(
		start_ckpt, tmp_path / "out", algo="ppo", value_warmup_epochs=5, value_epochs=3, measure_post_update_kl=True
	)
	rng = np.random.default_rng(1)
	eid = 0
	for g in range(2):
		for e in range(3):
			jobs = [gs._Job(_prep(rng), eid) for _ in range(3)]
			learner._serve(jobs)
			applied = [[j.result["prediction_id"], 0, LENGTH] for j in jobs]
			r = 0.75 - 0.01 * e if g == 0 else (0.7 if e else -0.3)  # group 0: all succeed, only the time varies
			learner.rollout_done(
				{"episode_id": eid, "group_id": g, "reward": r, "valid": True, "lifted": r > 0, "applied": applied}
			)
			eid += 1
	assert all(d.feat is not None and d.feat.ndim == 1 for ds in learner.decisions.values() for d in ds)
	decisions = [d for ds in learner.decisions.values() for d in ds]
	sampler_std = learner.log_std.detach().exp()
	st = learner.update(1)
	assert st["decisions_valued"] == 18 and st["decisions_trained"] == 18
	for k in ("value_warmup_loss", "value_loss", "value_explained_var", "kl_ref", "pg_loss"):
		assert math.isfinite(st[k]), k
	with torch.no_grad():
		inputs = [
			{"images": dict(zip(STUDENT_CAMERAS, d.images, strict=True)), "state": d.state, "grasp_prior": d.prior}
			for d in decisions
		]
		means, _ = gs.act_chunk_mean(learner.model, learner._batch_from(inputs, False), bf16=False, with_end=False)
		delta = (means - torch.from_numpy(np.stack([d.mu_old for d in decisions]))).numpy()
		projected = np.stack([learner._projection(d.first, d.n, d.length) @ x for d, x in zip(decisions, delta)])
		new = torch.distributions.Normal(torch.tensor(projected).transpose(1, 2), learner.log_std.exp())
		old = torch.distributions.Normal(torch.zeros_like(new.loc), sampler_std)
		kl = torch.distributions.kl_divergence(new, old).sum(dim=(-2, -1))
	assert st["kl_sampler_post_mean"] == pytest.approx(float(kl.mean()), rel=1e-4)
	assert st["kl_sampler_post_p95"] == pytest.approx(float(torch.quantile(kl, 0.95)), rel=1e-4)
	path = learner.save("it1")
	assert (tmp_path / "out" / "it1" / "ppo_value_head.pt").exists() and path
	# the grpo default stores no features
	g = _learner(start_ckpt, tmp_path / "g")
	jobs = [gs._Job(_prep(rng), 0)]
	g._serve(jobs)
	assert all(d.feat is None for d in g.store._pending[0].values())


def test_seeded_value_head_does_not_change_global_torch_rng(start_ckpt, tmp_path):
	a = _learner(start_ckpt, tmp_path / "a", algo="ppo", seed_value_init=True, seed=7)
	b = _learner(start_ckpt, tmp_path / "b", algo="ppo", seed_value_init=True, seed=7)
	state = torch.get_rng_state()
	a._ensure_value(12)
	assert torch.equal(state, torch.get_rng_state())
	_ = torch.rand(3)
	state = torch.get_rng_state()
	b._ensure_value(12)
	assert torch.equal(state, torch.get_rng_state())
	assert all(torch.equal(p, q) for p, q in zip(a.value.parameters(), b.value.parameters(), strict=True))
