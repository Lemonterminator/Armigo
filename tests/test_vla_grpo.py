"""GRPO pure logic (vla/grpo.py): log-prob, advantages and group filtering, PPO-clip gradients, analytic KL,
executed-step masking, and which predictions the decision store keeps. CPU only, no simulator."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from digital_twin_armigo.vla import grpo

H, D, K, LENGTH = 40, 6, 4, 25


def _basis():
	return grpo.noise_basis(H, LENGTH, K)


def _proj(first: int, n: int):
	p = grpo.executed_projection(_basis(), first, n)
	assert p is not None
	return torch.as_tensor(p, dtype=torch.float64)[None]


def test_logp_matches_torch_distributions():
	g = torch.Generator().manual_seed(0)
	log_std = torch.randn(D, K, generator=g, dtype=torch.float64) * 0.3 - 2.0
	eps = grpo.sample_eps(log_std, 5, g)
	ref = torch.distributions.Normal(torch.zeros(D, K, dtype=torch.float64), log_std.exp()).log_prob(eps).sum((-2, -1))
	assert torch.allclose(grpo.gaussian_logp(eps, log_std), ref)
	# sampled std ~ sigma
	big = grpo.sample_eps(log_std, 20000, g)
	assert torch.allclose(big.std(0), log_std.exp(), rtol=0.05)


def test_noise_basis_is_smooth_and_projection_inverts_it():
	b = _basis()
	assert b.shape == (H, K)
	assert np.allclose(b[LENGTH - 1 :], b[LENGTH - 1])  # held beyond the nominal length
	assert np.abs(np.diff(b, axis=0)).max() < 0.5  # no jumps
	for first, n in ((0, LENGTH), (0, 12), (7, 20)):
		p = grpo.executed_projection(b, first, n)
		assert np.allclose(p @ b, np.eye(K))  # P B = I over the executed rows
		assert not p[:, :first].any() and not p[:, first + n :].any()
	assert grpo.executed_projection(b, 0, K - 1) is None  # cannot identify K coefficients from K-1 steps


def test_group_advantages_and_zero_variance_filtering():
	a = grpo.group_advantages([1.0, 0.0, 0.0, 1.0])
	assert np.allclose(a, [1, -1, -1, 1], atol=1e-3) and abs(a.sum()) < 1e-9
	eps = [
		grpo.EpisodeRecord(0, 0, 1.0, lifted=True), grpo.EpisodeRecord(1, 0, 1.0, lifted=True),  # all success
		grpo.EpisodeRecord(2, 0, 1.0, lifted=True),
		grpo.EpisodeRecord(3, 1, 1.0, lifted=True), grpo.EpisodeRecord(4, 1, 0.0), grpo.EpisodeRecord(5, 1, 0.0),  # mixed
		grpo.EpisodeRecord(6, 2, 0.0), grpo.EpisodeRecord(7, 2, 0.0, valid=False),  # one valid left
		grpo.EpisodeRecord(8, 3, 0.0), grpo.EpisodeRecord(9, 3, 0.0),  # all fail
	]  # fmt: skip
	plan = grpo.plan_batch(eps)
	assert set(plan.advantage) == {3, 4, 5}
	assert plan.advantage[3] > 0 > plan.advantage[4] == plan.advantage[5]
	s = plan.stats()
	assert (s["groups_total"], s["groups_informative"], s["groups_zero_variance"], s["groups_too_small"]) == (
		4,
		1,
		2,
		1,
	)
	assert s["episodes_invalid"] == 1 and s["informative_frac"] == 0.25


def test_episode_reward_is_plain_lifted_by_default_on_the_real_student_codes():
	"""The codes a student episode really ends with (agent/student_rollout.py, twin_mujoco.py): every failure is 0, so
	the better failure (clamped, then dropped) is not punished relative to no_clamp."""
	cfg = grpo.RewardConfig()
	assert (cfg.retry_penalty, cfg.lost_penalty, cfg.collision_penalty) == (0.0, 0.0, 0.0)
	assert grpo.episode_reward({"lifted": True, "grasp_retries": 0}, cfg) == (
		1.0,
		pytest.approx({"lift": 1.0, "retry": 0.0, "lost": 0.0, "collision": 0.0}),
		True,
	)
	assert grpo.episode_reward({"lifted": True, "grasp_retries": 2}, cfg)[0] == 1.0
	for code in ("no_clamp", "gripper_blocked", "BRICK_LOST", "SEGMENT_FRAME_BUDGET"):
		for key in ("aborted", "error"):
			r, _, valid = grpo.episode_reward({"lifted": False, key: code}, cfg)
			assert (r, valid) == (0.0, True), (code, key)
	assert grpo.episode_reward({"lifted": False, "aborted": "BRICK_LOST", "error": None}, cfg)[0] == 0.0


def test_episode_reward_shaping_is_opt_in():
	cfg = grpo.RewardConfig(retry_penalty=0.05, lost_penalty=0.1, collision_penalty=0.1)
	r, terms, _ = grpo.episode_reward({"lifted": True, "grasp_retries": 1}, cfg)
	assert r == pytest.approx(0.95) and terms["retry"] == pytest.approx(-0.05)
	assert grpo.episode_reward({"lifted": False, "aborted": "BRICK_LOST"}, cfg)[0] == pytest.approx(-0.1)
	assert grpo.episode_reward({"lifted": False, "error": "path_collision"}, cfg)[0] == pytest.approx(-0.1)
	assert grpo.episode_reward({"lifted": False, "aborted": "no_clamp"}, cfg)[0] == 0.0


def test_invalid_and_crash_episodes():
	cfg = grpo.RewardConfig()
	assert not grpo.episode_reward({"lifted": False, "error": "BRICK_NOT_FOUND"}, cfg)[2]  # perception, not policy
	assert not grpo.episode_reward({"lifted": False, "error": "infra:RuntimeError:HTTP POST failed"}, cfg)[2]
	r, _, valid = grpo.episode_reward({"lifted": False, "error": "crash:ValueError:x"}, cfg)
	assert (r, valid) == (0.0, True)  # any other crash is a failure, not dropped


def test_is_infra_error_classification():
	import http.client

	assert grpo.is_infra_error(RuntimeError("HTTP POST http://127.0.0.1:1/predict failed: boom"))
	assert grpo.is_infra_error(RuntimeError("server error HTTP 500 from /predict: x"))
	assert grpo.is_infra_error(RuntimeError("invalid JSON from http://h/predict (status 200): x"))
	assert grpo.is_infra_error(ConnectionResetError()) and grpo.is_infra_error(http.client.RemoteDisconnected())
	assert grpo.is_infra_error(TimeoutError())
	try:  # via the cause chain
		try:
			raise ConnectionRefusedError("refused")
		except OSError as exc:
			raise ValueError("wrapped") from exc
	except ValueError as exc:
		assert grpo.is_infra_error(exc)
	assert not grpo.is_infra_error(RuntimeError("segment frame budget"))
	assert not grpo.is_infra_error(ValueError("bad shape")) and not grpo.is_infra_error(KeyError("k"))


def test_all_fail_group_with_a_shaping_gap_is_not_informative():
	"""Shaped rewards differ (-0.1 vs 0) but every episode failed: no signal, and the std floor keeps advantages small."""
	eps = [grpo.EpisodeRecord(i, 0, -0.1 if i % 2 else 0.0, lifted=False) for i in range(8)]
	plan = grpo.plan_batch(eps)
	assert plan.groups_informative == 0 and plan.groups_zero_variance == 1 and not plan.advantage
	a = grpo.group_advantages([-0.1, 0.0, 0.0, -0.1])
	assert np.abs(a).max() <= 0.05 / 0.1 + 1e-9  # (r - mean) / 0.1, not / 0.05
	# a mixed group still gets unit-scale advantages
	b = grpo.group_advantages([1.0, 0.0, 0.0, 1.0])
	assert np.allclose(b, [1, -1, -1, 1])


def _loss_inputs(adv: float, shift: float, first=0, n=20):
	"""One decision; ``mu_new = mu_old + shift * (unit coefficient step of the constant basis column on joint 0)``."""
	g = torch.Generator().manual_seed(1)
	log_std = torch.full((D, K), math.log(0.1), dtype=torch.float64)
	eps = grpo.sample_eps(log_std, 1, g)
	eps[0, 0, 0] = 0.3  # a 3-sigma draw on joint 0's constant coefficient
	mu_old = torch.randn(1, H, D, generator=g, dtype=torch.float64)
	proj = _proj(first, n)
	logp_old = grpo.gaussian_logp(eps, log_std)
	mu_new = mu_old.clone()
	mu_new[:, :, 0] += shift  # a constant offset on joint 0 == coefficient step `shift` on basis column 0
	mu_new.requires_grad_(True)
	return {
		"eps_old": eps,
		"mu_old": mu_old,
		"mu_new": mu_new,
		"mu_ref": mu_old,
		"proj": proj,
		"logp_old": logp_old,
		"adv": torch.tensor([adv], dtype=torch.float64),
		"log_std": log_std,
		"log_std_ref": log_std,
	}


def test_ratio_is_one_without_change_and_gradient_follows_the_sampled_noise():
	kw = _loss_inputs(adv=1.0, shift=0.0)
	loss, stats = grpo.grpo_loss(**kw, clip=0.2, kl_coef=0.0)
	assert stats["ratio_mean"].item() == pytest.approx(1.0) and stats["clip_frac"].item() == 0.0
	assert loss.item() == pytest.approx(-1.0)  # -(ratio * A)
	loss.backward()
	# Positive advantage: step mu along the executed noise B @ eps (so that the sample becomes more likely).
	noise = grpo.noise_to_actions(torch.as_tensor(_basis()), kw["eps_old"])[0]  # (H, D)
	g = kw["mu_new"].grad[0]
	assert (g[:20] * noise[:20]).sum() < 0  # descending the loss moves mu along +noise
	assert g[20:].abs().max() == 0  # nothing outside the executed rows


def test_clip_gradient_sign_and_cutoff():
	def grad(adv, shift):
		kw = _loss_inputs(adv=adv, shift=shift)
		kw["mu_new"].retain_grad()
		loss, stats = grpo.grpo_loss(**kw, clip=0.2, kl_coef=0.0)
		loss.backward()
		return kw["mu_new"].grad.abs().sum().item(), stats["clip_frac"].item()

	# Moving mu by +0.3 puts the executed action exactly at the new mean (eps_new = 0): ratio = exp(4.5) >> 1;
	# moving it by -0.3 doubles the offset (eps_new = 0.6): ratio << 1.
	up = 0.3
	g_in, c_in = grad(1.0, 0.0)  # ratio 1, A > 0: gradient flows
	assert g_in > 0 and c_in == 0
	g_hi, c_hi = grad(1.0, up)  # ratio >> 1, A > 0: clipped, no gradient
	assert c_hi == 1 and g_hi == 0
	g_lo, c_lo = grad(-1.0, up)  # ratio >> 1, A < 0: NOT clipped (min picks the unclipped term)
	assert c_lo == 0 and g_lo > 0
	g_down, c_down = grad(-1.0, -up)  # ratio << 1, A < 0: clipped
	assert c_down == 1 and g_down == 0


def test_executed_step_masking():
	"""Moving mu outside the executed rows does not change the log-prob; inside it does; the log-prob of the executed
	action is the Gaussian density of the re-projected coefficients."""
	first, n = 3, 15
	kw = _loss_inputs(adv=1.0, shift=0.0, first=first, n=n)
	mu_old, eps, proj = kw["mu_old"], kw["eps_old"], kw["proj"]
	mu_out = mu_old.clone()
	mu_out[:, :first] += 5.0
	mu_out[:, first + n :] -= 3.0
	lp_out = grpo.gaussian_logp(grpo.reproject_eps(eps, mu_old, mu_out, proj), kw["log_std"])
	assert torch.allclose(lp_out, kw["logp_old"])
	mu_in = mu_old.clone()
	mu_in[:, first + 2] += 1.0
	assert not torch.allclose(
		grpo.gaussian_logp(grpo.reproject_eps(eps, mu_old, mu_in, proj), kw["log_std"]), kw["logp_old"]
	)
	# Same executed action a = mu_old + B eps under mu_new: eps_new = P(a) - P(mu_new).
	b = torch.as_tensor(_basis())
	a = mu_old + grpo.noise_to_actions(b, eps)
	mu_new = mu_old + torch.randn_like(mu_old) * 0.1
	eps_new = grpo.reproject_eps(eps, mu_old, mu_new, proj)
	expect = torch.einsum("bkh,bhd->bdk", proj, a - mu_new)
	assert torch.allclose(eps_new, expect)


@pytest.mark.parametrize("sigma_ratio", [1.0, 1.4])
def test_analytic_kl_matches_monte_carlo(sigma_ratio):
	g = torch.Generator().manual_seed(3)
	log_std_ref = torch.full((D, K), math.log(0.1), dtype=torch.float64)
	log_std = log_std_ref + math.log(sigma_ratio)
	delta = torch.randn(1, D, K, generator=g, dtype=torch.float64) * 0.05
	analytic = grpo.analytic_kl(delta, log_std, log_std_ref).item()
	# c ~ new = N(delta, sigma^2); KL = E_new[log new(c) - log ref(c)]
	c = delta + grpo.sample_eps(log_std, 400000, g)
	lp_new = grpo.gaussian_logp(c - delta, log_std)
	lp_ref = grpo.gaussian_logp(c, log_std_ref)
	assert (lp_new - lp_ref).mean().item() == pytest.approx(analytic, rel=0.03, abs=0.02)
	if sigma_ratio == 1.0:
		assert analytic == pytest.approx(0.5 * (delta**2 / log_std.exp() ** 2).sum().item())


def test_kl_anchor_pulls_mu_back_to_the_reference():
	kw = _loss_inputs(adv=0.0, shift=0.3)
	loss, stats = grpo.grpo_loss(**kw, clip=0.2, kl_coef=1.0)
	loss.backward()
	assert stats["kl_ref"].item() > 0
	assert (
		kw["mu_new"].grad[0, :20, 0].sum() > 0
	)  # shifted up: along the shift the gradient is positive (descent moves it back)


def _decision(eid: int, pid: int) -> grpo.Decision:
	z = np.zeros((D, K))
	return grpo.Decision(
		eid, pid, (np.zeros((3, 2, 2), np.uint8),), np.zeros(3), None, LENGTH, z, np.zeros((H, D)), 0.0
	)


def test_discarded_prefetch_predictions_are_excluded():
	store = grpo.DecisionStore()
	for pid in (10, 11, 12, 13):
		store.put(_decision(7, pid))
	store.put(_decision(8, 20))
	# episode 7: 10 applied for 50 steps, 11 prefetched then discarded, 12 applied for 3 steps, 13 applied for 0 steps
	kept = store.finish_episode(7, [(10, 0, 50), (12, 0, 3), (13, 0, 0), (99, 0, 5)])
	assert [(d.prediction_id, d.first, d.n) for d in kept] == [(10, 0, 50), (12, 0, 3)]
	assert store.discarded == 2 and store.unknown == 1  # 11 and 13 never ran; 99 was never served
	assert store.pending() == 1  # episode 8 untouched
	assert store.finish_episode(7, [(10, 0, 50)]) == []  # a duplicate report finds nothing
	assert store.drop_all() == 1 and store.pending() == 0


def test_plan_length_and_amplification_gate():
	assert grpo.plan_length(0, 100, 50) == 50 and grpo.plan_length(101, 100, 50) == 50  # no usable end head
	assert grpo.plan_length(30, 100, 50) == 30 and grpo.plan_length(80, 100, 50) == 50
	assert grpo.plan_length(1, 100, 50, min_length=8) == 8
	# stretched over the plan, a window that covers the plan is well conditioned for any length ...
	for n in (50, 20, 10):
		p = grpo.executed_projection(grpo.noise_basis(100, n, 4), 0, n)
		assert grpo.projection_amp(p) < 6.0
	# ... whereas a basis fixed at 50 steps seen through a 10-step window is not
	assert grpo.projection_amp(grpo.executed_projection(grpo.noise_basis(100, 50, 4), 0, 10)) > 6.0


def test_batched_basis_noise_matches_per_sample():
	g = torch.Generator().manual_seed(5)
	eps = torch.randn(2, D, K, generator=g, dtype=torch.float64)
	bs = [torch.as_tensor(grpo.noise_basis(H, n, K)) for n in (12, 30)]
	out = grpo.noise_to_actions(torch.stack(bs), eps)
	for i in range(2):
		assert torch.allclose(out[i], grpo.noise_to_actions(bs[i], eps[i : i + 1])[0])


def _anchor_inputs(shift_resid: float = 0.0, shift_repr: float = 0.0, first=2, n=18):
	"""mu_new = mu_ref + (a component the basis represents) + (one the basis cannot represent), executed rows only."""
	g = torch.Generator().manual_seed(7)
	basis = torch.as_tensor(_basis())[None]
	proj = _proj(first, n)
	mu_ref = torch.randn(1, H, D, generator=g, dtype=torch.float64)
	row_mask = torch.zeros(1, H, dtype=torch.float64)
	row_mask[0, first : first + n] = 1.0
	# a vector orthogonal to the span of the basis over the executed rows: (I - B P) of a random one
	z = torch.randn(1, H, D, generator=g, dtype=torch.float64) * row_mask.unsqueeze(-1)
	resid = z - torch.einsum("bhk,bkd->bhd", basis, torch.einsum("bkh,bhd->bkd", proj, z))
	resid = resid * row_mask.unsqueeze(-1)
	repr_ = torch.ones(1, H, D, dtype=torch.float64) * row_mask.unsqueeze(-1)  # constant: inside the span
	mu_new = (mu_ref + shift_resid * resid + shift_repr * repr_).requires_grad_(True)
	log_std = torch.full((D, K), math.log(0.1), dtype=torch.float64)
	return basis, proj, row_mask, mu_ref, mu_new, log_std, resid


def test_residual_anchor_sees_only_the_unrepresented_part_and_pulls_it_back():
	basis, proj, row_mask, mu_ref, mu_new, log_std, resid = _anchor_inputs(shift_resid=0.5)
	val = grpo.residual_anchor(mu_new, mu_ref, basis, proj, row_mask, log_std)
	assert val.item() > 0
	# a pure basis-space shift costs nothing (that is the KL / ratio's business), a residual shift does
	_, _, _, ref2, new2, _, _ = _anchor_inputs(shift_repr=0.5)
	assert grpo.residual_anchor(new2, ref2, basis, proj, row_mask, log_std).item() == pytest.approx(0.0, abs=1e-12)
	# analytic value: mean over executed rows of sum_d r^2 / (2 sigma^2)
	expect = ((0.5 * resid) ** 2 / (2 * 0.1**2)).sum(-1)[0].sum() / row_mask.sum()
	assert val.item() == pytest.approx(expect.item())
	val.backward()
	g = mu_new.grad
	assert (g * resid).sum() > 0  # descent (-g) moves mu_new back against the residual shift
	assert g[:, row_mask[0] == 0].abs().max() == 0  # nothing outside the executed rows


def test_residual_anchor_in_the_loss_leaves_the_policy_gradient_term_alone():
	kw = _loss_inputs(adv=1.0, shift=0.0)
	basis = torch.as_tensor(_basis())[None]
	row_mask = torch.zeros(1, H, dtype=torch.float64)
	row_mask[0, :20] = 1.0
	loss0, st0 = grpo.grpo_loss(**kw, clip=0.2, kl_coef=0.0)
	loss1, st1 = grpo.grpo_loss(**kw, clip=0.2, kl_coef=0.0, basis=basis, row_mask=row_mask, resid_coef=1.0)
	assert loss1.item() == pytest.approx(loss0.item())  # mu_new == mu_ref: the anchor is zero
	assert st1["resid_anchor"].item() == pytest.approx(0.0, abs=1e-12) and "resid_anchor" not in st0
	kw2 = _loss_inputs(adv=1.0, shift=0.0)
	kw2["mu_new"] = (kw2["mu_old"] + 0.2 * torch.randn_like(kw2["mu_old"])).requires_grad_(True)
	kw2["mu_ref"] = kw2["mu_old"]
	loss2, st2 = grpo.grpo_loss(**kw2, clip=0.2, kl_coef=0.0, basis=basis, row_mask=row_mask, resid_coef=5.0)
	assert (
		st2["resid_anchor"].item() > 0
		and loss2.item() > grpo.grpo_loss(**{**kw2, "mu_new": kw2["mu_new"].detach()}, clip=0.2, kl_coef=0.0)[0].item()
	)


def test_end_head_kl_is_zero_at_the_reference_and_pulls_toward_it():
	g = torch.Generator().manual_seed(11)
	ref_logits = torch.randn(4, H + 2, generator=g, dtype=torch.float64)
	ref = torch.log_softmax(ref_logits, -1)
	assert grpo.end_head_kl(ref, ref).abs().max() == pytest.approx(0.0, abs=1e-12)
	new_logits = (ref_logits + torch.randn(4, H + 2, generator=g, dtype=torch.float64)).requires_grad_(True)
	new = torch.log_softmax(new_logits, -1)
	kl = grpo.end_head_kl(ref, new)
	assert (kl > 0).all()
	assert kl.sum().item() == pytest.approx(
		sum(
			torch.distributions.kl_divergence(
				torch.distributions.Categorical(logits=ref_logits[i]),
				torch.distributions.Categorical(logits=new_logits[i].detach()),
			).item()
			for i in range(4)
		)
	)
	kl.sum().backward()
	step = new_logits - 0.5 * new_logits.grad  # a gradient-descent step moves the logits toward the reference
	new_kl = grpo.end_head_kl(ref, torch.log_softmax(step.detach(), -1))
	assert new_kl.sum() < kl.sum()


def test_end_anchor_in_the_loss_reports_agreement_and_adds_its_gradient():
	kw = _loss_inputs(adv=0.0, shift=0.0)
	ref = torch.log_softmax(torch.tensor([[2.0, 0.0, -1.0, 0.5]], dtype=torch.float64), -1)
	new_logits = torch.tensor([[0.0, 2.5, -1.0, 0.5]], dtype=torch.float64, requires_grad=True)  # argmax flipped
	loss, st = grpo.grpo_loss(
		**kw, clip=0.2, kl_coef=0.0, end_logp_new=torch.log_softmax(new_logits, -1), end_logp_ref=ref, end_kl_coef=2.0
	)
	assert st["end_agree"].item() == 0.0 and st["end_kl"].item() > 0
	assert loss.item() == pytest.approx(2.0 * st["end_kl"].item())  # adv = 0, no other term
	loss.backward()
	assert new_logits.grad[0, 1] > 0 > new_logits.grad[0, 0]  # descent lowers the over-confident class, raises class 0


# ---- r2: adaptive KL coefficient, in-update early stop, end-head flips, delta-mu in rad -------------------------


def test_adaptive_kl_coefficient_update_rule():
	f = grpo.adapt_kl_coef
	assert f(0.5, 0.5, 0.5) == 0.5  # inside the band [target/1.5, 1.5 target] = [0.333, 0.75]: unchanged
	assert f(0.5, 0.75, 0.5) == 0.5 and f(0.5, 0.34, 0.5) == 0.5  # band edges are inclusive of "unchanged"
	assert f(0.5, 0.76, 0.5) == 1.0  # above 1.5 x target: double
	assert f(0.5, 0.33, 0.5) == 0.25  # below target / 1.5: halve
	assert f(99.0, 5.0, 0.5) == grpo.KL_BETA_MAX == 100.0  # clamped at the top ...
	assert f(1.5e-3, 0.0, 0.5) == grpo.KL_BETA_MIN == 1e-3  # ... and at the bottom
	assert f(1e-3, 0.0, 0.5) == 1e-3
	assert f(0.5, 9.0, 0.0) == 0.5  # target 0 = fixed-beta mode: never adapts
	assert f(0.5, float("nan"), 0.5) == 0.5
	beta = 0.5  # a persistently high KL walks beta up geometrically, then saturates
	for _ in range(20):
		beta = f(beta, 2.0, 0.5)
	assert beta == 100.0


def test_learner_config_defaults_for_r2():
	cfg = grpo.LearnerConfig()
	assert (cfg.kl_target, cfg.kl_coef_init, cfg.kl_stop, cfg.end_kl_coef) == (0.5, 0.5, 0.03, 20.0)


def test_kl_early_stop_uses_the_running_mean_over_the_minibatches_so_far():
	s = grpo.KLEarlyStop(0.03)
	assert not s.update(0.0) and not s.update(0.02)  # mean 0.01
	assert not s.update(0.06)  # mean 0.0267
	assert s.update(0.06) and s.n == 4  # mean 0.035 > 0.03
	assert s.mean == pytest.approx(0.035)
	off = grpo.KLEarlyStop(0.0)  # 0 = disabled
	assert not any(off.update(10.0) for _ in range(5)) and off.n == 5
	one = grpo.KLEarlyStop(0.03)
	assert one.update(0.5) and one.n == 1  # the check follows a minibatch: at least one always runs
	neg = grpo.KLEarlyStop(0.03)  # the estimator is noisy and can be negative
	assert not neg.update(-0.4) and not neg.update(0.2)


def _onehot_logp(classes, c=8):
	return torch.log_softmax(torch.eye(c, dtype=torch.float64)[classes] * 5.0, -1)


def test_end_flip_metrics_count_moves_into_and_out_of_the_no_end_classes():
	# classes 0 .. 7: 0 = ended at once, 1..6 = end steps, 7 = H + 1 = no end in the chunk
	ref, new = _onehot_logp([3, 7, 0, 5, 7]), _onehot_logp([3, 2, 0, 7, 7])
	s = grpo.end_flip_stats(new, ref)
	assert s["end_abs_dargmax"].item() == pytest.approx((0 + 5 + 0 + 2 + 0) / 5)
	assert s["end_flip_out_of_noend"].item() == pytest.approx(1 / 5)  # 7 -> 2
	assert s["end_flip_into_noend"].item() == pytest.approx(1 / 5)  # 5 -> 7
	assert s["end_noend_flip"].item() == pytest.approx(2 / 5)
	assert all(v.item() == 0.0 for v in grpo.end_flip_stats(ref, ref).values())
	# a move between the two no-end classes (0 <-> H+1) is not a flip into / out of "no end"
	z = grpo.end_flip_stats(_onehot_logp([0]), _onehot_logp([7]))
	assert z["end_noend_flip"].item() == 0.0 and z["end_abs_dargmax"].item() == 7.0


def test_end_flip_metrics_are_reported_by_the_loss():
	kw = _loss_inputs(adv=0.0, shift=0.0)
	ref = torch.log_softmax(torch.tensor([[0.0, 0.0, 0.0, 9.0]], dtype=torch.float64), -1)  # class 3 = last = no end
	new = torch.log_softmax(torch.tensor([[0.0, 9.0, 0.0, 0.0]], dtype=torch.float64), -1)
	_, st = grpo.grpo_loss(**kw, clip=0.2, kl_coef=0.0, end_logp_new=new, end_logp_ref=ref, end_kl_coef=1.0)
	assert st["end_abs_dargmax"].item() == 2.0 and st["end_flip_out_of_noend"].item() == 1.0


def test_delta_mu_in_rad_scales_the_projected_move_and_summaries_are_rms_and_p95():
	p = _proj(5, 15)
	mu_ref = torch.zeros(1, H, D, dtype=torch.float64)
	mu_new = mu_ref.clone()
	mu_new[0, 5:20, 2] = 0.5  # constant offset on joint 2 over the executed rows -> coefficient 0.5 on the constant
	std = torch.tensor([1.0, 1.0, 0.4, 1.0, 1.0, 1.0], dtype=torch.float64)
	d = grpo.delta_mu_rad(p, mu_new, mu_ref, std)
	assert d.shape == (1, D, K)
	assert d[0, 2, 0].item() == pytest.approx(0.5 * 0.4) and d[0].abs().sum().item() == pytest.approx(0.2, abs=1e-9)
	s = grpo.summarize_abs(np.array([3.0, -4.0]))
	assert s["rms"] == pytest.approx(math.sqrt(12.5))
	x = np.arange(1, 101, dtype=float) * np.where(np.arange(100) % 2, -1, 1)
	assert grpo.summarize_abs(x)["p95"] == pytest.approx(np.percentile(np.arange(1, 101), 95))
	assert grpo.summarize_abs(np.zeros(0)) == {"rms": 0.0, "p95": 0.0}


# --- r3: jaw-centring shaping -------------------------------------------------------------------------------------


def _cen(offset_mm: float, closed: bool = True) -> dict:
	return {"closed": closed, "offset_mm": offset_mm}


def test_center_penalty_off_by_default_and_deadband():
	off = grpo.RewardConfig()
	assert grpo.episode_reward({"lifted": True, "centering": _cen(9.0)}, off)[0] == 1.0
	cfg = grpo.RewardConfig(center_coef=0.3)
	assert grpo.episode_reward({"lifted": True, "centering": _cen(1.5)}, cfg)[0] == 1.0  # inside the deadband
	assert grpo.episode_reward({"lifted": True, "centering": _cen(5.0)}, cfg)[0] == pytest.approx(1.0 - 0.3 * 0.5)
	assert grpo.episode_reward({"lifted": True, "centering": _cen(20.0)}, cfg)[0] == pytest.approx(0.7)  # clipped
	assert grpo.episode_reward({"lifted": True}, cfg)[0] == 1.0  # no probe
	assert grpo.episode_reward({"lifted": True, "centering": _cen(9.0, closed=False)}, cfg)[0] == 1.0
	assert grpo.episode_reward({"lifted": False, "centering": _cen(9.0)}, cfg)[0] == 0.0  # failures: no extra term


def test_shaped_groups_informative_only_when_enabled_and_all_lifted():
	all_lifted = [1.0] * 4
	spread = [1.0, 0.85, 0.7, 1.0]
	assert not grpo.is_informative(all_lifted, rewards=spread)  # off: r1 / r2 behaviour
	assert grpo.is_informative(all_lifted, rewards=spread, shaped_min_std=0.05)
	assert not grpo.is_informative(all_lifted, rewards=[1.0] * 4, shaped_min_std=0.05)  # no spread
	assert not grpo.is_informative([0.0] * 4, rewards=[0.0, -0.1, 0.0, 0.0], shaped_min_std=0.05)  # all-fail stays out
	eps = [grpo.EpisodeRecord(i, 0, r, lifted=True) for i, r in enumerate(spread)]
	assert grpo.plan_batch(eps).groups_informative == 0
	assert grpo.plan_batch(eps, shaped_min_std=0.05).groups_informative == 1
