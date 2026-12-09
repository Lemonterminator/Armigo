"""Unit tests for Round-1 SmolVLA sorting end-head label alignment, loss weighting, and calibrated handoff monitor.

Environments:
  - Repo ``.venv`` (numpy, av, pytest):
      ``E:/digital_twin_armigo/.venv/Scripts/python.exe -m pytest tests/vla/test_vla_sort_carry.py -v``
  - CUDA env ``E:/il/lerobot-cuda`` (torch, EndStepHead, SortCarryDataset):
      ``$env:PYTHONPATH='src;tests'; E:/il/lerobot-cuda/Scripts/python.exe tests/vla/test_vla_sort_carry.py``
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from repo_paths import REPO_ROOT

try:
	import pytest
except ImportError:  # pragma: no cover
	pytest = None  # type: ignore[assignment]

ROOT = REPO_ROOT
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.core.constants import BOWL_H
from digital_twin_armigo.vla.contract import STUDENT_CAMERA_NAMES
from digital_twin_armigo.vla.sort_carry import (
	SORT_HOLD_FRAMES,
	AbovePlateHandoffMonitor,
	_post_ready_passive_hold,
	blend_action_chunk_prefix,
	causal_ema_arm_cmd,
	load_frozen_inference_policy,
	temporal_ensemble_arm_cmd,
	write_sort_episode,
)


def _make_dummy_episodes(root: Path, ready_frames: tuple[int, ...] = (12, 65), *, include_terminal_zero: bool) -> None:
	rng = np.random.default_rng(20261202)
	for ep_i, rf in enumerate(ready_frames):
		plate = "green" if ep_i % 2 == 0 else "pink"
		n_rows = rf + 1 if include_terminal_zero else rf
		rows = []
		q = np.zeros(6, dtype=np.float32)
		q[5] = 0.06
		for t in range(n_rows):
			act = q.copy()
			if t < rf:
				act[:5] = (t + 1) * 0.01
			else:
				act[:5] = rf * 0.01  # terminal READY frame holds last carry command
			act[5] = 0.06
			rows.append(
				{
					"q_t": q.copy(),
					"q_prev": q.copy(),
					"prev_action": q.copy(),
					"gripper_cmd": 0.06,
					"action": act,
					"segment_frame": t,
				}
			)
			q = act.copy()
		images = {
			cam: [rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8) for _ in range(n_rows)]
			for cam in STUDENT_CAMERA_NAMES
		}
		write_sort_episode(
			root / f"ep_{ep_i:04d}",
			meta={
				"case": [6999000 + ep_i, False, 5],
				"target_plate": plate,
				"ready_frame": rf,
				"has_terminal_zero_frame": include_terminal_zero,
			},
			rows=rows,
			images=images,
		)


def _skip_if_no_torch() -> None:
	try:
		import torch  # noqa: F401
	except ImportError:
		if pytest is not None:
			pytest.skip("torch not installed in this environment")


def test_end_step_alignment_and_action_masks():
	"""Verify end_step_target, runtime stop simulation (step_idx + k_hat == ready_frame), and OOB masks."""
	_skip_if_no_torch()
	import torch  # noqa: F401

	from digital_twin_armigo.vla.sort_dataset import SortCarryDataset

	horizon = 10
	for include_zero in (False, True):
		with tempfile.TemporaryDirectory(prefix="armigo-ut-ds-", ignore_cleanup_errors=True) as tmp:
			ds_dir = Path(tmp) / f"ds_zero_{int(include_zero)}"
			_make_dummy_episodes(ds_dir, ready_frames=(6, 18), include_terminal_zero=include_zero)
			ds = SortCarryDataset(ds_dir, horizon=horizon, uint8_images=True)
			vm = ds.verify_masks()
			assert vm["pass"] is True
			assert vm["max_state_bowl_onehot_abs"] == 0.0
			assert vm["max_supervised_gripper_action_rad"] <= 0.061

			if include_zero:
				assert vm["zero_frame_samples"] == 2
			else:
				assert vm["zero_frame_samples"] == 0

			# Replay runtime stopping semantics for every sample: step_idx + k_hat MUST equal ready_frame
			for s in ds._samples:
				rf = s.ready_frame
				t = s.frame_idx
				cvl = rf - t
				assert float(np.max(np.abs(s.state_vec[31:34]))) == 0.0
				assert s.state_vec[28] == 1.0  # carry_to_bowl one-hot

				k_hat = s.end_step_target
				if cvl == 0:
					assert include_zero
					assert k_hat == 0
					assert not bool(np.any(s.action_mask)), "terminal READY frame must mask all actions"
					assert t + k_hat == rf
				elif cvl <= horizon:
					assert k_hat == cvl
					assert bool(np.all(s.action_mask[:cvl]))
					if cvl < horizon:
						assert not bool(np.any(s.action_mask[cvl:]))
						assert np.allclose(s.action_chunk[cvl:], ds._episodes[s.ep_idx]["action"][rf - 1])
					# Runtime loop checks planned_stop_step = step_idx + k_hat BEFORE step rf executes
					assert t + k_hat == rf
				else:
					assert k_hat == horizon + 1
					assert bool(np.all(s.action_mask))
					assert not (0 <= k_hat <= horizon), "out-of-horizon class must NOT schedule stop"


def test_group_balanced_weights_eliminate_inverse_freq_skew():
	"""Group-balanced weights keep 0..H vs H+1 ratio bounded (<= 3.0) instead of 15x inverse-freq skew."""
	_skip_if_no_torch()
	from digital_twin_armigo.vla.sort_dataset import SortCarryDataset

	horizon = 50
	with tempfile.TemporaryDirectory(prefix="armigo-ut-cw-", ignore_cleanup_errors=True) as tmp:
		ds_dir = Path(tmp) / "ds_cw"
		# Realistic carry length ~200 frames -> ~75% class 51, ~25% in classes 1..50 (~0.5% each)
		_make_dummy_episodes(ds_dir, ready_frames=(200, 200), include_terminal_zero=True)
		ds = SortCarryDataset(ds_dir, horizon=horizon, uint8_images=True)

		cw_inv = ds.end_step_class_weights(max_weight=15.0, mode="inverse_freq")
		assert float(cw_inv[1] / cw_inv[51]) > 10.0  # reproduces the Batch-1 15:1 skew

		cw_bal = ds.end_step_class_weights(max_weight=3.0, mode="group_balanced")
		counts = np.bincount([s.end_step_target for s in ds._samples], minlength=horizon + 2)
		mean_w = float((cw_bal * counts).sum() / counts.sum())
		assert np.isclose(mean_w, 1.0, atol=1e-4)
		assert np.isclose(float(cw_bal[0]), float(cw_bal[1]), atol=1e-5)
		assert np.isclose(float(cw_bal[1]), float(cw_bal[50]), atol=1e-5)
		assert float(cw_bal[1] / cw_bal[51]) <= 3.05


def test_ordinal_end_step_loss_and_end_head_grad():
	"""Ordinal loss keeps H+1 sharp, isolates 0..H from H+1, and trains EndStepHead cleanly."""
	_skip_if_no_torch()
	import torch
	import torch.nn.functional as F

	from digital_twin_armigo.vla.models import EndStepHead
	from digital_twin_armigo.vla.sort_dataset import compute_end_head_diagnostics, compute_ordinal_end_step_loss

	h = 10
	# Check exact match with F.cross_entropy at sigma=0
	logits = torch.randn(6, h + 2, requires_grad=True)
	tgts = torch.tensor([0, 1, 5, 10, 11, 11], dtype=torch.long)
	cw = torch.ones(h + 2)
	loss0 = compute_ordinal_end_step_loss(logits, tgts, cw, horizon=h, sigma=0.0)
	ce0 = F.cross_entropy(logits, tgts, weight=cw, reduction="none").mean()
	assert torch.allclose(loss0, ce0, atol=1e-6)

	# Ordinal smoothness: predicting peak near true class (e.g. 6 when target=5) yields LOWER loss than far (1)
	near_logits = torch.zeros(1, h + 2)
	near_logits[0, 6] = 8.0
	far_logits = torch.zeros(1, h + 2)
	far_logits[0, 1] = 8.0
	t5 = torch.tensor([5], dtype=torch.long)
	assert float(compute_ordinal_end_step_loss(near_logits, t5, horizon=h, sigma=1.5)) < float(
		compute_ordinal_end_step_loss(far_logits, t5, horizon=h, sigma=1.5)
	)

	# Class H+1 remains sharp (zero smoothing leakage into 0..H)
	c10_logits = torch.zeros(1, h + 2)
	c10_logits[0, h] = 6.0
	c0_logits = torch.zeros(1, h + 2)
	c0_logits[0, 0] = 6.0
	t_out = torch.tensor([h + 1], dtype=torch.long)
	assert np.isclose(
		float(compute_ordinal_end_step_loss(c10_logits, t_out, horizon=h, sigma=1.5)),
		float(compute_ordinal_end_step_loss(c0_logits, t_out, horizon=h, sigma=1.5)),
		atol=1e-5,
	)

	# Quick tiny EndStepHead optimization check: must converge far below ln(12)=2.485
	torch.manual_seed(0)
	head = EndStepHead(16, h + 2, hidden_dim=32, dropout=0.0)
	opt = torch.optim.Adam(head.parameters(), lr=1e-2)
	x = torch.randn(32, 16)
	y = torch.tensor([0] * 4 + [3] * 4 + [8] * 4 + [h + 1] * 20, dtype=torch.long)
	for _ in range(120):
		opt.zero_grad()
		out = head(x)
		loss = compute_ordinal_end_step_loss(out, y, horizon=h, sigma=1.0)
		loss.backward()
		opt.step()
	diag = compute_end_head_diagnostics(head(x), y, horizon=h)
	assert diag["l_done_unw"] < 1.2  # far below ln(12)=2.485 even with Gaussian label entropy
	assert diag["end_acc_51"] == 1.0
	assert diag["end_false_early"] == 0.0
	assert diag["end_in_recall"] == 1.0
	assert diag["end_mae_in"] == 0.0


def test_calibrated_handoff_monitor_bias_and_asymmetric_window():
	"""Monitor subtracts 3.8 mm bias, enforces [14, 35] mm window over 5 frames, and ignores instructions."""

	class _FakeExpert:
		lost = False

	class _FakeCell:
		def __init__(self, z_brick_center: float):
			self.z = z_brick_center

		def brick_pos(self):
			return np.array([0.2, 0.1, self.z], dtype=np.float64)

		def brick_quat_xyzw(self):
			return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

	class _FakeLayout:
		brick_size = (0.04, 0.04, 0.03)

	class _FakeTwin:
		def __init__(self, clearance_est_m: float, clearance_true_m: float):
			self.expert = _FakeExpert()
			self._grip_from_brick = np.eye(4, dtype=np.float64)
			self._grip_from_brick[2, 3] = 0.0
			self.bowls = {"green": np.array([0.2, 0.1]), "pink": np.array([0.2, -0.1])}
			self._est_z = BOWL_H + clearance_est_m + 0.015
			self._true_z = BOWL_H + clearance_true_m + 0.015
			self.cell = _FakeCell(self._true_z)
			self.layout = _FakeLayout()

		def _grip_pose(self):
			tf = np.eye(4, dtype=np.float64)
			tf[:3, 3] = np.array([0.2, 0.1, self._est_z], dtype=np.float64)
			return tf

		def _believed_brick_size(self):
			return (0.04, 0.04, 0.03)

		def _true_bowl_xy(self, plate):
			return self.bowls[plate]

	# Corrected target 20 mm, bias 3.8 mm, tol_down 6 mm, tol_up 15 mm -> corr in [14, 35] mm (raw est in [17.8, 38.8] mm)
	mon = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	obs = {"jaw_normal": np.array([3.0, 3.0])}

	# Step 0 has inf speed -> resets streak; steps 1..5 at raw_est = 33.8 mm (corr = 30.0 mm, true = 29.0 mm) MUST pass!
	twin_high_ok = _FakeTwin(0.0338, 0.0290)
	for _ in range(6):
		row = mon.observe(twin_high_ok, obs)
	assert abs(row["clearance_corr_m"] - 0.0300) < 1e-9
	ev = mon.evaluate_ready()
	assert ev["accepted"] is True
	assert ev["detected_plate"] == "green"

	# Raw est = 16.0 mm -> corr = 12.2 mm (< 14.0 mm) MUST be rejected as height_out_of_range!
	mon_low = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	twin_low = _FakeTwin(0.0160, 0.0120)
	for _ in range(SORT_HOLD_FRAMES + 1):
		mon_low.observe(twin_low, obs)
	ev_low = mon_low.evaluate_ready()
	assert ev_low["accepted"] is False
	assert ev_low["reason"] == "height_out_of_range"

	# Raw est = 40.0 mm -> corr = 36.2 mm (> 35.0 mm) MUST be rejected as height_out_of_range!
	mon_over = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	twin_over = _FakeTwin(0.0400, 0.0360)
	for _ in range(SORT_HOLD_FRAMES + 1):
		mon_over.observe(twin_over, obs)
	ev_over = mon_over.evaluate_ready()
	assert ev_over["accepted"] is False
	assert ev_over["reason"] == "height_out_of_range"


def test_post_ready_passive_hold_rules():
	"""Verify protocol_v3 post-READY zero-correction <=15-frame passive hold rules."""

	class _FakeParams:
		lost_force_n = 0.5
		lost_frames = 3

	class _FakeExpert:
		def __init__(self, initial_q: np.ndarray):
			self.p = _FakeParams()
			self._lo = np.full(6, -3.14, dtype=np.float64)
			self._hi = np.full(6, 3.14, dtype=np.float64)
			self.clipped_frames = 0
			self.last = initial_q.copy()
			self._frame_idx = 0
			self.lost = False
			self._no_dual = 0

	class _FakeEp:
		def __init__(self):
			self.jaw_env_force = [0.0]

		def last(self, key: str):
			if key == "substep_unintended":
				return np.array([0.0], dtype=np.float64)
			raise KeyError(key)

	class _FakeCell:
		def __init__(self, state_seq: list[tuple[float, float, float, float]]):
			self._seq = state_seq
			self._idx = 0

		def _cur(self):
			return self._seq[min(self._idx, len(self._seq) - 1)]

		def brick_pos(self):
			x, y, clr, _ = self._cur()
			return np.array([x, y, BOWL_H + clr + 0.015], dtype=np.float64)

		def brick_quat_xyzw(self):
			return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

	class _FakeLayout:
		brick_size = (0.04, 0.04, 0.03)

	class _FakeTwin:
		def __init__(self, initial_q: np.ndarray, state_seq: list[tuple[float, float, float, float]]):
			self.expert = _FakeExpert(initial_q)
			self.ep = _FakeEp()
			self._grip_from_brick = np.eye(4, dtype=np.float64)
			self.bowls = {"green": np.array([0.2, 0.1]), "pink": np.array([0.2, -0.1])}
			self._seq = state_seq
			self._idx = 0
			self.cell = _FakeCell(state_seq)
			self.layout = _FakeLayout()
			self.commands: list[np.ndarray] = []

		def _cur(self):
			return self._seq[min(self._idx, len(self._seq) - 1)]

		def _grip_pose(self):
			x, y, clr, _ = self._cur()
			tf = np.eye(4, dtype=np.float64)
			tf[:3, 3] = np.array([x, y, BOWL_H + clr + 0.015], dtype=np.float64)
			return tf

		def _believed_brick_size(self):
			return (0.04, 0.04, 0.03)

		def _true_bowl_xy(self, plate: str):
			return self.bowls[plate]

		def _observe(self):
			_, _, _, jaw = self._cur()
			return {"q": self.expert.last.copy(), "jaw_normal": np.array([jaw, jaw], dtype=np.float64)}

		def _apply_target(self, obs, target, phase):
			self.commands.append(np.asarray(target, dtype=np.float64).copy())
			self._idx += 1
			self.cell._idx = self._idx
			self.ep.jaw_env_force.append(0.0)
			return None

	q_frozen = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.06], dtype=np.float64)

	# Case 1: decelerating/moving at READY -> settles so monitor satisfies at hold frame 7 (stops early at 7, not 15)
	seq_settle = [
		(0.200, 0.100, 0.0238, 3.0),
		(0.202, 0.100, 0.0238, 3.0),
		(0.204, 0.100, 0.0238, 3.0),  # signal here: speed = 60 mm/s (moving)
	] + [(0.204, 0.100, 0.0238, 3.0)] * 20
	twin1 = _FakeTwin(q_frozen, seq_settle)
	mon1 = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	for s in range(3):
		if s > 0:
			twin1._apply_target(twin1._observe(), q_frozen, "place")
		obs1 = twin1._observe()
		mon1.observe(twin1, obs1)
	twin1.commands.clear()
	res1 = _post_ready_passive_hold(
		twin1, twin1._observe(), mon1, target_plate="green", held_grip_cmd=0.06, post_ready_hold_frames=15
	)
	assert res1["outcome"] == "ready_accepted"
	assert 1 <= res1["post_ready_hold_used"] <= 7
	assert res1["post_ready_hold_used"] == len(twin1.commands)
	assert res1["ready_eval_at_signal"]["reason"] == "moving"
	for c in twin1.commands:
		assert np.allclose(c, q_frozen)

	# Case 2: height out of range throughout -> exhausts all 15 hold frames and rejects
	seq_low = [(0.200, 0.100, 0.0150, 3.0)] * 25
	twin2 = _FakeTwin(q_frozen, seq_low)
	mon2 = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	obs2 = twin2._observe()
	mon2.observe(twin2, obs2)
	res2 = _post_ready_passive_hold(
		twin2, obs2, mon2, target_plate="green", held_grip_cmd=0.06, post_ready_hold_frames=15
	)
	assert res2["outcome"] == "ready_rejected:height_out_of_range"
	assert res2["post_ready_hold_used"] == 15
	assert len(twin2.commands) == 15

	# Case 3: brick lost on hold frame 3 -> aborts immediately at frame 3
	seq_drop = [(0.200, 0.100, 0.0238, 3.0)] * 2 + [(0.200, 0.100, 0.0238, 0.0)] * 20
	twin3 = _FakeTwin(q_frozen, seq_drop)
	mon3 = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	mon3.observe(twin3, twin3._observe())  # step 0 still inf speed -> streak=0
	res3 = _post_ready_passive_hold(
		twin3, twin3._observe(), mon3, target_plate="green", held_grip_cmd=0.06, post_ready_hold_frames=15
	)
	assert res3["outcome"] == "brick_lost"
	assert res3["post_ready_hold_used"] <= 4
	assert res3["post_ready_hold_used"] == len(twin3.commands)

	# Case 4: settles above wrong plate -> wrong_plate_ready
	seq_wrong = [(0.200, -0.100, 0.0238, 3.0)] * 15
	twin4 = _FakeTwin(q_frozen, seq_wrong)
	mon4 = AbovePlateHandoffMonitor(0.020, clearance_bias_m=0.0038, tol_down_m=0.006, tol_up_m=0.015)
	obs4 = twin4._observe()
	mon4.observe(twin4, obs4)
	res4 = _post_ready_passive_hold(
		twin4, obs4, mon4, target_plate="green", held_grip_cmd=0.06, post_ready_hold_frames=15
	)
	assert res4["outcome"] == "wrong_plate_ready:pink"
	assert res4["post_ready_hold_used"] == SORT_HOLD_FRAMES


def test_chunk_blend_prefix():
	"""Verify cosine chunk-boundary blending only touches the first K steps on joints 0..4."""
	prev_tail = np.zeros((10, 6), dtype=np.float64)
	prev_tail[:, 5] = 0.06
	new_act = np.ones((50, 6), dtype=np.float64)
	new_act[:, 5] = 0.12

	no_blend = blend_action_chunk_prefix(prev_tail, new_act, 0)
	assert np.allclose(no_blend, new_act)

	blended = blend_action_chunk_prefix(prev_tail, new_act, 4)
	assert np.all(np.diff(blended[:5, 0]) > 0.0)
	assert np.all((blended[:4, :5] > 0.0) & (blended[:4, :5] < 1.0))
	assert np.allclose(blended[4:, :5], 1.0)
	assert np.allclose(blended[:, 5], 0.12)


def test_temporal_ensemble_arm_cmd():
	"""Verify overlapping chunk recency-weighted ensemble on arm joints 0..4 and expiration handling."""
	c0 = np.full((15, 6), 0.0, dtype=np.float64)
	c1 = np.full((15, 6), 1.0, dtype=np.float64)
	c2 = np.full((15, 6), 2.0, dtype=np.float64)
	hist = [(0, c0), (10, c1), (20, c2)]

	# Before replan (step 5): only c0 covers it
	v5 = temporal_ensemble_arm_cmd(hist, 5, decay=0.05)
	assert v5.shape == (5,)
	assert np.allclose(v5, 0.0)

	# Step 12: covered by c0 (age 12 -> val 0.0) and c1 (age 2 -> val 1.0)
	w0 = float(np.exp(-0.05 * 12))
	w1 = float(np.exp(-0.05 * 2))
	expected12 = (w0 * 0.0 + w1 * 1.0) / (w0 + w1)
	v12 = temporal_ensemble_arm_cmd(hist, 12, decay=0.05)
	assert np.allclose(v12, expected12, atol=1e-9)

	# Step 20: c0 expired (len 15 -> covers 0..14), c1 (age 10 -> val 1.0), c2 (age 0 -> val 2.0)
	w1_20 = float(np.exp(-0.05 * 10))
	w2_20 = 1.0
	expected20 = (w1_20 * 1.0 + w2_20 * 2.0) / (w1_20 + w2_20)
	v20 = temporal_ensemble_arm_cmd(hist, 20, decay=0.05)
	assert np.allclose(v20, expected20, atol=1e-9)


def test_causal_ema_arm_cmd():
	"""Verify causal EMA update formula, step convergence, and sawtooth d2 attenuation."""
	state = np.zeros(5, dtype=np.float64)
	raw1 = np.ones(5, dtype=np.float64)
	out1 = causal_ema_arm_cmd(raw1, state, alpha=0.55)
	assert np.allclose(out1, 0.55)

	# Sawtooth (+0.1, -0.1, ...) attenuation check
	t = np.arange(40)
	saw = np.where(t % 2 == 0, 0.1, -0.1)
	raw_d2 = np.max(np.abs(saw[2:] - 2 * saw[1:-1] + saw[:-2]))
	for alpha, min_ratio in ((0.55, 2.0), (0.35, 3.0)):
		s = np.zeros(5, dtype=np.float64)
		ys = []
		for v in saw:
			s = causal_ema_arm_cmd(np.full(5, v), s, alpha=alpha)
			ys.append(s[0])
		ys_arr = np.asarray(ys)
		ema_d2 = np.max(np.abs(ys_arr[12:] - 2 * ys_arr[11:-1] + ys_arr[10:-2]))
		assert raw_d2 / ema_d2 > min_ratio


def test_load_frozen_inference_policy():
	"""Verify inference_policy.json auto-loading returns dict when present and None when missing."""
	with tempfile.TemporaryDirectory(prefix="armigo-ut-infpol-", ignore_cleanup_errors=True) as tmp:
		d = Path(tmp)
		assert load_frozen_inference_policy(d) is None
		assert load_frozen_inference_policy(None) is None
		payload = {
			"variant_name": "ema_a035",
			"zero_flow_noise": False,
			"temporal_ensemble_decay": None,
			"ema_alpha": 0.35,
		}
		(d / "inference_policy.json").write_text(json.dumps(payload), encoding="utf-8")
		loaded = load_frozen_inference_policy(d)
		assert loaded == payload


if __name__ == "__main__":
	tests = [
		test_end_step_alignment_and_action_masks,
		test_group_balanced_weights_eliminate_inverse_freq_skew,
		test_ordinal_end_step_loss_and_end_head_grad,
		test_calibrated_handoff_monitor_bias_and_asymmetric_window,
		test_post_ready_passive_hold_rules,
		test_chunk_blend_prefix,
		test_temporal_ensemble_arm_cmd,
		test_causal_ema_arm_cmd,
		test_load_frozen_inference_policy,
	]
	for fn in tests:
		fn()
		print(f"PASS: {fn.__name__}")
	print(json.dumps({"passed": len(tests), "total": len(tests)}))


def test_end_step_from_probs_threshold_rule():
	import numpy as np
	import pytest

	from digital_twin_armigo.vla.sort_carry import end_step_from_probs

	h = 4
	later = np.array([0.05, 0.05, 0.2, 0.05, 0.05, 0.6])  # in-chunk mass 0.4, argmax overall = "later"
	assert int(np.argmax(later)) == h + 1
	assert end_step_from_probs(later, h, 0.5) == h + 1
	assert end_step_from_probs(later, h, 0.4) == 2
	assert end_step_from_probs(later, h, 0.3) == 2
	with pytest.raises(ValueError):
		end_step_from_probs(later[:-1], h, 0.5)
