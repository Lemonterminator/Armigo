"""RL round 2026-11-30 (docs/vla/ACT_GRASP_RL_PPO_PLAN_2026-11-30.md): the hand-off reward, GAE, the per-layout
condition and the PPO stopping rule of the driver. Numpy only (no simulator, no learner)."""

from __future__ import annotations

import importlib.util
import io
import math
import random
import sys
from argparse import Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo.vla import grpo

_PATH = REPO_ROOT / "scripts" / "vla" / "grpo_act_grasp.py"
_spec = importlib.util.spec_from_file_location("grpo_act_grasp_ppo_under_test", _PATH)
drv = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = drv
_spec.loader.exec_module(drv)

CFG = grpo.HandoffRewardConfig()


def test_time_decay_is_three_quarters_at_the_median():
	assert CFG.k == pytest.approx(math.log(4.0 / 3.0) / 144.0)
	r, terms, valid = grpo.episode_reward({"stable": True, "handoff_frames": 144, "error": None}, CFG)
	assert valid and r == pytest.approx(0.75) and terms["center"] == 0.0
	assert grpo.episode_reward({"stable": True, "handoff_frames": 300}, CFG)[0] == pytest.approx(0.75 ** (300 / 144))
	assert grpo.episode_reward({"stable": True, "handoff_frames": 126}, CFG)[0] > 0.75


def test_centring_penalty_on_success_only_and_capped():
	cen = {"closed": True, "eff_offset_mm": 20.0, "offset_mm": 20.0}
	r = grpo.episode_reward({"stable": True, "handoff_frames": 144, "centering": cen}, CFG)[0]
	assert r == pytest.approx(0.75 - 0.2)
	half = {"closed": True, "eff_offset_mm": 5.0, "offset_mm": 5.0}
	assert grpo.episode_reward({"stable": True, "handoff_frames": 144, "centering": half}, CFG)[0] == pytest.approx(
		0.65
	)
	# a failure is not centring-penalised
	assert grpo.episode_reward({"stable": False, "error": "BRICK_LOST", "centering": cen}, CFG)[0] == 0.0


def test_graded_failures():
	clean = {"stable": False, "error": "no_clamp", "tilt_deg": 2.0, "moved_mm": 5.0}
	assert grpo.episode_reward(clean, CFG)[0] == 0.0
	assert grpo.episode_reward({**clean, "tilt_deg": 85.0}, CFG)[0] == pytest.approx(-0.3)
	assert grpo.episode_reward({**clean, "moved_mm": 25.0}, CFG)[0] == pytest.approx(-0.3)
	# no error code and no stable hand-off: the controller would carry on without a retry
	assert grpo.episode_reward({"stable": False, "error": None, "tilt_deg": 85.0}, CFG)[0] == pytest.approx(-0.5)
	assert grpo.episode_reward({**clean, "false_held": True}, CFG)[0] == pytest.approx(-0.5)


def test_perception_and_infra_failures_are_invalid():
	assert not grpo.episode_reward({"stable": False, "error": "BRICK_NOT_FOUND"}, CFG)[2]
	assert not grpo.episode_reward({"stable": False, "error": "infra:HTTP"}, CFG)[2]
	assert grpo.episode_reward({"stable": False, "error": "crash:X"}, CFG)[2]


def test_gae_terminal_reward_lambda_one_and_zero():
	v = [0.2, 0.5, 0.6]
	adv, ret = grpo.gae(v, 1.0, gamma=1.0, lam=1.0)
	np.testing.assert_allclose(adv, [0.8, 0.5, 0.4])  # Monte Carlo: R - V
	np.testing.assert_allclose(ret, [1.0, 1.0, 1.0])
	adv0, _ = grpo.gae(v, 1.0, gamma=1.0, lam=0.0)
	np.testing.assert_allclose(adv0, [0.3, 0.1, 0.4])  # one-step TD
	adv95, _ = grpo.gae(v, 1.0, gamma=1.0, lam=0.95)
	assert adv95[2] == pytest.approx(0.4) and adv95[1] == pytest.approx(0.1 + 0.95 * 0.4)


def test_normalise_advantages():
	a = grpo.normalise_advantages(np.array([1.0, 2.0, 3.0]))
	assert a.mean() == pytest.approx(0.0) and a.std() == pytest.approx(1.0)
	assert np.allclose(grpo.normalise_advantages(np.array([0.5, 0.5])), 0.0)


def test_condition_is_a_function_of_the_seed_with_the_agreed_mix():
	mix = drv.parse_condition_mix(drv.DEFAULT_CONDITION_MIX)
	assert [n for n, _ in mix] == ["static", "bias", "shift"]
	assert drv.condition_for(9724001, mix) == drv.condition_for(9724001, mix)
	c = Counter(drv.condition_for(s, mix) for s in range(9724001, 9730000))
	n = sum(c.values())
	assert abs(c["static"] / n - 0.4) < 0.03 and abs(c["bias"] / n - 0.3) < 0.03 and abs(c["shift"] / n - 0.3) < 0.03
	with pytest.raises(ValueError):
		drv.parse_condition_mix("static:1,wobble:1")


def _args(**kw):
	base = {
		"groups_per_iter": 3, "group_size": 4, "max_attempts_factor": 4, "workers": 4, "prefix_share": True, "group_split": 1,
		"replan_interval": 50, "keep_episode_dirs": False, "worker_timers": False, "infra_abort_frac": 0.10, "reward": "handoff",
		"condition_mix": drv.parse_condition_mix(drv.DEFAULT_CONDITION_MIX),
	}  # fmt: skip
	return Namespace(**{**base, **kw})


def _collect(args):
	tasks = []

	def run(task):
		tasks.append(task)
		return [
			{
				"episode_id": e,
				"group_id": task["group_id"],
				"seed": task["seed"],
				"applied": [],
				"wall_s": 1.0,
				"predict_calls": 3,
				"predict_http_s": 0.1,
				"result": {"lifted": True, "stable": True, "handoff_frames": 140 + i, "error": None},
			}
			for i, e in enumerate(task["episode_ids"])
		]

	with ThreadPoolExecutor(args.workers) as pool:
		batch = drv.collect_batch(
			pool, "http://x", args, drv.SeedSource(9724001, 0.0, random.Random(0)), CFG,
			{"group": 0, "episode": 0}, Path("unused"), io.StringIO(), run_task=run,
			post_fn=lambda url, ep, body: {"decisions": 3},
		)  # fmt: skip
	return batch, tasks


def test_ppo_counts_every_group_and_tasks_carry_the_condition():
	batch, tasks = _collect(_args(algo="ppo"))
	# all-success groups train under PPO (time reward, value baseline): every finished group counts
	assert batch["groups_informative_driver"] == batch["groups_started"] < 12
	mix = drv.parse_condition_mix(drv.DEFAULT_CONDITION_MIX)
	for t in tasks:
		assert t["reward"] == "handoff" and t["condition"] == drv.condition_for(t["seed"], mix)
	assert all(0.0 < r["reward"] < 1.0 for r in batch["rows"])


def test_grpo_control_skips_all_success_groups_without_shaped_spread():
	batch, _ = _collect(_args(algo="grpo", shaped_min_std=0.0))
	assert batch["groups_started"] == 12 and batch["groups_informative_driver"] == 0
	batch, _ = _collect(_args(algo="grpo", shaped_min_std=0.001))
	assert batch["groups_informative_driver"] == batch["groups_started"] < 12
