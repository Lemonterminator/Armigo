"""GRPO driver logic (scripts/vla/grpo_act_grasp.py): seed source and ``collect_batch`` with a fake rollout function:
dynamic-sampling stop, invalid / crash / infrastructure handling, the eval-seed guard. No simulator, no learner."""

from __future__ import annotations

import importlib.util
import io
import math
import random
import sys
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo.vla import grpo

_PATH = REPO_ROOT / "scripts" / "vla" / "grpo_act_grasp.py"
_spec = importlib.util.spec_from_file_location("grpo_act_grasp_under_test", _PATH)
drv = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = drv
_spec.loader.exec_module(drv)


def _args(**kw):
	base = dict(
		groups_per_iter=4, group_size=4, max_attempts_factor=6, workers=8, prefix_share=True, group_split=1,
		replan_interval=50, keep_episode_dirs=False, worker_timers=False, infra_abort_frac=0.10,
	)  # fmt: skip
	return Namespace(**{**base, **kw})


def _record(task, eid, result):
	return {
		"episode_id": eid, "group_id": task["group_id"], "seed": task["seed"], "result": result, "applied": [],
		"wall_s": 1.0, "predict_calls": 3, "predict_http_s": 0.1,
	}  # fmt: skip


def _fake(outcome):
	"""``outcome(seed, k)`` -> slim result of the k-th episode of that seed."""
	tasks = []

	def run(task):
		tasks.append(task)
		return [_record(task, e, outcome(task["seed"], i)) for i, e in enumerate(task["episode_ids"])]

	run.tasks = tasks
	return run


def _collect(run, args=None, seeds=None, counters=None, posts=None, *, group_limit=None):
	args = args or _args()
	seeds = seeds or drv.SeedSource(6100001, 0.0, random.Random(0))
	counters = counters if counters is not None else {"group": 0, "episode": 0}
	posts = posts if posts is not None else []

	def post_fn(url, endpoint, body):
		posts.append((endpoint, body))
		return {"decisions": 2}

	with ThreadPoolExecutor(args.workers) as pool:
		batch = drv.collect_batch(
			pool, "http://x", args, seeds, grpo.RewardConfig(), counters, Path("unused"), io.StringIO(),
			group_limit=group_limit, run_task=run, post_fn=post_fn,
		)  # fmt: skip
	return batch, seeds, counters, posts


def _mixed(seed, k):  # every group is informative: 2 of 4 lift
	return {"lifted": k < 2, "error": None, "aborted": None if k < 2 else "no_clamp"}


def test_dynamic_sampling_stops_at_the_informative_target():
	batch, _, counters, posts = _collect(_fake(_mixed))
	assert batch["groups_informative_driver"] >= 4
	assert batch["groups_started"] <= 8  # never more than the workers allow; here p_inf = 0.5 starts 8 at once
	assert counters["group"] == batch["groups_started"] and counters["episode"] == 4 * batch["groups_started"]
	assert len(posts) == batch["episodes"] and all(e == "/rollout_done" for e, _ in posts)
	assert batch["success_rate_all"] == pytest.approx(0.5) and batch["episodes_infra"] == 0


def test_exact_checkpoints_limit_groups_before_dispatch():
	args = drv.build_parser().parse_args(
		["--run-name", "test", "--exact-episode-budget", "--episode-budget", "24", "--group-size", "4",
		 "--episode-checkpoints", "8,16"]
	)  # fmt: skip
	assert drv.episode_checkpoints(args) == (8, 16, 24)
	batch, _, counters, posts = _collect(_fake(_mixed), args, group_limit=2)
	assert counters["episode"] == batch["episodes"] == len(posts) == 8
	args.episode_checkpoints = "8,18"
	with pytest.raises(ValueError, match="positive multiples"):
		drv.episode_checkpoints(args)


def test_post_update_kl_guard_uses_exact_kl_and_resets_the_streak():
	stats = dict.fromkeys(
		("loss", "grad_norm", "grad_norm_logstd", "sigma_mean", "clip_frac", "kl_ref", "approx_kl_old",
		 "dmu_rms_rad", "kl_sampler_post_p95", "decisions_trained"),
		1.0,
	)  # fmt: skip
	stats["kl_sampler_post_mean"] = 0.11
	assert drv.post_update_guard(stats, 0) == (None, 1)
	assert drv.post_update_guard(stats, 1) == (None, 2)
	assert "three consecutive" in drv.post_update_guard(stats, 2)[0]
	stats["kl_sampler_post_mean"] = 0.10
	assert drv.post_update_guard(stats, 2) == (None, 0)
	stats["kl_sampler_post_mean"] = 0.26
	assert "> 0.25" in drv.post_update_guard(stats, 0)[0]
	stats["kl_sampler_post_p95"] = math.nan
	assert "non-finite" in drv.post_update_guard(stats, 0)[0]


def test_seed_limit_is_inclusive_and_rejects_reserved_jump():
	src = drv.SeedSource(5100000, 0.0, random.Random(0), seed_max=5100200)
	assert src.draw() == 5100000
	with pytest.raises(RuntimeError, match="seed-max=5100200"):
		src.draw()
	with pytest.raises(ValueError, match="below seed0"):
		drv.SeedSource(6100001, 0.0, random.Random(0), seed_max=6100000)


def test_uninformative_groups_are_skipped_up_to_the_attempt_cap():
	def outcome(seed, k):  # only every 4th seed is mixed; the rest all fail
		mixed = seed % 4 == 0
		return {"lifted": mixed and k == 0, "error": None, "aborted": "no_clamp"}

	args = _args(groups_per_iter=2, workers=4)
	batch, *_ = _collect(_fake(outcome), args)
	assert batch["groups_informative_driver"] == 2  # found after drawing several all-fail groups
	assert batch["groups_started"] > 2
	hopeless = _args(groups_per_iter=2, max_attempts_factor=3, workers=4)
	batch, *_ = _collect(_fake(lambda s, k: {"lifted": False, "aborted": "no_clamp"}), hopeless)
	assert batch["groups_informative_driver"] == 0 and batch["groups_started"] == 6  # 2 x 3, then give up


def test_a_shaping_gap_does_not_make_an_all_fail_group_informative():
	cfg = grpo.RewardConfig(lost_penalty=0.1)

	def outcome(seed, k):  # shaped rewards differ (-0.1 vs 0), nobody lifts
		return {"lifted": False, "aborted": "BRICK_LOST" if k % 2 else "no_clamp"}

	args = _args(groups_per_iter=1, max_attempts_factor=2)
	seeds = drv.SeedSource(6100001, 0.0, random.Random(0))
	with ThreadPoolExecutor(4) as pool:
		batch = drv.collect_batch(
			pool, "u", args, seeds, cfg, {"group": 0, "episode": 0}, Path("."), io.StringIO(),
			run_task=_fake(outcome), post_fn=lambda *a: {"decisions": 0},
		)  # fmt: skip
	assert batch["groups_informative_driver"] == 0


def test_invalid_episodes_leave_their_group_and_crashes_count_as_failures():
	def outcome(seed, k):
		if k == 0:
			return {"lifted": False, "error": "BRICK_NOT_FOUND"}  # perception: invalid
		if k == 1:
			return {"lifted": False, "error": "crash:ValueError:boom", "infra": False}  # a failure
		return {"lifted": k == 2, "error": None, "aborted": None if k == 2 else "no_clamp"}

	batch, _, _, posts = _collect(_fake(outcome), _args(groups_per_iter=1, workers=2))
	bodies = [b for _, b in posts]
	invalid = [b for b in bodies if not b["valid"]]
	assert invalid and len(invalid) == sum(1 for b in bodies if not b["valid"])
	crashed = [b for b in bodies if b["valid"] and b["reward"] == 0.0 and not b["lifted"]]
	assert crashed  # the crash and the no_clamp episodes: valid, reward 0
	assert batch["episodes_crashed"] >= 1 and batch["episodes_invalid"] >= 1
	assert batch["groups_informative_driver"] >= 1  # 1 lifted vs the failures among the valid episodes


def test_infra_errors_are_dropped_below_the_threshold_and_abort_above_it():
	def one_infra_in_32(seed, k):
		infra = seed == 6100001 and k == 0
		if infra:
			return {"lifted": False, "error": "infra:RuntimeError:HTTP POST failed", "infra": True}
		return _mixed(seed, k)

	args = _args(groups_per_iter=8, group_size=4, workers=8)  # 8 groups x 4 = 32 episodes, 1 infra: 3 %
	batch, *_ = _collect(_fake(one_infra_in_32), args)
	assert batch["episodes_infra"] == 1 and batch["episodes_invalid"] == 1

	def many_infra(seed, k):
		if k < 2:
			return {"lifted": False, "error": "infra:ConnectionResetError:x", "infra": True}
		return _mixed(seed, k)

	with pytest.raises(drv.InfraFailure, match="learner / HTTP"):
		_collect(_fake(many_infra), _args(groups_per_iter=4, workers=4))


def test_prefix_sharing_task_layout():
	run = _fake(_mixed)
	_collect(run, _args(groups_per_iter=1, workers=8, group_size=8))
	assert run.tasks and all(t["share"] and len(t["episode_ids"]) == 8 for t in run.tasks)  # a whole group per task
	run = _fake(_mixed)
	_collect(run, _args(groups_per_iter=1, workers=8, group_size=8, group_split=2))
	assert all(len(t["episode_ids"]) == 4 for t in run.tasks) and len({t["group_id"] for t in run.tasks}) * 2 == len(
		run.tasks
	)
	run = _fake(_mixed)
	_collect(run, _args(groups_per_iter=1, workers=16, group_size=4, prefix_share=False))
	assert all(not t["share"] and len(t["episode_ids"]) == 1 for t in run.tasks)  # one episode per task


def test_chunks_cover_the_group_evenly():
	assert drv._chunks(list(range(8)), 1) == [list(range(8))]
	assert drv._chunks(list(range(8)), 3) == [[0, 1, 2], [3, 4, 5], [6, 7]]
	assert drv._chunks(list(range(2)), 5) == [[0], [1]]


# ---- seed source -------------------------------------------------------------------------------------------------


def test_eval_seeds_are_never_used():
	with pytest.raises(ValueError, match="eval seeds"):
		drv.SeedSource(5100001, 0.0, random.Random(0))
	with pytest.raises(ValueError):
		drv.SeedSource(5100200, 0.0, random.Random(0))
	src = drv.SeedSource(5100000, 0.0, random.Random(0))  # one below the eval range: it must jump over it
	drawn = [src.draw() for _ in range(5)]
	assert drawn[0] == 5100000 and all(s not in drv.EVAL_SEEDS for s in drawn) and drawn[1] == 5100201
	# nor can a pool entry bring one back
	src.pool.append(5100050)
	src.rng = random.Random(1)
	src.pool_frac = 1.0
	assert all(src.draw() not in drv.EVAL_SEEDS for _ in range(10))
	src.remember(5100077, [1.0, 0.0], 2)
	assert 5100077 not in src.pool


def test_no_seed_twice_in_a_batch_and_all_fail_redraws_are_capped():
	src = drv.SeedSource(6100001, 1.0, random.Random(0), fail_cap=2)
	for s in (6100001, 6100002, 6100003):
		src.pool.append(s)
	src.begin_batch()
	first = [src.draw() for _ in range(3)]
	assert sorted(first) == [6100001, 6100002, 6100003] and len(set(first)) == 3
	src.pool.append(first[0])  # re-queued while still in this batch: not drawn again in it
	fresh = src.draw()
	assert fresh not in first and fresh == 6100001 + 3
	src.begin_batch()
	assert src.draw() == first[0]  # next batch it is available again

	# an all-fail group is re-queued at most `fail_cap` times; a mixed one freely
	src = drv.SeedSource(6100001, 1.0, random.Random(0), fail_cap=2)
	for _ in range(5):
		src.remember(6100009, [0.0, 0.0, 0.0, 0.0], 4)
		if 6100009 in src.pool:
			src.pool.remove(6100009)
	assert src.fail_requeues[6100009] == 2 and 6100009 not in src.pool
	for _ in range(5):
		src.remember(6100010, [1.0, 0.0, 0.0, 0.0], 4)
		assert 6100010 in src.pool
		src.pool.remove(6100010)
	src.remember(6100011, [1.0, 1.0, 1.0], 3)  # all success: nothing to learn
	src.remember(6100012, [0.0], 1)  # too few valid episodes
	assert 6100011 not in src.pool and 6100012 not in src.pool


def test_crash_result_classification():
	import http.client

	r = drv.crash_result(RuntimeError("HTTP POST http://h/predict failed: boom"))
	assert r["infra"] and r["error"].startswith("infra:RuntimeError")
	assert drv.crash_result(http.client.RemoteDisconnected("x"))["infra"]
	r = drv.crash_result(ValueError("shape"))
	assert not r["infra"] and r["error"].startswith("crash:ValueError")
	assert grpo.episode_reward(r)[2] and not grpo.episode_reward(drv.crash_result(ConnectionError("x")))[2]


# ---- r2: fresh / pool split, deterministic-eval seeds, 16 groups in flight, restore check ---------------------


def test_fresh_and_pool_success_are_reported_separately():
	rows = [
		{"valid": True, "fresh": True, "result": {"lifted": True}},
		{"valid": True, "fresh": True, "result": {"lifted": False}},
		{"valid": True, "fresh": False, "result": {"lifted": True}},
		{"valid": True, "fresh": False, "result": {"lifted": True}},
		{"valid": False, "fresh": False, "result": {"lifted": False}},  # invalid: in neither rate
	]
	s = drv.success_split(rows)
	assert s["success_rate_fresh"] == 0.5 and s["episodes_fresh"] == 2
	assert s["success_rate_pool"] == 1.0 and s["episodes_pool"] == 2
	none = drv.success_split(rows[:2])
	assert math.isnan(none["success_rate_pool"]) and none["episodes_pool"] == 0


def test_collect_batch_tags_groups_fresh_unless_drawn_from_the_pool():
	seeds = drv.SeedSource(6100001, 1.0, random.Random(0))
	seeds.pool.extend([6100500, 6100501])  # always revisited first (pool_frac 1)
	draws = []
	orig = seeds.draw

	def spy():
		s = orig()
		draws.append((s, seeds.last_from_pool))
		return s

	seeds.draw = spy
	batch, _, _, _ = _collect(_fake(_mixed), _args(groups_per_iter=2, workers=4), seeds=seeds)
	fresh_seeds = {s for s, from_pool in draws if not from_pool}
	assert {s for s, p in draws if p} >= {6100500, 6100501} and fresh_seeds  # both kinds drawn
	for r in batch["rows"]:
		assert r["fresh"] == (r["seed"] in fresh_seeds)
	n_fresh = sum(r["fresh"] for r in batch["rows"])
	assert batch["episodes_fresh"] == n_fresh and batch["episodes_pool"] == len(batch["rows"]) - n_fresh
	assert batch["success_rate_fresh"] == pytest.approx(0.5) and batch["success_rate_pool"] == pytest.approx(0.5)
	assert batch["success_rate_all"] == pytest.approx(0.5)


def test_seed_source_without_a_pool_marks_every_draw_fresh():
	seeds = drv.SeedSource(6100001, 0.5, random.Random(0))
	seeds.begin_batch()
	assert seeds.draw() == 6100001 and not seeds.last_from_pool


def test_det_eval_seeds_are_disjoint_from_eval_and_training_seeds():
	det = drv.det_eval_seeds(64)
	assert len(det) == 64 and det[0] == 7100001
	assert not set(det) & set(drv.EVAL_SEEDS) and not set(det) & set(range(5100001, 5100201))
	assert not set(drv.det_eval_seeds(len(drv.DET_EVAL_RANGE))) & set(drv.EVAL_SEEDS)
	with pytest.raises(ValueError):
		drv.det_eval_seeds(len(drv.DET_EVAL_RANGE) + 1)
	with pytest.raises(ValueError):
		drv.SeedSource(7100001, 0.0, random.Random(0))  # a training run may not start inside the det range
	src = drv.SeedSource(7099999, 0.0, random.Random(0))
	src.begin_batch()
	drawn = [src.draw() for _ in range(3)]
	assert drawn[:2] == [7099999, 7100000] and drawn[2] == drv.DET_EVAL_RANGE.stop  # skips the reserved block
	assert not set(drawn) & set(det)
	assert not set(range(6100001, 6100001 + 5000)) & set(det)  # the usual training range


def test_run_det_eval_uses_deterministic_single_episodes_on_the_reserved_seeds():
	tasks = []

	def run(task):
		tasks.append(task)
		err = "BRICK_NOT_FOUND" if task["seed"] == 7100002 else None  # perception failure: dropped
		lifted = task["seed"] % 4 != 0 and not err  # seeds 7100004 and 7100008 fail
		return [_record(task, task["episode_ids"][0], {"lifted": lifted, "error": err})]

	args = _args(det_eval_seeds=8)
	with ThreadPoolExecutor(4) as pool:
		res = drv.run_det_eval(pool, "http://x", args, Path("unused"), run_task=run)
	assert sorted(t["seed"] for t in tasks) == list(drv.det_eval_seeds(8))
	assert all(t["deterministic"] and not t["share"] and len(t["episode_ids"]) == 1 for t in tasks)
	assert res["det_n"] == 7 and res["det_invalid"] == 1
	assert res["det_success"] == pytest.approx(5 / 7)  # 7 valid seeds, 2 fail
	assert len(res["det_per_seed"]) == 8


def test_tagged_predictor_without_an_episode_id_requests_the_deterministic_mean():
	sent = []

	class Inner:
		def predict(self, payload):
			sent.append(payload)
			return {}

	drv._TaggedPredictor(Inner(), None).predict({"q_t": 1})
	drv._TaggedPredictor(Inner(), 5).predict({"q_t": 1})
	assert "episode_id" not in sent[0] and sent[1]["episode_id"] == 5


def test_sixteen_groups_run_in_flight_with_sixteen_workers():
	import threading

	barrier = threading.Barrier(16, timeout=10)
	started = []

	def run(task):
		started.append(task["group_id"])
		if len(started) <= 16:
			barrier.wait()  # breaks (raises) unless all 16 groups are running at once
		return [_record(task, e, _mixed(task["seed"], i)) for i, e in enumerate(task["episode_ids"])]

	args = _args(groups_per_iter=16, group_size=4, workers=16)
	batch, *_ = _collect(run, args)
	assert batch["groups_informative_driver"] >= 16 and batch["groups_started"] >= 16


class _FakeTwin:
	def __init__(self):
		self.phys, self.rng = 1.0, 7


class _FakePrefix:
	def __init__(self, broken=None):
		self.twin = _FakeTwin()
		self._snap = (1.0, 7)
		self.broken = broken
		self.restores = 0

	def restore(self):
		self.restores += 1
		self.twin.phys = self._snap[0]
		if self.broken != "rng":
			self.twin.rng = self._snap[1]

	def rollout(self, policy):
		self.restore()  # like GraspPrefix.rollout
		self.twin.phys += 0.5
		self.twin.rng += 1
		return {"lifted": True}


def _hasher(twin):
	return {"physics": str(twin.phys), "rng": str(twin.rng)}


def test_restore_check_wraps_restore_and_reports_mismatching_components():
	good = _FakePrefix()
	checks = drv.install_restore_check(good, _hasher)
	good.rollout(None)
	good.rollout(None)  # the second restore must undo the first rollout
	assert good.restores == 2 and checks == [{"ok": True, "mismatch": []}] * 2
	bad = _FakePrefix(broken="rng")
	checks = drv.install_restore_check(bad, _hasher)
	bad.rollout(None)
	bad.rollout(None)
	assert checks[0]["ok"] and checks[1] == {"ok": False, "mismatch": ["rng"]}  # RNG advanced and was not rewound


def test_restore_check_summary_in_the_batch_stats():
	def run(task):
		out = []
		for i, e in enumerate(task["episode_ids"]):
			r = _record(task, e, _mixed(task["seed"], i))
			r["restore_check"] = {"ok": i != 1, "mismatch": [] if i != 1 else ["physics"]}
			out.append(r)
		return out

	batch, *_ = _collect(run, _args(groups_per_iter=2, workers=2, check_restore=True))
	assert batch["restore_checked"] == batch["episodes"] and batch["restore_mismatches"] == batch["groups_started"]
	clean, *_ = _collect(_fake(_mixed))
	assert clean["restore_checked"] == 0 and clean["restore_mismatches"] == 0


def test_restore_hash_on_a_real_physics_state_when_mujoco_is_available():
	mujoco = pytest.importorskip("mujoco")
	import numpy as np

	model = mujoco.MjModel.from_xml_string(
		"<mujoco><worldbody><body><joint type='slide'/><geom size='.1'/></body></worldbody></mujoco>"
	)

	class Holder:
		pass

	t = Holder()
	t.cell = Holder()
	t.cell.model, t.cell.data = model, mujoco.MjData(model)
	t._depth_rng = np.random.default_rng(1)
	h0 = drv.twin_state_hashes(t)
	assert drv.twin_state_hashes(t) == h0
	t._depth_rng.normal()
	h1 = drv.twin_state_hashes(t)
	assert h1["rng"] != h0["rng"] and h1["physics"] == h0["physics"]
	t.cell.data.qvel[0] = 1.0
	mujoco.mj_step(model, t.cell.data)
	assert drv.twin_state_hashes(t)["physics"] != h0["physics"]


def test_final_test_seeds_are_reserved_and_never_drawn():
	from digital_twin_armigo.vla import eval_seeds as es

	assert es.FINAL_TEST_SEEDS == range(8100001, 8100401)
	assert all(drv._reserved(s) for s in (8100001, 8100400, 8199999))
	assert not drv._reserved(8100000) and not drv._reserved(8200001)
	for a, b in [(a, b) for i, a in enumerate(es.RESERVED_RANGES) for b in es.RESERVED_RANGES[i + 1 :]]:
		assert not set(a) & set(b)  # disjoint blocks
	with pytest.raises(ValueError, match="final-test"):
		drv.SeedSource(8100001, 0.0, random.Random(0))
	src = drv.SeedSource(8099999, 0.0, random.Random(0))
	src.begin_batch()
	drawn = [src.draw() for _ in range(3)]
	assert drawn == [8099999, 8100000, es.FINAL_TEST_RANGE.stop]  # jumps over the whole final-test block
	# nor can a pool entry bring a final-test seed back
	src.pool.extend([8100050, 8100123])
	src.pool_frac, src.rng = 1.0, random.Random(1)
	src.begin_batch()
	assert not any(s in es.FINAL_TEST_RANGE for s in (src.draw() for _ in range(10)))
	src.remember(8100077, [1.0, 0.0], 2)
	assert 8100077 not in src.pool
