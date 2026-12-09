"""Unit tests for the sort-curriculum DAgger restore-point plan and the arm comparison / selection rule."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str):
	spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/vla" / f"{name}.py")
	mod = importlib.util.module_from_spec(spec)
	assert spec.loader is not None
	spec.loader.exec_module(mod)
	return mod


def _branch(success: bool, n: int, **kw):
	b = {
		"success": success,
		"trace": [{"cmd": [0.0] * 5, "brick_pos": [0.0, 0.0, 0.0], "tcp_pos": [0.1, 0.1, 0.1]} for _ in range(n)],
		"ready_signal_frame": None,
	}
	b.update(kw)
	return b


def test_restore_plan_points_and_cap():
	m = _load("sort_dagger_corrections")
	rows = [
		{"index": 0, "green": _branch(True, 200, ready_signal_frame=200), "pink": _branch(False, 150, brick_lost=True)},
		{
			"index": 1,
			"green": _branch(
				False, 230, ready_signal_frame=230, ready_rejected=True, ready_reject_reason="height_out_of_range"
			),
			"pink": _branch(False, 420, timeout=True),
		},
	]
	plan = m.plan_restore_points(rows, every=30, fail_offsets=[10, 30], cap=10_000, seed=1)
	pts = {(p["index"], p["plate"], p["t"], p["source"]) for p in plan["points"]}
	# success branch: periodic only, strictly before the end
	assert {t for (i, pl, t, s) in pts if i == 0 and pl == "green"} == {30, 60, 90, 120, 150, 180}
	# drop at frame 150 -> fail-10 = 140, fail-30 = 120 (120 not duplicated as periodic)
	drop = sorted((t, s) for (i, pl, t, s) in pts if i == 0 and pl == "pink")
	assert (140, "fail-10") in drop and (120, "fail-30") in drop
	assert (120, "periodic") not in drop and max(t for t, _ in drop) < 150
	# height reject uses the READY signal frame
	assert (1, "green", 220, "fail-10") in pts and (1, "green", 200, "fail-30") in pts
	# timeout -> 410 / 390
	assert (1, "pink", 410, "fail-10") in pts and (1, "pink", 390, "fail-30") in pts
	assert m.failure_kind(rows[1]["pink"]) == "timeout"
	# cap keeps every failure point and fills the rest with periodic ones
	capped = m.plan_restore_points(rows, every=30, fail_offsets=[10, 30], cap=8, seed=1)
	assert capped["n_requested"] == 8
	assert sum(1 for p in capped["points"] if p["source"] != "periodic") == plan["n_fail_points"] == 6
	assert all(p["t"] < len(rows[p["index"]][p["plate"]]["trace"]) for p in plan["points"])


def test_selection_rule_gates_and_ties():
	m = _load("sort_compare_arms")
	base = {
		"n_layouts": 128,
		"collision_branches": 0,
		"wrong_plate_ready": 0,
		"brick_lost": 0,
		"dual_success": 100,
		"timeout": 5,
		"signal_moving_rate": 0.5,
	}
	arms = {
		"a": {**base},
		"b": {**base, "timeout": 3},  # same dual, fewer timeouts -> beats a
		"c": {**base, "dual_success": 120, "brick_lost": 6},  # 6 > 2% of 256 -> gated out
		"d": {**base, "dual_success": 125, "wrong_plate_ready": 1},  # gated out
		"e": {**base, "timeout": 3, "signal_moving_rate": 0.4},  # ties b on timeouts, lower signal_moving -> best
	}
	rule = {"candidates": [{"id": k} for k in "abcde"]}
	sel = m.apply_rule(arms, rule)
	assert not sel["gates"]["c"]["pass"] and not sel["gates"]["d"]["pass"]
	assert sel["ranked"] == ["e", "b", "a"] and sel["winner"] == "e"
	arms["c"]["brick_lost"] = 5  # exactly 2% of 256 = 5.12 -> passes
	assert m.apply_rule(arms, rule)["winner"] == "c"


def test_wrong_direction_frame_and_priority():
	m = _load("sort_dagger_corrections")
	target, other = (0.30, 0.0), (0.0, 0.30)
	# 20 frames toward the target (+x), then 12 frames toward the other plate (+y), 30 mm/frame
	pos = [(0.10 + 0.003 * i, 0.10) for i in range(20)]
	x_end = pos[-1][0]
	pos += [(x_end - 0.002 * (i + 1), 0.10 + 0.003 * (i + 1)) for i in range(12)]
	trace = [{"tcp_pos": [x, y, 0.1], "cmd": [0.0] * 5, "brick_pos": [0, 0, 0]} for x, y in pos]
	assert m.wrong_direction_frame(trace, target, other) == 20
	assert m.wrong_direction_frame(trace[:23], target, other) is None  # only 3 wrong frames
	still = [{"tcp_pos": [0.1, 0.1, 0.1]} for _ in range(30)]
	assert m.wrong_direction_frame(still, target, other) is None  # below the speed floor
	rows = [
		{
			"index": 0,
			"green": {**_branch(True, 32, ready_signal_frame=32), "trace": trace},
			"pink": _branch(True, 200, ready_signal_frame=200),
		}
	]
	plates = {0: {"green": target, "pink": other}}
	plan = m.plan_restore_points(rows, every=30, fail_offsets=[10, 30], cap=3, seed=0, plates=plates)
	srcs = sorted(p["source"] for p in plan["points"])
	assert plan["n_wrongdir_points"] == 2 and "wrongdir-0" in srcs and "wrongdir-10" in srcs and len(srcs) == 3


if __name__ == "__main__":
	test_restore_plan_points_and_cap()
	test_selection_rule_gates_and_ties()
	test_wrong_direction_frame_and_priority()
	print("ok")


def test_excursion_stats_gate():
	excursion_stats = _load("sort_dagger_corrections").excursion_stats

	ok = excursion_stats([0.0] * 96 + [0.03] * 4)
	assert ok["pass"] and ok["median_m"] == 0.0 and ok["frac_gt_20mm"] == 0.04
	bad = excursion_stats([0.0] * 90 + [0.03] * 10)
	assert not bad["pass"]
	assert not excursion_stats([0.006] * 10)["pass"]
	assert not excursion_stats([])["pass"]


def _run_schedule(n_settle_still: int = 10, hold_frames: int = 30):
	"""Drive HoverDescendSchedule with an ideal TCP that tracks its height offset; return (schedule, ready_frame)."""
	import numpy as np

	from digital_twin_armigo.vla.sort_carry import HoverDescendSchedule

	h = HoverDescendSchedule(hover_m=0.015, speed_mps=0.012)
	z0 = 0.10
	ready = None
	for f in range(200):
		tcp = np.array([0.2, -0.1, z0 + h.h_off_m])
		h.update(f, tcp, height_err_m=h.h_off_m)
		if h.ready_allowed():
			ready = f
			break
	return h, ready


def test_hover_descend_no_end_label_in_descent():
	from digital_twin_armigo.vla.sort_carry import descent_end_label_leakage

	h, ready = _run_schedule()
	assert ready is not None and h.descent_start_frame is not None and h.descent_end_frame is not None
	# 15 mm at 12 mm/s -> 1.25 s -> 38 frames at 30 fps
	assert 36 <= h.descent_end_frame - h.descent_start_frame <= 40
	assert ready >= h.descent_end_frame + h.stable_n - 1
	assert descent_end_label_leakage(ready, h.descent_start_frame, h.descent_end_frame) == 0
	# the dataset's end target for frame t points at the READY frame: none of those targets may lie in the descent
	for t in range(ready + 1):
		end_frame = t + (ready - t)
		assert not (h.descent_start_frame <= end_frame < h.descent_end_frame)
	assert descent_end_label_leakage(h.descent_start_frame + 3, h.descent_start_frame, h.descent_end_frame) == 1
	assert descent_end_label_leakage(10, None, None) == 1


def test_hover_descend_ready_blocked_while_moving():
	import numpy as np

	from digital_twin_armigo.vla.sort_carry import HoverDescendSchedule

	h = HoverDescendSchedule()
	# keep moving horizontally at 20 mm/s: settle times out, but hold never becomes stable -> READY never allowed
	for f in range(300):
		h.update(f, np.array([0.02 * f / 30, 0.0, 0.1 + h.h_off_m]), height_err_m=0.0)
		assert not h.ready_allowed()
	assert h.phase == "hold"


def test_noclimb_waypoint_never_climbs_to_transit():
	import numpy as np

	from digital_twin_armigo.vla.sort_carry import noclimb_transit_waypoint

	hold = np.array([0.20, 0.10, 0.07])
	# mid-carry, below transit height: waypoint above the hold pose at the current height (no climb)
	wp = noclimb_transit_waypoint([0.05, 0.0, 0.115], hold, 0.12)
	assert np.allclose(wp, [0.20, 0.10, 0.115])
	# above transit height: capped at the demo transit height
	wp = noclimb_transit_waypoint([0.05, 0.0, 0.15], hold, 0.12)
	assert np.isclose(wp[2], 0.12)
	# low near the plate: floored at hold + min_descent so the last leg is a real descent
	wp = noclimb_transit_waypoint([0.15, 0.10, 0.08], hold, 0.12, min_descent_m=0.04)
	assert np.isclose(wp[2], 0.11)
	# already at the waypoint (hovering over the target): no zero-length first leg
	assert noclimb_transit_waypoint([0.205, 0.10, 0.115], hold, 0.12) is None
	# demo-like start (far away at transit height) reproduces the demo transit point
	wp = noclimb_transit_waypoint([-0.1, 0.0, 0.12], hold, 0.12)
	assert np.allclose(wp, [0.20, 0.10, 0.12])
