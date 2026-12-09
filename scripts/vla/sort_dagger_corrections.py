#!/usr/bin/env python
"""DAgger correction collection for the SmolVLA sort curriculum (sim env).

Input is a student pass from ``sort_eval.py --record-trace`` on the round's fresh training starts. For each branch
the pre-registered plan picks restore points along the student trajectory (every ``--every`` frames; for failed
branches also ``fail-10`` and ``fail-30``). A restore point is reproduced exactly by restoring the held-brick start
and replaying the student's logged arm commands (MuJoCo is deterministic for identical commands; the replayed brick
position is checked against the logged one). From there the realistic teacher (same settings as the train512
collection: 23.8 mm teacher height, protocol monitor, terminal zero frame) carries to the instructed plate in this
independent copy. A correction is kept only if the teacher reaches a monitor-accepted READY without collision or
drop and the fixed open-jaw release settles in the instructed plate. Kept segments are written as ordinary sort
episodes whose ``segment_frame`` continues from the restore frame, so observations are the student's states.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.sort_carry import (  # noqa: E402
	DEFAULT_DETECTOR,
	AbovePlateHandoffMonitor,
	SORT_PLATES,
	_step_and_check,
	_update_lost_watch,
	close_twin,
	make_sort_task,
	restore_held_start,
	HoverDescendSchedule,
	run_teacher_carry_and_hold,
	write_sort_episode,
)

_SCORER = None
# Replay of the logged commands reproduces the student state to ~0.2 mm (not bit-exact: a residual difference
# appears at the first step and stays flat, see the DAgger report); 2 mm keeps the restore point at the student state
# for this task (plate radius ~50 mm, height window 6 mm) while rejecting a real divergence.
REPLAY_TOL_M = 2e-3


def _init_worker(detector_path: str) -> None:
	global _SCORER
	if str(ROOT / "src") not in sys.path:
		sys.path.insert(0, str(ROOT / "src"))
	from digital_twin_armigo.inspection.scorer import default_sup_scorer

	_SCORER = default_sup_scorer(Path(detector_path))


def failure_frame(b: dict[str, Any]) -> int | None:
	"""Frame of the student's failure (None for a successful branch)."""
	if b.get("success"):
		return None
	n = len(b.get("trace") or [])
	if b.get("ready_signal_frame") is not None and not b.get("brick_lost"):
		return int(b["ready_signal_frame"])
	return n


def failure_kind(b: dict[str, Any]) -> str:
	if b.get("brick_lost"):
		return "drop"
	if b.get("timeout"):
		return "timeout"
	if b.get("wrong_plate_ready"):
		return "wrong_plate"
	if b.get("ready_rejected"):
		return f"reject:{b.get('ready_reject_reason')}"
	return str(b.get("outcome"))


def wrong_direction_frame(
	trace: list[dict[str, Any]],
	target_xy: Any,
	other_xy: Any,
	*,
	min_speed_mps: float = 0.010,
	consecutive: int = 5,
	fps: float = 30.0,
) -> int | None:
	"""First frame t0 starting a run of >= ``consecutive`` frames whose TCP horizontal velocity points more toward the
	non-instructed plate than toward the instructed one (positive projection on it, speed >= ``min_speed_mps``)."""
	tgt = np.asarray(target_xy, dtype=np.float64)[:2]
	oth = np.asarray(other_xy, dtype=np.float64)[:2]
	run = 0
	for t in range(1, len(trace)):
		p0 = np.asarray(trace[t - 1]["tcp_pos"], dtype=np.float64)[:2]
		p1 = np.asarray(trace[t]["tcp_pos"], dtype=np.float64)[:2]
		v = (p1 - p0) * fps
		speed = float(np.linalg.norm(v))
		hit = False
		if speed >= min_speed_mps:
			u_t = tgt - p1
			u_o = oth - p1
			n_t = float(np.linalg.norm(u_t))
			n_o = float(np.linalg.norm(u_o))
			if n_t > 1e-9 and n_o > 1e-9:
				c_t = float(v @ u_t) / (speed * n_t)
				c_o = float(v @ u_o) / (speed * n_o)
				hit = c_o > 0.0 and c_o > c_t
		run = run + 1 if hit else 0
		if run >= consecutive:
			return t - consecutive + 1
	return None


def plan_restore_points(
	rows: list[dict[str, Any]],
	*,
	every: int,
	fail_offsets: list[int],
	cap: int,
	seed: int,
	plates: dict[int, dict[str, Any]] | None = None,
	wrongdir_offsets: tuple[int, ...] = (0, 10),
	wrongdir_consecutive: int = 5,
) -> dict[str, Any]:
	"""Restore points; priority under ``cap``: failure points, wrong-direction points (if ``plates`` given), periodic."""
	periodic: list[dict[str, Any]] = []
	fail_pts: list[dict[str, Any]] = []
	wd_pts: list[dict[str, Any]] = []
	n_wrongdir_branches = 0
	for r in rows:
		for plate in SORT_PLATES:
			b = r[plate]
			n = len(b.get("trace") or [])
			ff = failure_frame(b)
			fk = None if ff is None else failure_kind(b)
			limit = n if ff is None else min(n, ff)
			taken: set[int] = set()
			if ff is not None:
				for off in fail_offsets:
					t = ff - off
					if 1 <= t < n and t not in taken:
						taken.add(t)
						fail_pts.append({"index": r["index"], "plate": plate, "t": t, "source": f"fail-{off}", "fail_kind": fk})
			if plates is not None:
				other = "pink" if plate == "green" else "green"
				t0 = wrong_direction_frame(b.get("trace") or [], plates[r["index"]][plate], plates[r["index"]][other], consecutive=wrongdir_consecutive)
				if t0 is not None:
					n_wrongdir_branches += 1
					for off in wrongdir_offsets:
						t = t0 - off
						if 1 <= t < n and t not in taken:
							taken.add(t)
							wd_pts.append({"index": r["index"], "plate": plate, "t": t, "source": f"wrongdir-{off}", "fail_kind": fk})
			for t in range(every, limit, every):
				if t not in taken:
					periodic.append({"index": r["index"], "plate": plate, "t": t, "source": "periodic", "fail_kind": fk})
	rng = random.Random(seed)
	rng.shuffle(periodic)
	priority = fail_pts + wd_pts
	room = max(0, cap - len(priority))
	chosen = priority[:cap] + periodic[:room]
	chosen.sort(key=lambda d: (d["index"], d["plate"], d["t"]))
	return {
		"n_periodic_available": len(periodic),
		"n_fail_points": len(fail_pts),
		"n_wrongdir_points": len(wd_pts),
		"n_wrongdir_branches": n_wrongdir_branches,
		"n_requested": len(chosen),
		"points": chosen,
	}


def excursion_stats(vals: list[float], median_max_m: float = 0.005, big_m: float = 0.020, big_frac_max: float = 0.05) -> dict[str, Any]:
	"""Max upward TCP excursion in the first 30 teacher frames; r1b pre-training gate: median <= 5 mm, <= 5% > 20 mm."""
	if not vals:
		return {"n": 0, "pass": False}
	a = np.asarray(vals, dtype=np.float64)
	frac_big = float(np.mean(a > big_m))
	med = float(np.median(a))
	return {
		"n": int(a.size),
		"median_m": round(med, 5),
		"p95_m": round(float(np.quantile(a, 0.95)), 5),
		"max_m": round(float(a.max()), 5),
		"frac_gt_20mm": round(frac_big, 4),
		"pass": bool(med <= median_max_m and frac_big <= big_frac_max),
	}


def hover_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
	"""r1c teacher logs: end-label leakage into the descent (accepted segments), descent duration, xy offset at descent."""
	acc = [x for x in results if x["accepted"] and x.get("hover")]

	def q(vals: list[float]) -> dict[str, Any]:
		if not vals:
			return {"n": 0}
		a = np.asarray(vals, dtype=np.float64)
		return {"n": int(a.size), "p10": round(float(np.quantile(a, 0.1)), 5), "p50": round(float(np.median(a)), 5), "p90": round(float(np.quantile(a, 0.9)), 5), "max": round(float(a.max()), 5)}

	return {
		"n_accepted_with_hover": len(acc),
		"end_label_leakage": int(sum(int(x["hover"]["end_label_leakage"]) for x in acc)),
		"descent_frames": q([x["hover"]["descent_frames"] for x in acc if x["hover"]["descent_frames"] is not None]),
		"settle_frames": q([x["hover"]["settle_frames"] for x in acc]),
		"tcp_offset_xy_at_descent_m": q([x["hover"]["tcp_offset_xy_at_descent_m"] for x in acc if x["hover"]["tcp_offset_xy_at_descent_m"] is not None]),
		"ready_minus_descent_end_frames": q([x["ready_frame"] - x["hover"]["descent_end_frame"] for x in acc if x["hover"]["descent_end_frame"] is not None]),
		"ignored_ready_triggers_total": int(sum(x["hover"]["ignored_ready_triggers"] for x in acc)),
	}


def _worker(task: dict[str, Any]) -> dict[str, Any]:
	pt = task["point"]
	out = {k: pt[k] for k in ("index", "plate", "t", "source", "fail_kind")}
	start_dir = Path(task["start_dir"])
	cmds = np.asarray(task["cmds"], dtype=np.float64)
	render_steps = set(int(x) for x in task["render_steps"])
	t_restore = int(pt["t"])
	with tempfile.TemporaryDirectory(prefix="armigo-dagger-", ignore_cleanup_errors=True) as tmp:
		twin, meta = restore_held_start(start_dir, _SCORER, Path(tmp) / "roll", video=False)
		try:
			held = float(meta["held_grip_cmd"])
			# Mirror the student loop exactly: monitor.observe every frame and a render at every replan frame
			# (rendering runs mj_forward, which updates solver warm-start state, and draws depth-noise RNG).
			monitor = AbovePlateHandoffMonitor(
				task["monitor_h_m"], tol_down_m=task["tol_down_m"], tol_up_m=task["tol_up_m"], clearance_bias_m=task["bias_m"]
			)
			q_prev = np.asarray(meta["q_prev"], dtype=np.float64)
			prev_action = np.asarray(meta["prev_action"], dtype=np.float64)
			for step in range(t_restore):
				obs = twin._observe()
				if step > 0 and _update_lost_watch(twin, obs):
					out.update(accepted=False, reason="replay_lost")
					return out
				monitor.observe(twin, obs)
				if step in render_steps:
					twin.record._render(twin.cell)
				cmd = np.concatenate([cmds[step], [held]])
				st = _step_and_check(twin, obs, cmd, "place")
				q_prev = np.asarray(obs["q"], dtype=np.float64).copy()
				prev_action = st["target"].copy()
				if st["fault"]:
					out.update(accepted=False, reason=f"replay_fault:{st['fault']}")
					return out
			err = float(np.max(np.abs(np.asarray(twin.cell.brick_pos()) - np.asarray(task["brick_pos_expected"]))))
			out["replay_err_m"] = err
			if err > REPLAY_TOL_M:
				out.update(accepted=False, reason="replay_mismatch")
				return out
			meta2 = {**meta, "q_prev": q_prev.tolist(), "prev_action": prev_action.tolist()}
			tr = run_teacher_carry_and_hold(
				twin,
				meta2,
				pt["plate"],
				task["teacher_h_m"],
				max_frames=task["max_frames"],
				record_frames=True,
				do_release=True,
				clearance_bias_m=task["bias_m"],
				tol_down_m=task["tol_down_m"],
				tol_up_m=task["tol_up_m"],
				monitor_target_height_m=task["monitor_h_m"],
				record_terminal_zero_frame=True,
				takeover=task.get("takeover", "transit"),
				takeover_clear_margin_m=task.get("clear_margin_m", 0.015),
				noclimb_min_descent_m=task.get("min_descent_m", 0.040),
				hover_schedule=HoverDescendSchedule(hover_m=task["hover_m"], speed_mps=task["descent_speed_mps"])
				if task.get("hover_m")
				else None,
			)
		finally:
			close_twin(twin)
	out["max_up_first30_m"] = tr.get("max_up_first30_m")
	out["takeover_lift_m"] = tr.get("takeover_lift_m")
	if tr.get("hover") is not None:
		out["hover"] = tr["hover"]
	if tr["brick_lost"]:
		reason = "teacher_drop"
	elif tr["collision_any"]:
		reason = "teacher_collision"
	elif not tr["ready_accepted"]:
		reason = f"teacher_{tr['outcome']}"
	elif not (tr.get("release") or {}).get("settled_in_target", False):
		reason = f"teacher_drop_miss:{(tr.get('release') or {}).get('settled_plate')}"
	else:
		reason = None
	if reason is not None:
		out.update(accepted=False, reason=reason)
		return out
	rows = tr["recorded_rows"]
	for r in rows:
		r["segment_frame"] = int(r["segment_frame"]) + t_restore
	ep_dir = Path(task["ep_dir"])
	write_sort_episode(
		ep_dir,
		meta={
			"case": meta["case"],
			"target_plate": pt["plate"],
			"instruction": make_sort_task(pt["plate"])["instruction"],
			"near_plate": meta["actual_near_plate"],
			"green_on_left": bool(meta["green_on_left"]),
			"height_m": float(task["teacher_h_m"]),
			"monitor_target_height_m": float(task["monitor_h_m"]),
			"ready_frame": tr["ready_frame"],
			"has_terminal_zero_frame": bool(tr.get("has_terminal_zero_frame", False)),
			"dagger": {"restore_frame": t_restore, "source": pt["source"], "fail_kind": pt["fail_kind"], "start_dir": str(start_dir), "hover": tr.get("hover")},
		},
		rows=rows,
		images=tr["recorded_images"],
	)
	out.update(accepted=True, ep_dir=str(ep_dir), n_frames=len(rows), ready_frame=tr["ready_frame"])
	return out


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--student-summary", type=Path, required=True)
	p.add_argument("--protocol", type=Path, required=True)
	p.add_argument("--out", type=Path, required=True, help="correction dataset dir (episodes ep_XXXX)")
	p.add_argument("--every", type=int, default=30)
	p.add_argument("--fail-offsets", type=int, nargs="+", default=[10, 30])
	p.add_argument("--cap", type=int, default=1024)
	p.add_argument("--seed", type=int, default=20261203)
	p.add_argument("--workers", type=int, default=8)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--max-points", type=int, default=None, help="smoke test only")
	p.add_argument("--no-wrongdir", action="store_true", help="skip the wrong-direction restore points")
	p.add_argument("--wrongdir-consecutive", type=int, default=5)
	p.add_argument("--takeover", choices=["transit", "direct", "noclimb"], default="transit")
	p.add_argument("--min-descent", type=float, default=0.040, help="noclimb: floor of the transit height above the hold pose (m)")
	p.add_argument("--clear-margin", type=float, default=0.015, help="direct takeover: min brick-bottom clearance above plate rims (m)")
	p.add_argument("--hover-m", type=float, default=0.0, help="r1c: settle this far above the hand-off height, then descend vertically (needs --takeover direct)")
	p.add_argument("--descent-speed", type=float, default=0.012, help="r1c: constant vertical descent speed (m/s)")
	args = p.parse_args(argv)
	if args.out.exists() and any(args.out.iterdir()):
		raise SystemExit(f"{args.out} is not empty")
	args.out.mkdir(parents=True, exist_ok=True)

	proto = json.loads(args.protocol.read_text(encoding="utf-8"))
	monitor_h = float(proto["handoff_height_m"])
	bias = float(proto.get("clearance_bias_m", 0.0))
	teacher_h = float(proto.get("teacher_height_m", monitor_h + bias))
	tol_down = float(proto["handoff_tol_down_m"]) if proto.get("handoff_tol_down_m") is not None else None
	tol_up = float(proto["handoff_tol_up_m"]) if proto.get("handoff_tol_up_m") is not None else None
	max_frames = int(proto["max_carry_frames"])

	student = json.loads(args.student_summary.read_text(encoding="utf-8"))
	rows = sorted(student["layout_rows"], key=lambda r: r["index"])
	plates = None
	if not args.no_wrongdir:
		plates = {}
		for r in rows:
			sm = json.loads((Path(r["start_dir"]) / "start_meta.json").read_text(encoding="utf-8"))
			plates[r["index"]] = sm["true_bowls"]
	plan = plan_restore_points(rows, every=args.every, fail_offsets=list(args.fail_offsets), cap=args.cap, seed=args.seed, plates=plates,
		wrongdir_consecutive=args.wrongdir_consecutive,
	)
	(args.out.parent / f"{args.out.name}_restore_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
	points = plan["points"][: args.max_points] if args.max_points else plan["points"]
	by_idx = {r["index"]: r for r in rows}
	tasks = []
	for k, pt in enumerate(points):
		r = by_idx[pt["index"]]
		tr = r[pt["plate"]]["trace"]
		tasks.append(
			{
				"point": pt,
				"start_dir": r["start_dir"],
				"cmds": [row["cmd"] for row in tr[: pt["t"]]],
				"render_steps": [row["step"] for row in tr[: pt["t"]] if int(row.get("step_in_chunk", -1)) == 0],
				"brick_pos_expected": tr[pt["t"]]["brick_pos"],
				"teacher_h_m": teacher_h,
				"monitor_h_m": monitor_h,
				"bias_m": bias,
				"tol_down_m": tol_down,
				"tol_up_m": tol_up,
				"max_frames": max_frames,
				"takeover": args.takeover,
				"clear_margin_m": args.clear_margin,
				"min_descent_m": args.min_descent,
				"hover_m": args.hover_m,
				"descent_speed_mps": args.descent_speed,
				"ep_dir": str(args.out / f"ep_{k:04d}"),
			}
		)
	t0 = time.perf_counter()
	results = []
	with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"), initializer=_init_worker, initargs=(str(args.detector),)) as pool:
		for i, res in enumerate(pool.map(_worker, tasks, chunksize=1)):
			results.append(res)
			if (i + 1) % 64 == 0 or i + 1 == len(tasks):
				acc = sum(1 for x in results if x["accepted"])
				print(f"[dagger] {i + 1}/{len(tasks)} accepted={acc} ({time.perf_counter() - t0:.0f}s)", flush=True)
	reasons = Counter(x.get("reason") for x in results if not x["accepted"])
	by_source: dict[str, dict[str, int]] = {}
	for x in results:
		key = x["source"] if x["source"] == "periodic" else f"{x['source']}:{x['fail_kind']}"
		d = by_source.setdefault(key, {"requested": 0, "accepted": 0})
		d["requested"] += 1
		d["accepted"] += int(x["accepted"])
	errs = [x["replay_err_m"] for x in results if "replay_err_m" in x]
	exc = excursion_stats([x["max_up_first30_m"] for x in results if x.get("max_up_first30_m") is not None])
	exc_acc = excursion_stats([x["max_up_first30_m"] for x in results if x["accepted"] and x.get("max_up_first30_m") is not None])
	summary = {
		"student_summary": str(args.student_summary),
		"protocol": str(args.protocol),
		"every": args.every,
		"fail_offsets": list(args.fail_offsets),
		"cap": args.cap,
		"seed": args.seed,
		"plan_counts": {k: v for k, v in plan.items() if k != "points"},
		"requested": len(results),
		"accepted": sum(1 for x in results if x["accepted"]),
		"rejected_by_reason": dict(reasons),
		"by_source": by_source,
		"accepted_frames": int(sum(x.get("n_frames", 0) for x in results)),
		"replay_err_max_m": max(errs) if errs else None,
		"takeover": args.takeover,
		"clear_margin_m": args.clear_margin,
		"min_descent_m": args.min_descent,
		"wrongdir_consecutive": args.wrongdir_consecutive,
		"excursion_first30_all_segments": exc,
		"excursion_first30_accepted": exc_acc,
		"n_takeover_lifted": sum(1 for x in results if (x.get("takeover_lift_m") or 0) > 0),
		"hover_m": args.hover_m,
		"descent_speed_mps": args.descent_speed,
		"hover_stats": hover_stats(results) if args.hover_m else None,
		"accepted_frac": round(sum(1 for x in results if x["accepted"]) / max(1, len(results)), 4),
		"wall_s": round(time.perf_counter() - t0, 1),
		"results": results,
	}
	(args.out.parent / f"{args.out.name}_collection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
	print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
