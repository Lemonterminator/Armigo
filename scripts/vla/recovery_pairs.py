"""Recovery pairing: when the scripted first grasp fails, is the retry better scripted or by ACT?

Per layout and condition (static / bias / shift, agent/grasp_perturb.py): the hybrid twin runs the G0 contract prefix
(drift cameras, vote + drift alarm) and the scripted open grasp (``--open-scale`` free-space approach, the M2a open arm)
with the student off. A stable hand-off ends the trial. When the first grasp fails on a deployable signal (an error code:
``no_clamp``, ``BRICK_LOST``, ...), the post-failure state is snapshotted (act_grasp.GraspPrefix machinery) and each
recovery arm starts from it:

1. let go where the gripper is (open, rise 6 cm; twin_mujoco._retry's ``let_go``), to the rest pose (clear top view),
2. re-localise (the graph's ``localize`` node: vote, wrist ring, pin; the drift alarm's recalibrate retry),
3. one grasp: ``script`` (the scripted open grasp) or ``act`` (the frozen ACT checkpoint, live wrist, public executor;
   a policy fault with empty jaws falls back to the scripted grasp as deployed, counted in ``fallback``).

Bias condition: the perception bias is a property of the first grasp's perception in M2a; here it is either re-applied
to the retry's perception (``persist``: a systematic error) or not (``fresh``). Both are run, each with both arms. Shift:
the displacement fires once (first attempt); the retry sees the brick where it ended up.

A first-attempt failure without an error code (the controller believes it holds) gets no recovery and counts as a
failure of every arm. Outcome per arm: the retry's stable hand-off (agent/handoff.py, truth verified), its error,
frames from the failure to the hand-off (recovery time), policy faults.

	PYTHONPATH=src ARMIGO_CALIB_CACHE=<scratch>/calib_cache python scripts/vla/recovery_pairs.py \\
		--seed0 9730001 --n 400 --out <scratch>/speedacc/recovery --ckpt <scratch>/grpo/r1/iter-0060
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(p) not in sys.path:
		sys.path.insert(0, str(p))
from digital_twin_armigo.core.local_paths import local_path


def _arms(cond: str, check: bool) -> list[tuple[str, str]]:
	"""(arm, bias mode) pairs run from the snapshot."""
	modes = ("persist", "fresh") if cond == "bias" else ("-",)
	arms = [(a, m) for m in modes for a in ("script", "act")]
	if check:
		arms.append(("script", modes[0]))  # repeat: the snapshot restore must reproduce the scripted retry exactly
	return arms


def _summary(twin, clock, error, frame0: int, *, student: bool) -> dict:
	h = clock.summary(twin.segments, student=student)
	return {
		"stable": bool(h.get("stable_handoff")),
		"error": error,
		"handoff_rel": h.get("handoff"),
		"grasp_start": h.get("grasp_start"),
		"frames_from_failure": (int(clock.handoff_frame - frame0) if clock.handoff_frame is not None else None),
		"end_frame": int(twin.ep.n_frames),
		"brick_xyz": np.round(np.asarray(twin.cell.brick_pos(), dtype=np.float64), 5).tolist(),
		"tcp_xyz": np.round(np.asarray(twin.cell.tcp_pos(), dtype=np.float64), 5).tolist(),
		"false_held": bool(h.get("false_held")),
		"tilt_deg": _tilt_deg(twin.cell),
	}


def _tilt_deg(cell) -> float:
	"""Angle between the brick's z axis and the world z axis (truth diagnostic: a tipped brick)."""
	rot = np.asarray(cell.data.xmat[cell.brick_body], dtype=np.float64).reshape(3, 3)
	return round(float(np.degrees(np.arccos(np.clip(abs(rot[2, 2]), -1.0, 1.0)))), 2)


def _recover(twin, arm: str, bias_mode: str, policy, plan, expert_overrides: dict | None = None) -> dict:
	"""Let go, ready, re-localise, one grasp (``arm``) from the current (post-failure) state."""
	from digital_twin_armigo.agent.act_grasp import _verify_hold, run_localize
	from digital_twin_armigo.agent.handoff import DEFAULT_HANDOFF, GraspClock

	frame0 = int(twin.ep.n_frames)
	twin.clock = None
	ex0 = twin.expert
	params = ex0.p
	if expert_overrides:  # the retry's scripted grasp parameters (scripts/vla/final_m3.py: open 0.80x for every arm)
		from dataclasses import replace

		params = replace(params, **expert_overrides)
	ex = twin._make_expert(params, ex0.rp)
	ex.last = twin.cell.joints().copy()
	twin.expert = ex
	twin._contact.reset()
	twin.student_grasp = False

	def let_go():  # open where the gripper is, then rise (twin_mujoco._retry)
		q = ex.last.copy()
		q[5] = ex.p.open_g
		yield from ex._move(q, ex.p.close_s, "place")
		up = ex._ik(twin.cell.tcp_pos() + np.array([0.0, 0.0, 0.06]), q, float(q[4]))
		up[5] = ex.p.open_g
		yield from ex._move(up, ex.p.descend_s, "place")

	twin.event("recovery", arm=arm, bias_mode=bias_mode)
	error = twin._execute(let_go())
	twin.held = None
	twin._grip_from_brick = None
	twin.brick_est = None
	if not error:
		# To the rest pose (twin_mujoco._clear_top_depth's move): the localize node reads the top view where the arm
		# is, and at the ready pose the arm hides part of the brick (wrong footprint -> wrong size and yaw).
		def clear_view():  # the name maps it to the "prepare" (clear_view) segment
			q_rest = ex.q_start.copy()
			q_rest[5] = ex.p.open_g
			yield from ex._move(q_rest, ex._carry_secs(q_rest, ex.p.ready_move_s, 1.0), "approach")
			yield from ex._hold(ex.p.final_hold_s, "approach")

		error = twin._execute(clear_view())
	if not error:
		error = run_localize(twin)
	clock = GraspClock(DEFAULT_HANDOFF)
	if error:
		return {"stage": "relocalise", **_summary(twin, clock, error, frame0, student=arm == "act")}
	clock.reset(z0=float(twin.cell.brick_pos()[2]))
	twin.clock = clock
	if plan is not None:
		twin.perceive_bias = plan if bias_mode == "persist" else None
		twin._bias_done = False
	faults0 = int(getattr(twin, "policy_faults", 0))
	n_ev = len(twin.record.events)
	if arm == "act":
		twin.segment_policy = policy
		twin.student_grasp = True
	error = twin._grasp()
	if not error and twin.held is not None and not twin.expert.lost:
		_verify_hold(twin, clock)
	out = {"stage": "grasp", **_summary(twin, clock, error, frame0, student=arm == "act")}
	out["policy_faults"] = int(getattr(twin, "policy_faults", 0)) - faults0
	out["fallback"] = False
	out["fallback"] = any(e.get("kind") == "policy_fault_regrasp" for e in twin.record.events[n_ev:])
	twin.clock = None
	twin.student_grasp = False
	return out


def _case(args: tuple) -> dict:
	seed, cond, out, url, cfg = args
	from eval_act_grasp import make_case

	from digital_twin_armigo.agent.act_grasp import GraspPrefix, _build_twin, _run_prefix, _verify_hold
	from digital_twin_armigo.agent.grasp_perturb import DescentShift, plan_for
	from digital_twin_armigo.agent.handoff import DEFAULT_HANDOFF, GraspClock
	from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams

	plan = plan_for(seed, cond)
	case = make_case(seed)
	row: dict = {"seed": seed, "condition": cond, "plan": plan.as_dict()}
	s = cfg["open_scale"]
	try:
		twin, trace = _build_twin(
			case,
			out / f"case-{seed}",
			policy=None,
			hybrid=True,
			localise="vote",
			drift_alarm=True,
			executor="public",
			prior_source="perceived",
			expert_overrides={"hover_move_s": ExpertParams.hover_move_s * s, "descend_s": ExpertParams.descend_s * s},
		)
		twin.student_grasp = False
		z0, error = _run_prefix(twin)
		row["prefix_error"] = error
		if error:
			trace.finish(row, {"engine": "mujoco", "case": list(case)})
			return row
		shift = DescentShift(plan) if cond == "shift" else None
		clock = GraspClock(DEFAULT_HANDOFF)
		clock.reset(z0=z0)
		twin.clock = clock
		twin.perturb = shift
		if cond == "bias":
			twin.perceive_bias = plan
		error = twin._grasp()
		if not error and twin.held is not None and not twin.expert.lost:
			_verify_hold(twin, clock)
		row["first"] = _summary(twin, clock, error, int(clock.grasp_start or 0), student=False)
		row["shift"] = None if shift is None else shift.record
		twin.perturb = None
		twin.clock = None
		if row["first"]["stable"] or not error:
			row["recovery"] = None if row["first"]["stable"] else "undetected"
			trace.finish(row, {"engine": "mujoco", "case": list(case)})
			return row
		snap = GraspPrefix.__new__(GraspPrefix)
		snap.twin, snap.trace, snap.case, snap.trial_kw = twin, trace, case, {}
		snap._take_snapshot()
		row["recovery"] = "run"
		row["arms"] = []
		for arm, mode in _arms(cond, cfg["check"]):
			snap.restore()
			policy = None
			if arm == "act":
				from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

				policy = ChunkClientPolicy(RemoteChunkPredictor(url, timeout_s=30.0), replan_interval=50)
			try:
				r = _recover(twin, arm, mode, policy, plan if cond == "bias" else None)
			except Exception as e:  # noqa: BLE001 - a crashed retry is a reported failure
				r = {"stage": "crash", "stable": False, "error": f"crash:{type(e).__name__}:{e}"[:300]}
			finally:
				if policy is not None:
					policy.close()
			row["arms"].append({"arm": arm, "bias_mode": mode, **r})
		trace.finish(row, {"engine": "mujoco", "case": list(case)})
	except Exception as e:  # noqa: BLE001 - a crashed trial is a reported failure
		row["crash"] = f"{type(e).__name__}: {e}"[:300]
	return row


def main(argv: list[str] | None = None) -> int:
	from eval_closed_loop import managed_policy_server

	from digital_twin_armigo.vla.eval_seeds import SPEEDACC_RECOVERY_RANGE

	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--seed0", type=int, default=SPEEDACC_RECOVERY_RANGE.start)
	ap.add_argument("--n", type=int, default=400)
	ap.add_argument("--seeds", default=None, help="comma-separated explicit seeds (overrides --seed0/--n)")
	ap.add_argument("--conditions", default="static,bias,shift")
	ap.add_argument("--ckpt", type=Path, default=local_path("scratch", "grpo/r1/iter-0060"))
	ap.add_argument("--open-scale", type=float, default=0.80)
	ap.add_argument("--check", action="store_true", help="repeat the scripted retry (snapshot determinism check)")
	ap.add_argument("--workers", type=int, default=14)
	a = ap.parse_args(argv)
	seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(range(a.seed0, a.seed0 + a.n))
	if any(s not in SPEEDACC_RECOVERY_RANGE for s in seeds):
		ap.error(f"recovery layouts come from {SPEEDACC_RECOVERY_RANGE}")
	cfg = {"open_scale": a.open_scale, "check": a.check}
	a.out.mkdir(parents=True, exist_ok=True)
	(a.out / "protocol.json").write_text(
		json.dumps(
			{"seeds": [seeds[0], seeds[-1], len(seeds)], "conditions": a.conditions, "ckpt": str(a.ckpt), **cfg}
		),
		encoding="utf-8",
	)
	with managed_policy_server(ckpt=a.ckpt, precision="fp32") as url:
		for cond in a.conditions.split(","):
			out = a.out / cond
			if (out / "results.jsonl").exists():
				print(f"[recovery] skip {cond} (done)", flush=True)
				continue
			out.mkdir(parents=True, exist_ok=True)
			rows = []
			with ProcessPoolExecutor(a.workers) as pool, (out / "partial.jsonl").open("w", encoding="utf-8") as fh:
				for r in pool.map(_case, [(s, cond, out, url, cfg) for s in seeds]):
					rows.append(r)
					fh.write(json.dumps(r, default=str) + "\n")
					fh.flush()
					if len(rows) % 25 == 0:
						print(f"[recovery] {cond} {len(rows)}/{len(seeds)}", flush=True)
			(out / "partial.jsonl").replace(out / "results.jsonl")
			first = sum(bool((r.get("first") or {}).get("stable")) for r in rows)
			rec = [r for r in rows if r.get("recovery") == "run"]
			msg = f"[recovery] {cond}: first {first}/{len(rows)}, recovery runs {len(rec)}"
			for arm, mode in _arms(cond, False):
				ok = sum(
					any(x["arm"] == arm and x["bias_mode"] == mode and x["stable"] for x in r["arms"]) for r in rec
				)
				msg += f", {arm}/{mode} {ok}"
			print(msg, flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
